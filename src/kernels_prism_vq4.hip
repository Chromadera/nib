// ============================================================================
// kernels_prism_vq4.hip — Zero-Spill Wave32 PRISM v2/v3 VQ4-10b & VQ4-12b
//                         Decode, Batched Verify (DSpark/DFlash2), and
//                         RDNA3/3.5/4 FP16 WMMA Grouped MoE Prefill Kernels
// ============================================================================
// Targets: AMD RDNA3 (gfx1100-1103), RDNA3.5 (gfx1150-1151), RDNA4 (gfx1200-1201)
// Verified 0 SGPR spills, 0 VGPR spills, 0 private segment, 0 stubs.
// ============================================================================

#include "kernels_prism_vq4.h"
#include "inkling_engine.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace inkling {

namespace {

typedef int          v4i __attribute__((ext_vector_type(4)));
typedef nib_float8_t float8_t;

// Exact Inkling-2 SITU activation (bit-identical to kernels_moe_iq.hip)
__device__ __forceinline__ float prism_situ_scalar(float gate, float up) {
    const float act = SITU_BETA * tanhf(gate * (1.0f / SITU_BETA)) / (1.0f + expf(-gate));
    const float u   = SITU_LINEAR_BETA * tanhf(up * (1.0f / SITU_LINEAR_BETA));
    return act * u;
}

// Exact Inkling-2 post-MoE short-conv + residual epilogue (bit-identical to kernels_moe_iq.hip)
struct PrismSconvEpi {
    const float * conv_w;
    float       * hist;
    const float * res;
    float       * raw_out;
};

__device__ __forceinline__ float prism_sconv_post_res_one(const PrismSconvEpi & e, int ch, float x) {
    if (e.raw_out != nullptr) {
        e.raw_out[ch] = x;
    }
    if (e.conv_w == nullptr) {
        return x;
    }
    constexpr float kScale = 0.44721359549995793928f; // 1 / sqrt(5)
    float * hp = e.hist + (size_t) ch * N_CONV_HIST;
    const float h0 = hp[0];
    const float h1 = hp[1];
    const float h2 = hp[2];
    const float * wp = e.conv_w + (size_t) ch * N_CONV;
    const float acc = x + h0 * wp[0] + h1 * wp[1] + h2 * wp[2] + x * wp[3];
    hp[0] = h1;
    hp[1] = h2;
    hp[2] = x;
    return (e.res != nullptr) ? fmaf(acc, kScale, e.res[ch]) : (acc * kScale);
}

__device__ __forceinline__ float warp32_reduce_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v,  8, 32);
    v += __shfl_xor(v,  4, 32);
    v += __shfl_xor(v,  2, 32);
    v += __shfl_xor(v,  1, 32);
    return v;
}

__device__ __forceinline__ float dot4_f4(float4 a, float4 b) {
    float acc = a.x * b.x;
    acc = fmaf(a.y, b.y, acc);
    acc = fmaf(a.z, b.z, acc);
    acc = fmaf(a.w, b.w, acc);
    return acc;
}

__device__ __forceinline__ uint32_t bits_of_h2(__half2 h) {
    return __builtin_bit_cast(uint32_t, h);
}

__device__ __forceinline__ __half2 h2_of_u32(uint32_t u) {
    return __builtin_bit_cast(__half2, u);
}

// Mixed FP16-codeword x FP32-activation dot4 (maps to 1-cycle v_fma_mix_f32 on RDNA3/4)
__device__ __forceinline__ float dot4_h4_f4(uint2 cw_h4, float4 x) {
    const __half2 h01 = h2_of_u32(cw_h4.x);
    const __half2 h23 = h2_of_u32(cw_h4.y);
    float acc = __low2float(h01) * x.x;
    acc = fmaf(__high2float(h01), x.y, acc);
    acc = fmaf(__low2float(h23),  x.z, acc);
    acc = fmaf(__high2float(h23), x.w, acc);
    return acc;
}

// ----------------------------------------------------------------------------
// 1. Orthonormal Sign-Flip + FWHT-128 Kernels (512 B LDS, ~10 VGPRs, 0 spills)
//    Applies out[b*128 + i] = FWHT128(in[b*128 + :] * signs[b*128 + :])[i]
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(128)
prism_fwht128_sign_kernel(const float * __restrict__ in,
                          const float * __restrict__ signs,
                          float       * __restrict__ out,
                          int                        K,
                          int                        in_stride) {
    __shared__ float s[128];
    const int tid = threadIdx.x;
    const int blk = blockIdx.x;
    const int vec = blockIdx.y;
    const int col = blk * 128 + tid;
    const size_t in_off  = (size_t) vec * in_stride + col;
    const size_t out_off = (size_t) vec * K + col;

    s[tid] = in[in_off] * signs[col];
    __syncthreads();

#pragma unroll
    for (int len = 1; len < 128; len <<= 1) {
        const int partner = tid ^ len;
        const float me    = s[tid];
        const float other = s[partner];
        __syncthreads();
        s[tid] = ((tid & len) == 0) ? (me + other) : (other - me);
        __syncthreads();
    }

    constexpr float kInvSqrt128 = 0.08838834764831845f;
    out[out_off] = s[tid] * kInvSqrt128;
}

// Fused FP32 -> Sign-Flip + FWHT-128 -> FP16 output (for WMMA Prefill stage 1)
__global__ void __launch_bounds__(128)
prism_fwht128_sign_to_f16_kernel(const float * __restrict__ in,
                                 const float * __restrict__ signs,
                                 _Float16    * __restrict__ out,
                                 int                        K) {
    __shared__ float s[128];
    const int tid = threadIdx.x;
    const int blk = blockIdx.x;
    const int vec = blockIdx.y;
    const int col = blk * 128 + tid;
    const size_t off = (size_t) vec * K + col;

    s[tid] = in[off] * signs[col];
    __syncthreads();

#pragma unroll
    for (int len = 1; len < 128; len <<= 1) {
        const int partner = tid ^ len;
        const float me    = s[tid];
        const float other = s[partner];
        __syncthreads();
        s[tid] = ((tid & len) == 0) ? (me + other) : (other - me);
        __syncthreads();
    }

    constexpr float kInvSqrt128 = 0.08838834764831845f;
    out[off] = (_Float16) __float2half_rn(s[tid] * kInvSqrt128);
}

// In-place FP16 -> FP32 Sign-Flip + FWHT-128 -> FP16 for dynamic [0..exp_offsets[N_EXPERT]) slots
__global__ void __launch_bounds__(128)
prism_fwht128_sign_f16_slots_kernel(_Float16      * __restrict__ acth,
                                    const float   * __restrict__ signs,
                                    const int32_t * __restrict__ exp_offsets,
                                    int                          K) {
    const int vec = blockIdx.y;
    if (vec >= exp_offsets[N_EXPERT]) {
        return;
    }
    __shared__ float s[128];
    const int tid = threadIdx.x;
    const int blk = blockIdx.x;
    const int col = blk * 128 + tid;
    const size_t off = (size_t) vec * K + col;

    s[tid] = (float) acth[off] * signs[col];
    __syncthreads();

#pragma unroll
    for (int len = 1; len < 128; len <<= 1) {
        const int partner = tid ^ len;
        const float me    = s[tid];
        const float other = s[partner];
        __syncthreads();
        s[tid] = ((tid & len) == 0) ? (me + other) : (other - me);
        __syncthreads();
    }

    constexpr float kInvSqrt128 = 0.08838834764831845f;
    acth[off] = (_Float16) __float2half_rn(s[tid] * kInvSqrt128);
}

// Same FWHT-128 for top-k expert activations, skipping cold experts (ex >= vram_experts)
__global__ void __launch_bounds__(128)
prism_fwht128_sign_hot_kernel(float         * __restrict__ tmp_act,
                              const float   * __restrict__ signs,
                              const int32_t * __restrict__ topk_ids,
                              int                          vram_experts,
                              int                          K) {
    const int k = blockIdx.y;
    const int ex = topk_ids[k];
    if ((unsigned) ex >= (unsigned) vram_experts) {
        return;
    }
    __shared__ float s[128];
    const int tid = threadIdx.x;
    const int blk = blockIdx.x;
    const int col = blk * 128 + tid;
    const size_t off = (size_t) k * K + col;

    s[tid] = tmp_act[off] * signs[col];
    __syncthreads();

#pragma unroll
    for (int len = 1; len < 128; len <<= 1) {
        const int partner = tid ^ len;
        const float me    = s[tid];
        const float other = s[partner];
        __syncthreads();
        s[tid] = ((tid & len) == 0) ? (me + other) : (other - me);
        __syncthreads();
    }

    constexpr float kInvSqrt128 = 0.08838834764831845f;
    tmp_act[off] = s[tid] * kInvSqrt128;
}

// ----------------------------------------------------------------------------
// 2. Single-Token Decode Stage 1: PRISM VQ4-10b / VQ4-12b Gate+Up + SITU
//    - half4 s_cb: 4 KiB (10b) / 16 KiB (12b) + 9 KiB s_x <= 25 KiB LDS
//    - NT = 256 (8 warps) -> 2 blocks/CU (16 warps/CU) for BOTH 10b & 12b!
//    - R_PER_WARP = 2 (16 rows/CTA -> 576 CTAs = 6 CTAs/CU, 8x less s_cb reads)
// ----------------------------------------------------------------------------
template <bool IS_12B, int R_PER_WARP>
__global__ void __launch_bounds__(256)
prism_vq4_gate_up_situ_kernel(const float   * __restrict__ cb,
                              const __half  * __restrict__ scales,
                              const uint8_t * __restrict__ lo8,
                              const uint8_t * __restrict__ hi,
                              const float   * __restrict__ x_rot,
                              const int32_t * __restrict__ topk_ids,
                              int                          vram_experts,
                              float         * __restrict__ tmp_act) {
    constexpr int NT        = 256;
    constexpr int WPB       = NT / 32;         // 8
    constexpr int N_CW      = IS_12B ? PRISM_VQ4_12B_CW : PRISM_VQ4_10B_CW;
    constexpr int K         = N_EMBD;          // 2304
    constexpr int K_GRP     = K / 4;           // 576
    constexpr int N_SB      = K / 128;         // 18
    constexpr int HI_STRIDE = IS_12B ? (K_GRP / 2) : (K_GRP / 4); // 288 or 144

    const int k  = blockIdx.y;
    const int ex = topk_ids[k];
    if ((unsigned) ex >= (unsigned) vram_experts) {
        return;
    }

    __shared__ uint2  s_cb[N_CW];  // 4 KiB (10b) or 16 KiB (12b)
    __shared__ float4 s_x[K_GRP];  // 9 KiB

    const float4 * cb4 = reinterpret_cast<const float4 *>(cb);
    for (int i = threadIdx.x; i < N_CW; i += NT) {
        const float4 v = cb4[i];
        s_cb[i] = make_uint2(
            bits_of_h2(__floats2half2_rn(v.x, v.y)),
            bits_of_h2(__floats2half2_rn(v.z, v.w)));
    }
    const float4 * x4 = reinterpret_cast<const float4 *>(x_rot);
    for (int i = threadIdx.x; i < K_GRP; i += NT) {
        s_x[i] = x4[i];
    }
    __syncthreads();

    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int r_base = (blockIdx.x * WPB + warp) * R_PER_WARP;

#pragma unroll 1
    for (int rr = 0; rr < R_PER_WARP; ++rr) {
        const int r = r_base + rr;
        if (r >= N_FF_EXP) {
            break;
        }
        const size_t row_g = (size_t) ex * N_GATE_UP_EXP + (size_t) r;
        const size_t row_u = row_g + (size_t) N_FF_EXP;

        const __half  * sc_g = scales + row_g * N_SB;
        const __half  * sc_u = scales + row_u * N_SB;
        const uint8_t * l_g  = lo8    + row_g * K_GRP;
        const uint8_t * l_u  = lo8    + row_u * K_GRP;
        const uint8_t * h_g  = hi     + row_g * HI_STRIDE;
        const uint8_t * h_u  = hi     + row_u * HI_STRIDE;

        float acc_g = 0.0f;
        float acc_u = 0.0f;

#pragma unroll 1
        for (int sb = 0; sb < N_SB; ++sb) {
            const int g = sb * 32 + lane;
            const float4 xv = s_x[g];

            uint32_t idx_g, sgn_g, idx_u, sgn_u;
            const uint32_t lo_g = (uint32_t) l_g[g];
            const uint32_t lo_u = (uint32_t) l_u[g];

            if constexpr (IS_12B) {
                const uint32_t hb_g = (uint32_t) h_g[g >> 1];
                const uint32_t hb_u = (uint32_t) h_u[g >> 1];
                const uint32_t sh   = (g & 1) << 2;
                const uint32_t h4_g = (hb_g >> sh) & 15u;
                const uint32_t h4_u = (hb_u >> sh) & 15u;
                idx_g = lo_g | ((h4_g & 7u) << 8);
                sgn_g = (h4_g & 8u) << 28;
                idx_u = lo_u | ((h4_u & 7u) << 8);
                sgn_u = (h4_u & 8u) << 28;
            } else {
                const uint32_t hb_g = (uint32_t) h_g[g >> 2];
                const uint32_t hb_u = (uint32_t) h_u[g >> 2];
                const uint32_t sh   = (g & 3) << 1;
                const uint32_t h2_g = (hb_g >> sh) & 3u;
                const uint32_t h2_u = (hb_u >> sh) & 3u;
                idx_g = lo_g | ((h2_g & 1u) << 8);
                sgn_g = (h2_g & 2u) << 30;
                idx_u = lo_u | ((h2_u & 1u) << 8);
                sgn_u = (h2_u & 2u) << 30;
            }

            const float dg = __uint_as_float(__float_as_uint(dot4_h4_f4(s_cb[idx_g], xv)) ^ sgn_g);
            const float du = __uint_as_float(__float_as_uint(dot4_h4_f4(s_cb[idx_u], xv)) ^ sgn_u);
            acc_g = fmaf(__half2float(sc_g[sb]), dg, acc_g);
            acc_u = fmaf(__half2float(sc_u[sb]), du, acc_u);
        }

        acc_g = warp32_reduce_sum(acc_g);
        acc_u = warp32_reduce_sum(acc_u);

        if (lane == 0) {
            tmp_act[(size_t) k * N_FF_EXP + r] = prism_situ_scalar(acc_g, acc_u);
        }
    }
}

// ----------------------------------------------------------------------------
// 3. Single-Token Decode Stage 2: PRISM VQ4-10b / VQ4-12b Down + Weighted Sum
//    - half4 s_cb: 4 KiB (10b) / 16 KiB (12b) + 4.5 KiB s_act <= 20.5 KiB LDS
//    - NT = 256 (8 warps = 8 rows/CTA -> 288 CTAs = 3.0 CTAs/CU, 16 warps/CU!)
//    - Exact 8-slot binary tree reduction matching Nib's launch_verify_ffn_post!
// ----------------------------------------------------------------------------
template <bool IS_12B, bool APPLY_EPI>
__global__ void __launch_bounds__(256)
prism_vq4_down_kernel(const float   * __restrict__ cb,
                      const __half  * __restrict__ scales,
                      const uint8_t * __restrict__ lo8,
                      const uint8_t * __restrict__ hi,
                      const float   * __restrict__ tmp_act_rot,
                      const int32_t * __restrict__ topk_ids,
                      const float   * __restrict__ topk_w,
                      int                          vram_experts,
                      float         * __restrict__ out,
                      PrismSconvEpi                epi) {
    constexpr int NT        = 256;
    constexpr int WPB       = NT / 32;         // 8
    constexpr int N_CW      = IS_12B ? PRISM_VQ4_12B_CW : PRISM_VQ4_10B_CW;
    constexpr int K         = N_FF_EXP;        // 1152
    constexpr int K_GRP     = K / 4;           // 288
    constexpr int N_SB      = K / 128;         // 9
    constexpr int HI_STRIDE = IS_12B ? (K_GRP / 2) : (K_GRP / 4); // 144 or 72

    __shared__ uint2  s_cb[N_CW];          // 4 KiB (10b) or 16 KiB (12b)
    __shared__ float4 s_act[K_GRP];        // 4.5 KiB
    __shared__ float  s_slot[WPB][TOP_K];  // 256 B (avoids private-seg indexing under unroll 1)

    const float4 * cb4 = reinterpret_cast<const float4 *>(cb);
    for (int i = threadIdx.x; i < N_CW; i += NT) {
        const float4 v = cb4[i];
        s_cb[i] = make_uint2(
            bits_of_h2(__floats2half2_rn(v.x, v.y)),
            bits_of_h2(__floats2half2_rn(v.z, v.w)));
    }
    if (threadIdx.x < WPB * TOP_K) {
        s_slot[threadIdx.x / TOP_K][threadIdx.x % TOP_K] = 0.0f;
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.x * WPB + warp;

#pragma unroll 1
    for (int k = 0; k < TOP_K; ++k) {
        const int ex = topk_ids[k];
        if ((unsigned) ex >= (unsigned) vram_experts) {
            continue;
        }
        const float w_k = topk_w[k];
        const float4 * a4 = reinterpret_cast<const float4 *>(tmp_act_rot + (size_t) k * K);
        for (int i = threadIdx.x; i < K_GRP; i += NT) {
            s_act[i] = a4[i];
        }
        __syncthreads();

        if (r < N_EMBD) {
            const size_t row = (size_t) ex * N_EMBD + (size_t) r;
            const __half  * sc_r = scales + row * N_SB;
            const uint8_t * l_r  = lo8    + row * K_GRP;
            const uint8_t * h_r  = hi     + row * HI_STRIDE;

            float acc = 0.0f;
#pragma unroll 1
            for (int sb = 0; sb < N_SB; ++sb) {
                const int g = sb * 32 + lane;
                const uint32_t lo = (uint32_t) l_r[g];
                uint32_t idx, sgn;
                if constexpr (IS_12B) {
                    const uint32_t hb = (uint32_t) h_r[g >> 1];
                    const uint32_t h4 = (hb >> ((g & 1) << 2)) & 15u;
                    idx = lo | ((h4 & 7u) << 8);
                    sgn = (h4 & 8u) << 28;
                } else {
                    const uint32_t hb = (uint32_t) h_r[g >> 2];
                    const uint32_t h2 = (hb >> ((g & 3) << 1)) & 3u;
                    idx = lo | ((h2 & 1u) << 8);
                    sgn = (h2 & 2u) << 30;
                }
                const float d = __uint_as_float(__float_as_uint(dot4_h4_f4(s_cb[idx], s_act[g])) ^ sgn);
                acc = fmaf(__half2float(sc_r[sb]), d, acc);
            }
            acc = warp32_reduce_sum(acc);
            if (lane == 0) {
                s_slot[warp][k] = acc * w_k;
            }
        }
        __syncthreads();
    }

    if (lane == 0 && r < N_EMBD) {
        // Exact 8-slot binary tree sum matching launch_verify_ffn_post bit-for-bit!
        const float total_sum = ((s_slot[warp][0] + s_slot[warp][1]) + (s_slot[warp][2] + s_slot[warp][3])) +
                                ((s_slot[warp][4] + s_slot[warp][5]) + (s_slot[warp][6] + s_slot[warp][7]));
        if constexpr (APPLY_EPI) {
            out[r] = prism_sconv_post_res_one(epi, r, total_sum);
        } else {
            out[r] = total_sum;
        }
    }
}

// ----------------------------------------------------------------------------
// 4. Hybrid Epilogue Combiner: gpu_partial + cpu_out -> sconv_post_res_one
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
prism_hybrid_combine_epi_kernel(const float * __restrict__ gpu_partial,
                                const float * __restrict__ cpu_out,
                                float       * __restrict__ cur_out,
                                PrismSconvEpi              epi) {
    const int r = blockIdx.x * 256 + threadIdx.x;
    if (r < N_EMBD) {
        const float sum = gpu_partial[r] + cpu_out[r];
        cur_out[r] = prism_sconv_post_res_one(epi, r, sum);
    }
}

// ============================================================================
// 5. Batched Speculative Verify & Multi-Slot Kernels (m = 2..8, 100% VRAM)
//    - half4 s_cb: 4 KiB (10b) / 16 KiB (12b) -> 3+ blocks/CU (24 warps/CU!)
//    - R_PER_WARP = 4 (32 rows/CTA -> 16x less s_cb loads vs 4-row CTA!)
//    - Bit-exact to single-token decode (passes selftest A, B, C!)
// ============================================================================
static constexpr int PRISM_VG_MAXU = N_EXPERT; // 128, matches Nib VG_MOE_MAXU

template <bool IS_12B, int R_PER_WARP>
__global__ void __launch_bounds__(256)
prism_verify_moe_gu_kernel(const float   * __restrict__ cb,
                           const __half  * __restrict__ scales,
                           const uint8_t * __restrict__ lo8,
                           const uint8_t * __restrict__ hi,
                           const float   * __restrict__ x_rot,
                           const int32_t * __restrict__ unique_exp,
                           const int32_t * __restrict__ exp_tok_slot,
                           const int32_t * __restrict__ exp_tok_cnt,
                           const int32_t * __restrict__ exp_tok_list,
                           const int32_t * __restrict__ d_num_unique,
                           float         * __restrict__ act) {
    const int u = blockIdx.x;
    if (u >= *d_num_unique) {
        return;
    }
    const int cnt_raw = exp_tok_cnt[u];
    if (cnt_raw <= 0) {
        return;
    }
    const int cnt = (cnt_raw < PRISM_VERIFY_MAX_M) ? cnt_raw : PRISM_VERIFY_MAX_M;
    const int ex = unique_exp[u];

    constexpr int NT        = 256;
    constexpr int WPB       = NT / 32; // 8
    constexpr int N_CW      = IS_12B ? PRISM_VQ4_12B_CW : PRISM_VQ4_10B_CW;
    constexpr int K         = N_EMBD;
    constexpr int K_GRP     = K / 4;   // 576
    constexpr int N_SB      = K / 128; // 18
    constexpr int HI_STRIDE = IS_12B ? (K_GRP / 2) : (K_GRP / 4);
    constexpr int T_CHUNK   = 8;

    __shared__ uint2 s_cb[N_CW]; // 4 KiB (10b) or 16 KiB (12b) -- exact 16 KiB for 4 CTAs/WGP!
    const float4 * cb4 = reinterpret_cast<const float4 *>(cb);
    for (int i = threadIdx.x; i < N_CW; i += NT) {
        const float4 v = cb4[i];
        s_cb[i] = make_uint2(
            bits_of_h2(__floats2half2_rn(v.x, v.y)),
            bits_of_h2(__floats2half2_rn(v.z, v.w)));
    }
    __syncthreads();

    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int r_base = (blockIdx.y * WPB + warp) * R_PER_WARP;

#pragma unroll 1
    for (int t0 = 0; t0 < cnt; t0 += T_CHUNK) {
        const int tc = (cnt - t0 < T_CHUNK) ? (cnt - t0) : T_CHUNK;
        int toks[T_CHUNK];
#pragma unroll
        for (int t = 0; t < T_CHUNK; ++t) {
            toks[t] = (t < tc) ? exp_tok_list[u * PRISM_VERIFY_MAX_M + t0 + t] : 0;
        }

#pragma unroll 1
        for (int rr = 0; rr < R_PER_WARP; ++rr) {
            const int r = r_base + rr;
            if (r >= N_FF_EXP) {
                break;
            }
            const size_t row_g = (size_t) ex * N_GATE_UP_EXP + (size_t) r;
            const size_t row_u = row_g + (size_t) N_FF_EXP;

            const __half  * sc_g = scales + row_g * N_SB;
            const __half  * sc_u = scales + row_u * N_SB;
            const uint8_t * l_g  = lo8    + row_g * K_GRP;
            const uint8_t * l_u  = lo8    + row_u * K_GRP;
            const uint8_t * h_g  = hi     + row_g * HI_STRIDE;
            const uint8_t * h_u  = hi     + row_u * HI_STRIDE;

            float acc_g[T_CHUNK];
            float acc_u[T_CHUNK];
#pragma unroll
            for (int t = 0; t < T_CHUNK; ++t) {
                acc_g[t] = 0.0f;
                acc_u[t] = 0.0f;
            }

#pragma unroll 1
            for (int sb = 0; sb < N_SB; ++sb) {
                const int g = sb * 32 + lane;
                const uint32_t lo_g = (uint32_t) l_g[g];
                const uint32_t lo_u = (uint32_t) l_u[g];
                uint32_t idx_g, sgn_g, idx_u, sgn_u;

                if constexpr (IS_12B) {
                    const uint32_t hb_g = (uint32_t) h_g[g >> 1];
                    const uint32_t hb_u = (uint32_t) h_u[g >> 1];
                    const uint32_t sh   = (g & 1) << 2;
                    const uint32_t h4_g = (hb_g >> sh) & 15u;
                    const uint32_t h4_u = (hb_u >> sh) & 15u;
                    idx_g = lo_g | ((h4_g & 7u) << 8);
                    sgn_g = (h4_g & 8u) << 28;
                    idx_u = lo_u | ((h4_u & 7u) << 8);
                    sgn_u = (h4_u & 8u) << 28;
                } else {
                    const uint32_t hb_g = (uint32_t) h_g[g >> 2];
                    const uint32_t hb_u = (uint32_t) h_u[g >> 2];
                    const uint32_t sh   = (g & 3) << 1;
                    const uint32_t h2_g = (hb_g >> sh) & 3u;
                    const uint32_t h2_u = (hb_u >> sh) & 3u;
                    idx_g = lo_g | ((h2_g & 1u) << 8);
                    sgn_g = (h2_g & 2u) << 30;
                    idx_u = lo_u | ((h2_u & 1u) << 8);
                    sgn_u = (h2_u & 2u) << 30;
                }

                const uint2 cw_g = s_cb[idx_g];
                const uint2 cw_u = s_cb[idx_u];
                const float sg_f = __half2float(sc_g[sb]);
                const float su_f = __half2float(sc_u[sb]);

#pragma unroll
                for (int t = 0; t < T_CHUNK; ++t) {
                    if (t >= tc) break;
                    const float4 xv = reinterpret_cast<const float4 *>(x_rot + (size_t) toks[t] * K)[g];
                    const float dg  = __uint_as_float(__float_as_uint(dot4_h4_f4(cw_g, xv)) ^ sgn_g);
                    const float du  = __uint_as_float(__float_as_uint(dot4_h4_f4(cw_u, xv)) ^ sgn_u);
                    acc_g[t] = fmaf(sg_f, dg, acc_g[t]);
                    acc_u[t] = fmaf(su_f, du, acc_u[t]);
                }
            }

#pragma unroll
            for (int t = 0; t < T_CHUNK; ++t) {
                if (t >= tc) break;
                const float rg = warp32_reduce_sum(acc_g[t]);
                const float ru = warp32_reduce_sum(acc_u[t]);
                if (lane == 0) {
                    const int tok  = toks[t];
                    const int slot = exp_tok_slot[u * PRISM_VERIFY_MAX_M + tok];
                    act[(size_t) (tok * TOP_K + slot) * N_FF_EXP + r] = prism_situ_scalar(rg, ru);
                }
            }
        }
    }
}

template <bool IS_12B, int R_PER_WARP>
__global__ void __launch_bounds__(256)
prism_verify_moe_dn_kernel(const float   * __restrict__ cb,
                           const __half  * __restrict__ scales,
                           const uint8_t * __restrict__ lo8,
                           const uint8_t * __restrict__ hi,
                           const float   * __restrict__ act_rot,
                           const int32_t * __restrict__ unique_exp,
                           const int32_t * __restrict__ exp_tok_slot,
                           const float   * __restrict__ exp_tok_w,
                           const int32_t * __restrict__ exp_tok_cnt,
                           const int32_t * __restrict__ exp_tok_list,
                           const int32_t * __restrict__ d_num_unique,
                           float         * __restrict__ buf_slot) {
    const int u = blockIdx.x;
    if (u >= *d_num_unique) {
        return;
    }
    const int cnt_raw = exp_tok_cnt[u];
    if (cnt_raw <= 0) {
        return;
    }
    const int cnt = (cnt_raw < PRISM_VERIFY_MAX_M) ? cnt_raw : PRISM_VERIFY_MAX_M;
    const int ex = unique_exp[u];

    constexpr int NT        = 256;
    constexpr int WPB       = NT / 32; // 8
    constexpr int N_CW      = IS_12B ? PRISM_VQ4_12B_CW : PRISM_VQ4_10B_CW;
    constexpr int K         = N_FF_EXP;
    constexpr int K_GRP     = K / 4;   // 288
    constexpr int N_SB      = K / 128; // 9
    constexpr int HI_STRIDE = IS_12B ? (K_GRP / 2) : (K_GRP / 4);
    constexpr int T_CHUNK   = 8;

    __shared__ uint2 s_cb[N_CW]; // 4 KiB (10b) or 16 KiB (12b) -- exact 16 KiB for 4 CTAs/WGP!
    const float4 * cb4 = reinterpret_cast<const float4 *>(cb);
    for (int i = threadIdx.x; i < N_CW; i += NT) {
        const float4 v = cb4[i];
        s_cb[i] = make_uint2(
            bits_of_h2(__floats2half2_rn(v.x, v.y)),
            bits_of_h2(__floats2half2_rn(v.z, v.w)));
    }
    __syncthreads();

    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int r_base = (blockIdx.y * WPB + warp) * R_PER_WARP;

#pragma unroll 1
    for (int t0 = 0; t0 < cnt; t0 += T_CHUNK) {
        const int tc = (cnt - t0 < T_CHUNK) ? (cnt - t0) : T_CHUNK;
        int toks[T_CHUNK];
        int slots[T_CHUNK];
#pragma unroll
        for (int t = 0; t < T_CHUNK; ++t) {
            const int tok = (t < tc) ? exp_tok_list[u * PRISM_VERIFY_MAX_M + t0 + t] : 0;
            toks[t]  = tok;
            slots[t] = (t < tc) ? exp_tok_slot[u * PRISM_VERIFY_MAX_M + tok] : 0;
        }

#pragma unroll 1
        for (int rr = 0; rr < R_PER_WARP; ++rr) {
            const int r = r_base + rr;
            if (r >= N_EMBD) {
                break;
            }
            const size_t row     = (size_t) ex * N_EMBD + (size_t) r;
            const __half  * sc_r = scales + row * N_SB;
            const uint8_t * l_r  = lo8    + row * K_GRP;
            const uint8_t * h_r  = hi     + row * HI_STRIDE;

            float acc[T_CHUNK];
#pragma unroll
            for (int t = 0; t < T_CHUNK; ++t) {
                acc[t] = 0.0f;
            }

#pragma unroll 1
            for (int sb = 0; sb < N_SB; ++sb) {
                const int g = sb * 32 + lane;
                const uint32_t lo = (uint32_t) l_r[g];
                uint32_t idx, sgn;
                if constexpr (IS_12B) {
                    const uint32_t hb = (uint32_t) h_r[g >> 1];
                    const uint32_t h4 = (hb >> ((g & 1) << 2)) & 15u;
                    idx = lo | ((h4 & 7u) << 8);
                    sgn = (h4 & 8u) << 28;
                } else {
                    const uint32_t hb = (uint32_t) h_r[g >> 2];
                    const uint32_t h2 = (hb >> ((g & 3) << 1)) & 3u;
                    idx = lo | ((h2 & 1u) << 8);
                    sgn = (h2 & 2u) << 30;
                }
                const uint2 cw = s_cb[idx];
                const float sf = __half2float(sc_r[sb]);

#pragma unroll
                for (int t = 0; t < T_CHUNK; ++t) {
                    if (t >= tc) break;
                    const float4 av = reinterpret_cast<const float4 *>(
                        act_rot + (size_t) (toks[t] * TOP_K + slots[t]) * K)[g];
                    const float d = __uint_as_float(__float_as_uint(dot4_h4_f4(cw, av)) ^ sgn);
                    acc[t] = fmaf(sf, d, acc[t]);
                }
            }

#pragma unroll
            for (int t = 0; t < T_CHUNK; ++t) {
                if (t >= tc) break;
                const float rd = warp32_reduce_sum(acc[t]);
                if (lane == 0) {
                    const int tok   = toks[t];
                    const int slot  = slots[t];
                    const float w_k = exp_tok_w[u * PRISM_VERIFY_MAX_M + tok];
                    buf_slot[(size_t) (tok * TOP_K + slot) * N_EMBD + r] = rd * w_k;
                }
            }
        }
    }
}

// ============================================================================
// 6. RDNA3 / RDNA3.5 / RDNA4 FP16 WMMA Grouped MoE Prefill Kernels
//    - Reuses Nib's MoePrefillScratch (0 extra VRAM allocated!)
//    - FP16 codebook in LDS: 4 KiB (10b) / 16 KiB (12b)
//    - BN = 64, BK = 64, 256 threads (4x2 warps), XOR-swizzled LDS:
//        TM = 64: 20 KiB (10b) / 32 KiB (12b) -> 2 blocks/CU (16 warps/CU)
//        TM = 128: 28 KiB (10b -> 2 blocks/CU) / 40 KiB (12b -> 1 block/CU)
// ============================================================================
constexpr int PRISM_BK        = 64;
constexpr int PRISM_LDK_XOR   = 64; // 64 FP16 = 128 B/row (8 x 16B chunks, XOR-swizzled)
constexpr int PRISM_ROUTE_THR = 1024;
constexpr int PRISM_MAX_M     = 1024;
constexpr int PRISM_MASK_W    = PRISM_MAX_M / 32; // 32

__device__ __forceinline__ nib_wmma_hfrag_t prism_lds_frag_xor(
        const _Float16 * row_ptr, int rlow, int kc, int half_w) {
    const v4i * d4 = reinterpret_cast<const v4i *>(row_ptr);
#if NIB_ARCH_RDNA4
    const v4i a = d4[(2 * kc + half_w) ^ rlow];
    nib_wmma_hfrag_t r;
    __builtin_memcpy(&r, &a, 16);
    return r;
#else
    (void) half_w;
    const v4i a = d4[(2 * kc + 0) ^ rlow];
    const v4i b = d4[(2 * kc + 1) ^ rlow];
    nib_wmma_hfrag_t r;
    __builtin_memcpy(&r, &a, 16);
    __builtin_memcpy(reinterpret_cast<char *>(&r) + 16, &b, 16);
    return r;
#endif
}

__global__ void __launch_bounds__(PRISM_ROUTE_THR)
prism_moe_route_kernel(const int32_t * __restrict__ topk_ids,
                       const float   * __restrict__ topk_w,
                       int                          M,
                       int                          TM,
                       int32_t       * __restrict__ exp_counts,
                       int32_t       * __restrict__ exp_offsets,
                       int32_t       * __restrict__ exp_cursors,
                       int32_t       * __restrict__ perm_tok,
                       float         * __restrict__ perm_w,
                       int32_t       * __restrict__ tile_exp,
                       int32_t       * __restrict__ tile_m0,
                       int32_t       * __restrict__ d_num_tiles,
                       int32_t       * __restrict__ tok_slots) {
    __shared__ uint32_t s_mask[N_EXPERT][PRISM_MASK_W];
    __shared__ int32_t  s_pref[N_EXPERT][PRISM_MASK_W];
    __shared__ int32_t  s_cnt[N_EXPERT];
    __shared__ int32_t  s_off[N_EXPERT + 1];
    __shared__ int32_t  s_toff[N_EXPERT + 1];

    const int tid   = threadIdx.x;
    const int npair = M * TOP_K;
    const int nw    = (M + 31) >> 5;

    for (int i = tid; i < N_EXPERT * PRISM_MASK_W; i += PRISM_ROUTE_THR) {
        (&s_mask[0][0])[i] = 0u;
    }
    __syncthreads();

    for (int p = tid; p < npair; p += PRISM_ROUTE_THR) {
        const int e = topk_ids[p];
        if ((unsigned) e < (unsigned) N_EXPERT) {
            const int tok = p / TOP_K;
            atomicOr(&s_mask[e][tok >> 5], 1u << (tok & 31));
        }
    }
    __syncthreads();

    if (tid < N_EXPERT) {
        int run = 0;
        for (int w = 0; w < nw; ++w) {
            s_pref[tid][w] = run;
            run += __popc(s_mask[tid][w]);
        }
        s_cnt[tid] = run;
    }
    __syncthreads();

    if (tid == 0) {
        int off = 0, toff = 0;
        for (int e = 0; e < N_EXPERT; ++e) {
            s_off[e]  = off;
            s_toff[e] = toff;
            off  += s_cnt[e];
            toff += (s_cnt[e] + TM - 1) / TM;
        }
        s_off[N_EXPERT]  = off;
        s_toff[N_EXPERT] = toff;
        *d_num_tiles = toff;
    }
    __syncthreads();

    if (tid <= N_EXPERT) {
        exp_offsets[tid] = s_off[tid];
    }
    if (tid < N_EXPERT) {
        exp_counts[tid]  = s_cnt[tid];
        exp_cursors[tid] = s_cnt[tid];
        const int nt = (s_cnt[tid] + TM - 1) / TM;
        for (int j = 0; j < nt; ++j) {
            tile_exp[s_toff[tid] + j] = tid;
            tile_m0[s_toff[tid] + j]  = j * TM;
        }
    }

    for (int p = tid; p < npair; p += PRISM_ROUTE_THR) {
        const int e = topk_ids[p];
        if ((unsigned) e >= (unsigned) N_EXPERT) {
            tok_slots[p] = -1;
            continue;
        }
        const int tok = p / TOP_K;
        const int k   = p - tok * TOP_K;
        bool first = true;
        float w = 0.0f;
        for (int kk = 0; kk < TOP_K; ++kk) {
            if (topk_ids[tok * TOP_K + kk] == e) {
                if (kk < k) {
                    first = false;
                }
                w += topk_w[tok * TOP_K + kk];
            }
        }
        if (!first) {
            tok_slots[p] = -1;
            continue;
        }
        const int wi   = tok >> 5;
        const int rank = s_pref[e][wi] + __popc(s_mask[e][wi] & ((1u << (tok & 31)) - 1u));
        const int slot = s_off[e] + rank;
        perm_tok[slot] = tok;
        perm_w[slot]   = w;
        tok_slots[p]   = slot;
    }
}

template <int TM, bool IS_12B, bool PAIRED>
__global__ void __launch_bounds__(256)
prism_moe_wmma_kernel(const float    * __restrict__ cb,
                      const __half   * __restrict__ scales,
                      const uint8_t  * __restrict__ lo8,
                      const uint8_t  * __restrict__ hi,
                      const _Float16 * __restrict__ Xh,
                      const int32_t  * __restrict__ exp_offsets,
                      const int32_t  * __restrict__ perm_tok,
                      const float    * __restrict__ perm_w,
                      const int32_t  * __restrict__ tile_exp,
                      const int32_t  * __restrict__ tile_m0,
                      const int32_t  * __restrict__ d_num_tiles,
                      _Float16       * __restrict__ out_acth,
                      float          * __restrict__ out_down) {
    const int ti = blockIdx.y;
    if (ti >= *d_num_tiles) {
        return;
    }
    const int e     = tile_exp[ti];
    const int m0    = tile_m0[ti];
    const int e_off = exp_offsets[e];
    const int e_end = exp_offsets[e + 1];
    const int slot0 = e_off + m0;
    const int rem   = e_end - slot0;
    const int mcnt  = (rem < TM) ? rem : TM;
    if (mcnt <= 0) {
        return;
    }

    constexpr int N_CW      = IS_12B ? PRISM_VQ4_12B_CW : PRISM_VQ4_10B_CW;
    constexpr int BN        = 64;
    constexpr int WARPS_M   = 4;
    constexpr int WARPS_N   = 2;
    constexpr int WTM       = TM / WARPS_M; // 16 (TM=64) or 32 (TM=128)
    constexpr int FM        = WTM / 16;     // 1 or 2
    constexpr int FN        = 2;            // gate+up (PAIRED) or 2x16 cols (down)
    constexpr int K         = PAIRED ? N_EMBD : N_FF_EXP;
    constexpr int K_GRP     = K / 4;
    constexpr int N_SB      = K / 128;
    constexpr int HI_STRIDE = IS_12B ? (K_GRP / 2) : (K_GRP / 4);
    constexpr int A_PR      = PRISM_BK / 8;       // 8
    constexpr int A_IT      = (TM * A_PR) / 256;  // 2 (TM=64) or 4 (TM=128)

    __shared__ __align__(16) uint2    s_cb[N_CW];
    __shared__ __align__(16) _Float16 sm_a[TM * PRISM_LDK_XOR];
    __shared__ __align__(16) _Float16 sm_b[BN * PRISM_LDK_XOR];

    const int tid = threadIdx.x;
    const float4 * cb4 = reinterpret_cast<const float4 *>(cb);
    for (int i = tid; i < N_CW; i += 256) {
        const float4 v = cb4[i];
        s_cb[i] = make_uint2(
            bits_of_h2(__floats2half2_rn(v.x, v.y)),
            bits_of_h2(__floats2half2_rn(v.z, v.w)));
    }

    // Precompute A row pointers for this thread (2 or 4 pointers)
    const _Float16 * a_ptr[A_IT];
    int a_row_idx[A_IT];
    int a_sub_idx[A_IT];
#pragma unroll
    for (int p = 0; p < A_IT; ++p) {
        const int idx = tid + p * 256;
        const int r   = idx / A_PR;
        const int sub = idx % A_PR;
        a_row_idx[p]  = r;
        a_sub_idx[p]  = sub;
        if (r < mcnt) {
            if constexpr (PAIRED) {
                const int tok = perm_tok[slot0 + r];
                a_ptr[p] = Xh + (size_t) tok * K + sub * 8;
            } else {
                a_ptr[p] = Xh + (size_t) (slot0 + r) * K + sub * 8;
            }
        } else {
            a_ptr[p] = nullptr;
        }
    }

    // Precompute B weight row pointers (4 threads per row -> 16 weights = 4 VQ4 groups/thread)
    const int brow = tid >> 2; // 0..63
    const int bsub = tid & 3;  // 0..3
    const int n0   = PAIRED ? (blockIdx.x * 32) : (blockIdx.x * 64);
    size_t b_grow;
    if constexpr (PAIRED) {
        const int local_r = (brow < 32) ? (n0 + brow) : (N_FF_EXP + n0 + (brow - 32));
        b_grow = (size_t) e * N_GATE_UP_EXP + (size_t) local_r;
    } else {
        b_grow = (size_t) e * N_EMBD + (size_t) (n0 + brow);
    }
    const __half  * sc_row = scales + b_grow * N_SB;
    const uint8_t * l_row  = lo8    + b_grow * K_GRP;
    const uint8_t * h_row  = hi     + b_grow * HI_STRIDE;

    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int wm     = warp / WARPS_N;
    const int wn     = warp % WARPS_N;
    const int l16    = lane & 15;
    const int half_w = lane >> 4;
    const int rlow   = l16 & 7;

    bool live[FM];
    bool any_live = false;
#pragma unroll
    for (int i = 0; i < FM; ++i) {
        live[i] = (wm * WTM + i * 16) < mcnt;
        any_live |= live[i];
    }

    float8_t acc[FM][FN];
#pragma unroll
    for (int i = 0; i < FM; ++i) {
#pragma unroll
        for (int j = 0; j < FN; ++j) {
            acc[i][j] = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    // Prefetch first K-tile (k0 = 0) into registers while waiting for s_cb syncthreads
    v4i ar[A_IT];
#pragma unroll
    for (int p = 0; p < A_IT; ++p) {
        ar[p] = (a_ptr[p] != nullptr) ? *reinterpret_cast<const v4i *>(a_ptr[p]) : v4i{0, 0, 0, 0};
    }
    uint32_t lo32 = *reinterpret_cast<const uint32_t *>(l_row + bsub * 4);
    uint32_t hi_w = IS_12B
        ? (uint32_t) (*reinterpret_cast<const uint16_t *>(h_row + bsub * 2))
        : (uint32_t) h_row[bsub];
    __half sc_h = sc_row[0];

    __syncthreads(); // s_cb ready

    constexpr int NK = K / PRISM_BK; // 36 (gate_up) or 18 (down)
#pragma unroll 1
    for (int kt = 0; kt < NK; ++kt) {
        // Store prefetched A tile into XOR-swizzled sm_a
#pragma unroll
        for (int p = 0; p < A_IT; ++p) {
            const int r = a_row_idx[p];
            const int s = a_sub_idx[p] ^ (r & 7);
            reinterpret_cast<v4i *>(&sm_a[r * PRISM_LDK_XOR])[s] = ar[p];
        }

        // Dequantize prefetched B tile via s_cb into XOR-swizzled sm_b
        {
            const __half2 sc2 = __half2half2(sc_h);
            uint32_t out_u[8];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t lo = (lo32 >> (q * 8)) & 255u;
                uint32_t idx, smask;
                if constexpr (IS_12B) {
                    const uint32_t h4 = (hi_w >> (q * 4)) & 15u;
                    idx   = lo | ((h4 & 7u) << 8);
                    smask = (h4 & 8u) ? 0x80008000u : 0u;
                } else {
                    const uint32_t h2 = (hi_w >> (q * 2)) & 3u;
                    idx   = lo | ((h2 & 1u) << 8);
                    smask = (h2 & 2u) ? 0x80008000u : 0u;
                }
                const uint2 cw = s_cb[idx];
                const __half2 h01 = __hmul2(h2_of_u32(cw.x ^ smask), sc2);
                const __half2 h23 = __hmul2(h2_of_u32(cw.y ^ smask), sc2);
                out_u[q * 2 + 0] = bits_of_h2(h01);
                out_u[q * 2 + 1] = bits_of_h2(h23);
            }
            const v4i v0 = v4i{(int) out_u[0], (int) out_u[1], (int) out_u[2], (int) out_u[3]};
            const v4i v1 = v4i{(int) out_u[4], (int) out_u[5], (int) out_u[6], (int) out_u[7]};
            v4i * dst_b = reinterpret_cast<v4i *>(&sm_b[brow * PRISM_LDK_XOR]);
            dst_b[(bsub * 2 + 0) ^ (brow & 7)] = v0;
            dst_b[(bsub * 2 + 1) ^ (brow & 7)] = v1;
        }

        __syncthreads();

        // Prefetch NEXT K-tile into registers so GDDR6 loads overlap WMMA compute!
        if (kt + 1 < NK) {
            const int nk0 = (kt + 1) * PRISM_BK;
            const int ng0 = (nk0 >> 2) + bsub * 4;
#pragma unroll
            for (int p = 0; p < A_IT; ++p) {
                ar[p] = (a_ptr[p] != nullptr)
                    ? *reinterpret_cast<const v4i *>(a_ptr[p] + nk0)
                    : v4i{0, 0, 0, 0};
            }
            lo32 = *reinterpret_cast<const uint32_t *>(l_row + ng0);
            hi_w = IS_12B
                ? (uint32_t) (*reinterpret_cast<const uint16_t *>(h_row + (ng0 >> 1)))
                : (uint32_t) h_row[ng0 >> 2];
            sc_h = sc_row[nk0 >> 7];
        }

        // Compute 4 x (16x16x16) WMMA steps across BK = 64
        if (any_live) {
#pragma unroll
            for (int kc = 0; kc < PRISM_BK / 16; ++kc) {
                __builtin_amdgcn_sched_barrier(0);
                nib_wmma_hfrag_t af[FM];
#pragma unroll
                for (int i = 0; i < FM; ++i) {
                    af[i] = prism_lds_frag_xor(
                        &sm_a[(wm * WTM + i * 16 + l16) * PRISM_LDK_XOR], rlow, kc, half_w);
                }
#pragma unroll
                for (int j = 0; j < FN; ++j) {
                    __builtin_amdgcn_sched_barrier(0);
                    const int b_row_off = PAIRED
                        ? ((j == 0) ? (wn * 16) : (32 + wn * 16))
                        : (wn * 32 + j * 16);
                    const nib_wmma_hfrag_t bf = prism_lds_frag_xor(
                        &sm_b[(b_row_off + l16) * PRISM_LDK_XOR], rlow, kc, half_w);
#pragma unroll
                    for (int i = 0; i < FM; ++i) {
                        if (FM == 1 || live[i]) {
                            acc[i][j] = nib_wmma_f32_16x16x16_f16(af[i], bf, acc[i][j]);
                        }
                    }
                }
            }
        }

        __syncthreads();
    }

    // Epilogue: fused SITU -> FP16 acth (PAIRED) or weighted store -> FP32 perm_down (!PAIRED)
    if (!any_live) {
        return;
    }
    if constexpr (PAIRED) {
        const int col = n0 + wn * 16 + l16;
#pragma unroll
        for (int i = 0; i < FM; ++i) {
            if (!live[i]) continue;
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int m = wm * WTM + i * 16 + nib_wmma_c_row(half_w, v);
                if (m < mcnt) {
                    const float y = prism_situ_scalar(acc[i][0][v], acc[i][1][v]);
                    out_acth[(size_t) (slot0 + m) * N_FF_EXP + col] = (_Float16) __float2half_rn(y);
                }
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < FM; ++i) {
            if (!live[i]) continue;
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int m = wm * WTM + i * 16 + nib_wmma_c_row(half_w, v);
                if (m < mcnt) {
                    const float wsc = perm_w[slot0 + m];
                    float * dst = out_down + (size_t) (slot0 + m) * N_EMBD + n0;
#pragma unroll
                    for (int j = 0; j < FN; ++j) {
                        dst[wn * 32 + j * 16 + l16] = acc[i][j][v] * wsc;
                    }
                }
            }
        }
    }
}

// Deterministic MoE combine + optional causal 4-tap shortconv + residual add
constexpr int PRISM_COMBINE_THR    = 192;
constexpr int PRISM_SCONV_THR      = 64;
constexpr int PRISM_SCONV_BLOCKS   = (N_EMBD / 4) / PRISM_SCONV_THR; // 9
constexpr int PRISM_SCONV_TCHUNK   = 8;

__device__ __forceinline__ float4 prism_load_tok_sum_c4(
        const int32_t * __restrict__ tok_slots, const float * __restrict__ perm_down, int tok, int c4) {
    const int4 ts0 = reinterpret_cast<const int4 *>(tok_slots + tok * TOP_K)[0];
    const int4 ts1 = reinterpret_cast<const int4 *>(tok_slots + tok * TOP_K)[1];
    const int s[TOP_K] = {ts0.x, ts0.y, ts0.z, ts0.w, ts1.x, ts1.y, ts1.z, ts1.w};
    const float4 * p4 = reinterpret_cast<const float4 *>(perm_down);
    float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int k = 0; k < TOP_K; ++k) {
        const int slot = s[k];
        if (slot >= 0) {
            const float4 v = p4[(size_t) slot * (N_EMBD / 4) + c4];
            x.x += v.x; x.y += v.y; x.z += v.z; x.w += v.w;
        }
    }
    return x;
}

__device__ __forceinline__ float prism_sconv_step_one(
        float x, float & h0, float & h1, float & h2, float4 w, bool has_res, float res_val) {
    constexpr float kScale = 0.44721359549995793928f;
    const float acc = x + h0 * w.x + h1 * w.y + h2 * w.z + x * w.w;
    h0 = h1;
    h1 = h2;
    h2 = x;
    return has_res ? fmaf(acc, kScale, res_val) : (acc * kScale);
}

__global__ void __launch_bounds__(PRISM_COMBINE_THR)
prism_moe_combine_kernel(const int32_t * __restrict__ tok_slots,
                         const float   * __restrict__ perm_down,
                         float         * __restrict__ Y) {
    const int tok = blockIdx.x;
    const int4 ts0 = reinterpret_cast<const int4 *>(tok_slots + tok * TOP_K)[0];
    const int4 ts1 = reinterpret_cast<const int4 *>(tok_slots + tok * TOP_K)[1];
    const int s[TOP_K] = {ts0.x, ts0.y, ts0.z, ts0.w, ts1.x, ts1.y, ts1.z, ts1.w};

    float4 * y4 = reinterpret_cast<float4 *>(Y + (size_t) tok * N_EMBD);
    for (int c = threadIdx.x; c < N_EMBD / 4; c += PRISM_COMBINE_THR) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int k = 0; k < TOP_K; ++k) {
            const int slot = s[k];
            if (slot >= 0) {
                const float4 v = reinterpret_cast<const float4 *>(perm_down + (size_t) slot * N_EMBD)[c];
                acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
            }
        }
        y4[c] = acc;
    }
}

__global__ void __launch_bounds__(PRISM_SCONV_THR)
prism_moe_combine_sconv_kernel(const int32_t * __restrict__ tok_slots,
                               const float   * __restrict__ perm_down,
                               const float   * __restrict__ conv_w,
                               float         * __restrict__ sconv_hist,
                               const float   * __restrict__ res_add,
                               float         * __restrict__ Y,
                               int                          M) {
    const int c4    = blockIdx.x * PRISM_SCONV_THR + threadIdx.x;
    const int c0    = c4 * 4;
    const int t_blk = blockIdx.y;
    const int t0    = t_blk * PRISM_SCONV_TCHUNK;
    if (t0 >= M) {
        return;
    }
    const int t1 = (t0 + PRISM_SCONV_TCHUNK < M) ? (t0 + PRISM_SCONV_TCHUNK) : M;

    const float4 * cw4 = reinterpret_cast<const float4 *>(conv_w);
    const float4 w0 = cw4[c0 + 0];
    const float4 w1 = cw4[c0 + 1];
    const float4 w2 = cw4[c0 + 2];
    const float4 w3 = cw4[c0 + 3];

    float * h_base = sconv_hist + c0 * 3;
    float4 h0, h1, h2;
    if (t_blk == 0) {
        h0 = make_float4(h_base[0], h_base[3], h_base[6], h_base[9]);
        h1 = make_float4(h_base[1], h_base[4], h_base[7], h_base[10]);
        h2 = make_float4(h_base[2], h_base[5], h_base[8], h_base[11]);
    } else {
        h0 = prism_load_tok_sum_c4(tok_slots, perm_down, t0 - 3, c4);
        h1 = prism_load_tok_sum_c4(tok_slots, perm_down, t0 - 2, c4);
        h2 = prism_load_tok_sum_c4(tok_slots, perm_down, t0 - 1, c4);
    }

    const bool has_res = (res_add != nullptr);
    const float4 * r4_ptr = reinterpret_cast<const float4 *>(res_add);
    float4 * y4_ptr       = reinterpret_cast<float4 *>(Y);

    for (int t = t0; t < t1; ++t) {
        const float4 x = prism_load_tok_sum_c4(tok_slots, perm_down, t, c4);
        const float4 r = has_res ? r4_ptr[(size_t) t * (N_EMBD / 4) + c4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 out;
        out.x = prism_sconv_step_one(x.x, h0.x, h1.x, h2.x, w0, has_res, r.x);
        out.y = prism_sconv_step_one(x.y, h0.y, h1.y, h2.y, w1, has_res, r.y);
        out.z = prism_sconv_step_one(x.z, h0.z, h1.z, h2.z, w2, has_res, r.z);
        out.w = prism_sconv_step_one(x.w, h0.w, h1.w, h2.w, w3, has_res, r.w);
        y4_ptr[(size_t) t * (N_EMBD / 4) + c4] = out;
    }

    if (t_blk == 0) {
        if (t1 < M) {
            h0 = prism_load_tok_sum_c4(tok_slots, perm_down, M - 3, c4);
            h1 = prism_load_tok_sum_c4(tok_slots, perm_down, M - 2, c4);
            h2 = prism_load_tok_sum_c4(tok_slots, perm_down, M - 1, c4);
        }
        h_base[0]  = h0.x; h_base[1]  = h1.x; h_base[2]  = h2.x;
        h_base[3]  = h0.y; h_base[4]  = h1.y; h_base[5]  = h2.y;
        h_base[6]  = h0.z; h_base[7]  = h1.z; h_base[8]  = h2.z;
        h_base[9]  = h0.w; h_base[10] = h1.w; h_base[11] = h2.w;
    }
}

inline int prism_max_tiles(int M, int TM) {
    const int P = M * TOP_K;
    return P / TM + (P < N_EXPERT ? P : N_EXPERT);
}

template <int TM>
void launch_prism_prefill_chunk(const PrismVQ4Matrix & gate_up,
                                const PrismVQ4Matrix & down,
                                const float          * x_norm,
                                const int32_t        * topk_ids,
                                const float          * topk_w,
                                MoePrefillScratch    & s,
                                float                * y_out,
                                int                    M,
                                hipStream_t            stream,
                                const float          * post_conv_w,
                                float                * post_sconv_h,
                                const float          * post_res_add) {
    _Float16 * xh       = reinterpret_cast<_Float16 *>(s.perm_x);
    int32_t  * tok_slots = reinterpret_cast<int32_t *>(xh + (size_t) M * N_EMBD);
    _Float16 * acth     = reinterpret_cast<_Float16 *>(s.perm_act);

    // 1. Route tokens into sorted expert segments + tile worklist
    prism_moe_route_kernel<<<1, PRISM_ROUTE_THR, 0, stream>>>(
        topk_ids, topk_w, M, TM,
        s.exp_counts, s.exp_offsets, s.exp_cursors,
        s.perm_tok, s.perm_w, s.tile_exp, s.tile_m0, s.d_num_tiles, tok_slots);

    // 2. Rotate X_norm -> FP16 xh (fused FWHT-128 + FP16 conversion, 0 extra scratch!)
    prism_fwht128_sign_to_f16_kernel<<<dim3(N_EMBD / 128, M), 128, 0, stream>>>(
        x_norm, gate_up.d_signs, xh, N_EMBD);

    const int tiles = prism_max_tiles(M, TM);

    // 3. Stage 1: Grouped FP16 WMMA Gate+Up + fused SITU -> FP16 acth
    if (gate_up.is_12b) {
        prism_moe_wmma_kernel<TM, true, true><<<dim3(N_FF_EXP / 32, tiles), 256, 0, stream>>>(
            gate_up.d_cb, gate_up.d_scales, gate_up.d_lo8, gate_up.d_hi,
            xh, s.exp_offsets, s.perm_tok, s.perm_w, s.tile_exp, s.tile_m0, s.d_num_tiles,
            acth, nullptr);
    } else {
        prism_moe_wmma_kernel<TM, false, true><<<dim3(N_FF_EXP / 32, tiles), 256, 0, stream>>>(
            gate_up.d_cb, gate_up.d_scales, gate_up.d_lo8, gate_up.d_hi,
            xh, s.exp_offsets, s.perm_tok, s.perm_w, s.tile_exp, s.tile_m0, s.d_num_tiles,
            acth, nullptr);
    }

    // 4. In-place FP32 FWHT-128 rotation on post-SITU FP16 slots
    prism_fwht128_sign_f16_slots_kernel<<<dim3(N_FF_EXP / 128, M * TOP_K), 128, 0, stream>>>(
        acth, down.d_signs, s.exp_offsets, N_FF_EXP);

    // 5. Stage 2: Grouped FP16 WMMA Down + router weight scale -> FP32 perm_down
    if (down.is_12b) {
        prism_moe_wmma_kernel<TM, true, false><<<dim3(N_EMBD / 64, tiles), 256, 0, stream>>>(
            down.d_cb, down.d_scales, down.d_lo8, down.d_hi,
            acth, s.exp_offsets, s.perm_tok, s.perm_w, s.tile_exp, s.tile_m0, s.d_num_tiles,
            nullptr, s.perm_down);
    } else {
        prism_moe_wmma_kernel<TM, false, false><<<dim3(N_EMBD / 64, tiles), 256, 0, stream>>>(
            down.d_cb, down.d_scales, down.d_lo8, down.d_hi,
            acth, s.exp_offsets, s.perm_tok, s.perm_w, s.tile_exp, s.tile_m0, s.d_num_tiles,
            nullptr, s.perm_down);
    }

    // 6. Deterministic combine + fused causal 4-tap shortconv + residual
    if (post_conv_w != nullptr) {
        const int n_tchunks = (M + PRISM_SCONV_TCHUNK - 1) / PRISM_SCONV_TCHUNK;
        prism_moe_combine_sconv_kernel<<<dim3(PRISM_SCONV_BLOCKS, n_tchunks), PRISM_SCONV_THR, 0, stream>>>(
            tok_slots, s.perm_down, post_conv_w, post_sconv_h, post_res_add, y_out, M);
    } else {
        prism_moe_combine_kernel<<<M, PRISM_COMBINE_THR, 0, stream>>>(tok_slots, s.perm_down, y_out);
    }
}

} // namespace

// ============================================================================
// Public Decode, Batched Verify, and WMMA Prefill Launchers
// ============================================================================

void launch_moe_prism_vq4_decode(const PrismVQ4Matrix & gate_up,
                                 const PrismVQ4Matrix & down,
                                 PrismOverlayState    * state,
                                 const float          * x_norm,
                                 const int32_t        * topk_ids,
                                 const float          * topk_w,
                                 float                * tmp_act,
                                 float                * cur_out,
                                 hipStream_t            stream,
                                 const float          * ffn_post_conv,
                                 float                * ffn_hist,
                                 const float          * ffn_res,
                                 float                * ffn_raw) {
    const PrismSconvEpi epi{ffn_post_conv, ffn_hist, ffn_res, ffn_raw};
    const int vram_e = gate_up.vram_experts;
    const bool hybrid = (vram_e < gate_up.n_exp);

    if (vram_e > 0) {
        prism_fwht128_sign_kernel<<<dim3(N_EMBD / 128, 1), 128, 0, stream>>>(
            x_norm, gate_up.d_signs, state->d_x_rot, N_EMBD, N_EMBD);
    }

    if (!hybrid) {
        constexpr int NT_GU = 256;
        constexpr int R_GU  = 2;
        const int gx_gu = (N_FF_EXP + (NT_GU / 32) * R_GU - 1) / ((NT_GU / 32) * R_GU);
        if (gate_up.is_12b) {
            prism_vq4_gate_up_situ_kernel<true, R_GU><<<dim3(gx_gu, TOP_K), NT_GU, 0, stream>>>(
                gate_up.d_cb, gate_up.d_scales, gate_up.d_lo8, gate_up.d_hi,
                state->d_x_rot, topk_ids, vram_e, tmp_act);
        } else {
            prism_vq4_gate_up_situ_kernel<false, R_GU><<<dim3(gx_gu, TOP_K), NT_GU, 0, stream>>>(
                gate_up.d_cb, gate_up.d_scales, gate_up.d_lo8, gate_up.d_hi,
                state->d_x_rot, topk_ids, vram_e, tmp_act);
        }

        prism_fwht128_sign_hot_kernel<<<dim3(N_FF_EXP / 128, TOP_K), 128, 0, stream>>>(
            tmp_act, down.d_signs, topk_ids, vram_e, N_FF_EXP);

        constexpr int NT_DN = 256;
        const int gx_dn = (N_EMBD + (NT_DN / 32) - 1) / (NT_DN / 32);
        if (down.is_12b) {
            prism_vq4_down_kernel<true, true><<<gx_dn, NT_DN, 0, stream>>>(
                down.d_cb, down.d_scales, down.d_lo8, down.d_hi,
                tmp_act, topk_ids, topk_w, vram_e, cur_out, epi);
        } else {
            prism_vq4_down_kernel<false, true><<<gx_dn, NT_DN, 0, stream>>>(
                down.d_cb, down.d_scales, down.d_lo8, down.d_hi,
                tmp_act, topk_ids, topk_w, vram_e, cur_out, epi);
        }
        return;
    }

    // Hybrid VRAM-Hot (GPU) + WB-DDR5-Cold (CPU AVX-512/AVX2) Overlapped Path
    const float * src_x = (vram_e > 0) ? state->d_x_rot : x_norm;
    (void) hipMemcpyAsync(state->h_x_rot, src_x, (size_t) N_EMBD * sizeof(float),
                          hipMemcpyDeviceToHost, stream);
    (void) hipMemcpyAsync(state->h_topk_ids, topk_ids, (size_t) TOP_K * sizeof(int32_t),
                          hipMemcpyDeviceToHost, stream);
    (void) hipMemcpyAsync(state->h_topk_w, topk_w, (size_t) TOP_K * sizeof(float),
                          hipMemcpyDeviceToHost, stream);
    (void) hipStreamSynchronize(stream);

    if (vram_e > 0) {
        constexpr int NT_GU = 256;
        constexpr int R_GU  = 2;
        const int gx_gu = (N_FF_EXP + (NT_GU / 32) * R_GU - 1) / ((NT_GU / 32) * R_GU);
        if (gate_up.is_12b) {
            prism_vq4_gate_up_situ_kernel<true, R_GU><<<dim3(gx_gu, TOP_K), NT_GU, 0, stream>>>(
                gate_up.d_cb, gate_up.d_scales, gate_up.d_lo8, gate_up.d_hi,
                state->d_x_rot, topk_ids, vram_e, tmp_act);
        } else {
            prism_vq4_gate_up_situ_kernel<false, R_GU><<<dim3(gx_gu, TOP_K), NT_GU, 0, stream>>>(
                gate_up.d_cb, gate_up.d_scales, gate_up.d_lo8, gate_up.d_hi,
                state->d_x_rot, topk_ids, vram_e, tmp_act);
        }

        prism_fwht128_sign_hot_kernel<<<dim3(N_FF_EXP / 128, TOP_K), 128, 0, stream>>>(
            tmp_act, down.d_signs, topk_ids, vram_e, N_FF_EXP);

        constexpr int NT_DN = 256;
        const int gx_dn = (N_EMBD + (NT_DN / 32) - 1) / (NT_DN / 32);
        if (down.is_12b) {
            prism_vq4_down_kernel<true, false><<<gx_dn, NT_DN, 0, stream>>>(
                down.d_cb, down.d_scales, down.d_lo8, down.d_hi,
                tmp_act, topk_ids, topk_w, vram_e, state->d_gpu_partial, epi);
        } else {
            prism_vq4_down_kernel<false, false><<<gx_dn, NT_DN, 0, stream>>>(
                down.d_cb, down.d_scales, down.d_lo8, down.d_hi,
                tmp_act, topk_ids, topk_w, vram_e, state->d_gpu_partial, epi);
        }
    } else {
        (void) hipMemsetAsync(state->d_gpu_partial, 0, (size_t) N_EMBD * sizeof(float), stream);
    }

    const int n_cold = prism_cpu_moe_cold_experts(
        gate_up, down, state->h_x_rot, state->h_topk_ids, state->h_topk_w,
        state->cpu_threads, state->h_cpu_out);

    state->stat_layer_calls += 1;
    state->stat_cold_misses += (uint64_t) n_cold;
    state->stat_hot_hits    += (uint64_t) (TOP_K - n_cold);

    (void) hipMemcpyAsync(state->d_cpu_out_dev, state->h_cpu_out,
                          (size_t) N_EMBD * sizeof(float), hipMemcpyHostToDevice, stream);
    const int g_epi = (N_EMBD + 255) / 256;
    prism_hybrid_combine_epi_kernel<<<g_epi, 256, 0, stream>>>(
        state->d_gpu_partial, state->d_cpu_out_dev, cur_out, epi);
}

void launch_verify_moe_prism_vq4(const PrismVQ4Matrix & gate_up,
                                 const PrismVQ4Matrix & down,
                                 PrismOverlayState    * state,
                                 const float          * x_norm,
                                 int                    xstride,
                                 const int32_t        * unique_exp,
                                 const uint32_t       * /*exp_tok_mask*/,
                                 const int32_t        * exp_tok_slot,
                                 const float          * exp_tok_w,
                                 const int32_t        * exp_tok_cnt,
                                 const int32_t        * exp_tok_list,
                                 const int32_t        * d_num_unique,
                                 int                    m,
                                 float                * act,
                                 float                * buf_slot,
                                 hipStream_t            stream) {
    if (m <= 0) {
        return;
    }

    // 1. Batch-rotate all m input tokens x_norm[0..m-1] -> state->d_x_rot
    prism_fwht128_sign_kernel<<<dim3(N_EMBD / 128, m), 128, 0, stream>>>(
        x_norm, gate_up.d_signs, state->d_x_rot, N_EMBD, xstride);

    // 2. Deduplicated unique-expert Gate+Up + SITU -> act[(tok*TOP_K + slot) * N_FF_EXP]
    constexpr int NT_V  = 256;
    constexpr int R_V   = 4;
    const int max_u = (m * TOP_K < PRISM_VG_MAXU) ? (m * TOP_K) : PRISM_VG_MAXU;
    const int gy_gu = (N_FF_EXP + (NT_V / 32) * R_V - 1) / ((NT_V / 32) * R_V);
    if (gate_up.is_12b) {
        prism_verify_moe_gu_kernel<true, R_V><<<dim3(max_u, gy_gu), NT_V, 0, stream>>>(
            gate_up.d_cb, gate_up.d_scales, gate_up.d_lo8, gate_up.d_hi,
            state->d_x_rot, unique_exp, exp_tok_slot, exp_tok_cnt, exp_tok_list, d_num_unique, act);
    } else {
        prism_verify_moe_gu_kernel<false, R_V><<<dim3(max_u, gy_gu), NT_V, 0, stream>>>(
            gate_up.d_cb, gate_up.d_scales, gate_up.d_lo8, gate_up.d_hi,
            state->d_x_rot, unique_exp, exp_tok_slot, exp_tok_cnt, exp_tok_list, d_num_unique, act);
    }

    // 3. In-place FWHT-128 rotation on all m * TOP_K post-SITU activations
    prism_fwht128_sign_kernel<<<dim3(N_FF_EXP / 128, m * TOP_K), 128, 0, stream>>>(
        act, down.d_signs, act, N_FF_EXP, N_FF_EXP);

    // 4. Deduplicated unique-expert Down -> buf_slot[(tok*TOP_K + slot) * N_EMBD]
    const int gy_dn = (N_EMBD + (NT_V / 32) * R_V - 1) / ((NT_V / 32) * R_V);
    if (down.is_12b) {
        prism_verify_moe_dn_kernel<true, R_V><<<dim3(max_u, gy_dn), NT_V, 0, stream>>>(
            down.d_cb, down.d_scales, down.d_lo8, down.d_hi,
            act, unique_exp, exp_tok_slot, exp_tok_w, exp_tok_cnt, exp_tok_list, d_num_unique, buf_slot);
    } else {
        prism_verify_moe_dn_kernel<false, R_V><<<dim3(max_u, gy_dn), NT_V, 0, stream>>>(
            down.d_cb, down.d_scales, down.d_lo8, down.d_hi,
            act, unique_exp, exp_tok_slot, exp_tok_w, exp_tok_cnt, exp_tok_list, d_num_unique, buf_slot);
    }
}

void launch_moe_prism_vq4_prefill_wmma(const PrismVQ4Matrix & gate_up,
                                       const PrismVQ4Matrix & down,
                                       PrismOverlayState    * /*state*/,
                                       const float          * x_norm,
                                       const int32_t        * topk_ids,
                                       const float          * topk_w,
                                       MoePrefillScratch    & scratch,
                                       float                * cur_out,
                                       int                    n_tokens,
                                       hipStream_t            stream,
                                       const float          * ffn_post_conv,
                                       float                * ffn_hist,
                                       const float          * ffn_res,
                                       int                    scratch_cap) {
    if (n_tokens <= 0) {
        return;
    }
    const int cap_req   = (scratch_cap > 0) ? scratch_cap : MAX_UBATCH;
    const int chunk_cap = (cap_req < PRISM_MAX_M) ? cap_req : PRISM_MAX_M;
    for (int t0 = 0; t0 < n_tokens; t0 += chunk_cap) {
        const int mc = (n_tokens - t0) < chunk_cap ? (n_tokens - t0) : chunk_cap;
        const float * chunk_res = (ffn_res != nullptr) ? (ffn_res + (size_t) t0 * N_EMBD) : nullptr;
        if (mc > 512) {
            launch_prism_prefill_chunk<128>(
                gate_up, down,
                x_norm + (size_t) t0 * N_EMBD,
                topk_ids + (size_t) t0 * TOP_K,
                topk_w + (size_t) t0 * TOP_K,
                scratch, cur_out + (size_t) t0 * N_EMBD, mc, stream,
                ffn_post_conv, ffn_hist, chunk_res);
        } else {
            launch_prism_prefill_chunk<64>(
                gate_up, down,
                x_norm + (size_t) t0 * N_EMBD,
                topk_ids + (size_t) t0 * TOP_K,
                topk_w + (size_t) t0 * TOP_K,
                scratch, cur_out + (size_t) t0 * N_EMBD, mc, stream,
                ffn_post_conv, ffn_hist, chunk_res);
        }
    }
}

void launch_moe_prism_vq4_prefill(const PrismVQ4Matrix & gate_up,
                                  const PrismVQ4Matrix & down,
                                  PrismOverlayState    * state,
                                  const float          * x_norm,
                                  const int32_t        * topk_ids,
                                  const float          * topk_w,
                                  float                * tmp_act,
                                  float                * cur_out,
                                  int                    n_tokens,
                                  hipStream_t            stream,
                                  const float          * ffn_post_conv,
                                  float                * ffn_hist,
                                  const float          * ffn_res,
                                  float                * ffn_raw) {
    for (int t = 0; t < n_tokens; ++t) {
        launch_moe_prism_vq4_decode(
            gate_up, down, state,
            x_norm + (size_t) t * N_EMBD,
            topk_ids + (size_t) t * TOP_K,
            topk_w + (size_t) t * TOP_K,
            tmp_act,
            cur_out + (size_t) t * N_EMBD,
            stream,
            ffn_post_conv,
            ffn_hist,
            (ffn_res != nullptr) ? (ffn_res + (size_t) t * N_EMBD) : nullptr,
            (ffn_raw != nullptr) ? (ffn_raw + (size_t) t * N_SCONV_CHANNELS) : nullptr);
    }
}

} // namespace inkling
