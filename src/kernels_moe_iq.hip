// ============================================================================
// kernels_moe_iq.hip — Wave32 Decode, Batched Verify, and Grouped FP16 WMMA
// Prefill for all 9 GSQ-RCO MoE Quantization Formats
// ============================================================================
// Zero modifications to any existing NVFP4 / Q8_0 .hip file.
// Formats supported:
//   - down:    Q2_0 (QK=64), IQ4_NL (QK=32)
//   - gate_up: IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S (QK=256)
//   (all 9 are instantiated for both gate_up and down if ever paired arbitrarily,
//    or dispatched cleanly via switch on MoEQuantType)
// ============================================================================

#include "kernels_iq.h"
#include "iq_dequant_device.h"
#include "nib_arch.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace inkling {
namespace {

typedef int v4i __attribute__((ext_vector_type(4)));
using wmma_hfrag_t = nib_wmma_hfrag_t;
using wmma_ffrag_t = nib_float8_t;

[[noreturn]] void iq_moe_fail(const char * msg) {
    std::fprintf(stderr, "[kernels_moe_iq] CONTRACT VIOLATION: %s\n", msg);
    std::abort();
}

// ---------------------------------------------------------------------------
// Shared helpers: SITU, dot4, warp/group reductions, sconv epilogue
// ---------------------------------------------------------------------------
__device__ __forceinline__ float situ_scalar(float gate, float up) {
    const float act = SITU_BETA * tanhf(gate * (1.0f / SITU_BETA)) / (1.0f + expf(-gate));
    const float u   = SITU_LINEAR_BETA * tanhf(up * (1.0f / SITU_LINEAR_BETA));
    return act * u;
}

__device__ __forceinline__ float dot4_acc(float4 w, float4 x, float acc) {
    acc = fmaf(w.x, x.x, acc);
    acc = fmaf(w.y, x.y, acc);
    acc = fmaf(w.z, x.z, acc);
    acc = fmaf(w.w, x.w, acc);
    return acc;
}

template <int LPR>
__device__ __forceinline__ float group_reduce_sum(float v) {
#pragma unroll
    for (int off = LPR >> 1; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

struct IqSconvEpi {
    const float * conv_w;
    float       * hist;
    const float * res;
    float       * raw_out;
};

__device__ __forceinline__ float sconv_post_res_one(const IqSconvEpi & e, int ch, float x) {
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

__device__ __forceinline__ wmma_hfrag_t lds_frag_xor(const _Float16 * row_ptr, int rlow, int kc, int half_w) {
    const v4i * d4 = reinterpret_cast<const v4i *>(row_ptr);
#if NIB_ARCH_RDNA4
    const v4i a = d4[(2 * kc + half_w) ^ rlow];
    wmma_hfrag_t r;
    __builtin_memcpy(&r, &a, 16);
    return r;
#else
    (void) half_w;
    const v4i a = d4[(2 * kc + 0) ^ rlow];
    const v4i b = d4[(2 * kc + 1) ^ rlow];
    wmma_hfrag_t r;
    __builtin_memcpy(&r, &a, 16);
    __builtin_memcpy(reinterpret_cast<char *>(&r) + 16, &b, 16);
    return r;
#endif
}

// ============================================================================
// 1. Single-Token Decode: Stage 1 (gate_up + SITU) & Stage 2 (down + wsum)
// ============================================================================

template <MoEQuantType Q>
__global__ void __launch_bounds__(128)
moe_iq_gate_up_situ_kernel(const uint8_t * __restrict__ p0,
                           const uint8_t * __restrict__ p1,
                           const __half  * __restrict__ d_in,
                           const float   * __restrict__ x_norm,
                           const int32_t * __restrict__ topk_ids,
                           float         * __restrict__ tmp_act) {
    using T = iq_dev::IqTraits<Q>;
    constexpr int K        = N_EMBD;            // 2304
    constexpr int NB_ROW   = K / T::QK;
    constexpr int NT       = 128;               // 4 warps
    constexpr int LPR      = 8;                 // 8 lanes per (gate, up) pair
    constexpr int PPB      = NT / LPR;          // 16 pairs per block
    constexpr int NSUB8    = K >> 3;            // 288 chunks of 8 elements

    __shared__ float4 s_x[K / 4];               // 576 float4 = 9 KB
    const float4 * x4 = reinterpret_cast<const float4 *>(x_norm);
    for (int i = threadIdx.x; i < K / 4; i += NT) {
        s_x[i] = x4[i];
    }
    __syncthreads();

    const int k    = blockIdx.y;
    const int expr = topk_ids[k];
    const bool eok = (unsigned) expr < (unsigned) N_EXPERT;
    const int ex   = eok ? expr : 0;

    const int pair_in_blk = threadIdx.x >> 3;   // 0..15
    const int g           = threadIdx.x & 7;    // 0..7
    const int r           = blockIdx.x * PPB + pair_in_blk; // 0..1151

    const size_t blk_g = ((size_t) ex * N_GATE_UP_EXP + r) * NB_ROW;
    const size_t blk_u = blk_g + (size_t) N_FF_EXP * NB_ROW;

    const uint8_t * p0_g = p0 + blk_g * T::P0B;
    const uint8_t * p0_u = p0 + blk_u * T::P0B;
    const uint8_t * p1_g = (T::P1B > 0) ? (p1 + blk_g * T::P1B) : nullptr;
    const uint8_t * p1_u = (T::P1B > 0) ? (p1 + blk_u * T::P1B) : nullptr;
    const __half  * d_g  = T::HAS_D ? (d_in + blk_g) : nullptr;
    const __half  * d_u  = T::HAS_D ? (d_in + blk_u) : nullptr;

    float accg = 0.0f;
    float accu = 0.0f;

    if constexpr (T::QK == 256) {
        // 9 super-blocks x 8 32-elem sub-blocks: lane g owns sub-block ib32 = g (4 x 8 elems)
#pragma unroll 1
        for (int b = 0; b < NB_ROW; ++b) {
            const float dg = T::HAS_D ? __half2float(d_g[b]) : 0.0f;
            const float du = T::HAS_D ? __half2float(d_u[b]) : 0.0f;
            const uint8_t * gp0 = p0_g + (size_t) b * T::P0B;
            const uint8_t * up0 = p0_u + (size_t) b * T::P0B;
            const uint8_t * gp1 = (T::P1B > 0) ? (p1_g + (size_t) b * T::P1B) : nullptr;
            const uint8_t * up1 = (T::P1B > 0) ? (p1_u + (size_t) b * T::P1B) : nullptr;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int sub8 = g * 4 + l;
                const int k4   = (b * 256 + sub8 * 8) >> 2;
                const float4 x0 = s_x[k4 + 0];
                const float4 x1 = s_x[k4 + 1];
                float4 wg0, wg1, wu0, wu1;
                T::dequant8(gp0, gp1, dg, sub8, wg0, wg1);
                T::dequant8(up0, up1, du, sub8, wu0, wu1);
                accg = dot4_acc(wg0, x0, accg);
                accg = dot4_acc(wg1, x1, accg);
                accu = dot4_acc(wu0, x0, accu);
                accu = dot4_acc(wu1, x1, accu);
            }
        }
    } else {
        for (int s8 = g; s8 < NSUB8; s8 += LPR) {
            const int k0 = s8 << 3;
            const float4 x0 = s_x[2 * s8 + 0];
            const float4 x1 = s_x[2 * s8 + 1];
            float4 wg0, wg1, wu0, wu1;
            iq_dev::dequant_row_k8<Q>(p0_g, p1_g, d_g, k0, wg0, wg1);
            iq_dev::dequant_row_k8<Q>(p0_u, p1_u, d_u, k0, wu0, wu1);
            accg = dot4_acc(wg0, x0, accg);
            accg = dot4_acc(wg1, x1, accg);
            accu = dot4_acc(wu0, x0, accu);
            accu = dot4_acc(wu1, x1, accu);
        }
    }

    accg = group_reduce_sum<LPR>(accg);
    accu = group_reduce_sum<LPR>(accu);
    if (g == 0) {
        tmp_act[k * N_FF_EXP + r] = eok ? situ_scalar(accg, accu) : 0.0f;
    }
}

template <MoEQuantType Q>
__global__ void __launch_bounds__(256)
moe_iq_down_wsum_kernel(const uint8_t * __restrict__ p0,
                        const uint8_t * __restrict__ p1,
                        const __half  * __restrict__ d_in,
                        const float   * __restrict__ tmp_act,
                        const int32_t * __restrict__ topk_ids,
                        const float   * __restrict__ topk_w,
                        float         * __restrict__ out,
                        const IqSconvEpi epi) {
    // 8 warps (256 threads): warp k owns expert k (0..7).
    // Grid = 288 blocks -> 8 rows per block (4 steps of 2 rows/warp; 16 lanes per row).
    using T = iq_dev::IqTraits<Q>;
    constexpr int K      = N_FF_EXP;        // 1152
    constexpr int NB_ROW = K / T::QK;       // 18 for Q2_0, 36 for IQ4_NL
    constexpr int NSUB8  = K >> 3;          // 144 chunks of 8 elements
    constexpr int RPB    = 8;               // rows per block -> 2304 / 8 = 288 blocks

    __shared__ float4 s_act[TOP_K][K / 4];  // 8 * 288 * 16 B = 36,864 B
    __shared__ float  s_part[TOP_K][2];     // 8 experts x 2 rows per step

    const int warp = threadIdx.x >> 5;      // 0..7 = expert slot k
    const int lane = threadIdx.x & 31;
    const int rloc = lane >> 4;             // 0 or 1 (2 rows per warp)
    const int g    = lane & 15;             // 0..15 (16 lanes per row -> 144/16 = 9 chunks/lane)

    const float4 * act4 = reinterpret_cast<const float4 *>(tmp_act + (size_t) warp * K);
    for (int i = lane; i < K / 4; i += 32) {
        s_act[warp][i] = act4[i];
    }
    __syncthreads();

    const int expr = topk_ids[warp];
    const bool eok = (unsigned) expr < (unsigned) N_EXPERT;
    const int ex   = eok ? expr : 0;
    const float w_k = eok ? topk_w[warp] : 0.0f;

    const int row_base = blockIdx.x * RPB;
    const float4 * my_act = s_act[warp];

#pragma unroll 1
    for (int step = 0; step < RPB; step += 2) {
        const int row = row_base + step + rloc;
        const size_t blk_row = ((size_t) ex * N_EMBD + row) * NB_ROW;
        const uint8_t * p0_row = p0 + blk_row * T::P0B;
        const uint8_t * p1_row = (T::P1B > 0) ? (p1 + blk_row * T::P1B) : nullptr;
        const __half  * d_row  = T::HAS_D ? (d_in + blk_row) : nullptr;

        float acc = 0.0f;
#pragma unroll 1
        for (int s8 = g; s8 < NSUB8; s8 += 16) {
            float4 w0, w1;
            iq_dev::dequant_row_k8<Q>(p0_row, p1_row, d_row, s8 << 3, w0, w1);
            acc = dot4_acc(w0, my_act[2 * s8 + 0], acc);
            acc = dot4_acc(w1, my_act[2 * s8 + 1], acc);
        }
        acc = group_reduce_sum<16>(acc);
        if (g == 0) {
            s_part[warp][rloc] = acc * w_k;
        }
        __syncthreads();

        if (warp == 0 && lane < 2) {
            const int out_row = row_base + step + lane;
            const float s0 = s_part[0][lane], s1 = s_part[1][lane];
            const float s2 = s_part[2][lane], s3 = s_part[3][lane];
            const float s4 = s_part[4][lane], s5 = s_part[5][lane];
            const float s6 = s_part[6][lane], s7 = s_part[7][lane];
            const float sum = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
            out[out_row] = sconv_post_res_one(epi, out_row, sum);
        }
        __syncthreads();
    }
}

// ============================================================================
// 2. Batched Verify / Multi-Slot Decode (unique-expert deduplicated)
// ============================================================================

template <MoEQuantType Q>
__global__ void __launch_bounds__(128)
verify_moe_gu_iq_kernel(const uint8_t * __restrict__ p0,
                        const uint8_t * __restrict__ p1,
                        const __half  * __restrict__ d_in,
                        const float   * __restrict__ x_norm, int xstride,
                        const int32_t * __restrict__ unique_exp,
                        const int32_t * __restrict__ exp_tok_slot,
                        const int32_t * __restrict__ exp_tok_cnt,
                        const int32_t * __restrict__ exp_tok_list,
                        const int32_t * __restrict__ d_num_unique,
                        float         * __restrict__ act) {
    const int u = blockIdx.y;
    if (u >= *d_num_unique) return;

    using T = iq_dev::IqTraits<Q>;
    constexpr int K      = N_EMBD;
    constexpr int NB_ROW = K / T::QK;
    constexpr int LPR    = 8;
    constexpr int PPB    = 128 / LPR; // 16 pairs/block -> 72 blocks
    constexpr int NSUB8  = K >> 3;

    constexpr int MAX_T   = 16; // Matches VG_MOE_MAXT
    constexpr int T_CHUNK = 8;
    const int ex      = unique_exp[u];
    const int cnt_raw = exp_tok_cnt[u];
    const int cnt     = (cnt_raw < MAX_T) ? cnt_raw : MAX_T;

    const int pair_in_blk = threadIdx.x >> 3;
    const int g           = threadIdx.x & 7;
    const int row         = blockIdx.x * PPB + pair_in_blk;

    const size_t blk_g = ((size_t) ex * N_GATE_UP_EXP + row) * NB_ROW;
    const size_t blk_u = blk_g + (size_t) N_FF_EXP * NB_ROW;
    const uint8_t * p0_g = p0 + blk_g * T::P0B;
    const uint8_t * p0_u = p0 + blk_u * T::P0B;
    const uint8_t * p1_g = (T::P1B > 0) ? (p1 + blk_g * T::P1B) : nullptr;
    const uint8_t * p1_u = (T::P1B > 0) ? (p1 + blk_u * T::P1B) : nullptr;
    const __half  * d_g  = T::HAS_D ? (d_in + blk_g) : nullptr;
    const __half  * d_u  = T::HAS_D ? (d_in + blk_u) : nullptr;

    #pragma unroll 1
    for (int t0 = 0; t0 < cnt; t0 += T_CHUNK) {
        const int tc = (cnt - t0 < T_CHUNK) ? (cnt - t0) : T_CHUNK;
        int toks[T_CHUNK];
        int slots[T_CHUNK];
#pragma unroll
        for (int t = 0; t < T_CHUNK; ++t) {
            if (t < tc) {
                const int r = exp_tok_list[u * MAX_T + t0 + t];
                toks[t]  = r;
                slots[t] = exp_tok_slot[u * MAX_T + r];
            } else {
                toks[t]  = 0;
                slots[t] = 0;
            }
        }
        float accg[T_CHUNK] = {};
        float accu[T_CHUNK] = {};

        #pragma unroll 1
        for (int s8 = g; s8 < NSUB8; s8 += LPR) {
            const int k0 = s8 << 3;
            float4 wg0, wg1, wu0, wu1;
            iq_dev::dequant_row_k8<Q>(p0_g, p1_g, d_g, k0, wg0, wg1);
            iq_dev::dequant_row_k8<Q>(p0_u, p1_u, d_u, k0, wu0, wu1);
#pragma unroll
            for (int t = 0; t < T_CHUNK; ++t) {
                if (t >= tc) break;
                const float4 * x4 = reinterpret_cast<const float4 *>(x_norm + (size_t) toks[t] * xstride + k0);
                const float4 x0 = x4[0];
                const float4 x1 = x4[1];
                accg[t] = dot4_acc(wg0, x0, accg[t]);
                accg[t] = dot4_acc(wg1, x1, accg[t]);
                accu[t] = dot4_acc(wu0, x0, accu[t]);
                accu[t] = dot4_acc(wu1, x1, accu[t]);
            }
        }

#pragma unroll
        for (int t = 0; t < T_CHUNK; ++t) {
            if (t >= tc) break;
            const float sg = group_reduce_sum<LPR>(accg[t]);
            const float su = group_reduce_sum<LPR>(accu[t]);
            if (g == 0) {
                act[(size_t) (toks[t] * TOP_K + slots[t]) * N_FF_EXP + row] = situ_scalar(sg, su);
            }
        }
    }
}

template <MoEQuantType Q>
__global__ void __launch_bounds__(128)
verify_moe_dn_iq_kernel(const uint8_t * __restrict__ p0,
                        const uint8_t * __restrict__ p1,
                        const __half  * __restrict__ d_in,
                        const float   * __restrict__ act,
                        const int32_t * __restrict__ unique_exp,
                        const int32_t * __restrict__ exp_tok_slot,
                        const float   * __restrict__ exp_tok_w,
                        const int32_t * __restrict__ exp_tok_cnt,
                        const int32_t * __restrict__ exp_tok_list,
                        const int32_t * __restrict__ d_num_unique,
                        float         * __restrict__ buf_slot) {
    const int u = blockIdx.y;
    if (u >= *d_num_unique) return;

    using T = iq_dev::IqTraits<Q>;
    constexpr int K       = N_FF_EXP;
    constexpr int NB_ROW  = K / T::QK;
    constexpr int LPR     = 8;
    constexpr int RPB     = 128 / LPR; // 16 rows/block -> 144 blocks
    constexpr int NSUB8   = K >> 3;
    constexpr int MAX_T   = 16; // Matches VG_MOE_MAXT
    constexpr int T_CHUNK = 8;

    const int ex      = unique_exp[u];
    const int cnt_raw = exp_tok_cnt[u];
    const int cnt     = (cnt_raw < MAX_T) ? cnt_raw : MAX_T;

    const int row_in_blk = threadIdx.x >> 3;
    const int g          = threadIdx.x & 7;
    const int row        = blockIdx.x * RPB + row_in_blk;

    const size_t blk_row = ((size_t) ex * N_EMBD + row) * NB_ROW;
    const uint8_t * p0_row = p0 + blk_row * T::P0B;
    const uint8_t * p1_row = (T::P1B > 0) ? (p1 + blk_row * T::P1B) : nullptr;
    const __half  * d_row  = T::HAS_D ? (d_in + blk_row) : nullptr;

    #pragma unroll 1
    for (int t0 = 0; t0 < cnt; t0 += T_CHUNK) {
        const int tc = (cnt - t0 < T_CHUNK) ? (cnt - t0) : T_CHUNK;
        int   toks[T_CHUNK];
        int   slots[T_CHUNK];
        float ws[T_CHUNK];
#pragma unroll
        for (int t = 0; t < T_CHUNK; ++t) {
            if (t < tc) {
                const int r = exp_tok_list[u * MAX_T + t0 + t];
                toks[t]  = r;
                slots[t] = exp_tok_slot[u * MAX_T + r];
                ws[t]    = exp_tok_w[u * MAX_T + r];
            } else {
                toks[t]  = 0;
                slots[t] = 0;
                ws[t]    = 0.0f;
            }
        }
        float acc[T_CHUNK] = {};
        #pragma unroll 1
        for (int s8 = g; s8 < NSUB8; s8 += LPR) {
            const int k0 = s8 << 3;
            float4 w0, w1;
            iq_dev::dequant_row_k8<Q>(p0_row, p1_row, d_row, k0, w0, w1);
#pragma unroll
            for (int t = 0; t < T_CHUNK; ++t) {
                if (t >= tc) break;
                const float4 * a4 = reinterpret_cast<const float4 *>(
                    act + (size_t) (toks[t] * TOP_K + slots[t]) * N_FF_EXP + k0);
                acc[t] = dot4_acc(w0, a4[0], acc[t]);
                acc[t] = dot4_acc(w1, a4[1], acc[t]);
            }
        }

#pragma unroll
        for (int t = 0; t < T_CHUNK; ++t) {
            if (t >= tc) break;
            const float s = group_reduce_sum<LPR>(acc[t]);
            if (g == 0) {
                buf_slot[(size_t) (toks[t] * TOP_K + slots[t]) * N_EMBD + row] = s * ws[t];
            }
        }
    }
}

// ============================================================================
// 3. Grouped FP16 WMMA Prefill (RDNA3 + RDNA4, supports M <= 1024)
// ============================================================================
constexpr int IQ_PREFILL_MAX_M = 1024;
constexpr int IQ_ROUTE_THREADS = 1024;
constexpr int IQ_MASK_WORDS    = IQ_PREFILL_MAX_M / 32; // 32

__global__ void __launch_bounds__(IQ_ROUTE_THREADS)
iq_moe_route_kernel(const int32_t * __restrict__ topk_ids, const float * __restrict__ topk_w, int M, int TM,
                    int32_t * __restrict__ exp_counts, int32_t * __restrict__ exp_offsets,
                    int32_t * __restrict__ exp_cursors, int32_t * __restrict__ perm_tok,
                    float * __restrict__ perm_w, int32_t * __restrict__ tile_exp,
                    int32_t * __restrict__ tile_m0, int32_t * __restrict__ d_num_tiles,
                    int32_t * __restrict__ tok_slots) {
    __shared__ uint32_t s_mask[N_EXPERT][IQ_MASK_WORDS];
    __shared__ int32_t  s_pref[N_EXPERT][IQ_MASK_WORDS];
    __shared__ int32_t  s_cnt[N_EXPERT];
    __shared__ int32_t  s_off[N_EXPERT + 1];
    __shared__ int32_t  s_toff[N_EXPERT + 1];

    const int tid   = threadIdx.x;
    const int npair = M * TOP_K;
    const int nw    = (M + 31) >> 5;

    for (int i = tid; i < N_EXPERT * IQ_MASK_WORDS; i += IQ_ROUTE_THREADS) {
        (&s_mask[0][0])[i] = 0u;
    }
    __syncthreads();

    for (int p = tid; p < npair; p += IQ_ROUTE_THREADS) {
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

    if (tid <= N_EXPERT) exp_offsets[tid] = s_off[tid];
    if (tid < N_EXPERT) {
        exp_counts[tid]  = s_cnt[tid];
        exp_cursors[tid] = s_cnt[tid];
        const int nt = (s_cnt[tid] + TM - 1) / TM;
        for (int j = 0; j < nt; ++j) {
            tile_exp[s_toff[tid] + j] = tid;
            tile_m0[s_toff[tid] + j]  = j * TM;
        }
    }

    for (int p = tid; p < npair; p += IQ_ROUTE_THREADS) {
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
                if (kk < k) first = false;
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

constexpr int IQ_CVT_THREADS = N_EMBD / 8; // 288: 8 elements (one 16B store) per thread

__global__ void __launch_bounds__(IQ_CVT_THREADS)
iq_x_to_f16_kernel(const float * __restrict__ X, _Float16 * __restrict__ Xh) {
    const size_t base = (size_t) blockIdx.x * N_EMBD + threadIdx.x * 8;
    const float4 a = *reinterpret_cast<const float4 *>(X + base);
    const float4 b = *reinterpret_cast<const float4 *>(X + base + 4);
    const v4i o = v4i{
        __builtin_bit_cast(int, __floats2half2_rn(a.x, a.y)),
        __builtin_bit_cast(int, __floats2half2_rn(a.z, a.w)),
        __builtin_bit_cast(int, __floats2half2_rn(b.x, b.y)),
        __builtin_bit_cast(int, __floats2half2_rn(b.z, b.w)),
    };
    *reinterpret_cast<v4i *>(Xh + base) = o;
}

__device__ __forceinline__ float4 iq_load_tok_sum_c4(
    const int32_t * __restrict__ tok_slots, const float * __restrict__ perm_down, int t, int c4) {
    const int4 ts0 = reinterpret_cast<const int4 *>(tok_slots + (size_t) t * TOP_K)[0];
    const int4 ts1 = reinterpret_cast<const int4 *>(tok_slots + (size_t) t * TOP_K)[1];
    const int s[TOP_K] = {ts0.x, ts0.y, ts0.z, ts0.w, ts1.x, ts1.y, ts1.z, ts1.w};
    const float4 * pd4 = reinterpret_cast<const float4 *>(perm_down);
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int k = 0; k < TOP_K; ++k) {
        const int slot = s[k];
        if (slot >= 0) {
            const float4 v = pd4[(size_t) slot * (N_EMBD / 4) + c4];
            sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
        }
    }
    return sum;
}

constexpr int IQ_COMBINE_THREADS = 192; // 576 float4 per row -> 3 per thread

__global__ void __launch_bounds__(IQ_COMBINE_THREADS)
iq_moe_combine_kernel(const int32_t * __restrict__ tok_slots,
                      const float   * __restrict__ perm_down,
                      float         * __restrict__ Y_out) {
    const int t = blockIdx.x;
    const int4 ts0 = reinterpret_cast<const int4 *>(tok_slots + (size_t) t * TOP_K)[0];
    const int4 ts1 = reinterpret_cast<const int4 *>(tok_slots + (size_t) t * TOP_K)[1];
    const int s[TOP_K] = {ts0.x, ts0.y, ts0.z, ts0.w, ts1.x, ts1.y, ts1.z, ts1.w};
    const float4 * pd4 = reinterpret_cast<const float4 *>(perm_down);
    float4 * y4 = reinterpret_cast<float4 *>(Y_out + (size_t) t * N_EMBD);
    for (int c4 = threadIdx.x; c4 < N_EMBD / 4; c4 += IQ_COMBINE_THREADS) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int k = 0; k < TOP_K; ++k) {
            const int slot = s[k];
            if (slot >= 0) {
                const float4 v = pd4[(size_t) slot * (N_EMBD / 4) + c4];
                acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
            }
        }
        y4[c4] = acc;
    }
}

__device__ __forceinline__ float iq_sconv_step_one(
    float x, float & h0, float & h1, float & h2, const float4 w, bool has_res, float res) {
    constexpr float kScale = 0.44721359549995793928f; // 1 / sqrt(5)
    const float acc = x + h0 * w.x + h1 * w.y + h2 * w.z + x * w.w;
    h0 = h1; h1 = h2; h2 = x;
    return has_res ? fmaf(acc, kScale, res) : (acc * kScale);
}

constexpr int IQ_COMBINE_SCONV_THREADS = 64;
constexpr int IQ_COMBINE_SCONV_TCHUNK  = 8;
constexpr int IQ_COMBINE_SCONV_BLOCKS  = (N_EMBD / 4) / IQ_COMBINE_SCONV_THREADS;

__global__ void __launch_bounds__(IQ_COMBINE_SCONV_THREADS)
iq_moe_combine_sconv_kernel(const int32_t * __restrict__ tok_slots,
                            const float   * __restrict__ perm_down,
                            const float   * __restrict__ conv_w,
                            float         * __restrict__ sconv_h,
                            const float   * __restrict__ res_add,
                            float         * __restrict__ Y_out,
                            int M) {
    const int c4 = blockIdx.x * IQ_COMBINE_SCONV_THREADS + threadIdx.x;
    const int t_blk = blockIdx.y;
    const int t0 = t_blk * IQ_COMBINE_SCONV_TCHUNK;
    if (t0 >= M) return;
    const int t1 = (t0 + IQ_COMBINE_SCONV_TCHUNK < M) ? (t0 + IQ_COMBINE_SCONV_TCHUNK) : M;

    const float4 * w4 = reinterpret_cast<const float4 *>(conv_w + (size_t) c4 * 4 * N_CONV);
    const float4 w0 = w4[0], w1 = w4[1], w2 = w4[2], w3 = w4[3];
    float * h_base = sconv_h + (size_t) c4 * 4 * N_CONV_HIST;

    float4 h0, h1, h2;
    if (t_blk == 0) {
        h0 = make_float4(h_base[0], h_base[3], h_base[6], h_base[9]);
        h1 = make_float4(h_base[1], h_base[4], h_base[7], h_base[10]);
        h2 = make_float4(h_base[2], h_base[5], h_base[8], h_base[11]);
    } else {
        // t0 >= 8 >= 3, so t0-3, t0-2, t0-1 are strictly in [0, M-1]
        h0 = iq_load_tok_sum_c4(tok_slots, perm_down, t0 - 3, c4);
        h1 = iq_load_tok_sum_c4(tok_slots, perm_down, t0 - 2, c4);
        h2 = iq_load_tok_sum_c4(tok_slots, perm_down, t0 - 1, c4);
    }

    const bool has_res = (res_add != nullptr);
    const float4 * r4_ptr = reinterpret_cast<const float4 *>(res_add);
    float4 * y4_ptr = reinterpret_cast<float4 *>(Y_out);

    for (int t = t0; t < t1; ++t) {
        const float4 x = iq_load_tok_sum_c4(tok_slots, perm_down, t, c4);
        const float4 r = has_res ? r4_ptr[(size_t) t * (N_EMBD / 4) + c4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 out;
        out.x = iq_sconv_step_one(x.x, h0.x, h1.x, h2.x, w0, has_res, r.x);
        out.y = iq_sconv_step_one(x.y, h0.y, h1.y, h2.y, w1, has_res, r.y);
        out.z = iq_sconv_step_one(x.z, h0.z, h1.z, h2.z, w2, has_res, r.z);
        out.w = iq_sconv_step_one(x.w, h0.w, h1.w, h2.w, w3, has_res, r.w);
        y4_ptr[(size_t) t * (N_EMBD / 4) + c4] = out;
    }

    if (t_blk == 0) {
        if (t1 < M) {
            h0 = iq_load_tok_sum_c4(tok_slots, perm_down, M - 3, c4);
            h1 = iq_load_tok_sum_c4(tok_slots, perm_down, M - 2, c4);
            h2 = iq_load_tok_sum_c4(tok_slots, perm_down, M - 1, c4);
        }
        h_base[0]  = h0.x; h_base[1]  = h1.x; h_base[2]  = h2.x;
        h_base[3]  = h0.y; h_base[4]  = h1.y; h_base[5]  = h2.y;
        h_base[6]  = h0.z; h_base[7]  = h1.z; h_base[8]  = h2.z;
        h_base[9]  = h0.w; h_base[10] = h1.w; h_base[11] = h2.w;
    }
}

// ---------------------------------------------------------------------------
// Fast bit-exact 32-weight (2-lane per row) IQ -> FP16 LDS helpers
// ---------------------------------------------------------------------------
// Exact FP16 scale & (-1024 * scale) from 4-bit odd integer (1 + 2*sc_n) * 2^(-exp_shift):
//   exp_shift = 0 (IQ3_S:   1 + 2*sc_n in [1, 31],     -1024*sc in [-31744, -1024])
//   exp_shift = 2 (IQ3_XXS: (0.5 + sc_n)*0.5,          -1024*sc in [-7936, -256])
//   exp_shift = 3 (IQ2_*:   (0.5 + sc_n)*0.25,         -1024*sc in [-3968, -128])
template <int EXP_SHIFT>
__device__ __forceinline__ void iq_odd_scale_h2(uint32_t sc_n, __half2 & sc_h2, __half2 & neg1024_sc_h2) {
    const __half sc_int = __hsub(__ushort_as_half((uint16_t) (0x6400u | (1u + 2u * sc_n))),
                                 __ushort_as_half(0x6400u));
    const uint16_t u_int = __half_as_ushort(sc_int);
    const uint16_t u_sc  = (uint16_t) (u_int - (uint16_t) (EXP_SHIFT << 10));
    const uint16_t u_neg = (uint16_t) ((u_int + (uint16_t) ((10 - EXP_SHIFT) << 10)) | 0x8000u);
    sc_h2         = __half2half2(__ushort_as_half(u_sc));
    neg1024_sc_h2 = __half2half2(__ushort_as_half(u_neg));
}

// 100% BIT-EXACT packed FP16 dequant (proven 0/9,650,176 bit mismatches across all finite FP16 d):
//   v_perm_b32   -> (1024 + g) exact FP16
//   v_pk_fma_f16 -> (1024 + g)*sc - 1024*sc = g*sc exact FP16 (<= 1922, <= 11 sig bits)
//   v_pk_mul_f16 -> (g*sc)*d bit-exact IEEE-754 RNE FP16
//   ^ sign_mask  -> branchless IEEE-754 sign flip (RNE is sign-symmetric)
__device__ __forceinline__ v4i pack_u32x2_signs_to_h8_fp16(
    uint32_t g1, uint32_t g2, uint32_t signs, __half2 sc_h2, __half2 neg1024_sc, __half2 d_h2) {
    const uint32_t f01 = __builtin_amdgcn_perm(0x64646464u, g1, 0x04010400u);
    const uint32_t f23 = __builtin_amdgcn_perm(0x64646464u, g1, 0x04030402u);
    const uint32_t f45 = __builtin_amdgcn_perm(0x64646464u, g2, 0x04010400u);
    const uint32_t f67 = __builtin_amdgcn_perm(0x64646464u, g2, 0x04030402u);

    const __half2 gs01 = __hfma2(__builtin_bit_cast(__half2, f01), sc_h2, neg1024_sc);
    const __half2 gs23 = __hfma2(__builtin_bit_cast(__half2, f23), sc_h2, neg1024_sc);
    const __half2 gs45 = __hfma2(__builtin_bit_cast(__half2, f45), sc_h2, neg1024_sc);
    const __half2 gs67 = __hfma2(__builtin_bit_cast(__half2, f67), sc_h2, neg1024_sc);

    const uint32_t h01 = __builtin_bit_cast(uint32_t, __hmul2(gs01, d_h2));
    const uint32_t h23 = __builtin_bit_cast(uint32_t, __hmul2(gs23, d_h2));
    const uint32_t h45 = __builtin_bit_cast(uint32_t, __hmul2(gs45, d_h2));
    const uint32_t h67 = __builtin_bit_cast(uint32_t, __hmul2(gs67, d_h2));

    const uint32_t m01 = ((signs &   1u) << 15) | ((signs &   2u) << 30);
    const uint32_t m23 = ((signs &   4u) << 13) | ((signs &   8u) << 28);
    const uint32_t m45 = ((signs &  16u) << 11) | ((signs &  32u) << 26);
    const uint32_t m67 = ((signs &  64u) <<  9) | ((signs & 128u) << 24);
    return v4i{(int) (h01 ^ m01), (int) (h23 ^ m23), (int) (h45 ^ m45), (int) (h67 ^ m67)};
}

__device__ __forceinline__ v4i pack_iq1_grid_to_h8(uint32_t g32, float delta, float scale) {
    const uint32_t lo = g32 & 0x0f0f0f0fu;
    const uint32_t hi = (g32 >> 4) & 0x0f0f0f0fu;
    const float w0 = scale * ((float) ((lo >>  0) & 0xffu) + delta);
    const float w1 = scale * ((float) ((lo >>  8) & 0xffu) + delta);
    const float w2 = scale * ((float) ((lo >> 16) & 0xffu) + delta);
    const float w3 = scale * ((float) ((lo >> 24) & 0xffu) + delta);
    const float w4 = scale * ((float) ((hi >>  0) & 0xffu) + delta);
    const float w5 = scale * ((float) ((hi >>  8) & 0xffu) + delta);
    const float w6 = scale * ((float) ((hi >> 16) & 0xffu) + delta);
    const float w7 = scale * ((float) ((hi >> 24) & 0xffu) + delta);
    return v4i{
        __builtin_bit_cast(int, __floats2half2_rn(w0, w1)),
        __builtin_bit_cast(int, __floats2half2_rn(w2, w3)),
        __builtin_bit_cast(int, __floats2half2_rn(w4, w5)),
        __builtin_bit_cast(int, __floats2half2_rn(w6, w7)),
    };
}

// Precomputed exact FP16 bit patterns for kvalues_iq4nl[16] = {-127,-104,...113}
__device__ __constant__ uint16_t kvalues_iq4nl_h16[16] = {
    0xd7f0u, 0xd680u, 0xd530u, 0xd410u, 0xd220u, 0xd060u, 0xcd80u, 0xc900u,
    0x3c00u, 0x4a80u, 0x4e40u, 0x50c0u, 0x52a0u, 0x5450u, 0x5590u, 0x5710u,
};

// Per-format 32-weight loader (overlapped with compute) + hoisted dequant -> XOR-swizzled LDS.
template <MoEQuantType Q>
struct IqTileFmt;

template <>
struct IqTileFmt<MOE_Q_Q2_0> {
    static constexpr int SUPER = 1;
    struct BReg { uint32_t q0, q1; __half d; };

    __device__ __forceinline__ static BReg load(
        const uint8_t * p0, const uint8_t * /*p1*/, const __half * d_in, int kb) {
        const int blk = kb >> 6;
        const int half32 = (kb >> 5) & 1;
        const uint2 q = *reinterpret_cast<const uint2 *>(p0 + (size_t) blk * 16 + half32 * 8);
        return BReg{q.x, q.y, d_in[blk]};
    }

    __device__ __forceinline__ static v4i unpack16_word(uint32_t w, uint32_t L23, uint32_t L01) {
        // 8 weights (16 bits) -> 4 __half2 via v_perm_b32: 100% bit-exact, 0 FP32 ops
        const uint32_t c0 = (w >>  0) & 3u, c1 = (w >>  2) & 3u;
        const uint32_t c2 = (w >>  4) & 3u, c3 = (w >>  6) & 3u;
        const uint32_t c4 = (w >>  8) & 3u, c5 = (w >> 10) & 3u;
        const uint32_t c6 = (w >> 12) & 3u, c7 = (w >> 14) & 3u;
        const uint32_t h01 = __builtin_amdgcn_perm(L23, L01, 0x01000100u | (c0 * 0x00000202u) | (c1 * 0x02020000u));
        const uint32_t h23 = __builtin_amdgcn_perm(L23, L01, 0x01000100u | (c2 * 0x00000202u) | (c3 * 0x02020000u));
        const uint32_t h45 = __builtin_amdgcn_perm(L23, L01, 0x01000100u | (c4 * 0x00000202u) | (c5 * 0x02020000u));
        const uint32_t h67 = __builtin_amdgcn_perm(L23, L01, 0x01000100u | (c6 * 0x00000202u) | (c7 * 0x02020000u));
        return v4i{(int) h01, (int) h23, (int) h45, (int) h67};
    }

    __device__ __forceinline__ static void store_xor(_Float16 * dst_row, int rlow, int bchk, const BReg & r) {
        const uint16_t dp  = __builtin_bit_cast(uint16_t, r.d);
        const uint16_t dm  = (uint16_t) (dp ^ 0x8000u);
        const uint16_t dp2 = __builtin_bit_cast(uint16_t, __float2half(2.0f * __half2float(r.d)));
        const uint32_t L01 = (uint32_t) dm;                       // lut[0] = -d, lut[1] = 0
        const uint32_t L23 = (uint32_t) dp | ((uint32_t) dp2 << 16); // lut[2] = +d, lut[3] = +2d
        v4i * d4 = reinterpret_cast<v4i *>(dst_row);
        d4[(4 * bchk + 0) ^ rlow] = unpack16_word(r.q0,       L23, L01);
        d4[(4 * bchk + 1) ^ rlow] = unpack16_word(r.q0 >> 16, L23, L01);
        d4[(4 * bchk + 2) ^ rlow] = unpack16_word(r.q1,       L23, L01);
        d4[(4 * bchk + 3) ^ rlow] = unpack16_word(r.q1 >> 16, L23, L01);
    }
};

template <>
struct IqTileFmt<MOE_Q_IQ4_NL> {
    static constexpr int SUPER = 1;
    struct BReg { v4i q; __half d; };

    __device__ __forceinline__ static BReg load(
        const uint8_t * p0, const uint8_t * /*p1*/, const __half * d_in, int kb) {
        const int blk = kb >> 5;
        return BReg{*reinterpret_cast<const v4i *>(p0 + (size_t) blk * 16), d_in[blk]};
    }

    __device__ __forceinline__ static v4i unpack8_nib(uint32_t q0, uint32_t q1, int shift, __half2 d2) {
        // Direct FP16 LUT + __hmul2: 0 FP32 ops, 100% bit-exact!
        const uint32_t u01 = (uint32_t) kvalues_iq4nl_h16[(q0 >> ( 0 + shift)) & 0xfu]
                           | ((uint32_t) kvalues_iq4nl_h16[(q0 >> ( 8 + shift)) & 0xfu] << 16);
        const uint32_t u23 = (uint32_t) kvalues_iq4nl_h16[(q0 >> (16 + shift)) & 0xfu]
                           | ((uint32_t) kvalues_iq4nl_h16[(q0 >> (24 + shift)) & 0xfu] << 16);
        const uint32_t u45 = (uint32_t) kvalues_iq4nl_h16[(q1 >> ( 0 + shift)) & 0xfu]
                           | ((uint32_t) kvalues_iq4nl_h16[(q1 >> ( 8 + shift)) & 0xfu] << 16);
        const uint32_t u67 = (uint32_t) kvalues_iq4nl_h16[(q1 >> (16 + shift)) & 0xfu]
                           | ((uint32_t) kvalues_iq4nl_h16[(q1 >> (24 + shift)) & 0xfu] << 16);
        return v4i{
            __builtin_bit_cast(int, __hmul2(__builtin_bit_cast(__half2, u01), d2)),
            __builtin_bit_cast(int, __hmul2(__builtin_bit_cast(__half2, u23), d2)),
            __builtin_bit_cast(int, __hmul2(__builtin_bit_cast(__half2, u45), d2)),
            __builtin_bit_cast(int, __hmul2(__builtin_bit_cast(__half2, u67), d2)),
        };
    }

    __device__ __forceinline__ static void store_xor(_Float16 * dst_row, int rlow, int bchk, const BReg & r) {
        const __half2 d2 = __half2half2(r.d);
        v4i * d4 = reinterpret_cast<v4i *>(dst_row);
        d4[(4 * bchk + 0) ^ rlow] = unpack8_nib((uint32_t) r.q[0], (uint32_t) r.q[1], 0, d2);
        d4[(4 * bchk + 1) ^ rlow] = unpack8_nib((uint32_t) r.q[2], (uint32_t) r.q[3], 0, d2);
        d4[(4 * bchk + 2) ^ rlow] = unpack8_nib((uint32_t) r.q[0], (uint32_t) r.q[1], 4, d2);
        d4[(4 * bchk + 3) ^ rlow] = unpack8_nib((uint32_t) r.q[2], (uint32_t) r.q[3], 4, d2);
    }
};

template <>
struct IqTileFmt<MOE_Q_IQ3_S> {
    // SUPER = 4: 2 adjacent lanes (bchk = 0,1) load one entire 256-weight super-block once every 4 k-steps
    // via 3 coalesced 128-bit v4i loads (qs + signs) + 1x p1 (qh, scales) + 1x d -> 3.3x fewer global loads!
    static constexpr int SUPER = 4;
    struct BReg { uint32_t q0, q1, signs; uint8_t qh, sc; __half d; };
    struct SReg { v4i q_lo, q_hi, s_4; uint2 qh; uint32_t sc; __half d; };

    __device__ __forceinline__ static SReg sload(
        const uint8_t * p0, const uint8_t * p1, const __half * d_in, int bchk, int ks0) {
        const int blk = ks0 >> 8;
        const uint8_t * p0_blk = p0 + (size_t) blk * 96;
        const uint8_t * p1_blk = p1 + (size_t) blk * 12;
        const v4i q_lo = *reinterpret_cast<const v4i *>(p0_blk + bchk * 32 + 0);
        const v4i q_hi = *reinterpret_cast<const v4i *>(p0_blk + bchk * 32 + 16);
        const v4i s_4  = *reinterpret_cast<const v4i *>(p0_blk + 64 + bchk * 16);
        const uint32_t qh0 = *reinterpret_cast<const uint32_t *>(p1_blk + 0);
        const uint32_t qh1 = *reinterpret_cast<const uint32_t *>(p1_blk + 4);
        const uint32_t sc  = *reinterpret_cast<const uint32_t *>(p1_blk + 8);
        return SReg{q_lo, q_hi, s_4, make_uint2(qh0, qh1), sc, d_in[blk]};
    }

    __device__ __forceinline__ static void sstore_xor(
        _Float16 * dst_row, int rlow, int bchk, const SReg & r, int t) {
        const v4i & qv = (t & 1) ? r.q_hi : r.q_lo;
        const uint32_t q0_a = (uint32_t) qv[0], q1_a = (uint32_t) qv[1];
        const uint32_t q0_b = (uint32_t) qv[2], q1_b = (uint32_t) qv[3];
        const uint32_t sg_a = (uint32_t) r.s_4[2 * (t & 1) + 0];
        const uint32_t sg_b = (uint32_t) r.s_4[2 * (t & 1) + 1];

        uint32_t q0, q1, signs;
        if (t < 2) {
            const uint32_t sh_q0 = __shfl_xor(q0_b, 1, 32);
            const uint32_t sh_q1 = __shfl_xor(q1_b, 1, 32);
            const uint32_t sh_sg = __shfl_xor(sg_b, 1, 32);
            q0    = bchk ? sh_q0 : q0_a;
            q1    = bchk ? sh_q1 : q1_a;
            signs = bchk ? sh_sg : sg_a;
        } else {
            const uint32_t sh_q0 = __shfl_xor(q0_a, 1, 32);
            const uint32_t sh_q1 = __shfl_xor(q1_a, 1, 32);
            const uint32_t sh_sg = __shfl_xor(sg_a, 1, 32);
            q0    = bchk ? q0_b : sh_q0;
            q1    = bchk ? q1_b : sh_q1;
            signs = bchk ? sg_b : sh_sg;
        }

        const uint32_t qh_w = (t < 2) ? r.qh.x : r.qh.y;
        const uint32_t qh   = (qh_w >> (8 * (2 * (t & 1) + bchk))) & 0xffu;
        const uint32_t sc_n = (r.sc >> (8 * t + 4 * bchk)) & 0xfu;
        __half2 sc_h2, neg1024_sc;
        iq_odd_scale_h2<0>(sc_n, sc_h2, neg1024_sc);
        const __half2 d_h2 = __half2half2(r.d);

        v4i * d4 = reinterpret_cast<v4i *>(dst_row);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qw = (l < 2) ? q0 : q1;
            const int sh = 16 * (l & 1);
            const uint32_t b0 = (qw >> (sh + 0)) & 0xffu;
            const uint32_t b1 = (qw >> (sh + 8)) & 0xffu;
            const uint32_t g1 = iq_lut::iq3s_grid[b0 | ((qh << (8 - 2 * l)) & 256u)];
            const uint32_t g2 = iq_lut::iq3s_grid[b1 | ((qh << (7 - 2 * l)) & 256u)];
            const uint32_t sb = (signs >> (8 * l)) & 0xffu;
            d4[(4 * bchk + l) ^ rlow] = pack_u32x2_signs_to_h8_fp16(g1, g2, sb, sc_h2, neg1024_sc, d_h2);
        }
    }
};

template <>
struct IqTileFmt<MOE_Q_IQ2_S> {
    // SUPER = 4: 3 coalesced 128-bit v4i loads (qs, signs, qh+scales) + 1x d per 256 weights (5x fewer loads!)
    static constexpr int SUPER = 4;
    struct BReg { uint32_t q4, s4; uint8_t qh, sc; __half d; };
    struct SReg { v4i q4, s4, qh_sc; __half d; };

    __device__ __forceinline__ static SReg sload(
        const uint8_t * p0, const uint8_t * /*p1*/, const __half * d_in, int bchk, int ks0) {
        const int blk = ks0 >> 8;
        const uint8_t * p0_blk = p0 + (size_t) blk * 80;
        const v4i q4    = *reinterpret_cast<const v4i *>(p0_blk + bchk * 16);
        const v4i s4    = *reinterpret_cast<const v4i *>(p0_blk + 32 + bchk * 16);
        const v4i qh_sc = *reinterpret_cast<const v4i *>(p0_blk + 64);
        return SReg{q4, s4, qh_sc, d_in[blk]};
    }

    __device__ __forceinline__ static void sstore_xor(
        _Float16 * dst_row, int rlow, int bchk, const SReg & r, int t) {
        const int idx = 2 * (t & 1);
        uint32_t qw, sw;
        if (t < 2) {
            const uint32_t sh_q = __shfl_xor((uint32_t) r.q4[idx + 1], 1, 32);
            const uint32_t sh_s = __shfl_xor((uint32_t) r.s4[idx + 1], 1, 32);
            qw = bchk ? sh_q : (uint32_t) r.q4[idx];
            sw = bchk ? sh_s : (uint32_t) r.s4[idx];
        } else {
            const uint32_t sh_q = __shfl_xor((uint32_t) r.q4[idx], 1, 32);
            const uint32_t sh_s = __shfl_xor((uint32_t) r.s4[idx], 1, 32);
            qw = bchk ? (uint32_t) r.q4[idx + 1] : sh_q;
            sw = bchk ? (uint32_t) r.s4[idx + 1] : sh_s;
        }
        const uint32_t qh_w = (t < 2) ? (uint32_t) r.qh_sc[0] : (uint32_t) r.qh_sc[1];
        const uint32_t sc_w = (t < 2) ? (uint32_t) r.qh_sc[2] : (uint32_t) r.qh_sc[3];
        const uint32_t qh   = (qh_w >> (8 * (idx + bchk))) & 0xffu;
        const uint32_t sc_b = (sc_w >> (8 * (idx + bchk))) & 0xffu;

        __half2 sc0_h2, neg0_h2, sc1_h2, neg1_h2;
        iq_odd_scale_h2<3>(sc_b & 0xfu, sc0_h2, neg0_h2);
        iq_odd_scale_h2<3>(sc_b >> 4,   sc1_h2, neg1_h2);
        const __half2 d_h2 = __half2half2(r.d);

        v4i * d4 = reinterpret_cast<v4i *>(dst_row);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qb   = (qw >> (8 * l)) & 0xffu;
            const uint32_t sb   = (sw >> (8 * l)) & 0xffu;
            const uint32_t gidx = qb | ((qh << (8 - 2 * l)) & 0x300u);
            const uint64_t g64  = iq_lut::iq2s_grid[gidx];
            d4[(4 * bchk + l) ^ rlow] = pack_u32x2_signs_to_h8_fp16(
                (uint32_t) g64, (uint32_t) (g64 >> 32), sb,
                (l < 2) ? sc0_h2 : sc1_h2, (l < 2) ? neg0_h2 : neg1_h2, d_h2);
        }
    }
};

template <>
struct IqTileFmt<MOE_Q_IQ2_XS> {
    static constexpr int SUPER = 1;
    struct BReg { uint32_t q0, q1; uint8_t sc; __half d; };

    __device__ __forceinline__ static BReg load(
        const uint8_t * p0, const uint8_t * p1, const __half * d_in, int kb) {
        const int blk  = kb >> 8;
        const int ib32 = (kb >> 5) & 7;
        const uint2 q = *reinterpret_cast<const uint2 *>(p0 + (size_t) blk * 64 + ib32 * 8);
        return BReg{q.x, q.y, p1[(size_t) blk * 8 + ib32], d_in[blk]};
    }

    __device__ __forceinline__ static void store_xor(_Float16 * dst_row, int rlow, int bchk, const BReg & r) {
        __half2 sc0_h2, neg0_h2, sc1_h2, neg1_h2;
        iq_odd_scale_h2<3>(r.sc & 0xfu, sc0_h2, neg0_h2);
        iq_odd_scale_h2<3>(r.sc >> 4,   sc1_h2, neg1_h2);
        const __half2 d_h2 = __half2half2(r.d);
        v4i * d4 = reinterpret_cast<v4i *>(dst_row);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qw    = (l < 2) ? r.q0 : r.q1;
            const uint32_t q16   = (qw >> (16 * (l & 1))) & 0xffffu;
            const uint32_t signs = iq_lut::ksigns_iq2xs[q16 >> 9];
            const uint64_t g64   = iq_lut::iq2xs_grid[q16 & 511u];
            d4[(4 * bchk + l) ^ rlow] = pack_u32x2_signs_to_h8_fp16(
                (uint32_t) g64, (uint32_t) (g64 >> 32), signs,
                (l < 2) ? sc0_h2 : sc1_h2, (l < 2) ? neg0_h2 : neg1_h2, d_h2);
        }
    }
};

template <>
struct IqTileFmt<MOE_Q_IQ2_XXS> {
    static constexpr int SUPER = 1;
    struct BReg { uint32_t aux0, aux1; __half d; };

    __device__ __forceinline__ static BReg load(
        const uint8_t * p0, const uint8_t * /*p1*/, const __half * d_in, int kb) {
        const int blk  = kb >> 8;
        const int ib32 = (kb >> 5) & 7;
        const uint2 aux = *reinterpret_cast<const uint2 *>(p0 + (size_t) blk * 64 + ib32 * 8);
        return BReg{aux.x, aux.y, d_in[blk]};
    }

    __device__ __forceinline__ static void store_xor(_Float16 * dst_row, int rlow, int bchk, const BReg & r) {
        __half2 sc_h2, neg_h2;
        iq_odd_scale_h2<3>(r.aux1 >> 28, sc_h2, neg_h2);
        const __half2 d_h2 = __half2half2(r.d);
        v4i * d4 = reinterpret_cast<v4i *>(dst_row);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t gidx  = (r.aux0 >> (8 * l)) & 0xffu;
            const uint32_t signs = iq_lut::ksigns_iq2xs[(r.aux1 >> (7 * l)) & 127u];
            const uint64_t g64   = iq_lut::iq2xxs_grid[gidx];
            d4[(4 * bchk + l) ^ rlow] = pack_u32x2_signs_to_h8_fp16(
                (uint32_t) g64, (uint32_t) (g64 >> 32), signs, sc_h2, neg_h2, d_h2);
        }
    }
};

template <>
struct IqTileFmt<MOE_Q_IQ3_XXS> {
    static constexpr int SUPER = 1;
    struct BReg { uint32_t q0, q1, aux32; __half d; };

    __device__ __forceinline__ static BReg load(
        const uint8_t * p0, const uint8_t * /*p1*/, const __half * d_in, int kb) {
        const int blk  = kb >> 8;
        const int ib32 = (kb >> 5) & 7;
        const uint8_t * p0_blk = p0 + (size_t) blk * 96;
        const uint2 q = *reinterpret_cast<const uint2 *>(p0_blk + ib32 * 8);
        const uint32_t aux32 = *reinterpret_cast<const uint32_t *>(p0_blk + 64 + ib32 * 4);
        return BReg{q.x, q.y, aux32, d_in[blk]};
    }

    __device__ __forceinline__ static void store_xor(_Float16 * dst_row, int rlow, int bchk, const BReg & r) {
        __half2 sc_h2, neg_h2;
        iq_odd_scale_h2<2>(r.aux32 >> 28, sc_h2, neg_h2);
        const __half2 d_h2 = __half2half2(r.d);
        v4i * d4 = reinterpret_cast<v4i *>(dst_row);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qw    = (l < 2) ? r.q0 : r.q1;
            const int sh = 16 * (l & 1);
            const uint32_t signs = iq_lut::ksigns_iq2xs[(r.aux32 >> (7 * l)) & 127u];
            const uint32_t g1    = iq_lut::iq3xxs_grid[(qw >> (sh + 0)) & 0xffu];
            const uint32_t g2    = iq_lut::iq3xxs_grid[(qw >> (sh + 8)) & 0xffu];
            d4[(4 * bchk + l) ^ rlow] = pack_u32x2_signs_to_h8_fp16(g1, g2, signs, sc_h2, neg_h2, d_h2);
        }
    }
};

template <>
struct IqTileFmt<MOE_Q_IQ1_S> {
    static constexpr int SUPER = 1;
    struct BReg { uint32_t q4; uint16_t qh16; __half d; };

    __device__ __forceinline__ static BReg load(
        const uint8_t * p0, const uint8_t * /*p1*/, const __half * d_in, int kb) {
        const int blk  = kb >> 8;
        const int ib32 = (kb >> 5) & 7;
        const uint8_t * p0_blk = p0 + (size_t) blk * 48;
        const uint32_t q4   = *reinterpret_cast<const uint32_t *>(p0_blk + ib32 * 4);
        const uint16_t qh16 = reinterpret_cast<const uint16_t *>(p0_blk + 32)[ib32];
        return BReg{q4, qh16, d_in[blk]};
    }

    __device__ __forceinline__ static void store_xor(_Float16 * dst_row, int rlow, int bchk, const BReg & r) {
        const float dl    = __half2float(r.d) * (float) (2 * ((r.qh16 >> 12) & 7u) + 1);
        const float delta = (r.qh16 & 0x8000u) ? (-1.0f - iq_lut::IQ1S_DELTA) : (-1.0f + iq_lut::IQ1S_DELTA);
        v4i * d4 = reinterpret_cast<v4i *>(dst_row);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = ((r.q4 >> (8 * l)) & 0xffu) | (((uint32_t) (r.qh16 >> (3 * l)) & 7u) << 8);
            d4[(4 * bchk + l) ^ rlow] = pack_iq1_grid_to_h8(iq_lut::iq1s_grid_gpu[idx], delta, dl);
        }
    }
};

template <>
struct IqTileFmt<MOE_Q_IQ1_M> {
    static constexpr int SUPER = 1;
    struct BReg { uint32_t q4; uint2 sc2; uint16_t qh2; uint8_t ib32; };

    __device__ __forceinline__ static BReg load(
        const uint8_t * p0, const uint8_t * p1, const __half * /*d_in*/, int kb) {
        const int blk  = kb >> 8;
        const int ib32 = (kb >> 5) & 7;
        const uint8_t * p0_blk = p0 + (size_t) blk * 48;
        const uint32_t q4  = *reinterpret_cast<const uint32_t *>(p0_blk + ib32 * 4);
        const uint16_t qh2 = reinterpret_cast<const uint16_t *>(p0_blk + 32)[ib32];
        const uint2 sc2    = *reinterpret_cast<const uint2 *>(p1 + (size_t) blk * 8);
        return BReg{q4, sc2, qh2, (uint8_t) ib32};
    }

    __device__ __forceinline__ static void store_xor(_Float16 * dst_row, int rlow, int bchk, const BReg & r) {
        const uint16_t sc0 = (uint16_t) (r.sc2.x & 0xffffu);
        const uint16_t sc1 = (uint16_t) (r.sc2.x >> 16);
        const uint16_t sc2 = (uint16_t) (r.sc2.y & 0xffffu);
        const uint16_t sc3 = (uint16_t) (r.sc2.y >> 16);
        const uint16_t d_u16 = (uint16_t) ((sc0 >> 12) | ((sc1 >> 8) & 0x00f0u) |
                                           ((sc2 >> 4) & 0x0f00u) | (sc3 & 0xf000u));
        const float df = __half2float(__ushort_as_half(d_u16));
        const uint16_t sc_w = (r.ib32 < 2) ? sc0 : ((r.ib32 < 4) ? sc1 : ((r.ib32 < 6) ? sc2 : sc3));
        const int sh0 = (r.ib32 & 1) ? 6 : 0;
        const float dl0 = df * (float) (2 * ((sc_w >> (sh0 + 0)) & 7u) + 1);
        const float dl1 = df * (float) (2 * ((sc_w >> (sh0 + 3)) & 7u) + 1);
        v4i * d4 = reinterpret_cast<v4i *>(dst_row);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qh_b = (l < 2) ? (r.qh2 & 0xffu) : (r.qh2 >> 8);
            const int sh = 4 * (l & 1);
            const uint32_t idx = ((r.q4 >> (8 * l)) & 0xffu) | (((qh_b >> sh) & 7u) << 8);
            const float delta = (qh_b & (0x08u << sh)) ? (-1.0f - iq_lut::IQ1M_DELTA) : (-1.0f + iq_lut::IQ1M_DELTA);
            d4[(4 * bchk + l) ^ rlow] = pack_iq1_grid_to_h8(iq_lut::iq1s_grid_gpu[idx], delta, (l < 2) ? dl0 : dl1);
        }
    }
};

// ---------------------------------------------------------------------------
// Pipelined Grouped FP16 WMMA Tile Mainloop for all 9 IQ / Q2_0 formats
// ---------------------------------------------------------------------------
// Mirrors TileGemmMoe (kernels_wmma_prefill.hip):
//   - 2 adjacent threads per B row (brow = tid >> 1, bchk = tid & 1), 100% utilized
//   - Overlapped A + raw B global prefetch during WMMA compute() (SUPER=4 coalesced 128B for IQ3_S/IQ2_S)
//   - Zero-padding XOR-swizzled LDS (LDK_XOR = 64 halves = 128 B/row)
//   - Dead-warp early exit when wm * WTM >= m_valid
//   - Exact LDS budgets: TM=32 -> 20 KB (3 blk/CU), TM=64 -> 24 KB (2 blk/CU), TM=128 -> 32 KB (2 blk/CU)
template <MoEQuantType Q, int BM, int BN, int WARPS_M, int WARPS_N, bool PAIRED>
struct TileGemmMoeIqF16 {
    static constexpr int BK    = 64;
    static constexpr int NT    = WARPS_M * WARPS_N * 32;
    static constexpr int WTM   = BM / WARPS_M;
    static constexpr int FM    = WTM / 16;
    static constexpr int OUTN  = PAIRED ? BN / 2 : BN;
    static constexpr int WTN   = OUTN / WARPS_N;
    static constexpr int FNO   = WTN / 16;
    static constexpr int FN    = PAIRED ? 2 * FNO : FNO;
    static constexpr int A_PR  = BK / 8; // 8 FP16 elements per 16B v4i load
    static constexpr int A_N   = BM * A_PR;
    static constexpr int A_IT  = (A_N + NT - 1) / NT;
    static constexpr bool A_EXACT = (A_N % NT) == 0;
    static_assert(BM % (16 * WARPS_M) == 0 && OUTN % (16 * WARPS_N) == 0, "warp tiling");
    static_assert(NT == 2 * BN, "two lanes per weight row");

    using Fmt = IqTileFmt<Q>;

    struct Smem {
        _Float16 a[BM * BK];
        _Float16 b[BN * BK];
    };

    const _Float16 * a_ptr[A_IT];
    const uint8_t  * s_p0 = nullptr;
    const uint8_t  * s_p1 = nullptr;
    const __half   * s_d  = nullptr;
    v4i              ar[A_IT];

    __device__ __forceinline__ static bool a_live(int p) { return A_EXACT || threadIdx.x + p * NT < A_N; }
    __device__ __forceinline__ static int  a_row(int p)  { return a_live(p) ? (threadIdx.x + p * NT) / A_PR : 0; }
    __device__ __forceinline__ static int  a_sub(int p)  { return (threadIdx.x + p * NT) % A_PR; }
    __device__ __forceinline__ static int  a_col(int p)  { return a_sub(p) * 8; }

    __device__ __forceinline__ void loadA(int k0) {
#pragma unroll
        for (int p = 0; p < A_IT; ++p) {
            ar[p] = (a_ptr[p] != nullptr)
                ? *reinterpret_cast<const v4i *>(a_ptr[p] + k0 + a_col(p))
                : v4i{0, 0, 0, 0};
        }
    }

    __device__ __forceinline__ void storeA(Smem & sm) {
#pragma unroll
        for (int p = 0; p < A_IT; ++p) {
            if (a_live(p)) {
                const int r = a_row(p);
                reinterpret_cast<v4i *>(&sm.a[r * BK])[a_sub(p) ^ (r & 7)] = ar[p];
            }
        }
    }

    __device__ __forceinline__ static int b_frag_row(int wn, int f) {
        if (PAIRED) {
            return (f < FNO) ? (wn * WTN + f * 16) : (OUTN + wn * WTN + (f - FNO) * 16);
        }
        return wn * WTN + f * 16;
    }

    __device__ __forceinline__ void compute(const Smem & sm, wmma_ffrag_t (&acc)[FM][FN],
                                            int wm, int wn, int l16, int half_w, int m_valid) {
        bool live[FM];
        bool any = false;
#pragma unroll
        for (int i = 0; i < FM; ++i) {
            live[i] = wm * WTM + i * 16 < m_valid;
            any |= live[i];
        }
        if (!any) {
            return;
        }
        const int rlow = l16 & 7;
#pragma unroll
        for (int kc = 0; kc < BK / 16; ++kc) {
            __builtin_amdgcn_sched_barrier(0);
            wmma_hfrag_t af[FM];
#pragma unroll
            for (int i = 0; i < FM; ++i) {
                af[i] = lds_frag_xor(&sm.a[(wm * WTM + i * 16 + l16) * BK], rlow, kc, half_w);
            }
#pragma unroll
            for (int j = 0; j < FN; ++j) {
                __builtin_amdgcn_sched_barrier(0);
                const wmma_hfrag_t bf = lds_frag_xor(&sm.b[(b_frag_row(wn, j) + l16) * BK], rlow, kc, half_w);
#pragma unroll
                for (int i = 0; i < FM; ++i) {
                    if (FM == 1 || live[i]) {
                        acc[i][j] = nib_wmma_f32_16x16x16_f16(af[i], bf, acc[i][j]);
                    }
                }
            }
        }
    }

    __device__ __forceinline__ void run(Smem & sm, int K, wmma_ffrag_t (&acc)[FM][FN], int m_valid) {
        const int warp   = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
        const int lane   = threadIdx.x & 31;
        const int wm     = warp / WARPS_N;
        const int wn     = warp % WARPS_N;
        const int l16    = lane & 15;
        const int half_w = lane >> 4;
        const int brow   = threadIdx.x >> 1;
        const int bchk   = threadIdx.x & 1;

#pragma unroll
        for (int i = 0; i < FM; ++i) {
#pragma unroll
            for (int j = 0; j < FN; ++j) {
                acc[i][j] = wmma_ffrag_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            }
        }

        if constexpr (Fmt::SUPER > 1) {
            constexpr int SU = Fmt::SUPER;
            const int nks = K / (SU * BK);
            loadA(0);
            typename Fmt::SReg sr = Fmt::sload(s_p0, s_p1, s_d, bchk, 0);

#pragma unroll 1
            for (int ks = 0; ks < nks; ++ks) {
                const int ks0 = ks * SU * BK;
#pragma unroll
                for (int t = 0; t < SU; ++t) {
                    __builtin_amdgcn_sched_barrier(0);
                    storeA(sm);
                    Fmt::sstore_xor(&sm.b[brow * BK], brow & 7, bchk, sr, t);
                    __syncthreads();
                    if (t + 1 < SU) {
                        loadA(ks0 + (t + 1) * BK);
                    } else if (ks + 1 < nks) {
                        const int ks_next = (ks + 1) * SU * BK;
                        loadA(ks_next);
                        sr = Fmt::sload(s_p0, s_p1, s_d, bchk, ks_next);
                    }
                    compute(sm, acc, wm, wn, l16, half_w, m_valid);
                    __syncthreads();
                }
            }
        } else {
            const int nk = K / BK;
            loadA(0);
            typename Fmt::BReg br = Fmt::load(s_p0, s_p1, s_d, bchk * 32);

#pragma unroll 1
            for (int kt = 0; kt < nk; ++kt) {
                __builtin_amdgcn_sched_barrier(0);
                storeA(sm);
                Fmt::store_xor(&sm.b[brow * BK], brow & 7, bchk, br);
                __syncthreads();
                if (kt + 1 < nk) {
                    const int k_next = (kt + 1) * BK;
                    loadA(k_next);
                    br = Fmt::load(s_p0, s_p1, s_d, k_next + bchk * 32);
                }
                compute(sm, acc, wm, wn, l16, half_w, m_valid);
                __syncthreads();
            }
        }
    }

    __device__ __forceinline__ static int out_row(int i, int v) {
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        return (warp / WARPS_N) * WTM + i * 16 + nib_wmma_c_row(lane >> 4, v);
    }
    __device__ __forceinline__ static int out_col(int j) {
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        return (warp % WARPS_N) * WTN + j * 16 + (lane & 15);
    }
};

// Grouped FP16 WMMA Stage 1 (gate_up + SITU)
template <MoEQuantType Q, int TM, int WARPS_M, int WARPS_N, int S1_OUT>
__global__ void __launch_bounds__(WARPS_M * WARPS_N * 32, 2)
iq_moe_gate_up_wmma_kernel(const uint8_t * __restrict__ p0,
                           const uint8_t * __restrict__ p1,
                           const __half  * __restrict__ d_in,
                           const _Float16 * __restrict__ Xh,
                           const int32_t * __restrict__ exp_offsets,
                           const int32_t * __restrict__ perm_tok,
                           const int32_t * __restrict__ tile_exp,
                           const int32_t * __restrict__ tile_m0,
                           const int32_t * __restrict__ d_num_tiles,
                           _Float16      * __restrict__ perm_act) {
    using G = TileGemmMoeIqF16<Q, TM, 2 * S1_OUT, WARPS_M, WARPS_N, true>;
    using T = iq_dev::IqTraits<Q>;
    __shared__ __align__(16) typename G::Smem sm;

    const int tile_id = blockIdx.y;
    if (tile_id >= *d_num_tiles) return;

    constexpr int K      = N_EMBD;
    constexpr int NB_ROW = K / T::QK;

    const int ex    = tile_exp[tile_id];
    const int slot0 = exp_offsets[ex] + tile_m0[tile_id];
    const int mrem  = exp_offsets[ex + 1] - slot0;
    const int mcnt  = mrem < TM ? mrem : TM;
    const int n0    = blockIdx.x * S1_OUT;

    G g;
#pragma unroll
    for (int p = 0; p < G::A_IT; ++p) {
        const int i = G::a_row(p);
        g.a_ptr[p] = (G::a_live(p) && i < mcnt) ? Xh + (size_t) perm_tok[slot0 + i] * K : nullptr;
    }
    const int brow = threadIdx.x >> 1;
    const int w_row = (brow < S1_OUT) ? (n0 + brow) : (N_FF_EXP + n0 + (brow - S1_OUT));
    const size_t blk_row = ((size_t) ex * N_GATE_UP_EXP + w_row) * NB_ROW;
    g.s_p0 = p0 + blk_row * T::P0B;
    g.s_p1 = (T::P1B > 0) ? (p1 + blk_row * T::P1B) : nullptr;
    g.s_d  = T::HAS_D ? (d_in + blk_row) : nullptr;

    wmma_ffrag_t acc[G::FM][G::FN];
    g.run(sm, K, acc, mcnt);

#pragma unroll
    for (int i = 0; i < G::FM; ++i) {
#pragma unroll
        for (int j = 0; j < G::FNO; ++j) {
            const int col = n0 + G::out_col(j);
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int m = G::out_row(i, v);
                if (m < mcnt) {
                    perm_act[(size_t) (slot0 + m) * N_FF_EXP + col] =
                        static_cast<_Float16>(situ_scalar(acc[i][j][v], acc[i][j + G::FNO][v]));
                }
            }
        }
    }
}

// Grouped FP16 WMMA Stage 2 (down * perm_w)
template <MoEQuantType Q, int TM, int WARPS_M, int WARPS_N, int S2_BN>
__global__ void __launch_bounds__(WARPS_M * WARPS_N * 32, 2)
iq_moe_down_wmma_kernel(const uint8_t * __restrict__ p0,
                        const uint8_t * __restrict__ p1,
                        const __half  * __restrict__ d_in,
                        const _Float16 * __restrict__ perm_act,
                        const int32_t * __restrict__ exp_offsets,
                        const float   * __restrict__ perm_w,
                        const int32_t * __restrict__ tile_exp,
                        const int32_t * __restrict__ tile_m0,
                        const int32_t * __restrict__ d_num_tiles,
                        float         * __restrict__ perm_down) {
    using G = TileGemmMoeIqF16<Q, TM, S2_BN, WARPS_M, WARPS_N, false>;
    using T = iq_dev::IqTraits<Q>;
    __shared__ __align__(16) typename G::Smem sm;

    const int tile_id = blockIdx.y;
    if (tile_id >= *d_num_tiles) return;

    constexpr int K      = N_FF_EXP;
    constexpr int NB_ROW = K / T::QK;

    const int ex    = tile_exp[tile_id];
    const int slot0 = exp_offsets[ex] + tile_m0[tile_id];
    const int mrem  = exp_offsets[ex + 1] - slot0;
    const int mcnt  = mrem < TM ? mrem : TM;
    const int n0    = blockIdx.x * S2_BN;

    G g;
#pragma unroll
    for (int p = 0; p < G::A_IT; ++p) {
        const int i = G::a_row(p);
        g.a_ptr[p] = (G::a_live(p) && i < mcnt) ? perm_act + (size_t) (slot0 + i) * K : nullptr;
    }
    const int brow = threadIdx.x >> 1;
    const size_t blk_row = ((size_t) ex * N_EMBD + (n0 + brow)) * NB_ROW;
    g.s_p0 = p0 + blk_row * T::P0B;
    g.s_p1 = (T::P1B > 0) ? (p1 + blk_row * T::P1B) : nullptr;
    g.s_d  = T::HAS_D ? (d_in + blk_row) : nullptr;

    wmma_ffrag_t acc[G::FM][G::FN];
    g.run(sm, K, acc, mcnt);

#pragma unroll
    for (int i = 0; i < G::FM; ++i) {
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int m = G::out_row(i, v);
            if (m < mcnt) {
                const float wsc = perm_w[slot0 + m];
                float * dst = perm_down + (size_t) (slot0 + m) * N_EMBD + n0;
#pragma unroll
                for (int j = 0; j < G::FN; ++j) {
                    dst[G::out_col(j)] = acc[i][j][v] * wsc;
                }
            }
        }
    }
}

// ============================================================================
// Dispatch macros over the 9 GSQ-RCO MoE types
// ============================================================================
#define IQ_DISPATCH_GU(TYPE, CALL) do {              \
    switch (TYPE) {                                  \
        case MOE_Q_IQ1_S:   CALL(MOE_Q_IQ1_S);   break; \
        case MOE_Q_IQ1_M:   CALL(MOE_Q_IQ1_M);   break; \
        case MOE_Q_IQ2_XXS: CALL(MOE_Q_IQ2_XXS); break; \
        case MOE_Q_IQ2_XS:  CALL(MOE_Q_IQ2_XS);  break; \
        case MOE_Q_IQ2_S:   CALL(MOE_Q_IQ2_S);   break; \
        case MOE_Q_IQ3_XXS: CALL(MOE_Q_IQ3_XXS); break; \
        case MOE_Q_IQ3_S:   CALL(MOE_Q_IQ3_S);   break; \
        case MOE_Q_Q2_0:    CALL(MOE_Q_Q2_0);    break; \
        case MOE_Q_IQ4_NL:  CALL(MOE_Q_IQ4_NL);  break; \
        default: iq_moe_fail("unsupported gate_up IQ MoEQuantType"); \
    }                                                \
} while (0)

#define IQ_DISPATCH_DN(TYPE, CALL) do {              \
    switch (TYPE) {                                  \
        case MOE_Q_Q2_0:    CALL(MOE_Q_Q2_0);    break; \
        case MOE_Q_IQ4_NL:  CALL(MOE_Q_IQ4_NL);  break; \
        default: iq_moe_fail("unsupported down IQ MoEQuantType (must have QK | 1152)"); \
    }                                                \
} while (0)

inline int iq_max_tiles(int M, int tm) {
    const int P = M * TOP_K;
    return P / tm + (P < N_EXPERT ? P : N_EXPERT);
}

template <int TM_, int GWM_, int GWN_, int GOUT_, int DWM_, int DWN_, int DBN_>
struct IqMoeCfg {
    static constexpr int TM   = TM_;
    static constexpr int GWM  = GWM_, GWN  = GWN_, GOUT = GOUT_;
    static constexpr int DWM  = DWM_, DWN  = DWN_, DBN  = DBN_;
};

template <class C>
void launch_iq_moe_grouped(const SoaIQExperts & gate_up, const SoaIQExperts & down,
                           const float * X_norm, const int32_t * topk_ids, const float * topk_w,
                           MoePrefillScratch & scratch, float * Y_out, int mc, hipStream_t stream,
                           const float * post_conv_w, float * post_sconv_h, const float * post_res_add) {
    _Float16 * xh       = reinterpret_cast<_Float16 *>(scratch.perm_x);
    int32_t * tok_slots = reinterpret_cast<int32_t *>(xh + (size_t) mc * N_EMBD);
    _Float16 * acth     = reinterpret_cast<_Float16 *>(scratch.perm_act);

    iq_moe_route_kernel<<<1, IQ_ROUTE_THREADS, 0, stream>>>(
        topk_ids, topk_w, mc, C::TM,
        scratch.exp_counts, scratch.exp_offsets, scratch.exp_cursors,
        scratch.perm_tok, scratch.perm_w, scratch.tile_exp, scratch.tile_m0,
        scratch.d_num_tiles, tok_slots);
    iq_x_to_f16_kernel<<<mc, IQ_CVT_THREADS, 0, stream>>>(X_norm, xh);

    const int tiles = iq_max_tiles(mc, C::TM);

#define LAUNCH_GU_WMMA(Q) \
    iq_moe_gate_up_wmma_kernel<Q, C::TM, C::GWM, C::GWN, C::GOUT> \
        <<<dim3(N_FF_EXP / C::GOUT, tiles), C::GWM * C::GWN * 32, 0, stream>>>( \
        gate_up.p0, gate_up.p1, gate_up.d, xh, scratch.exp_offsets, scratch.perm_tok, \
        scratch.tile_exp, scratch.tile_m0, scratch.d_num_tiles, acth)
    IQ_DISPATCH_GU(gate_up.type, LAUNCH_GU_WMMA);
#undef LAUNCH_GU_WMMA

#define LAUNCH_DN_WMMA(Q) \
    iq_moe_down_wmma_kernel<Q, C::TM, C::DWM, C::DWN, C::DBN> \
        <<<dim3(N_EMBD / C::DBN, tiles), C::DWM * C::DWN * 32, 0, stream>>>( \
        down.p0, down.p1, down.d, acth, scratch.exp_offsets, scratch.perm_w, \
        scratch.tile_exp, scratch.tile_m0, scratch.d_num_tiles, scratch.perm_down)
    IQ_DISPATCH_DN(down.type, LAUNCH_DN_WMMA);
#undef LAUNCH_DN_WMMA

    if (post_conv_w != nullptr) {
        if (post_sconv_h == nullptr) {
            iq_moe_fail("launch_moe_iq_prefill_wmma: post_sconv_h must be non-null");
        }
        const int n_tchunks = (mc + IQ_COMBINE_SCONV_TCHUNK - 1) / IQ_COMBINE_SCONV_TCHUNK;
        iq_moe_combine_sconv_kernel<<<dim3(IQ_COMBINE_SCONV_BLOCKS, n_tchunks),
                                      IQ_COMBINE_SCONV_THREADS, 0, stream>>>(
            tok_slots, scratch.perm_down, post_conv_w, post_sconv_h, post_res_add,
            Y_out, mc);
    } else {
        iq_moe_combine_kernel<<<mc, IQ_COMBINE_THREADS, 0, stream>>>(
            tok_slots, scratch.perm_down, Y_out);
    }
}

} // namespace

// ============================================================================
// Public Launchers
// ============================================================================

void launch_moe_iq_decode(const SoaIQExperts & gate_up, const SoaIQExperts & down,
                          const float * x_norm, const int32_t * topk_ids, const float * topk_w,
                          float * tmp_act, float * out, hipStream_t stream,
                          const float * post_conv_w, float * post_sconv_h, const float * post_res_add,
                          float * raw_out) {
    if (gate_up.rows != N_GATE_UP_EXP || gate_up.K != N_EMBD ||
        down.rows != N_EMBD || down.K != N_FF_EXP) {
        iq_moe_fail("launch_moe_iq_decode: invalid gate_up/down dimensions");
    }
    const IqSconvEpi epi{post_conv_w, post_sconv_h, post_res_add, raw_out};

#define LAUNCH_GU_DEC(Q) \
    moe_iq_gate_up_situ_kernel<Q><<<dim3(N_FF_EXP / 16, TOP_K), 128, 0, stream>>>( \
        gate_up.p0, gate_up.p1, gate_up.d, x_norm, topk_ids, tmp_act)
    IQ_DISPATCH_GU(gate_up.type, LAUNCH_GU_DEC);
#undef LAUNCH_GU_DEC

#define LAUNCH_DN_DEC(Q) \
    moe_iq_down_wsum_kernel<Q><<<N_EMBD / 8, 256, 0, stream>>>( \
        down.p0, down.p1, down.d, tmp_act, topk_ids, topk_w, out, epi)
    IQ_DISPATCH_DN(down.type, LAUNCH_DN_DEC);
#undef LAUNCH_DN_DEC
}

void launch_verify_moe_gu_iq(const SoaIQExperts & gate_up,
                             const float * x_norm, int xstride,
                             const int32_t * unique_exp, const uint32_t * /*exp_tok_mask*/,
                             const int32_t * exp_tok_slot, const float * /*exp_tok_w*/,
                             const int32_t * exp_tok_cnt, const int32_t * exp_tok_list,
                             const int32_t * d_num_unique, int m,
                             float * act, hipStream_t stream) {
    const int max_u = (m * TOP_K < N_EXPERT) ? (m * TOP_K) : N_EXPERT;
#define LAUNCH_VGU(Q) \
    verify_moe_gu_iq_kernel<Q><<<dim3(N_FF_EXP / 16, max_u), 128, 0, stream>>>( \
        gate_up.p0, gate_up.p1, gate_up.d, x_norm, xstride, unique_exp, \
        exp_tok_slot, exp_tok_cnt, exp_tok_list, d_num_unique, act)
    IQ_DISPATCH_GU(gate_up.type, LAUNCH_VGU);
#undef LAUNCH_VGU
}

void launch_verify_moe_dn_iq(const SoaIQExperts & down,
                             const float * act,
                             const int32_t * unique_exp, const uint32_t * /*exp_tok_mask*/,
                             const int32_t * exp_tok_slot, const float * exp_tok_w,
                             const int32_t * exp_tok_cnt, const int32_t * exp_tok_list,
                             const int32_t * d_num_unique, int m,
                             float * buf_slot, hipStream_t stream) {
    const int max_u = (m * TOP_K < N_EXPERT) ? (m * TOP_K) : N_EXPERT;
#define LAUNCH_VDN(Q) \
    verify_moe_dn_iq_kernel<Q><<<dim3(N_EMBD / 16, max_u), 128, 0, stream>>>( \
        down.p0, down.p1, down.d, act, unique_exp, \
        exp_tok_slot, exp_tok_w, exp_tok_cnt, exp_tok_list, d_num_unique, buf_slot)
    IQ_DISPATCH_DN(down.type, LAUNCH_VDN);
#undef LAUNCH_VDN
}

void launch_moe_iq_prefill_wmma(const SoaIQExperts & gate_up, const SoaIQExperts & down,
                                const float * X_norm, const int32_t * topk_ids, const float * topk_w,
                                MoePrefillScratch & scratch, float * Y_out, int M, hipStream_t stream,
                                const float * post_conv_w, float * post_sconv_h, const float * post_res_add,
                                int scratch_cap) {
    if (M <= 0) return;
    if (gate_up.rows != N_GATE_UP_EXP || gate_up.K != N_EMBD ||
        down.rows != N_EMBD || down.K != N_FF_EXP) {
        iq_moe_fail("launch_moe_iq_prefill_wmma: invalid gate_up/down dimensions");
    }
    const int cap_req   = (scratch_cap > 0) ? scratch_cap : MAX_UBATCH;
    const int chunk_cap = (cap_req < IQ_PREFILL_MAX_M) ? cap_req : IQ_PREFILL_MAX_M;

    for (int t0 = 0; t0 < M; t0 += chunk_cap) {
        const int mc = (M - t0) < chunk_cap ? (M - t0) : chunk_cap;
        const float * chunk_res = (post_res_add != nullptr) ? (post_res_add + (size_t) t0 * N_EMBD) : nullptr;
        const float * chunk_x   = X_norm + (size_t) t0 * N_EMBD;
        const int32_t * chunk_i = topk_ids + (size_t) t0 * TOP_K;
        const float * chunk_w   = topk_w + (size_t) t0 * TOP_K;
        float * chunk_y         = Y_out + (size_t) t0 * N_EMBD;

        if (mc > 512) {
            // Warp grid 4x2 -> 2x4 at TM = 128 as well. This one does not change fragment
            // traffic: (FM,FN) only swaps from (2,4) to (4,2), so dsr_audit reports the same
            // 192 LDS fragment loads per gate_up Q9/Q11 instantiation and the same 32,768 B
            // LDS footprint; it moves which side of the tile each warp streams, and with it
            // the row spacing of the B fragments in LDS. Measured, not derived: 3 passes give
            // +0.6..+1.0% prefill at --ubatch 1024 with pp >= 1024, positive in 9 of 9 paired
            // cells. See docs/rx7900xt/moe_iq_lds_2026-11-30/NOTES.md.
            launch_iq_moe_grouped<IqMoeCfg<128, 2, 4, 64, 2, 4, 128>>(
                gate_up, down, chunk_x, chunk_i, chunk_w, scratch, chunk_y, mc, stream,
                post_conv_w, post_sconv_h, chunk_res);
        } else if (mc > 256) {
            // Warp grid 4x2 -> 2x4 for both IQ stages at TM = 64: each warp takes
            // (FM,FN) = (2,2) instead of (1,4), so the fragment loads each warp issues per k
            // step go from FM+FN = 5 per 4 WMMA sites to 4 per 4 sites, i.e. 1.25 -> 1.00 per
            // site, which dsr_audit reads back as 160 -> 128 LDS fragment loads for the
            // gate_up Q9/Q11 instantiations and 40 -> 32 for the narrower formats and both
            // down stages. Accumulators per warp stay at 4, so VGPR moves only +1..+4 and the
            // 24,576 B LDS footprint, the 256-thread launch and the launch bounds are
            // unchanged. Same lever and same shape as the rebalanced NVFP4 MoE tier in
            // kernels_wmma_prefill.hip; docs/rx7900xt/moe_iq_lds_2026-11-30/NOTES.md.
            launch_iq_moe_grouped<IqMoeCfg<64, 2, 4, 64, 2, 4, 128>>(
                gate_up, down, chunk_x, chunk_i, chunk_w, scratch, chunk_y, mc, stream,
                post_conv_w, post_sconv_h, chunk_res);
        } else {
            launch_iq_moe_grouped<IqMoeCfg<32, 2, 4, 64, 2, 4, 128>>(
                gate_up, down, chunk_x, chunk_i, chunk_w, scratch, chunk_y, mc, stream,
                post_conv_w, post_sconv_h, chunk_res);
        }
    }
}

} // namespace inkling
