// ============================================================================
// prism_cpu_moe.cpp — PRISM v2 .prism_vq4 Overlay Loader + AVX-512/AVX2
//                     L1-Tiled LUT-GEMV Cold-Expert Engine for Nib
// ============================================================================

#include "kernels_prism_vq4.h"
#include "inkling_engine.h"
#include "win_compat.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_OPENMP)
#  include <omp.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#  include <immintrin.h>
#endif

namespace inkling {

namespace {

inline void * alloc_aligned64(size_t bytes) {
    if (bytes == 0) return nullptr;
    size_t padded = (bytes + 63u) & ~size_t(63u);
    void * p = nullptr;
    if (posix_memalign(&p, 64, padded) != 0 || p == nullptr) {
        throw std::runtime_error("prism: posix_memalign failed for " + std::to_string(padded) + " bytes");
    }
    return p;
}

// Pairs with alloc_aligned64: Windows' posix_memalign shim uses
// _aligned_malloc (no plain-free guarantee), POSIX memory is free(3)-able.
inline void free_aligned64(void * p) {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}

inline float fp16_to_f32_cpu(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            f = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
#endif
}

inline float prism_situ_cpu(float gate, float up) {
    const float act = SITU_BETA * std::tanh(gate * (1.0f / SITU_BETA)) / (1.0f + std::exp(-gate));
    const float u   = SITU_LINEAR_BETA * std::tanh(up * (1.0f / SITU_LINEAR_BETA));
    return act * u;
}

// Exact bit-compatible orthonormal Sign-Flip + FWHT-128 on CPU
void fwht128_sign_cpu(const float * in, const float * signs, float * out, int K) {
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    for (int base = 0; base < K; base += 128) {
        float * b = out + base;
        for (int i = 0; i < 128; ++i) {
            b[i] = in[base + i] * signs[base + i];
        }
        for (int len = 1; len < 128; len <<= 1) {
            for (int i = 0; i < 128; i += 2 * len) {
                for (int j = 0; j < len; ++j) {
                    const float a = b[i + j];
                    const float c = b[i + j + len];
                    b[i + j]       = a + c;
                    b[i + j + len] = a - c;
                }
            }
        }
        for (int i = 0; i < 128; ++i) {
            b[i] *= kInvSqrt128;
        }
    }
}

// ----------------------------------------------------------------------------
// L1-Tiled AVX-512 / AVX2 / Scalar LUT-GEMV for ONE cold expert matrix [R, K]
// Computes y[r] = sum_{sb=0..n_sb-1} scale[r,sb] * sum_{g in sb} sgn * (cb[idx] . x_g)
// ----------------------------------------------------------------------------
void vq4_10b_gemv_cold_expert(const PrismVQ4Matrix & M,
                              int                    cold_idx,
                              const float          * x_rot,
                              float                * y_out,
                              int                    r0,
                              int                    r1) {
    const int R       = M.rows;
    const int K_grp   = M.K / 4;
    const int n_sb    = M.K / 128;
    const int hi_str  = K_grp / 4;
    const float    * cb     = M.h_cb;
    const uint16_t * scales = M.h_scales + (size_t) cold_idx * R * n_sb;
    const uint8_t  * lo8    = M.h_lo8    + (size_t) cold_idx * R * K_grp;
    const uint8_t  * hi2    = M.h_hi     + (size_t) cold_idx * R * hi_str;

    std::memset(y_out + r0, 0, (size_t) (r1 - r0) * sizeof(float));

    alignas(64) float lut16[16 * 512];
#if defined(__AVX512F__)
    const __m512i v_goff = _mm512_setr_epi32(
         0*512,  1*512,  2*512,  3*512,  4*512,  5*512,  6*512,  7*512,
         8*512,  9*512, 10*512, 11*512, 12*512, 13*512, 14*512, 15*512);
    const __m512i v_hsh  = _mm512_setr_epi32(
         0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i v_one  = _mm512_set1_epi32(1);
    const __m512i v_two  = _mm512_set1_epi32(2);
#elif defined(__AVX2__)
    const __m256i v_goff8 = _mm256_setr_epi32(
         0*512,  1*512,  2*512,  3*512,  4*512,  5*512,  6*512,  7*512);
    const __m256i v_hsh8  = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    const __m256i v_one8  = _mm256_set1_epi32(1);
    const __m256i v_two8  = _mm256_set1_epi32(2);
#endif

    for (int sb = 0; sb < n_sb; ++sb) {
        for (int half = 0; half < 2; ++half) {
            const int g0 = sb * 32 + half * 16;

            // Build L1-resident 32 KiB dot_lut for 16 groups
            for (int t = 0; t < 16; ++t) {
                const float * xg = x_rot + (g0 + t) * 4;
                const float x0 = xg[0], x1 = xg[1], x2 = xg[2], x3 = xg[3];
                float * dst = lut16 + t * 512;
                for (int c = 0; c < 512; ++c) {
                    const float * cw = cb + c * 4;
                    dst[c] = cw[0] * x0 + cw[1] * x1 + cw[2] * x2 + cw[3] * x3;
                }
            }

            // Sweep assigned row slice [r0, r1) with sequential DDR5 streaming + L1 gather
            for (int r = r0; r < r1; ++r) {
                const float sc = fp16_to_f32_cpu(scales[(size_t) r * n_sb + sb]);
                const uint8_t * lp = lo8 + (size_t) r * K_grp + g0;
                const uint8_t * hp = hi2 + (size_t) r * hi_str + (g0 >> 2);

#if defined(__AVX512F__)
                __m128i lo_b = _mm_loadu_si128(reinterpret_cast<const __m128i *>(lp));
                __m512i v_lo = _mm512_cvtepu8_epi32(lo_b);
                uint32_t h32;
                std::memcpy(&h32, hp, 4);
                __m512i v_h  = _mm512_srlv_epi32(_mm512_set1_epi32((int) h32), v_hsh);
                __m512i v_b8 = _mm512_slli_epi32(_mm512_and_si512(v_h, v_one), 8);
                __m512i v_idx = _mm512_add_epi32(_mm512_or_si512(v_lo, v_b8), v_goff);
                __m512i v_sgn = _mm512_slli_epi32(_mm512_and_si512(v_h, v_two), 30);
                __m512  v_val = _mm512_i32gather_ps(v_idx, lut16, 4);
                __m512  v_sv  = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(v_val), v_sgn));
                y_out[r] += sc * _mm512_reduce_add_ps(v_sv);
#elif defined(__AVX2__)
                float sum16 = 0.0f;
                for (int q = 0; q < 2; ++q) {
                    __m128i lo_b = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(lp + q * 8));
                    __m256i v_lo = _mm256_cvtepu8_epi32(lo_b);
                    uint16_t h16;
                    std::memcpy(&h16, hp + q * 2, 2);
                    __m256i v_h  = _mm256_srlv_epi32(_mm256_set1_epi32((int) h16), v_hsh8);
                    __m256i v_b8 = _mm256_slli_epi32(_mm256_and_si256(v_h, v_one8), 8);
                    __m256i v_idx = _mm256_add_epi32(_mm256_or_si256(v_lo, v_b8), v_goff8);
                    __m256i v_sgn = _mm256_slli_epi32(_mm256_and_si256(v_h, v_two8), 30);
                    __m256  v_val = _mm256_i32gather_ps(lut16 + q * 8 * 512, v_idx, 4);
                    __m256  v_sv  = _mm256_xor_ps(v_val, _mm256_castsi256_ps(v_sgn));
                    __m128  lo4   = _mm256_castps256_ps128(v_sv);
                    __m128  hi4   = _mm256_extractf128_ps(v_sv, 1);
                    __m128  s4    = _mm_add_ps(lo4, hi4);
                    __m128  s2    = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
                    __m128  s1    = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
                    sum16 += _mm_cvtss_f32(s1);
                }
                y_out[r] += sc * sum16;
#else
                float sum16 = 0.0f;
                for (int t = 0; t < 16; ++t) {
                    const uint32_t hb = hp[t >> 2];
                    const uint32_t h2 = (hb >> ((t & 3) * 2)) & 3u;
                    const uint32_t idx = (uint32_t) lp[t] | ((h2 & 1u) << 8);
                    const float val = lut16[t * 512 + idx];
                    sum16 += (h2 & 2u) ? -val : val;
                }
                y_out[r] += sc * sum16;
#endif
            }
        }
    }
}

void vq4_12b_gemv_cold_expert(const PrismVQ4Matrix & M,
                              int                    cold_idx,
                              const float          * x_rot,
                              float                * y_out,
                              int                    r0,
                              int                    r1) {
    const int R      = M.rows;
    const int K_grp  = M.K / 4;
    const int n_sb   = M.K / 128;
    const int hi_str = K_grp / 2;
    const float    * cb     = M.h_cb;
    const uint16_t * scales = M.h_scales + (size_t) cold_idx * R * n_sb;
    const uint8_t  * lo8    = M.h_lo8    + (size_t) cold_idx * R * K_grp;
    const uint8_t  * hi4    = M.h_hi     + (size_t) cold_idx * R * hi_str;

    std::memset(y_out + r0, 0, (size_t) (r1 - r0) * sizeof(float));

    // Tile over 4 consecutive groups: 4 * 2048 * 4 B = 32 KiB == exact Zen 5 L1D!
    alignas(64) float lut4[4 * 2048];
#if defined(__AVX512F__)
    const __m512i v_goff12 = _mm512_setr_epi32(
        0*2048, 1*2048, 2*2048, 3*2048,
        0*2048, 1*2048, 2*2048, 3*2048,
        0*2048, 1*2048, 2*2048, 3*2048,
        0*2048, 1*2048, 2*2048, 3*2048);
    const __m512i v_hsh12 = _mm512_setr_epi32(
        0, 4, 8, 12,  0, 4, 8, 12,  0, 4, 8, 12,  0, 4, 8, 12);
    const __m512i v_seven = _mm512_set1_epi32(7);
    const __m512i v_eight = _mm512_set1_epi32(8);
#endif

    for (int sb = 0; sb < n_sb; ++sb) {
        for (int q = 0; q < 8; ++q) {
            const int g0 = sb * 32 + q * 4;
            for (int t = 0; t < 4; ++t) {
                const float * xg = x_rot + (g0 + t) * 4;
                const float x0 = xg[0], x1 = xg[1], x2 = xg[2], x3 = xg[3];
                float * dst = lut4 + t * 2048;
                for (int c = 0; c < 2048; ++c) {
                    const float * cw = cb + c * 4;
                    dst[c] = cw[0] * x0 + cw[1] * x1 + cw[2] * x2 + cw[3] * x3;
                }
            }

            int r = r0;
#if defined(__AVX512F__)
            for (; r + 4 <= r1; r += 4) {
                uint32_t l0, l1, l2, l3;
                uint16_t h0, h1, h2, h3;
                std::memcpy(&l0, lo8 + (size_t) (r + 0) * K_grp + g0, 4);
                std::memcpy(&l1, lo8 + (size_t) (r + 1) * K_grp + g0, 4);
                std::memcpy(&l2, lo8 + (size_t) (r + 2) * K_grp + g0, 4);
                std::memcpy(&l3, lo8 + (size_t) (r + 3) * K_grp + g0, 4);
                std::memcpy(&h0, hi4 + (size_t) (r + 0) * hi_str + (g0 >> 1), 2);
                std::memcpy(&h1, hi4 + (size_t) (r + 1) * hi_str + (g0 >> 1), 2);
                std::memcpy(&h2, hi4 + (size_t) (r + 2) * hi_str + (g0 >> 1), 2);
                std::memcpy(&h3, hi4 + (size_t) (r + 3) * hi_str + (g0 >> 1), 2);

                __m128i lo_b = _mm_setr_epi32((int) l0, (int) l1, (int) l2, (int) l3);
                __m512i v_lo = _mm512_cvtepu8_epi32(lo_b);
                __m512i v_hr = _mm512_setr_epi32(
                    (int) h0, (int) h0, (int) h0, (int) h0,
                    (int) h1, (int) h1, (int) h1, (int) h1,
                    (int) h2, (int) h2, (int) h2, (int) h2,
                    (int) h3, (int) h3, (int) h3, (int) h3);
                __m512i v_h   = _mm512_srlv_epi32(v_hr, v_hsh12);
                __m512i v_hi  = _mm512_slli_epi32(_mm512_and_si512(v_h, v_seven), 8);
                __m512i v_idx = _mm512_add_epi32(_mm512_or_si512(v_lo, v_hi), v_goff12);
                __m512i v_sgn = _mm512_slli_epi32(_mm512_and_si512(v_h, v_eight), 28);
                __m512  v_val = _mm512_i32gather_ps(v_idx, lut4, 4);
                __m512  v_sv  = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(v_val), v_sgn));

                auto hsum4 = [](__m128 v) -> float {
                    __m128 s2 = _mm_add_ps(v, _mm_movehl_ps(v, v));
                    __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
                    return _mm_cvtss_f32(s1);
                };
                y_out[r + 0] += fp16_to_f32_cpu(scales[(size_t) (r + 0) * n_sb + sb]) * hsum4(_mm512_castps512_ps128(v_sv));
                y_out[r + 1] += fp16_to_f32_cpu(scales[(size_t) (r + 1) * n_sb + sb]) * hsum4(_mm512_extractf32x4_ps(v_sv, 1));
                y_out[r + 2] += fp16_to_f32_cpu(scales[(size_t) (r + 2) * n_sb + sb]) * hsum4(_mm512_extractf32x4_ps(v_sv, 2));
                y_out[r + 3] += fp16_to_f32_cpu(scales[(size_t) (r + 3) * n_sb + sb]) * hsum4(_mm512_extractf32x4_ps(v_sv, 3));
            }
#endif
            for (; r < r1; ++r) {
                const float sc = fp16_to_f32_cpu(scales[(size_t) r * n_sb + sb]);
                const uint8_t * lp = lo8 + (size_t) r * K_grp + g0;
                const uint8_t * hp = hi4 + (size_t) r * hi_str + (g0 >> 1);
                const uint32_t hb0 = hp[0];
                const uint32_t hb1 = hp[1];

                const uint32_t h0 = hb0 & 15u;
                const uint32_t h1 = (hb0 >> 4) & 15u;
                const uint32_t h2 = hb1 & 15u;
                const uint32_t h3 = (hb1 >> 4) & 15u;

                const float v0 = lut4[0 * 2048 + ((uint32_t) lp[0] | ((h0 & 7u) << 8))];
                const float v1 = lut4[1 * 2048 + ((uint32_t) lp[1] | ((h1 & 7u) << 8))];
                const float v2 = lut4[2 * 2048 + ((uint32_t) lp[2] | ((h2 & 7u) << 8))];
                const float v3 = lut4[3 * 2048 + ((uint32_t) lp[3] | ((h3 & 7u) << 8))];

                const float s0 = (h0 & 8u) ? -v0 : v0;
                const float s1 = (h1 & 8u) ? -v1 : v1;
                const float s2 = (h2 & 8u) ? -v2 : v2;
                const float s3 = (h3 & 8u) ? -v3 : v3;
                y_out[r] += sc * ((s0 + s1) + (s2 + s3));
            }
        }
    }
}

void read_exact(std::ifstream & f, void * dst, size_t bytes) {
    if (bytes == 0) return;
    f.read(reinterpret_cast<char *>(dst), (std::streamsize) bytes);
    if (!f) {
        throw std::runtime_error("prism: unexpected EOF reading .prism_vq4 overlay");
    }
}

void load_matrix_from_file(std::ifstream  & f,
                           PrismVQ4Matrix & M,
                           int              n_exp,
                           int              vram_experts,
                           int              rows,
                           int              K,
                           bool             is_12b,
                           ModelWeights   & weights,
                           hipStream_t      stream,
                           size_t         & out_vram_bytes,
                           size_t         & out_host_bytes) {
    M.n_exp        = n_exp;
    M.vram_experts = vram_experts;
    M.rows         = rows;
    M.K            = K;
    M.is_12b       = is_12b;

    const int n_cw      = is_12b ? PRISM_VQ4_12B_CW : PRISM_VQ4_10B_CW;
    const int k_grp     = K / 4;
    const int n_sb      = K / 128;
    const int hi_stride = is_12b ? (k_grp / 2) : (k_grp / 4);

    const size_t signs_bytes    = (size_t) K * sizeof(float);
    const size_t cb_bytes       = (size_t) n_cw * 4 * sizeof(float);
    const size_t sc_exp_bytes   = (size_t) rows * n_sb * sizeof(uint16_t);
    const size_t lo_exp_bytes   = (size_t) rows * k_grp * sizeof(uint8_t);
    const size_t hi_exp_bytes   = (size_t) rows * hi_stride * sizeof(uint8_t);

    const int cold_e = n_exp - vram_experts;

    // 1. Read signs & codebook into temporary (or host) buffers
    std::vector<float> tmp_signs(K);
    std::vector<float> tmp_cb((size_t) n_cw * 4);
    read_exact(f, tmp_signs.data(), signs_bytes);
    read_exact(f, tmp_cb.data(), cb_bytes);

    auto gpu_alloc = [&](size_t bytes) -> void * {
        void * p = nullptr;
        hipError_t err = hipMalloc(&p, bytes);
        if (err != hipSuccess) {
            throw std::runtime_error(std::string("prism: hipMalloc failed: ") + hipGetErrorString(err));
        }
        weights.gpu_allocs.push_back(p);
        weights.total_vram_bytes += bytes;
        out_vram_bytes += bytes;
        return p;
    };

    if (vram_experts > 0) {
        M.d_signs  = reinterpret_cast<float *>(gpu_alloc(signs_bytes));
        M.d_cb     = reinterpret_cast<float *>(gpu_alloc(cb_bytes));
        M.d_scales = reinterpret_cast<__half *>(gpu_alloc((size_t) vram_experts * sc_exp_bytes));
        M.d_lo8    = reinterpret_cast<uint8_t *>(gpu_alloc((size_t) vram_experts * lo_exp_bytes));
        M.d_hi     = reinterpret_cast<uint8_t *>(gpu_alloc((size_t) vram_experts * hi_exp_bytes));

        (void)hipMemcpyAsync(M.d_signs, tmp_signs.data(), signs_bytes, hipMemcpyHostToDevice, stream);
        (void)hipMemcpyAsync(M.d_cb, tmp_cb.data(), cb_bytes, hipMemcpyHostToDevice, stream);
    }

    if (cold_e > 0) {
        M.h_signs  = reinterpret_cast<float *>(alloc_aligned64(signs_bytes));
        M.h_cb     = reinterpret_cast<float *>(alloc_aligned64(cb_bytes));
        M.h_scales = reinterpret_cast<uint16_t *>(alloc_aligned64((size_t) cold_e * sc_exp_bytes));
        M.h_lo8    = reinterpret_cast<uint8_t *>(alloc_aligned64((size_t) cold_e * lo_exp_bytes));
        M.h_hi     = reinterpret_cast<uint8_t *>(alloc_aligned64((size_t) cold_e * hi_exp_bytes));
        std::memcpy(M.h_signs, tmp_signs.data(), signs_bytes);
        std::memcpy(M.h_cb, tmp_cb.data(), cb_bytes);
        out_host_bytes += signs_bytes + cb_bytes + (size_t) cold_e * (sc_exp_bytes + lo_exp_bytes + hi_exp_bytes);
    }

    // 2. Read scales [n_exp, rows, n_sb]
    if (vram_experts > 0) {
        std::vector<uint8_t> buf((size_t) vram_experts * sc_exp_bytes);
        read_exact(f, buf.data(), buf.size());
        (void)hipMemcpyAsync(M.d_scales, buf.data(), buf.size(), hipMemcpyHostToDevice, stream);
        (void)hipStreamSynchronize(stream);
    }
    if (cold_e > 0) {
        read_exact(f, M.h_scales, (size_t) cold_e * sc_exp_bytes);
    }

    // 3. Read lo8 [n_exp, rows, k_grp]
    if (vram_experts > 0) {
        std::vector<uint8_t> buf((size_t) vram_experts * lo_exp_bytes);
        read_exact(f, buf.data(), buf.size());
        (void)hipMemcpyAsync(M.d_lo8, buf.data(), buf.size(), hipMemcpyHostToDevice, stream);
        (void)hipStreamSynchronize(stream);
    }
    if (cold_e > 0) {
        read_exact(f, M.h_lo8, (size_t) cold_e * lo_exp_bytes);
    }

    // 4. Read hi [n_exp, rows, hi_stride]
    if (vram_experts > 0) {
        std::vector<uint8_t> buf((size_t) vram_experts * hi_exp_bytes);
        read_exact(f, buf.data(), buf.size());
        (void)hipMemcpyAsync(M.d_hi, buf.data(), buf.size(), hipMemcpyHostToDevice, stream);
        (void)hipStreamSynchronize(stream);
    }
    if (cold_e > 0) {
        read_exact(f, M.h_hi, (size_t) cold_e * hi_exp_bytes);
    }
}

} // namespace

// ============================================================================
// Public CPU Cold-Expert Executor (Parallel across cold experts via OpenMP)
// ============================================================================

int prism_cpu_moe_cold_experts(const PrismVQ4Matrix & gate_up,
                               const PrismVQ4Matrix & down,
                               const float          * x_rot_gu,
                               const int32_t        * topk_ids,
                               const float          * topk_w,
                               int                    n_cold_threads,
                               float                * out_embd) {
    const int vram_e = gate_up.vram_experts;
    int cold_slots[TOP_K];
    int n_cold = 0;
    for (int k = 0; k < TOP_K; ++k) {
        const int ex = topk_ids[k];
        if (ex >= vram_e && ex < gate_up.n_exp) {
            cold_slots[n_cold++] = k;
        }
    }

    std::memset(out_embd, 0, (size_t) N_EMBD * sizeof(float));
    if (n_cold == 0) {
        return 0;
    }

    thread_local std::vector<float> x_rot_local_v;
    const float * x_use = x_rot_gu;
    if (vram_e == 0) {
        x_rot_local_v.resize((size_t) N_EMBD);
        fwht128_sign_cpu(x_rot_gu, gate_up.h_signs, x_rot_local_v.data(), N_EMBD);
        x_use = x_rot_local_v.data();
    }

    // Heap-backed scratch buffers (safe for both Mini and Small dims, zero stack pressure!)
    // Capture raw pointers by value so OpenMP worker threads share the master thread's buffers!
    thread_local std::vector<float> gu_buf;
    thread_local std::vector<float> act_rot_buf;
    thread_local std::vector<float> part_buf;
    gu_buf.resize((size_t) n_cold * N_GATE_UP_EXP);
    act_rot_buf.resize((size_t) n_cold * N_FF_EXP);
    part_buf.resize((size_t) n_cold * N_EMBD);
    float * const gu_ptr      = gu_buf.data();
    float * const act_rot_ptr = act_rot_buf.data();
    float * const part_ptr    = part_buf.data();
    auto gu_row   = [gu_ptr](int ci) -> float * { return gu_ptr + (size_t) ci * N_GATE_UP_EXP; };
    auto act_row  = [act_rot_ptr](int ci) -> float * { return act_rot_ptr + (size_t) ci * N_FF_EXP; };
    auto part_row = [part_ptr](int ci) -> float * { return part_ptr + (size_t) ci * N_EMBD; };

    int nt = n_cold_threads;
#if defined(_OPENMP)
    if (nt <= 0) {
        nt = std::min(16, omp_get_max_threads());
    }
    nt = std::max(1, nt);
#else
    nt = 1;
#endif

    // Balanced task split: distribute nt threads evenly across n_cold experts (zero tail stragglers!)
    const int base_ch  = nt / n_cold;
    const int rem_ch   = nt % n_cold;
    int exp_ch_start[TOP_K + 1];
    exp_ch_start[0] = 0;
    for (int ci = 0; ci < n_cold; ++ci) {
        int ch_i = std::max(1, base_ch + (ci < rem_ch ? 1 : 0));
        exp_ch_start[ci + 1] = exp_ch_start[ci] + ch_i;
    }
    const int total_tasks = exp_ch_start[n_cold];

    // Phase 1: Parallel (cold_expert x balanced row_chunk) Gate+Up across ALL CPU cores!
#pragma omp parallel for schedule(static) num_threads(nt)
    for (int task = 0; task < total_tasks; ++task) {
        int ci = 0;
        while (ci + 1 < n_cold && task >= exp_ch_start[ci + 1]) ++ci;
        const int ch     = task - exp_ch_start[ci];
        const int n_ch   = exp_ch_start[ci + 1] - exp_ch_start[ci];
        const int ex       = topk_ids[cold_slots[ci]];
        const int cold_idx = ex - vram_e;
        const int r0       = (ch * N_GATE_UP_EXP) / n_ch;
        const int r1       = ((ch + 1) * N_GATE_UP_EXP) / n_ch;
        if (gate_up.is_12b) {
            vq4_12b_gemv_cold_expert(gate_up, cold_idx, x_use, gu_row(ci), r0, r1);
        } else {
            vq4_10b_gemv_cold_expert(gate_up, cold_idx, x_use, gu_row(ci), r0, r1);
        }
    }

    // Phase 2: SITU + FWHT-128 per cold expert
#pragma omp parallel for schedule(static) num_threads(std::min(nt, n_cold))
    for (int ci = 0; ci < n_cold; ++ci) {
        std::vector<float> act((size_t) N_FF_EXP);
        const float * gu_ci = gu_row(ci);
        for (int f = 0; f < N_FF_EXP; ++f) {
            act[f] = prism_situ_cpu(gu_ci[f], gu_ci[N_FF_EXP + f]);
        }
        fwht128_sign_cpu(act.data(), down.h_signs, act_row(ci), N_FF_EXP);
    }

    // Phase 3: Parallel (cold_expert x balanced row_chunk) Down across ALL CPU cores!
#pragma omp parallel for schedule(static) num_threads(nt)
    for (int task = 0; task < total_tasks; ++task) {
        int ci = 0;
        while (ci + 1 < n_cold && task >= exp_ch_start[ci + 1]) ++ci;
        const int ch     = task - exp_ch_start[ci];
        const int n_ch   = exp_ch_start[ci + 1] - exp_ch_start[ci];
        const int ex       = topk_ids[cold_slots[ci]];
        const int cold_idx = ex - vram_e;
        const int r0       = (ch * N_EMBD) / n_ch;
        const int r1       = ((ch + 1) * N_EMBD) / n_ch;
        if (down.is_12b) {
            vq4_12b_gemv_cold_expert(down, cold_idx, act_row(ci), part_row(ci), r0, r1);
        } else {
            vq4_10b_gemv_cold_expert(down, cold_idx, act_row(ci), part_row(ci), r0, r1);
        }
    }

    // Deterministic weighted reduction in exact slot order
    for (int ci = 0; ci < n_cold; ++ci) {
        const float w = topk_w[cold_slots[ci]];
        const float * p = part_row(ci);
        for (int r = 0; r < N_EMBD; ++r) {
            out_embd[r] += w * p[r];
        }
    }
    return n_cold;
}

// ============================================================================
// Public Overlay Loader & Cleanup
// ============================================================================

bool load_prism_vq4_overlay(const char   * path,
                            int            vram_experts,
                            ModelWeights & weights,
                            hipStream_t    stream) {
    if (path == nullptr || path[0] == '\0') {
        return false;
    }

    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error(std::string("prism: failed to open overlay file: ") + path);
    }

    char magic[8] = {};
    uint32_t hdr[7] = {};
    read_exact(f, magic, 8);
    read_exact(f, hdr, sizeof(hdr));
    if (std::memcmp(magic, "PRSMVQ42", 8) != 0) {
        throw std::runtime_error("prism: invalid magic in .prism_vq4 overlay (expected PRSMVQ42)");
    }

    const uint32_t version   = hdr[0];
    const uint32_t n_layers  = hdr[1];
    const uint32_t n_experts = hdr[2];
    const uint32_t n_embd    = hdr[3];
    const uint32_t n_ff      = hdr[4];
    const uint32_t fwht_blk  = hdr[5];
    const uint32_t scale_blk = hdr[6];

    if (version != 2 || n_layers != (uint32_t) N_LAYER_PHYS || n_experts != (uint32_t) N_EXPERT ||
        n_embd != (uint32_t) N_EMBD || n_ff != (uint32_t) N_FF_EXP ||
        fwht_blk != (uint32_t) PRISM_FWHT_BLK || scale_blk != (uint32_t) PRISM_SCALE_BLK) {
        throw std::runtime_error("prism: overlay header dimensions do not match Inkling-2-Mini");
    }

    vram_experts = std::max(0, std::min((int) n_experts, vram_experts));

    auto * st = new PrismOverlayState();
    st->enabled      = true;
    st->vram_experts = vram_experts;
    if (const char * nt_env = std::getenv("INKLING_PRISM_CPU_THREADS")) {
        st->cpu_threads = std::atoi(nt_env);
    }
    weights.prism_state = st;

    // Allocate GPU scratch + pinned mailbox (~20 KiB total)
    auto alloc_gpu_f32 = [&](size_t count) -> float * {
        void * p = nullptr;
        hipError_t err = hipMalloc(&p, count * sizeof(float));
        if (err != hipSuccess) {
            throw std::runtime_error(std::string("prism: hipMalloc scratch failed: ") + hipGetErrorString(err));
        }
        weights.gpu_allocs.push_back(p);
        weights.total_vram_bytes += count * sizeof(float);
        return reinterpret_cast<float *>(p);
    };
    st->d_x_rot       = alloc_gpu_f32((size_t) PRISM_VERIFY_MAX_M * N_EMBD);
    st->d_gpu_partial = alloc_gpu_f32(N_EMBD);
    st->d_cpu_out_dev = alloc_gpu_f32(N_EMBD);

    if (vram_experts < (int) n_experts) {
        auto alloc_pinned = [&](size_t bytes) -> void * {
            void * p = nullptr;
            hipError_t err = hipHostMalloc(&p, bytes, hipHostMallocDefault);
            if (err != hipSuccess) {
                throw std::runtime_error(std::string("prism: hipHostMalloc mailbox failed: ") + hipGetErrorString(err));
            }
            return p;
        };
        st->h_x_rot    = reinterpret_cast<float *>(alloc_pinned((size_t) N_EMBD * sizeof(float)));
        st->h_topk_ids = reinterpret_cast<int32_t *>(alloc_pinned((size_t) TOP_K * sizeof(int32_t)));
        st->h_topk_w   = reinterpret_cast<float *>(alloc_pinned((size_t) TOP_K * sizeof(float)));
        st->h_cpu_out  = reinterpret_cast<float *>(alloc_pinned((size_t) N_EMBD * sizeof(float)));
    }

    int n_gu10 = 0, n_gu12 = 0, n_dn10 = 0, n_dn12 = 0;
    for (int l = 0; l < N_LAYER_PHYS; ++l) {
        uint32_t lhdr[4] = {};
        read_exact(f, lhdr, sizeof(lhdr));
        if (lhdr[0] != (uint32_t) l) {
            throw std::runtime_error("prism: layer index mismatch at layer " + std::to_string(l));
        }
        const bool gu_is_12b = (lhdr[1] & 1u) != 0;
        const bool dn_is_12b = (lhdr[2] != 0) ? ((lhdr[2] & 1u) != 0) : gu_is_12b;
        if (gu_is_12b) ++n_gu12; else ++n_gu10;
        if (dn_is_12b) ++n_dn12; else ++n_dn10;

        PhysLayerWeights & L = weights.layers[l];
        L.is_prism_vq4 = true;
        L.is_nvfp4     = false;
        L.is_iq_moe    = false;

        load_matrix_from_file(f, L.gate_up_prism, N_EXPERT, vram_experts, N_GATE_UP_EXP, N_EMBD,
                              gu_is_12b, weights, stream, st->vram_bytes, st->host_ram_bytes);
        load_matrix_from_file(f, L.down_prism, N_EXPERT, vram_experts, N_EMBD, N_FF_EXP,
                              dn_is_12b, weights, stream, st->vram_bytes, st->host_ram_bytes);
    }

    std::printf("[prism] loaded PRISM overlay '%s': gu=(%d x 10b, %d x 12b) dn=(%d x 10b, %d x 12b) | "
                "vram_experts=%d/%d (MoE VRAM=%.2f GiB, Host WB-DDR5=%.2f GiB, mode=%s)\n",
                path, n_gu10, n_gu12, n_dn10, n_dn12, vram_experts, N_EXPERT,
                st->vram_bytes / (1024.0 * 1024.0 * 1024.0),
                st->host_ram_bytes / (1024.0 * 1024.0 * 1024.0),
                (vram_experts == N_EXPERT) ? "100%-GPU-VRAM" : "HYBRID-GPU+CPU-AVX");
    std::fflush(stdout);
    return true;
}

void free_prism_vq4_overlay(ModelWeights & weights) {
    PrismOverlayState * st = weights.prism_state;
    if (st == nullptr) {
        return;
    }

    if (st->stat_layer_calls > 0) {
        const double total = (double)(st->stat_hot_hits + st->stat_cold_misses);
        std::printf("[prism] hybrid telemetry: calls=%llu hot_hits=%llu (%.1f%%) cold_cpu=%llu (%.1f%%)\n",
                    (unsigned long long) st->stat_layer_calls,
                    (unsigned long long) st->stat_hot_hits,
                    total > 0 ? 100.0 * st->stat_hot_hits / total : 0.0,
                    (unsigned long long) st->stat_cold_misses,
                    total > 0 ? 100.0 * st->stat_cold_misses / total : 0.0);
        std::fflush(stdout);
    }

    for (int l = 0; l < N_LAYER_PHYS; ++l) {
        auto free_mat = [](PrismVQ4Matrix & M) {
            free_aligned64(M.h_signs);  M.h_signs  = nullptr;
            free_aligned64(M.h_cb);     M.h_cb     = nullptr;
            free_aligned64(M.h_scales); M.h_scales = nullptr;
            free_aligned64(M.h_lo8);    M.h_lo8    = nullptr;
            free_aligned64(M.h_hi);     M.h_hi     = nullptr;
        };
        free_mat(weights.layers[l].gate_up_prism);
        free_mat(weights.layers[l].down_prism);
    }

    if (st->h_x_rot)    (void)hipHostFree(st->h_x_rot);
    if (st->h_topk_ids) (void)hipHostFree(st->h_topk_ids);
    if (st->h_topk_w)   (void)hipHostFree(st->h_topk_w);
    if (st->h_cpu_out)  (void)hipHostFree(st->h_cpu_out);

    delete st;
    weights.prism_state = nullptr;
}

} // namespace inkling
