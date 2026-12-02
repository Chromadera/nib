// mb_matrix_lds.hip v2 — gfx1100 (RDNA3) matrix-engine + LDS roofline probe.
//
//   T-A  matrix only      : WMMA on register fragments, CHAINS independent accumulators
//                           -> peak TFLOP/s per instruction flavour (f16/f32acc, f16/f16acc, iu8, bf16)
//   T-B  LDS only         : fragment-shaped ds_load_b128 stream (XOR swizzle), no WMMA
//   T-C  combined         : nib's compute() structure per (FM,FN), sched_barrier on/off
//   T-C8 combined int8    : same but int8 LDS fragments (1 b128 per fragment) -> iu8 shape cost
//
// Fragment layout / LDS swizzle copied from src/kernels_wmma_prefill.hip (lds_frag_xor,
// LDK_XOR = 64 halves = 128 B rows; RDNA3 fragment = 16 halves = 2 x v4i = 2 x ds_load_b128).
//
// Build: /opt/rocm/core/bin/hipcc --offload-arch=gfx1100 -O3 -std=c++17 -DGPU_TARGET=gfx1100 mb_matrix_lds.hip -o mb
// Run:   HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 ./mb [clock_ghz]
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    std::fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); \
    std::exit(1); } } while (0)

typedef _Float16 h16t __attribute__((ext_vector_type(16)));
typedef float    f8t  __attribute__((ext_vector_type(8)));
typedef int4     v4i;
typedef unsigned char  u8x16 __attribute__((ext_vector_type(16)));
typedef signed char    i8x16 __attribute__((ext_vector_type(16)));
typedef int              i32x8 __attribute__((ext_vector_type(8)));


#define LDS_ROWS 256                       // 256 x 128 B = 32 KB LDS block
static __device__ __forceinline__ h16t lds_frag_xor(const _Float16 * row_ptr, int rlow, int kc) {
    const v4i * d4 = reinterpret_cast<const v4i *>(row_ptr);
    const v4i a = d4[(2 * kc + 0) ^ rlow];
    const v4i b = d4[(2 * kc + 1) ^ rlow];
    h16t r;
    __builtin_memcpy(&r, &a, 16);
    __builtin_memcpy(reinterpret_cast<char *>(&r) + 16, &b, 16);
    return r;
}
static __device__ __forceinline__ u8x16 lds_frag8_xor(const unsigned char * row_ptr, int rlow, int kc) {
    const v4i * d4 = reinterpret_cast<const v4i *>(row_ptr);
    const v4i a = d4[(kc + 0) ^ rlow];
    u8x16 r;
    __builtin_memcpy(&r, &a, 16);
    return r;
}

// ---------------------------------------------------------------------------
template <int CHAINS, int FLAVOUR>   // 0 f16->f32acc, 1 f16->f16acc, 2 u8->i32acc, 3 bf16->f32acc
static __global__ void __launch_bounds__(512) tA(float * out, int iters) {
    f8t   accf[CHAINS];
    h16t  acch[CHAINS];
    i32x8 acci[CHAINS];
    h16t  af[2], bf[2];
    u8x16 aq[2], bq[2];
#pragma unroll
    for (int l = 0; l < 16; ++l) {
        af[0][l] = (_Float16)((threadIdx.x + l) & 7); af[1][l] = (_Float16)((threadIdx.x + l) & 7);
        bf[0][l] = (_Float16)((threadIdx.x + l + 1) & 7); bf[1][l] = (_Float16)((threadIdx.x + l + 1) & 7);
        acch[0][l] = (_Float16)0; acch[1][l] = (_Float16)0;
    }
#pragma unroll
    for (int l = 0; l < 16; ++l) { aq[0][l] = (unsigned char)(l & 3); bq[0][l] = (unsigned char)(l & 3); aq[1][l] = aq[0][l]; bq[1][l] = bq[0][l]; }
#pragma unroll
    for (int c = 0; c < CHAINS; ++c) { accf[c] = f8t{}; acch[c] = h16t{}; acci[c] = i32x8{}; }

    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int c = 0; c < CHAINS; ++c) {
            if (FLAVOUR == 0)      accf[c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af[c & 1], bf[c & 1], accf[c]);
            else if (FLAVOUR == 1) acch[c] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(af[c & 1], bf[c & 1], acch[c], true);
            else if (FLAVOUR == 2) acci[c] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, aq[c & 1], false, bq[c & 1], acci[c], false);
            else                   accf[c] = accf[c];
        }
    }
    float s = 0.0f;
#pragma unroll
    for (int c = 0; c < CHAINS; ++c)
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            if (FLAVOUR == 0) s += accf[c][l];
            else if (FLAVOUR == 1) s += (float)acch[c][l];
            else s += (float)acci[c][l];
        }
    if (s == 12345.678f) out[threadIdx.x] = s;
}

// ---------------------------------------------------------------------------
template <int FRAGS, int WARPS>
static __global__ void __launch_bounds__(WARPS * 32) tB(float * out, int iters) {
    __shared__ __align__(16) _Float16 sm[LDS_ROWS * 64];
    const int tid = threadIdx.x, lane = tid & 31, rlow = (lane & 15) & 7;
    for (int i = tid; i < LDS_ROWS * 64; i += WARPS * 32) sm[i] = (_Float16)(i & 15);
    __syncthreads();

    float s = 0.0f;
    for (int it = 0; it < iters; ++it) {
        const int kc = it & 3;
        const int row0 = (it * 8 + (tid >> 5) * 16) & (LDS_ROWS - 1);
#pragma unroll
        for (int f = 0; f < FRAGS; ++f) {
            const h16t v = lds_frag_xor(&sm[(((row0 + f * 16) & (LDS_ROWS - 1)) << 6)], rlow, kc);
#pragma unroll
            for (int l = 0; l < 16; ++l) s += (float)v[l];
        }
    }
    if (s == 12345.678f) out[tid] = s;
}

// ---------------------------------------------------------------------------
template <int FM, int FN, int WARPS, bool BARRIER>
static __global__ void __launch_bounds__(WARPS * 32) tC(float * out, int iters) {
    __shared__ __align__(16) _Float16 sm[LDS_ROWS * 64];
    const int tid = threadIdx.x, lane = tid & 31, l16 = lane & 15, rlow = l16 & 7;
    for (int i = tid; i < LDS_ROWS * 64; i += WARPS * 32) sm[i] = (_Float16)(i & 15);
    __syncthreads();

    f8t acc[FM][FN];
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int j = 0; j < FN; ++j) acc[i][j] = f8t{};

    for (int it = 0; it < iters; ++it) {
        const int kc = it & 3;
        const int arow = (it * 4) & (LDS_ROWS - 64);
        h16t af[FM];
#pragma unroll
        for (int i = 0; i < FM; ++i) af[i] = lds_frag_xor(&sm[(((arow + i * 16 + l16) & (LDS_ROWS - 1)) << 6)], rlow, kc);
#pragma unroll
        for (int j = 0; j < FN; ++j) {
            if (BARRIER) __builtin_amdgcn_sched_barrier(0);
            const h16t bf = lds_frag_xor(&sm[(((arow + 64 + j * 16 + l16) & (LDS_ROWS - 1)) << 6)], rlow, kc);
#pragma unroll
            for (int i = 0; i < FM; ++i) acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af[i], bf, acc[i][j]);
        }
    }
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int j = 0; j < FN; ++j)
#pragma unroll
            for (int l = 0; l < 8; ++l) s += acc[i][j][l];
    if (s == 12345.678f) out[tid] = s;
}

// int8 operands: fragment = 16 int8 = 1 x ds_load_b128
template <int FM, int FN, int WARPS>
static __global__ void __launch_bounds__(WARPS * 32) tC8(float * out, int iters) {
    __shared__ __align__(16) unsigned char sm8[LDS_ROWS * 32];    // 32 B rows
    const int tid = threadIdx.x, lane = tid & 31, l16 = lane & 15, rlow = l16 & 7;
    for (int i = tid; i < LDS_ROWS * 32; i += WARPS * 32) sm8[i] = (unsigned char)(i & 15);
    __syncthreads();

    i32x8 acc[FM][FN];
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int j = 0; j < FN; ++j) acc[i][j] = i32x8{};

    for (int it = 0; it < iters; ++it) {
        const int kc = it & 3;
        const int arow = (it * 4) & (LDS_ROWS - 64);
        u8x16 af[FM];
#pragma unroll
        for (int i = 0; i < FM; ++i) af[i] = lds_frag8_xor(&sm8[((arow + i * 16 + l16) & (LDS_ROWS - 1)) * 32], rlow, kc);
#pragma unroll
        for (int j = 0; j < FN; ++j) {
            __builtin_amdgcn_sched_barrier(0);
            const u8x16 bf = lds_frag8_xor(&sm8[(((arow + 64 + j * 16 + l16) & (LDS_ROWS - 1)) * 32)], rlow, kc);
#pragma unroll
            for (int i = 0; i < FM; ++i) acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, af[i], false, bf, acc[i][j], false);
        }
    }
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int j = 0; j < FN; ++j)
#pragma unroll
            for (int l = 0; l < 8; ++l) s += (float)acc[i][j][l];
    if (s == 12345.678f) out[tid] = s;
}

// ---------------------------------------------------------------------------
static double g_ghz = 2.46;
static int    g_mp  = 42;

struct Res { double ms; long long units; };   // units = WMMA count or b128 count

template <typename K>
static Res run(K kern, int warps, int blocksPerMP, int iters, long long unitsPerIter) {
    float * out; CK(hipMalloc(&out, 2048 * sizeof(float)));
    const int grid = g_mp * blocksPerMP;
    kern<<<grid, warps * 32>>>(out, 32);
    CK(hipGetLastError()); CK(hipDeviceSynchronize());
    hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    CK(hipEventRecord(e0));
    const int reps = 3;
    for (int r = 0; r < reps; ++r) kern<<<grid, warps * 32>>>(out, iters);
    CK(hipEventRecord(e1));
    CK(hipDeviceSynchronize());
    float ms; CK(hipEventElapsedTime(&ms, e0, e1));
    CK(hipEventDestroy(e0)); CK(hipEventDestroy(e1)); CK(hipFree(out));
    return {ms / reps, (long long)grid * warps * iters * unitsPerIter};
}

static void pr_matrix(const char * tag, long long wmma, double ms) {
    const double tf = (double)wmma * 8192.0 / (ms * 1e-3) / 1e12;
    const double clk = ms * 1e-3 * g_ghz * 1e9 * g_mp / (double)wmma;
    std::printf("%-30s %9.3f ms  %7.2f TFLOP/s  %6.2f clk/WMMA/MP\n", tag, ms, tf, clk);
}
static void pr_lds(const char * tag, long long b128, double ms) {
    const double bytes = (double)b128 * 512.0;
    const double gbs = bytes / (ms * 1e-3) / 1e9;
    std::printf("%-30s %9.3f ms  %9.1f GB/s total  %7.1f GB/s/MP  %6.1f B/clk/MP\n",
                tag, ms, gbs, gbs / g_mp, gbs / g_mp / (g_ghz * 1e9));
}

int main(int argc, char ** argv) {
    g_ghz = argc > 1 ? std::atof(argv[1]) : 2.46;
    hipDeviceProp_t p{}; CK(hipGetDeviceProperties(&p, 0));
    g_mp = p.multiProcessorCount;
    std::printf("device=%s arch=%s MPs(HIP)=%d  clock assumption=%.3f GHz\n\n", p.name, p.gcnArchName, g_mp, g_ghz);
    const int IT = 200000;
    Res r;

    std::printf("--- T-A: matrix only, CHAINS independent accumulators (no LDS) ---\n");
    for (int chains = 1; chains <= 8; chains *= 2) {
        char tag[64];
        std::snprintf(tag, sizeof tag, "f16 -> f32acc  chains=%d", chains);
        switch (chains) {
            case 1: r = run(tA<1, 0>, 8, 2, IT, 1); break;
            case 2: r = run(tA<2, 0>, 8, 2, IT, 2); break;
            case 4: r = run(tA<4, 0>, 8, 2, IT, 4); break;
            default: r = run(tA<8, 0>, 8, 2, IT, 8); break;
        }
        pr_matrix(tag, r.units, r.ms);
    }
    for (int warps = 4; warps <= 16; warps *= 2) {
        char tag[64]; std::snprintf(tag, sizeof tag, "f16 -> f32acc  chains=4 warps=%d", warps);
        if (warps == 4)   r = run(tA<4, 0>, 4, 2, IT, 4);
        else if (warps == 8)  r = run(tA<4, 0>, 8, 2, IT, 4);
        else if (warps == 16) r = run(tA<4, 0>, 16, 1, IT, 4);
        else              r = run(tA<4, 0>, 8, 4, IT, 4);
        pr_matrix(tag, r.units, r.ms);
    }
    r = run(tA<4, 1>, 8, 2, IT, 4); pr_matrix("f16 -> f16acc  chains=4", r.units, r.ms);
    r = run(tA<8, 1>, 8, 2, IT, 8); pr_matrix("f16 -> f16acc  chains=8", r.units, r.ms);
    r = run(tA<4, 2>, 8, 2, IT, 4); pr_matrix("u8  -> i32acc  chains=4", r.units, r.ms);
    r = run(tA<8, 2>, 8, 2, IT, 8); pr_matrix("u8  -> i32acc  chains=8", r.units, r.ms);

    std::printf("\n--- T-B: LDS only (fragment-shaped ds_load_b128, no WMMA) ---\n");
    for (int bpc = 1; bpc <= 4; ++bpc) {
        char tag[64]; std::snprintf(tag, sizeof tag, "8 frags/iter  blk/MP=%d", bpc);
        if (bpc == 1)      r = run(tB<8, 8>, 8, 1, IT, 8);
        else if (bpc == 2) r = run(tB<8, 8>, 8, 2, IT, 8);
        else if (bpc == 3) r = run(tB<8, 8>, 8, 3, IT, 8);
        else               r = run(tB<8, 8>, 8, 4, IT, 8);
        pr_lds(tag, r.units, r.ms);
    }
    r = run(tB<4, 8>, 8, 2, IT, 4);  pr_lds("4 frags/iter  blk/MP=2", r.units, r.ms);
    r = run(tB<16, 8>, 8, 2, IT, 16); pr_lds("16 frags/iter blk/MP=2", r.units, r.ms);
    r = run(tB<8, 16>, 16, 1, IT, 8); pr_lds("8 frags/iter  16w blk/MP=1", r.units, r.ms);

    std::printf("\n--- T-C: nib compute() shape (LDS frags + WMMA), blk/MP=2 ---\n");
#define TC(FM, FN, BAR)                                                                                    \
    {                                                                                                      \
        char tag[80]; std::snprintf(tag, sizeof tag, "FM=%d FN=%d tiles=%-2d %s", FM, FN, FM * FN,         \
                                    BAR ? "barrier" : "no-barrier");                                       \
        if (FM == 1 && FN == 1)      r = BAR ? run(tC<1, 1, 8, true>,  8, 2, IT, 1) : run(tC<1, 1, 8, false>,  8, 2, IT, 1); \
        else if (FM == 1 && FN == 2) r = BAR ? run(tC<1, 2, 8, true>,  8, 2, IT, 1) : run(tC<1, 2, 8, false>,  8, 2, IT, 1); \
        else if (FM == 1 && FN == 4) r = BAR ? run(tC<1, 4, 8, true>,  8, 2, IT, 1) : run(tC<1, 4, 8, false>,  8, 2, IT, 1); \
        else if (FM == 2 && FN == 2) r = BAR ? run(tC<2, 2, 8, true>,  8, 2, IT, 1) : run(tC<2, 2, 8, false>,  8, 2, IT, 1); \
        else if (FM == 2 && FN == 4) r = BAR ? run(tC<2, 4, 8, true>,  8, 2, IT, 1) : run(tC<2, 4, 8, false>,  8, 2, IT, 1); \
        else if (FM == 2 && FN == 8) r = BAR ? run(tC<2, 8, 8, true>,  8, 2, IT, 1) : run(tC<2, 8, 8, false>,  8, 2, IT, 1); \
        else                         r = BAR ? run(tC<4, 4, 8, true>,  8, 2, IT, 1) : run(tC<4, 4, 8, false>,  8, 2, IT, 1); \
        r.units *= (long long)FM * FN;                                                                     \
        pr_matrix(tag, r.units, r.ms);                                                                     \
        std::printf("       LDS: %.0f B/WMMA -> ", 2.0 * (FM + FN) * 512.0 / (FM * FN));                   \
        pr_lds("", (long long)(g_mp * 2) * 8 * IT * 2 * (FM + FN), r.ms);                                  \
    }
    TC(1, 1, true) TC(1, 4, true) TC(2, 2, true) TC(2, 4, true) TC(2, 8, true) TC(4, 4, true)
    TC(1, 4, false) TC(2, 4, false) TC(2, 8, false)
#undef TC
    std::printf("\n--- T-C8: int8 fragments (1 b128 per fragment) -> iu8 WMMA ---\n");
    r = run(tC8<2, 4, 8>, 8, 2, IT, 8); r.units *= 8; pr_matrix("int8 FM=2 FN=4 tiles=8", r.units, r.ms);
    pr_lds("   LDS int8", (long long)(g_mp * 2) * 8 * IT * (2 + 4), r.ms);
    return 0;
}
