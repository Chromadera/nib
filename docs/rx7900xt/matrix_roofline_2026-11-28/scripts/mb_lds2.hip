// mb_lds2.hip — clean LDS read/write bandwidth probe (no VALU contamination).
// Build: /opt/rocm/core/bin/hipcc --offload-arch=gfx1100 -O3 -std=c++17 mb_lds2.hip -o mb2
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#define CK(x) do { hipError_t e_=(x); if(e_!=hipSuccess){std::fprintf(stderr,"HIP %s @%d\n",hipGetErrorString(e_),__LINE__);std::exit(1);} } while(0)
typedef int4 v4i;
#define ROWS 256            // 256 x 128 B = 32 KB

// MODE 0: read fragments (2 v4i each) ; 1: write only ; 2: read+write 1:1
template <int FRAGS, int MODE, int WARPS>
static __global__ void __launch_bounds__(WARPS * 32) k(int * out, int iters) {
    __shared__ __align__(16) _Float16 sm[ROWS * 64];
    const int tid = threadIdx.x, lane = tid & 31, rlow = lane & 7;
    for (int i = tid; i < ROWS * 64; i += WARPS * 32) sm[i] = (_Float16)(i & 15);
    __syncthreads();
    int s = 0;
    for (int it = 0; it < iters; ++it) {
        const int kc = it & 3;
        const int row0 = (it * 8 + (tid >> 5) * 16) & (ROWS - 1);
#pragma unroll
        for (int f = 0; f < FRAGS; ++f) {
            v4i * p = reinterpret_cast<v4i *>(sm + (((row0 + f * 16) & (ROWS - 1)) << 6));
            if (MODE == 0) {
                const v4i a = p[(2 * kc + 0) ^ rlow];
                const v4i b = p[(2 * kc + 1) ^ rlow];
                s += a.x + b.y;
            } else if (MODE == 1) {
                p[(2 * kc + 0) ^ rlow] = make_int4(it, f, tid, kc);
            } else {
                const v4i a = p[(2 * kc + 0) ^ rlow];
                p[(2 * kc + 1) ^ rlow] = make_int4(it + a.x, f, tid, kc);
                s += a.z;
            }
        }
    }
    if (s == 1234567) out[tid] = s;
}

static double GHZ = 2.46; static int MP = 42;
template <typename K>
static void run(const char * tag, K kern, int warps, int bpc, int frags, int bytesPerFrag, int iters) {
    int * out; CK(hipMalloc(&out, 2048 * sizeof(int)));
    const int grid = MP * bpc;
    kern<<<grid, warps * 32>>>(out, 64);
    CK(hipGetLastError()); CK(hipDeviceSynchronize());
    hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    CK(hipEventRecord(a));
    const int reps = 3;
    for (int r = 0; r < reps; ++r) kern<<<grid, warps * 32>>>(out, iters);
    CK(hipEventRecord(b)); CK(hipDeviceSynchronize());
    float ms; CK(hipEventElapsedTime(&ms, a, b)); ms /= reps;
    const double fragsTotal = (double)grid * warps * iters * frags;
    const double bytes = fragsTotal * bytesPerFrag;
    std::printf("%-34s %8.2f ms  %9.1f GB/s total  %7.1f GB/s/MP  %6.1f B/clk/MP\n",
                tag, ms, bytes / (ms * 1e-3) / 1e9, bytes / (ms * 1e-3) / 1e9 / MP,
                bytes / (ms * 1e-3) / 1e9 / MP / (GHZ * 1e9));
    CK(hipEventDestroy(a)); CK(hipEventDestroy(b)); CK(hipFree(out));
}

int main(int argc, char ** argv) {
    GHZ = argc > 1 ? std::atof(argv[1]) : 2.46;
    hipDeviceProp_t p{}; CK(hipGetDeviceProperties(&p, 0)); MP = p.multiProcessorCount;
    const int IT = 300000;
    std::printf("MPs=%d clock=%.3f GHz  (fragment = 2 x ds_load_b128 = 1024 B/warp)\n\n", MP, GHZ);
    run("read  8 frags  8w  blk/MP=1", k<8, 0, 8>, 8, 1, 8, 1024, IT);
    run("read  8 frags  8w  blk/MP=2", k<8, 0, 8>, 8, 2, 8, 1024, IT);
    run("read  8 frags  8w  blk/MP=3", k<8, 0, 8>, 8, 3, 8, 1024, IT);
    run("read  8 frags  8w  blk/MP=4", k<8, 0, 8>, 8, 4, 8, 1024, IT);
    run("read  2 frags  8w  blk/MP=4", k<2, 0, 8>, 8, 4, 2, 1024, IT);
    run("read 16 frags  8w  blk/MP=2", k<16, 0, 8>, 8, 2, 16, 1024, IT);
    run("read  8 frags 16w  blk/MP=2", k<8, 0, 16>, 16, 2, 8, 1024, IT);
    run("read  8 frags 12w  blk/MP=2", k<8, 0, 12>, 12, 2, 8, 1024, IT);
    run("write 8 frags  8w  blk/MP=2", k<8, 1, 8>, 8, 2, 8, 512, IT);
    run("wr+rd 8 frags  8w  blk/MP=2", k<8, 2, 8>, 8, 2, 8, 1024, IT);
    return 0;
}
