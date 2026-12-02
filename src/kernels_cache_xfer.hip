#include "cache_xfer.h"

namespace inkling {

namespace {

constexpr int XFER_THREADS = 256;
constexpr int XFER_BLOCKS_PER_DESC = 8;

__global__ void __launch_bounds__(XFER_THREADS)
cache_xfer_kernel(const CacheXferDesc * __restrict__ descs, uint8_t * __restrict__ stage, int to_stage) {
    const CacheXferDesc x = descs[blockIdx.y];
    uint8_t * devp = reinterpret_cast<uint8_t *>(x.dev);
    uint8_t * stp  = stage + x.stage_off;
    const uint8_t * src = to_stage ? devp : stp;
    uint8_t *       dst = to_stage ? stp : devp;
    const uint32_t stride = gridDim.x * blockDim.x;
    const uint32_t first  = blockIdx.x * blockDim.x + threadIdx.x;
    if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst) | (uintptr_t)x.bytes) & 15u) == 0) {
        const uint32_t n = x.bytes >> 4;
        const uint4 * s = reinterpret_cast<const uint4 *>(src);
        uint4 *       d = reinterpret_cast<uint4 *>(dst);
        for (uint32_t i = first; i < n; i += stride) d[i] = s[i];
    } else {
        const uint32_t n = x.bytes >> 2;
        const uint32_t * s = reinterpret_cast<const uint32_t *>(src);
        uint32_t *       d = reinterpret_cast<uint32_t *>(dst);
        for (uint32_t i = first; i < n; i += stride) d[i] = s[i];
    }
}

} // namespace

void launch_cache_xfer(const CacheXferDesc * d_descs, int n_descs, uint8_t * stage,
                       bool to_stage, hipStream_t stream) {
    if (n_descs <= 0) return;
    const dim3 grid(XFER_BLOCKS_PER_DESC, (unsigned)n_descs, 1);
    hipLaunchKernelGGL(cache_xfer_kernel, grid, dim3(XFER_THREADS), 0, stream,
                       d_descs, stage, to_stage ? 1 : 0);
}

} // namespace inkling
