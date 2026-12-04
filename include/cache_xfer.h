#pragma once
// Batched VRAM <-> staging copies for the host-RAM prompt cache.
//
// A slot's cache state is scattered over hundreds of small strided regions (per
// layer, plane and KV head).  Copying each with its own hipMemcpy costs ~20 us of
// per-call overhead, which dominated the transfer time.  Instead one kernel packs
// all the regions of a window into a contiguous VRAM staging buffer (or unpacks
// them from it), and a single large DMA moves the staging buffer to/from host.

#include <hip/hip_runtime.h>
#include <cstdint>

namespace inkling {

struct CacheXferDesc {
    uint64_t dev;        // device address of the region
    uint64_t stage_off;  // byte offset in the staging buffer
    uint32_t bytes;      // region size (multiple of 4)
    uint32_t pad;
};

// to_stage = true : stage[stage_off..] <- dev   (gather, before D2H)
// to_stage = false: dev <- stage[stage_off..]   (scatter, after H2D)
void launch_cache_xfer(const CacheXferDesc * d_descs, int n_descs, uint8_t * stage,
                       bool to_stage, hipStream_t stream);

} // namespace inkling
