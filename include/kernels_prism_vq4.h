#pragma once

// ============================================================================
// PRISM v2 — VQ4-10b (2.625 bpw) & VQ4-12b (3.125 bpw) MoE Kernels for Nib
// ============================================================================
// Supports:
//   - AMD RDNA3 (gfx1100-1103), RDNA3.5 Strix Halo (gfx1150-1151), RDNA4 (gfx1200-1201)
//   - Zero-spill Wave32 persistent-LDS HIP decode/prefill kernels
//   - Zero-repack Hybrid VRAM-hot (GPU) + WB-DDR5-cold (CPU AVX-512/AVX2) MoE execution
//   - Exact Inkling-2 SITU activation + FWHT-128 incoherence rotation + ffn_post_conv epilogue
// ============================================================================

#include <cstddef>
#include <cstdint>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "nib_arch.h"

namespace inkling {

static constexpr uint32_t PRISM_VQ4_MAGIC_LEN = 8;
static constexpr int      PRISM_FWHT_BLK      = 128;
static constexpr int      PRISM_SCALE_BLK     = 128; // 32 groups of 4 -> 1 exact Wave32 iteration!
static constexpr int      PRISM_VQ4_10B_CW    = 512;
static constexpr int      PRISM_VQ4_12B_CW    = 2048;
static constexpr int      PRISM_VERIFY_MAX_M  = 8;   // Matches Nib VG_MOE_MAX_M (DSpark/DFlash2/slots)

struct PrismVQ4Matrix {
    int  n_exp        = 0;   // 128
    int  vram_experts = 0;   // 0..n_exp; experts [0..vram_experts) on GPU, [vram_experts..n_exp) on WB DDR5
    int  rows         = 0;   // 2304 (gate_up) or 2304 (down)
    int  K            = 0;   // 2304 (gate_up) or 1152 (down)
    bool is_12b       = false;

    // GPU VRAM pointers (allocated for vram_experts > 0; signs & cb always on GPU if vram_experts > 0)
    float    * d_signs   = nullptr; // [K]
    float    * d_cb      = nullptr; // [n_cw * 4]
    __half   * d_scales  = nullptr; // [vram_experts * rows * (K / 128)]
    uint8_t  * d_lo8     = nullptr; // [vram_experts * rows * (K / 4)]
    uint8_t  * d_hi      = nullptr; // [vram_experts * rows * (is_12b ? K/8 : K/16)]

    // Host WB-cached DDR5 pointers (64-byte aligned, allocated when vram_experts < n_exp)
    // Exact same Wave-Coalesced SoA binary layout — ZERO repacking!
    float    * h_signs   = nullptr; // [K]
    float    * h_cb      = nullptr; // [n_cw * 4]
    uint16_t * h_scales  = nullptr; // [cold_experts * rows * (K / 128)] (indexed by ex - vram_experts)
    uint8_t  * h_lo8     = nullptr; // [cold_experts * rows * (K / 4)]
    uint8_t  * h_hi      = nullptr; // [cold_experts * rows * (is_12b ? K/8 : K/16)]
};

// Shared scratch & pinned host/device activation mailbox for PRISM v2 (owned by ModelWeights)
struct PrismOverlayState {
    bool   enabled          = false;
    int    vram_experts     = 128;   // 128 = 100% VRAM (HIP-graph safe), <128 = Hybrid GPU+CPU
    int    cpu_threads      = 0;     // 0 = auto (min(16, omp_max))
    size_t vram_bytes       = 0;
    size_t host_ram_bytes   = 0;

    // GPU scratch (allocated once at load time, HIP-graph safe)
    float * d_x_rot         = nullptr; // [PRISM_VERIFY_MAX_M * N_EMBD] = 72 KiB
    float * d_gpu_partial   = nullptr; // [N_EMBD] = 9 KiB (used in hybrid mode)
    float * d_cpu_out_dev   = nullptr; // [N_EMBD] = 9 KiB (device alias or copy target for hybrid)

    // Pinned host activation mailbox (only ~20 KiB total — NEVER weight data!)
    float   * h_x_rot       = nullptr; // [N_EMBD]
    int32_t * h_topk_ids    = nullptr; // [TOP_K]
    float   * h_topk_w      = nullptr; // [TOP_K]
    float   * h_cpu_out     = nullptr; // [N_EMBD]

    // Runtime hybrid telemetry (hot vs cold expert hits)
    uint64_t stat_hot_hits    = 0;
    uint64_t stat_cold_misses = 0;
    uint64_t stat_layer_calls = 0;
};

struct ModelWeights;
struct MoePrefillScratch;

// Load PRISM v2 .prism_vq4 overlay for all 24 physical layers into ModelWeights.
// Returns true on success; throws std::runtime_error on malformed file.
bool load_prism_vq4_overlay(const char   * path,
                            int            vram_experts,
                            ModelWeights & weights,
                            hipStream_t    stream);

// Free all host WB-cached cold arrays, pinned mailbox, and scratch owned by PRISM overlay.
void free_prism_vq4_overlay(ModelWeights & weights);

// CPU AVX-512 / AVX2 L1-Tiled LUT-GEMV for cold experts (ex >= vram_experts).
// Computes full gate_up -> SITU -> FWHT-128 -> down weighted sum into out[N_EMBD].
// Returns number of cold experts computed.
int prism_cpu_moe_cold_experts(const PrismVQ4Matrix & gate_up,
                               const PrismVQ4Matrix & down,
                               const float          * x_rot_gu,
                               const int32_t        * topk_ids,
                               const float          * topk_w,
                               int                    n_cold_threads,
                               float                * out_embd);

// Single-token decode launcher (handles both 100% GPU VRAM [HIP-graph safe] and Hybrid GPU+CPU!)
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
                                 float                * ffn_raw = nullptr);

// Batched speculative verify & multi-slot decode launcher (m=2..8, 100% GPU VRAM, HIP-graph safe,
// bit-exact FP32 to single-token decode; uses Nib's launch_verify_moe_dedup tables + launch_verify_ffn_post).
void launch_verify_moe_prism_vq4(const PrismVQ4Matrix & gate_up,
                                 const PrismVQ4Matrix & down,
                                 PrismOverlayState    * state,
                                 const float          * x_norm,
                                 int                    xstride,
                                 const int32_t        * unique_exp,
                                 const uint32_t       * exp_tok_mask,
                                 const int32_t        * exp_tok_slot,
                                 const float          * exp_tok_w,
                                 const int32_t        * exp_tok_cnt,
                                 const int32_t        * exp_tok_list,
                                 const int32_t        * d_num_unique,
                                 int                    m,
                                 float                * act,
                                 float                * buf_slot,
                                 hipStream_t            stream);

// High-throughput RDNA3/3.5/4 FP16 WMMA grouped MoE prefill launcher (100% GPU VRAM).
void launch_moe_prism_vq4_prefill_wmma(const PrismVQ4Matrix & gate_up,
                                       const PrismVQ4Matrix & down,
                                       PrismOverlayState    * state,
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
                                       int                    scratch_cap = 512);

// Multi-token prefill / verify fallback launcher (used for Hybrid GPU+CPU mode).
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
                                  float                * ffn_raw = nullptr);

} // namespace inkling
