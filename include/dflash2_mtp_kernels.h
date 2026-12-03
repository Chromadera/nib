#pragma once

// Native RDNA3/RDNA4 DFlash 2 speculative drafter kernel API
// (src/kernels_dflash2_mtp.hip).
// Every function is a raw-pointer stream-ordered launcher; none allocates or syncs.

#include "inkling_engine.h"

#include <cstdint>

namespace inkling {

static constexpr int DF2_MAX_SLOTS = 8;

// Per-call dynamic parameters for static HIP graph replay of DFlash 2 commit_slot().
// Includes `slot` and `row_off` so one single static commit graph serves ALL slots
// and ALL row offsets inside the engine's pinned d_taps_ buffer with 0 recaptures.
struct DFlash2DraftParams {
    int32_t anchor;   // unused in commit; kept for legacy single-slot helpers
    int32_t pos;      // commit(): start position
    int32_t ncommit;  // commit(): rows 1..8
    int32_t slot;     // commit(): target drafter slot 0..DF2_MAX_SLOTS-1
    int32_t row_off;  // commit(): row offset into d_taps_base_ (0..MAX_VERIFY_TOKENS-1)
    int32_t _pad[3];
};

// Per-call dynamic parameters for unified multi-slot commit_batch() (1..8 rows
// across arbitrary slots, positions, and source row offsets in d_taps_base_).
struct DFlash2BatchCommitParams {
    int32_t n_rows;                    // active rows 1..DF2_MAX_SLOTS
    int32_t _pad[3];
    int32_t slot[DF2_MAX_SLOTS];       // destination drafter KV ring slot for row r
    int32_t pos[DF2_MAX_SLOTS];        // destination token position for row r
    int32_t src_row[DF2_MAX_SLOTS];    // source row index in d_taps_base_ for row r
};

// Per-call dynamic parameters for unified multi-slot draft_nslot() (n_active = 1..DF2_MAX_SLOTS).
struct DFlash2DraftNParams {
    int32_t slot[DF2_MAX_SLOTS];    // drafter KV ring slot index for active item si
    int32_t anchor[DF2_MAX_SLOTS];  // anchor token id for active item si
    int32_t pos[DF2_MAX_SLOTS];     // anchor position P for active item si
    int32_t out_buf[DF2_MAX_SLOTS]; // output buffer index (0..DF2_MAX_SLOTS-1) for tokens/conf
};

// By-value per-layer device pointers to all DF2_MAX_SLOTS KV rings.
// Passed into captured commit/draft graphs so kernels index directly by runtime slot id.
struct DFlash2LayerCtxPtrs {
    uint16_t * k[DF2_MAX_SLOTS];
    uint16_t * v[DF2_MAX_SLOTS];
    int32_t  * pos[DF2_MAX_SLOTS];
};

// Stream-ordered by-value uploads of dynamic parameter structs.
void launch_dflash2_set_params(DFlash2DraftParams * d_dp, DFlash2DraftParams val,
                               hipStream_t stream);
void launch_dflash2_set_params_n(DFlash2DraftNParams * d_dpn, DFlash2DraftNParams val,
                                 hipStream_t stream);
void launch_dflash2_set_batch_commit_params(DFlash2BatchCommitParams * d_bcp,
                                            DFlash2BatchCommitParams val,
                                            hipStream_t stream);

// ---- Load-time helpers -----------------------------------------------------
// BF16 [rows, K] -> 16-byte-aligned SoA Q8_0 (K must be a multiple of 32).
void launch_dflash2_repack_q8(const uint16_t * bf16, int rows, int K,
                              int8_t * qs, __half * d, hipStream_t stream);

// Precompute bf16(RMSNorm(dequant(tok_embd[mask_token_id]), tok_norm, 1e-6)) [2304].
void launch_dflash2_precompute_mask_embed(const SoaQ8Matrix & tok_embd,
                                          const float * tok_norm,
                                          int32_t mask_token_id,
                                          uint16_t * mask_embed_out,
                                          hipStream_t stream);

// ---- m-row SoA Q8_0 GEMV / WMMA GEMM ---------------------------------------
// y[r * ystride + row] = sum_k W[row_offset + row, k] * x[r * xstride + k].
// K must be a multiple of 256 (all DFlash 2 projections: 2304, 4096, 6912, 9216).
// mode 0 = static m (fdot2 GEMV for m <= 8, FP16 WMMA GEMM for m > 8);
// mode 2 = dynamic m from dp->ncommit (1..8, row_off = 0);
// mode 3 = dynamic m from dp->ncommit (1..8) reading x_bf16 + dp->row_off * xstride.
void launch_dflash2_gemv(const SoaQ8Matrix & W, int row_offset, int rows,
                         const uint16_t * x_bf16, int xstride,
                         int m, float * y, int ystride, hipStream_t stream,
                         const DFlash2DraftParams * dp = nullptr, int mode = 0);

// Batched multi-slot commit GEMV: reads m = bcp->n_rows (1..8) rows.
// When gather_src is true, row r reads x_bf16 + bcp->src_row[r] * xstride (for fc_);
// when false, row r reads contiguous x_bf16 + r * xstride (for per-layer qkv).
void launch_dflash2_gemv_batch_commit(const SoaQ8Matrix & W, int row_offset, int rows,
                                      const uint16_t * x_bf16, int xstride,
                                      float * y, int ystride,
                                      const DFlash2BatchCommitParams * bcp,
                                      bool gather_src, hipStream_t stream);

// ---- Commit (target taps -> draft sliding-window KV) -----------------------
// out[r] = bf16(RMSNorm(x[r], w, 1e-6)), x is f32 [n, 2304].
// mode 0 = static n; mode 1 = dynamic n from dp->ncommit.
void launch_dflash2_rmsnorm_f32_to_bf16(const float * x, int n, const uint16_t * w,
                                        uint16_t * out, hipStream_t stream,
                                        const DFlash2DraftParams * dp = nullptr,
                                        int mode = 0);

void launch_dflash2_rmsnorm_f32_to_bf16_batch(const float * x, const uint16_t * w,
                                              uint16_t * out,
                                              const DFlash2BatchCommitParams * bcp,
                                              hipStream_t stream);

// Store committed context K/V into BF16 sliding-window ring (WINDOW = 2048).
// kv is f32 [n, 2048] = (k[1024] | v[1024]); K gets head-RMSNorm + NeoX RoPE (theta=1e4).
// When dp != nullptr, selects ring via ctx_ptrs[dp->slot], n = dp->ncommit, start = dp->pos.
void launch_dflash2_ctx_kv_store(const float * kv, int n, int start, int slot,
                                 const uint16_t * k_norm,
                                 DFlash2LayerCtxPtrs ctx_ptrs,
                                 hipStream_t stream,
                                 const DFlash2DraftParams * dp = nullptr);

// Batched multi-slot context K/V store: row r in [0, bcp->n_rows) writes into
// ctx_ptrs[bcp->slot[r]] at position bcp->pos[r].
void launch_dflash2_ctx_kv_store_batch(const float * kv,
                                       const uint16_t * k_norm,
                                       DFlash2LayerCtxPtrs ctx_ptrs,
                                       const DFlash2BatchCommitParams * bcp,
                                       hipStream_t stream);

// Invalidate ctx_pos entries >= new_len (used by rewind_slot).
void launch_dflash2_rewind_ctx_pos(int32_t * ctx_pos, int new_len, hipStream_t stream);

// ---- Unified n-slot draft backbone (n_active = 1..DF2_MAX_SLOTS) -----------
// For each active item si in [0, n_active):
//   res[si*8 + 0] = bf16(RMSNorm(tok_embd[anchor[si]], tok_norm))
//   res[si*8 + 1..7] = mask_embed
//   xn[si*8 + r] = bf16(RMSNorm(res[si*8 + r], in_norm))
void launch_dflash2_embed_block_nslot(const SoaQ8Matrix & tok_embd, const float * tok_norm,
                                      const uint16_t * mask_embed, const uint16_t * in_norm,
                                      int n_active, DFlash2DraftNParams val,
                                      uint16_t * res, uint16_t * xn,
                                      hipStream_t stream,
                                      const DFlash2DraftNParams * dpn = nullptr);

// Dynamic 2-tap grouped depthwise convolution (input side = 0) over n_active independent 8-row blocks.
// Tap-1 checks r_local > 0 so slots NEVER bleed across the 8-row boundary.
void launch_dflash2_conv_in(const uint16_t * xn, const float * coeff,
                            const uint16_t * base_kernel, uint16_t * out,
                            hipStream_t stream, int n_active = 1);

// Fused dynamic 2-tap grouped depthwise convolution (output side = 1) + residual add + RMSNorm
// over n_active independent 8-row blocks.
void launch_dflash2_conv_out_add_rmsnorm(const float * sub_out, const float * coeff,
                                         const uint16_t * base_kernel, uint16_t * res,
                                         const uint16_t * norm_w, uint16_t * xn_out,
                                         hipStream_t stream, int n_active = 1);

// Final norm on prediction rows 1..7 of each active slot ->
// BF16 [n_active * 7, 2304] (selector hidden_proj) + FP32 [n_active * 7, 2304] (target lm_head).
void launch_dflash2_final_norm_pred(const uint16_t * res, const uint16_t * norm_w,
                                    uint16_t * h_bf16, float * h_f32, hipStream_t stream,
                                    int n_active = 1);

// Block Q/K/V prep for n_active slots: qkv f32 [n_active*8, 6144] ->
// q_out bf16 [n_active*8, 32, 128] (q_norm + RoPE theta=1e4 at pos[si]+r_local);
// k/v written to slots WINDOW..WINDOW+7 of ctx_ptrs.k[slot[si]] / ctx_ptrs.v[slot[si]].
void launch_dflash2_qkv_rope_nslot(const float * qkv, const uint16_t * q_norm,
                                   const uint16_t * k_norm, int n_active,
                                   DFlash2DraftNParams val, DFlash2LayerCtxPtrs ctx_ptrs,
                                   uint16_t * q_out, hipStream_t stream,
                                   const DFlash2DraftNParams * dpn = nullptr);

// Bidirectional block attention + sliding-window (2048) context attention for n_active slots.
// out: bf16 [n_active * 8, 4096].
void launch_dflash2_attention_nslot(const uint16_t * q, int n_active,
                                    DFlash2DraftNParams val, DFlash2LayerCtxPtrs ctx_ptrs,
                                    float * ws, uint16_t * out, hipStream_t stream,
                                    const DFlash2DraftNParams * dpn = nullptr);
int64_t dflash2_attention_ws_floats();

// out = bf16(silu(gate) * up), gu f32 [rows, 2*inter] -> out bf16 [rows, inter].
void launch_dflash2_silu_mul(const float * gu, int rows, int inter, uint16_t * out,
                             hipStream_t stream);

// ---- Full-vocab Top-16 & Bilinear Candidate Path Selector ------------------
// Exact Top-16 per row over logits f32 [n_rows, V] (V = VOCAB_UNPADDED = 200058).
// part_val / part_idx workspace: [n_rows * 128 * 16].
// Outputs: cand_val f32 [n_rows, 16], cand_idx int32 [n_rows, 16].
void launch_dflash2_topk16(const float * logits, int V,
                           float * part_val, int32_t * part_idx,
                           float * cand_val, int32_t * cand_idx,
                           hipStream_t stream, int n_rows = 7);
int64_t dflash2_topk16_part_elems();

// Greedy bilinear Candidate Path Selector (rank=256, top_k=16, softcap=30 after correction)
// for n_active slots (1 CTA per active slot). Writes slot si's output into
// tokens_out + out_buf[si]*7 and conf_out + out_buf[si]*7.
void launch_dflash2_selector_walk_nslot(const SoaQ8Matrix & pred_cb,
                                        const SoaQ8Matrix & succ_cb,
                                        const float * sel_h,
                                        const float * cand_val,
                                        const int32_t * cand_idx,
                                        int n_active,
                                        DFlash2DraftNParams val,
                                        int32_t * tokens_out,
                                        float * conf_out,
                                        hipStream_t stream,
                                        const DFlash2DraftNParams * dpn = nullptr);

} // namespace inkling
