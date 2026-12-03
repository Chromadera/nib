#pragma once

// Internal kernel API of the Step 8A DSpark MTP drafter (src/kernels_dspark_mtp.hip).
// Every function is a plain raw-pointer launcher on `stream`; none of them
// allocates or synchronises.

#include "inkling_engine.h"

#include <cstdint>

namespace inkling {

static constexpr int DSG_MAX_SLOTS = 8;

// ---- Step 8B + Multi-slot: per-call dynamic values for captured commit graph --
// Every kernel of commit_slot() reads dynamic scalars from this 32-byte device
// struct so ONE static hipGraphExec_t serves all slots, ncommit=1..8, and any
// source row_off with zero recaptures.
struct DSparkDraftParams {
    int32_t anchor;       // legacy / single-slot draft anchor token id
    int32_t pos;          // draft(): P (anchor position); commit_slot(): start position
    int32_t nkeys_global; // draft(): min(P + BLOCK, ctx_)
    int32_t head_rows;    // draft(): short_K_ + short_E_ (shortlist head rows)
    int32_t ncommit;      // commit_slot(): rows 1..8
    int32_t slot;         // commit_slot(): destination drafter slot (0..DSG_MAX_SLOTS-1)
    int32_t row_off;      // commit_slot(): source row offset in base taps buffer
    int32_t _pad;
};

// Per-call dynamic parameters for unified multi-slot commit_batch() (1..8 rows
// across arbitrary slots, positions, and source row offsets in d_taps_base_).
struct DSparkBatchCommitParams {
    int32_t  n_rows;                   // active rows 1..DSG_MAX_SLOTS
    uint32_t rnn_mask;                 // bit r set => update f_rnn_[slot[r]] from src_row[r]
    int32_t  _pad[2];
    int32_t  slot[DSG_MAX_SLOTS];      // destination drafter KV ring slot for row r
    int32_t  pos[DSG_MAX_SLOTS];       // destination token position for row r
    int32_t  src_row[DSG_MAX_SLOTS];   // source row index in d_taps_base_ for row r
};

// Per-call dynamic values for unified n_active-slot DSpark draft graphs (n_active = 1..DSG_MAX_SLOTS).
struct DSparkDraftNParams {
    int32_t slot[DSG_MAX_SLOTS];         // drafter slot id for batch index si
    int32_t anchor[DSG_MAX_SLOTS];       // anchor token id for batch index si
    int32_t pos[DSG_MAX_SLOTS];          // anchor position P for batch index si
    int32_t out_buf[DSG_MAX_SLOTS];      // output buffer slot index for batch index si
    int32_t nkeys_global[DSG_MAX_SLOTS]; // min(P + BLOCK, ctx_) for batch index si
    int32_t head_rows;                   // active shortlist rows (short_K_ + short_E_)
    int32_t _pad[3];
};

// Fixed per-layer table of per-slot context KV ring pointers (passed by value
// so commit_slot and draft_nslot graphs are completely slot-ID-agnostic).
struct DSparkLayerCtxPtrs {
    int8_t  * k[DSG_MAX_SLOTS];
    __half  * d[DSG_MAX_SLOTS];
    int8_t  * v[DSG_MAX_SLOTS];
    __half  * vd[DSG_MAX_SLOTS];
    int32_t * pos[DSG_MAX_SLOTS];
};

// Stream-ordered by-value uploads (zero host-buffer race when commit_slot()
// and draft_nslot() are queued back-to-back without a host sync).
void launch_dspark_set_params(DSparkDraftParams * d_dp, DSparkDraftParams val,
                              hipStream_t stream);
void launch_dspark_set_params_n(DSparkDraftNParams * d_dpn, DSparkDraftNParams val,
                                hipStream_t stream);
void launch_dspark_set_batch_commit_params(DSparkBatchCommitParams * d_bcp,
                                           DSparkBatchCommitParams val,
                                           hipStream_t stream);

// Rewind a local layer's ctx_pos ring for one slot: sets ctx_pos[i] = -1 where ctx_pos[i] >= new_len.
void launch_dspark_rewind_ctx_pos(int32_t * ctx_pos, int new_len, hipStream_t stream);

// ---- load time -------------------------------------------------------------
// BF16 [rows, K] -> this engine's SoA Q8_0 (d = amax/127, round to nearest).
void launch_dspark_repack_q8(const uint16_t * bf16, int rows, int K,
                             int8_t * qs, __half * d, hipStream_t stream);

// Gather n rows of `src` (SoA Q8_0) into dst rows [dst_row0, dst_row0+n) and
// set map[i] = ids[i].
void launch_dspark_gather_q8(const SoaQ8Matrix & src, const int32_t * ids, int n,
                             int8_t * dst_qs, __half * dst_d, int dst_row0,
                             int32_t * map, hipStream_t stream);

// fold_w = bf16(U @ hw), fold_b = bf16(U @ hb) computed in FP64; U = the
// lm_head rows dequantized to bf16(float(d) * float(qs)) (the engine's own Q8_0
// inverse of the SoA GEMV).
void launch_dspark_fold_head(const SoaQ8Matrix & lm, const uint16_t * hw,
                             const uint16_t * hb, int rows,
                             uint16_t * fold_w, uint16_t * fold_b, hipStream_t stream);

// ---- m-row SoA Q8 GEMV / WMMA ----------------------------------------------
// y[r * ystride + row] = sum_k W[row, k] * x[r * xstride + k].
// For m <= 8 uses the exact 8-row LDS-staged GEMV (0% solo regression);
// for m > 8 and x_bf16 uses launch_soa_q8_bf16_gemm_wmma.
void launch_dspark_gemv(const SoaQ8Matrix & W, const void * x_rows, int xstride,
                        bool x_bf16, int m, float * y, int ystride, hipStream_t stream,
                        const DSparkDraftParams * dp = nullptr, int mode = 0,
                        int rows_static = 0);

// Batched commit GEMV reading m = bcp->n_rows (1..8) contiguous BF16 rows from xin_.
void launch_dspark_gemv_batch_commit(const SoaQ8Matrix & W, const uint16_t * x_bf16,
                                     int xstride, float * y, int ystride,
                                     const DSparkBatchCommitParams * bcp,
                                     hipStream_t stream);

// Shortlist head GEMV/GEMM with optional device row-count limit `d_head_rows`
// (pointing to &d_dpn->head_rows inside captured graphs).
// m <= 8 -> exact fdot2-free LDS GEMV; m > 8 -> FP16 WMMA BF16 GEMM.
void launch_dspark_gemv_shortlist(const SoaQ8Matrix & W, const uint16_t * x_bf16,
                                  int xstride, int m, float * y, int ystride,
                                  int rows_static, const int32_t * d_head_rows,
                                  hipStream_t stream);

// Gather prediction rows (r_local = 1..7) from [n_active * 8, H] -> [n_active * 7, H].
void launch_dspark_gather_pred_rows(const uint16_t * xn, uint16_t * h_pred,
                                    int n_active, hipStream_t stream);

// ---- commit & draft block --------------------------------------------------
// out[r] = bf16(rms(sum_j feats[rsrc,j] * alpha[j]) * w), feats bf16 [*, 4, H].
// mode 0 = static `n` starting at feats;
// mode 1 = dp->ncommit rows starting at feats[dp->row_off];
// mode 2 = single row feats[dp->row_off + dp->ncommit - 1] written to out[dp->slot].
void launch_dspark_mix_rmsnorm(const uint16_t * feats, int n, const uint16_t * alpha,
                               const uint16_t * w, uint16_t * out, hipStream_t stream,
                               const DSparkDraftParams * dp = nullptr, int mode = 0);

// Batched multi-slot tap mix + RMSNorm:
//   rnn_update == false: out[r] = mix_norm(feats[bcp->src_row[r]]) for r < bcp->n_rows
//   rnn_update == true:  out[bcp->slot[r]] = mix_norm(feats[bcp->src_row[r]]) where bit r of bcp->rnn_mask is set
void launch_dspark_mix_rmsnorm_batch(const uint16_t * feats, const uint16_t * alpha,
                                     const uint16_t * w, uint16_t * out,
                                     const DSparkBatchCommitParams * bcp,
                                     bool rnn_update, hipStream_t stream);

// Unified multi-slot embed block: for each si in 0..n_active-1,
// res[si*8+0] = bf16(rms(embed[anchor[si]]) * embed_norm),
// res[si*8+1..7] = mask_embed, xn = bf16(rms(res) * in_norm); clears picks[si*7..si*7+6].
void launch_dspark_embed_block_nslot(const SoaQ8Matrix & tok_embd, const float * embed_norm,
                                     const uint16_t * mask_embed, const uint16_t * in_norm,
                                     int n_active, DSparkDraftNParams val,
                                     uint16_t * res, uint16_t * xn, uint64_t * picks,
                                     hipStream_t stream, const DSparkDraftNParams * dpn = nullptr);

// Commit of context keys/values for one slot (or dp->slot when dp != nullptr).
void launch_dspark_ctx_kv_store_slot(const float * kv, int n, int start, int size,
                                     const uint16_t * k_norm, bool local,
                                     int slot, DSparkLayerCtxPtrs ctx_ptrs,
                                     hipStream_t stream, const DSparkDraftParams * dp = nullptr);

// Batched multi-slot commit of context K/V: row r in [0, bcp->n_rows) writes into
// ctx_ptrs[bcp->slot[r]] at position bcp->pos[r].
void launch_dspark_ctx_kv_store_batch(const float * kv, int size,
                                      const uint16_t * k_norm, bool local,
                                      DSparkLayerCtxPtrs ctx_ptrs,
                                      const DSparkBatchCommitParams * bcp,
                                      hipStream_t stream);

// Unified multi-slot QKV + QK-norm + NeoX RoPE -> q_out [n_active*8, 24, 128]
// and block K/V into each active slot's cache.
void launch_dspark_qkv_rope_nslot(const float * qkv, const uint16_t * q_norm,
                                  const uint16_t * k_norm, int n_active,
                                  DSparkDraftNParams val, bool local, int size,
                                  DSparkLayerCtxPtrs ctx_ptrs, uint16_t * q_out,
                                  hipStream_t stream, const DSparkDraftNParams * dpn = nullptr);

// Unified multi-slot bidirectional 8-row block attention (n_active slots in parallel).
// ws_stride_per_slot = dspark_attention_ws_floats(nkeys_bucket).
void launch_dspark_attention_nslot(const uint16_t * q, int n_active,
                                   DSparkDraftNParams val, int nkeys_cap, bool local, int size,
                                   DSparkLayerCtxPtrs ctx_ptrs, float * ws,
                                   uint16_t * out, hipStream_t stream,
                                   const DSparkDraftNParams * dpn = nullptr,
                                   int n_chunks_static = 0, int chunk_static = 0);

int64_t dspark_attention_ws_floats(int nkeys);
int dspark_attention_chunks(int nkeys);
int dspark_attention_chunk_len(int nkeys);

// res = bf16(res + delta); xn = bf16(rms(res) * w).
void launch_dspark_add_rmsnorm(uint16_t * res, const float * delta, const uint16_t * w,
                               uint16_t * xn, int rows, hipStream_t stream);

// out = bf16(silu(gate) * up), gu f32 [rows, 2*inter].
void launch_dspark_silu_mul(const float * gu, int rows, int inter, uint16_t * out,
                            hipStream_t stream);

// fill
void launch_dspark_fill(float * x, int64_t n, float v, hipStream_t stream);

// ---- Markov head (unified n_active slots) ----------------------------------
// Top-1024 candidates per row of base f32 [rows, stride], reading active V from
// *d_head_rows if non-null else V.
void launch_dspark_topk_candidates(const float * base, int rows, int V,
                                   const int32_t * map, float * cand_val,
                                   int32_t * cand_idx, float * ws, hipStream_t stream,
                                   const int32_t * d_head_rows = nullptr, int stride = 0);

// Unified multi-slot Markov precomputation:
// For each si in 0..n_active-1, h_si = h + si*gamma*H, f_si = f_rnn + slot[si]*H,
// part_si = part + si*gamma*RNN_OUT.
void launch_dspark_markov_pre_nslot(const uint16_t * rnn_w, const uint16_t * h,
                                    const uint16_t * f_rnn, int n_active,
                                    DSparkDraftNParams val, int gamma, float * part,
                                    hipStream_t stream, const DSparkDraftNParams * dpn = nullptr);

// Step i's GRU-like cell across n_active slots -> state[si*(gamma+1) + i + 1], latent[si].
void launch_dspark_markov_step_nslot(int i, const uint16_t * rnn_w, const uint16_t * rnn_b,
                                     const uint16_t * w1, const float * part,
                                     const uint64_t * picks, const int32_t * cand_idx,
                                     int n_active, DSparkDraftNParams val,
                                     uint16_t * state, uint16_t * latent,
                                     hipStream_t stream, const DSparkDraftNParams * dpn = nullptr);

// Step i's candidate logits (softcap 30 * tanh(x / 30)) and greedy pick across n_active slots.
void launch_dspark_markov_logits_nslot(int i, const uint16_t * fold_w, const uint16_t * fold_b,
                                       const float * cand_val, const int32_t * cand_idx,
                                       const uint16_t * latent, int n_active, int gamma,
                                       float * cand_logits, uint64_t * picks, hipStream_t stream);

// Emits tokens[out_buf[si]*7 + i] and conf[out_buf[si]*7 + i] across n_active slots.
void launch_dspark_markov_finish_nslot(const int32_t * cand_idx, const float * cand_logits,
                                       const uint64_t * picks, int n_active,
                                       DSparkDraftNParams val, int32_t * tokens, float * conf,
                                       hipStream_t stream, const DSparkDraftNParams * dpn = nullptr);

} // namespace inkling
