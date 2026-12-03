#pragma once

// Step 8A: Native RDNA3 DSpark MTP drafter for Inkling-2-Mini.
//
// Ports the reference DSpark drafter (ingine_ref/native/src/model/drafter.cpp +
// kernels/draft/*) to this engine's data structures:
//
//  * mtp.safetensors (54 BF16 tensors) parsed by a tiny header-only reader;
//  * the 3 draft layers' qkv / wo / gate_up / down / k|v_ctx projections repacked
//    on the GPU into this engine's 16-byte-aligned SoA Q8_0 layout (~278 MiB,
//    half the BF16 bytes) and driven by one m-row (<= 8) SoA Q8 GEMV that reads
//    every weight once for the whole drafted block;
//  * the shortlist head = `short_K_` ranked/special token rows of the target's
//    lm_head (SoA Q8_0 gather) + up to CONTEXT_ROWS dynamic context tokens,
//    plus fold_w/fold_b (the Markov head's hidden_out folded into the
//    unembedding) computed in FP64 on the GPU;
//  * draft context caches: layers 0 and 2 keep a BF16 sliding window
//    (WINDOW = 1024) + the 8 block rows, layer 1 a Q8_0 ring of
//    ctx = min(max_ctx, 65536) slots (exact same per-32-element format as the
//    engine's KV cache);
//  * exact DSpark math: NeoX RoPE (theta 1e6), RMSNorm eps 1e-6, the BF16
//    rounding points, bidirectional 8-row block attention, the GRU-like Markov
//    cell and the softcapped (30 * tanh(x/30)) candidate logits.
//
// Only *draft quality* depends on this module — the target verify is what makes
// generation exact — so the projections use Q8_0 weights (the reference uses
// FP8 rows), which keeps drafts well inside the reference's acceptance band.

#include "inkling_engine.h"
#include "dspark_mtp_kernels.h"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace inkling {

struct DSparkDraft {
    const int32_t * tokens = nullptr;  // device [GAMMA]: drafted tokens
    const float   * conf   = nullptr;  // device [GAMMA]: max softmax probability per step
};

class DSparkDrafter {
public:
    static constexpr int BLOCK     = 8;      // drafted block: anchor + 7 mask rows
    static constexpr int GAMMA     = BLOCK - 1;
    static constexpr int WINDOW    = 1024;   // local layers' context ring
    static constexpr int DRAFT_CTX = 65536;  // global layer's maximum ring slots
    static constexpr int DEFAULT_DRAFT_CTX = 8192; // Step 8D: fast 256k drafting (1.2 ms vs 3.6 ms)
    static constexpr int RANK      = 256;    // Markov head state width
    static constexpr int MAX_CTX_ROWS = 16384;
    static constexpr int MAX_SLOTS = DSG_MAX_SLOTS;

    DSparkDrafter() = default;
    ~DSparkDrafter();

    // Conservative VRAM estimate (bytes) for budget reservation in apply_vram_profile.
    static size_t estimate_vram_bytes(int n_slots = 1, int draft_ctx_cap = DEFAULT_DRAFT_CTX);

    // mtp_path: models/mtp.safetensors.  `w` supplies the target's tok_embd /
    // tok_norm (draft input embedding) and lm_head (shortlist head + fold), and
    // must outlive the drafter.  max_ctx and draft_ctx_cap bound the global ring.
    // Allocates per-slot context KV rings for `n_slots` (clamped to 1..MAX_SLOTS).
    bool init(const std::string & mtp_path, const ModelWeights & w, int max_ctx,
              int vocab, hipStream_t stream, int draft_ctx_cap = DEFAULT_DRAFT_CTX,
              int n_slots = 1);

    // Empty draft context across all slots (rings invalidated, lengths 0, no context tokens).
    void reset();
    // Empty draft context for a single slot (clears dynamic shortlist only when all slots are empty).
    void reset_slot(int slot);
    // Rewind a single slot's draft context to `new_len` (invalidates local ctx_pos >= new_len).
    void rewind_slot(int slot, int new_len);

    // Committed target rows: taps bf16 [*, 4, N_EMBD] on the device at row offset
    // `row_off..row_off+n-1` become draft context for `slot` at positions start..start+n-1.
    // Single static commit graph serves ALL slots and ALL row_off with 0 recaptures!
    void commit(const uint16_t * d_feats, int n, int start);
    void commit_slot(int slot, const uint16_t * d_feats, int n, int start, int row_off = 0);
    // Batched multi-slot commit: commits `n_rows` rows (chunked in <= 8) from `d_feats`
    // where row j reads `src_rows ? src_rows[j] : j` and writes into `slots[j]` at `pos[j]`,
    // updating f_rnn_[slots[j]] whenever bit j of `rnn_mask` is set.
    void commit_batch(const uint16_t * d_feats, int n_rows, const int * slots,
                      const int * pos, const int * src_rows = nullptr,
                      uint32_t rnn_mask = 0);

    // Context tokens join the shared union shortlist head (up to MAX_CTX_ROWS until all slots reset).
    // Stream-ordered; `ids` is a host array of n token ids.
    void note_tokens(const int32_t * ids, int n);

    // Drafts for positions P+1..P+7 after the anchor token at P (greedy).
    DSparkDraft draft(int32_t anchor, int P);
    DSparkDraft draft_slot(int slot, int32_t anchor, int P, int out_buf = 0);

    // Unified batched multi-slot draft: drafts `n_active` (1..n_slots_) active slots
    // in parallel, streaming all 3 draft layers' weights + shortlist head ONCE.
    bool draft_nslot(int n_active, const int * slots,
                     const int32_t * anchors, const int * pos,
                     DSparkDraft * outs);

    int num_slots() const { return n_slots_; }
    int length() const { return slot_length_[0]; }
    int slot_length(int slot) const { return (slot >= 0 && slot < n_slots_) ? slot_length_[slot] : 0; }
    int ctx() const { return ctx_; }
    int vocab() const { return vocab_; }
    size_t vram_bytes() const { return vram_bytes_; }
    int short_rows() const { return short_K_ + short_E_; }
    int commit_graph_captures() const { return commit_graph_captures_; }
    int draft_graph_captures() const { return draft_graph_captures_; }

    // Host-RAM snapshot of mutable per-slot drafter state at a prompt boundary (0 extra VRAM).
    struct Checkpoint {
        int length = 0;
        int ctx = 0;
        int short_E = 0;
        std::vector<int32_t>  short_extra;
        std::vector<uint8_t>  layers_blob;
        std::vector<uint16_t> f_rnn;
    };
    bool save_checkpoint(Checkpoint & out) const;
    bool restore_checkpoint(const Checkpoint & ckpt);
    bool save_slot_checkpoint(int slot, Checkpoint & out) const;
    bool restore_slot_checkpoint(int slot, const Checkpoint & ckpt);

private:
    struct Layer {
        const uint16_t * in_norm = nullptr;
        const uint16_t * post_norm = nullptr;
        const uint16_t * ctx_norm = nullptr;
        const uint16_t * q_norm = nullptr;
        const uint16_t * k_norm = nullptr;
        const uint16_t * k_norm_ctx = nullptr;
        SoaQ8Matrix qkv;      // [5120, 2304]
        SoaQ8Matrix wo;       // [2304, 3072]
        SoaQ8Matrix gate_up;  // [18432, 2304]
        SoaQ8Matrix w_down;   // [2304, 9216]
        SoaQ8Matrix wkv_ctx;  // [2048, 2304] = k_proj_ctx | v_proj_ctx
        DSparkLayerCtxPtrs ctx_ptrs{}; // per-slot KV ring pointers (0..n_slots_-1)
        bool local = true;
    };

    void run_commit_piece(int slot, const uint16_t * feats, int n, int start, bool last,
                          const DSparkDraftParams * dp);
    void run_commit_batch_piece(const uint16_t * feats, const DSparkBatchCommitParams * bcp);
    void run_draft_nslot_body(int n_active, DSparkDraftNParams val, int nkeys_cap,
                              const DSparkDraftNParams * dpn);
    void capture_draft_nslot_graphs(int n_active);
    void set_context_rows(int rows);

    const ModelWeights * w_ = nullptr;
    hipStream_t stream_ = nullptr;
    int ctx_ = 0;
    int vocab_ = 0;
    int inter_ = 0;          // 9216
    int n_slots_ = 1;
    int slot_length_[MAX_SLOTS] = {};
    size_t vram_bytes_ = 0;
    std::vector<void *> allocs_;

    Layer layers_[3];
    const uint16_t * alpha_ = nullptr;     // [4, 4] bf16 softmax(fuse_weight)
    const uint16_t * final_norm_ = nullptr;
    const uint16_t * mask_embed_ = nullptr;
    const uint16_t * f_norm_ = nullptr;
    const uint16_t * w1_ = nullptr;        // markov_w1 [V, 256]
    const uint16_t * rnn_w_ = nullptr;     // [768, 5120]
    const uint16_t * rnn_b_ = nullptr;     // [768]
    uint16_t * fold_w_ = nullptr;          // [V, 256]
    uint16_t * fold_b_ = nullptr;          // [V]

    // Shared union shortlist head: rows [0, short_K_) = ranked tokens + specials (ascending
    // ids), then dynamic context tokens across active slots.
    SoaQ8Matrix short_head_;
    int32_t * short_map_ = nullptr;
    int32_t * short_ids_ = nullptr;        // staging of ids to gather
    int short_K_ = 0;
    int short_E_ = 0;
    std::vector<uint8_t>  short_in_;       // host: token has a row
    std::vector<int32_t>  short_extra_;    // host: context tokens, in row order
    std::vector<int32_t>  short_base_list_; // host: the short_K_ static token ids

    // per-call scratch sized for up to n_slots_ concurrent slots
    uint16_t * res_ = nullptr;      // [n_slots_ * BLOCK, H]
    uint16_t * xn_ = nullptr;       // [n_slots_ * BLOCK, H]
    uint16_t * h_pred_ = nullptr;   // [n_slots_ * GAMMA, H] (gathered pred rows for n_active >= 2)
    uint16_t * q_ = nullptr;        // [n_slots_ * BLOCK, 24, 128]
    uint16_t * attn_o_ = nullptr;   // [n_slots_ * BLOCK, 3072]
    float    * delta_ = nullptr;    // [n_slots_ * BLOCK, H]
    uint16_t * act_ = nullptr;      // [n_slots_ * BLOCK, inter]
    float    * qkv_out_ = nullptr;  // [n_slots_ * BLOCK, 5120]
    float    * gu_out_ = nullptr;   // [n_slots_ * BLOCK, 2*inter]
    uint16_t * f_rnn_ = nullptr;    // [n_slots_, H] (persistent per-slot Markov feature state)
    uint16_t * xin_ = nullptr;      // [BLOCK, H] bf16 (commit mix)
    float    * kv_commit_ = nullptr;// [BLOCK, 2048]
    float    * base_ = nullptr;     // [n_slots_ * GAMMA, short rows]
    float    * cand_val_ = nullptr; // [n_slots_ * GAMMA, 1024]
    int32_t  * cand_idx_ = nullptr; // [n_slots_ * GAMMA, 1024]
    float    * cand_logits_ = nullptr; // [n_slots_ * GAMMA, 1024]
    uint16_t * state_ = nullptr;    // [n_slots_ * (GAMMA+1), RANK]
    uint16_t * latent_ = nullptr;   // [n_slots_, RANK]
    uint64_t * picks_ = nullptr;    // [n_slots_ * GAMMA]
    float    * part_ = nullptr;     // [n_slots_ * GAMMA, 768]
    float    * attn_ws_ = nullptr;  // [n_slots_, split-K attention partials]
    float    * topk_ws_ = nullptr;  // radix-select workspace
    int32_t  * tokens_ = nullptr;   // [MAX_SLOTS * GAMMA]
    float    * conf_ = nullptr;     // [MAX_SLOTS * GAMMA]

    // Static HIP graphs:
    //  - 1 single commit_graph_exec_ serving ALL slots & ALL row_off (0 recaptures)
    //  - 1 single commit_batch_graph_exec_ serving multi-slot batched commits
    //  - bucketed draft_nslot_execs_[n_active][bucket_idx] for n_active = 1..n_slots_
    DSparkDraftParams       * d_dp_  = nullptr;
    DSparkDraftNParams      * d_dpn_ = nullptr;
    DSparkBatchCommitParams * d_bcp_ = nullptr;
    const uint16_t          * d_taps_base_ = nullptr;
    const uint16_t          * d_batch_taps_base_ = nullptr;
    std::vector<int>            draft_buckets_;
    std::vector<hipGraphExec_t> draft_nslot_execs_[MAX_SLOTS + 1];
    hipGraphExec_t              commit_graph_exec_ = nullptr;
    hipGraphExec_t              commit_batch_graph_exec_ = nullptr;
    int                         commit_graph_captures_ = 0;
    int                         draft_graph_captures_  = 0;

    // lightweight per-call statistics (printed by the CLI)
    struct {
        double commit_ms = 0.0;
        double draft_ms = 0.0;
    } stats_;
public:
    // Selftest: differential check of the m-row SoA Q8 GEMV against the engine's
    // single-row GEMV on the same matrix (returns the max |difference|).
    double debug_gemv_check();
    double debug_shortlist_check();
    const int32_t * debug_cand_idx() const { return cand_idx_; }
    const float * debug_cand_val() const { return cand_val_; }
    void debug_base_copy(float * host_out) const;

    const void * stats() const { return &stats_; }
    double last_draft_ms() const { return stats_.draft_ms; }
    double last_commit_ms() const { return stats_.commit_ms; }
};

} // namespace inkling
