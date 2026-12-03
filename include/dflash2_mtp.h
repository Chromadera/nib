#pragma once

// Native RDNA3/RDNA4 DFlash 2 speculative drafter for Inkling-2-Mini
// (`incoai/Inkling-2-Mini-DFlash2`), plus a unified SpecDrafter facade that
// auto-detects DFlash 2 vs DSpark from the safetensors header behind `--mtp`.
//
// Architecture (verified from incoai/Inkling-2-Mini-DFlash2):
//  * 4 target hidden taps [5, 23, 41, 48] (identical to InklingEngine::d_taps_)
//    concatenated [n, 9216] -> fc [2304, 9216] -> hidden_norm [2304];
//  * 5-layer Qwen3-style draft decoder (hidden=2304, inter=6912, 32 Q heads,
//    8 KV heads, head_dim=128, NeoX RoPE theta=10000, RMSNorm eps=1e-6);
//  * all 5 layers use sliding_window=2048 BF16 context KV rings + 8-row
//    bidirectional block attention (is_causal=false) -> O(1) VRAM (~42 MiB KV)
//    and O(1) draft latency at any context up to 256k+;
//  * 2-tap grouped dynamic depthwise convolutions (kernel=2, group_size=16,
//    num_groups=144) wrapping both attention and MLP sublayers;
//  * full-vocabulary target lm_head projection (VOCAB_UNPADDED=200058) via the
//    engine's existing fdot2 m-row SoA Q8_0 GEMV + exact 2-stage Top-16;
//  * low-rank bilinear Candidate Path Selector (rank=256, top_k=16) with
//    softcap=30*tanh(x/30) applied after correction (`after_correction`).
//
// All large projections and codebooks are repacked to 16-byte-aligned SoA Q8_0
// on GPU at load time (~550 MiB total steady-state VRAM; temporary staging freed).

#include "dspark_mtp.h"
#include "dflash2_mtp_kernels.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace inkling {

class DFlash2Drafter {
public:
    static constexpr int BLOCK       = 8;      // anchor + 7 mask rows
    static constexpr int GAMMA       = BLOCK - 1;
    static constexpr int N_LAYERS    = 5;
    static constexpr int N_HEAD_D    = 32;
    static constexpr int N_KV_HEAD_D = 8;
    static constexpr int Q_DIM_D     = N_HEAD_D * HEAD_DIM;     // 4096
    static constexpr int KV_DIM_D    = N_KV_HEAD_D * HEAD_DIM;  // 1024
    static constexpr int QKV_DIM_D   = Q_DIM_D + 2 * KV_DIM_D;  // 6144
    static constexpr int INTER_D     = 6912;
    static constexpr int WINDOW      = 2048;
    static constexpr int CONV_GROUPS = N_EMBD / 16;             // 144
    static constexpr int CONV_PROJ   = 2 * 2 * CONV_GROUPS;     // 576
    static constexpr int SEL_RANK    = 256;
    static constexpr int SEL_TOP_K   = 16;
    static constexpr int MASK_TOK_ID = 200056;
    static constexpr int MAX_SLOTS   = DF2_MAX_SLOTS;           // 8

    DFlash2Drafter() = default;
    ~DFlash2Drafter();

    // Auto-detection helper: returns true if `path` (file or directory containing
    // model.safetensors) is a DFlash 2 safetensors checkpoint.
    static bool is_dflash2_checkpoint(const std::string & path,
                                      std::string * resolved_safetensors = nullptr);

    // Accurate post-repack VRAM estimate for apply_vram_profile().
    static size_t estimate_vram_bytes(int n_slots = 1);

    bool init(const std::string & mtp_path, const ModelWeights & w, int max_ctx,
              int vocab, hipStream_t stream, int draft_ctx_cap = 0, int n_slots = 1);

    void reset();
    void reset_slot(int slot);
    void rewind_slot(int slot, int new_len);
    void commit(const uint16_t * d_feats, int n, int start);
    void commit_slot(int slot, const uint16_t * d_feats, int n, int start, int row_off = 0);
    // Batched multi-slot commit: commits `n_rows` rows (chunked in <= 8) from `d_feats`
    // where row j reads `src_rows ? src_rows[j] : j` and writes into `slots[j]` at `pos[j]`.
    // Streams fc_ + 5x qkv weights ONCE per <= 8 rows via a single static HIP graph!
    void commit_batch(const uint16_t * d_feats, int n_rows, const int * slots,
                      const int * pos, const int * src_rows = nullptr,
                      uint32_t rnn_mask = 0);
    void note_tokens(const int32_t * ids, int n) { (void)ids; (void)n; }
    DSparkDraft draft(int32_t anchor, int P);
    DSparkDraft draft_slot(int slot, int32_t anchor, int P, int out_buf = 0);
    bool draft_nslot(int n_active, const int * slots,
                     const int32_t * anchors, const int * pos,
                     DSparkDraft * outs);

    int num_slots() const { return n_slots_; }
    int length() const { return slot_length_[0]; }
    int slot_length(int slot) const {
        return (slot >= 0 && slot < n_slots_) ? slot_length_[slot] : 0;
    }
    int ctx() const { return WINDOW; }
    int vocab() const { return vocab_; }
    size_t vram_bytes() const { return vram_bytes_; }
    int short_rows() const { return vocab_; }
    int commit_graph_captures() const { return commit_graph_captures_; }
    int draft_graph_captures() const { return draft_graph_captures_; }

    struct Checkpoint {
        int length = 0;
        std::vector<uint8_t> layers_blob;
    };
    bool save_checkpoint(Checkpoint & out) const;
    bool restore_checkpoint(const Checkpoint & ckpt);
    bool save_slot_checkpoint(int slot, Checkpoint & out) const;
    bool restore_slot_checkpoint(int slot, const Checkpoint & ckpt);

    // Selftest / debug helpers
    double debug_gemv_check();
    double debug_shortlist_check() { return 0.0; }
    const int32_t * debug_cand_idx() const { return cand_idx_; }
    const float   * debug_cand_val() const { return cand_val_; }
    void debug_base_copy(float * host_out) const;

private:
    struct Layer {
        const uint16_t * in_norm        = nullptr; // [2304]
        const uint16_t * post_norm      = nullptr; // [2304]
        const uint16_t * q_norm         = nullptr; // [128]
        const uint16_t * k_norm         = nullptr; // [128]
        const uint16_t * attn_conv_base = nullptr; // [2, 2, 2304]
        const uint16_t * mlp_conv_base  = nullptr; // [2, 2, 2304]
        SoaQ8Matrix      attn_conv_proj;           // [576, 2304]
        SoaQ8Matrix      mlp_conv_proj;            // [576, 2304]
        SoaQ8Matrix      qkv;                      // [6144, 2304] (k,v at rows 4096..6143)
        SoaQ8Matrix      wo;                       // [2304, 4096]
        SoaQ8Matrix      gate_up;                  // [13824, 2304]
        SoaQ8Matrix      w_down;                   // [2304, 6912]
        DFlash2LayerCtxPtrs ctx_ptrs{};            // per-slot ring pointers for this layer
    };

    void run_commit_piece(int slot, const uint16_t * feats, int n, int start,
                          const DFlash2DraftParams * dp);
    void run_commit_batch_piece(const uint16_t * feats, const DFlash2BatchCommitParams * bcp);
    void run_draft_nslot_body(int n_active, DFlash2DraftNParams val,
                              const DFlash2DraftNParams * dpn);
    void capture_draft_nslot_graph(int n_active);

    const ModelWeights * w_      = nullptr;
    hipStream_t          stream_ = nullptr;
    int                  vocab_  = 0;
    int                  n_slots_ = 1;
    int                  slot_length_[MAX_SLOTS] = {};
    size_t               vram_bytes_ = 0;
    std::vector<void *>  allocs_;

    SoaQ8Matrix          fc_;                      // [2304, 9216]
    const uint16_t     * hidden_norm_ = nullptr;   // [2304]
    const uint16_t     * final_norm_  = nullptr;   // [2304]
    uint16_t           * mask_embed_  = nullptr;   // [2304] precomputed
    Layer                layers_[N_LAYERS];

    // Per-slot sliding-window KV rings: [slot][layer]
    uint16_t           * slot_k_ctx_[MAX_SLOTS][N_LAYERS]   = {};
    uint16_t           * slot_v_ctx_[MAX_SLOTS][N_LAYERS]   = {};
    int32_t            * slot_ctx_pos_[MAX_SLOTS][N_LAYERS] = {};

    SoaQ8Matrix          sel_hidden_proj_;         // [256, 2304]
    SoaQ8Matrix          sel_pred_cb_;             // [vocab_, 256]
    SoaQ8Matrix          sel_succ_cb_;             // [vocab_, 256]

    // Per-call scratch (sized for n_slots_ concurrent blocks)
    uint16_t * res_        = nullptr; // [n_slots_ * 8, 2304]
    uint16_t * xn_         = nullptr; // [n_slots_ * 8, 2304]
    uint16_t * xconv_      = nullptr; // [n_slots_ * 8, 2304]
    float    * conv_coeff_ = nullptr; // [n_slots_ * 8, 576]
    float    * qkv_out_    = nullptr; // [n_slots_ * 8, 6144]
    uint16_t * q_          = nullptr; // [n_slots_ * 8, 32, 128]
    uint16_t * attn_o_     = nullptr; // [n_slots_ * 8, 4096]
    float    * delta_      = nullptr; // [n_slots_ * 8, 2304]
    float    * gu_out_     = nullptr; // [n_slots_ * 8, 2 * 6912]
    uint16_t * act_        = nullptr; // [n_slots_ * 8, 6912]
    uint16_t * h_final_bf_ = nullptr; // [n_slots_ * 7, 2304]
    float    * h_final_f32_= nullptr; // [n_slots_ * 7, 2304]
    float    * logits_     = nullptr; // [n_slots_ * 7, vocab_]
    float    * sel_h_      = nullptr; // [n_slots_ * 7, 256]
    float    * topk_pv_    = nullptr; // [n_slots_ * 7 * 128 * 16]
    int32_t  * topk_pi_    = nullptr; // [n_slots_ * 7 * 128 * 16]
    float    * cand_val_   = nullptr; // [n_slots_ * 7, 16]
    int32_t  * cand_idx_   = nullptr; // [n_slots_ * 7, 16]
    int32_t  * tokens_     = nullptr; // [MAX_SLOTS, 7]
    float    * conf_       = nullptr; // [MAX_SLOTS, 7]
    float    * attn_ws_    = nullptr; // [n_slots_] split-K attention partials
    float    * ctx_proj_   = nullptr; // [8, 2304] commit fc output
    uint16_t * ctx_h_      = nullptr; // [8, 2304] commit hidden_norm output
    float    * kv_commit_  = nullptr; // [8, 2048] commit k|v output

    // Static HIP graphs:
    //  - 1 single commit_graph_exec_ serving ALL slots and ALL row_off offsets (0 recaptures)
    //  - 1 single commit_batch_graph_exec_ serving multi-slot batched commits (decode_batch / verify_nslot)
    //  - 1 draft_nslot_graph_exec_[n_active] per active batch size 1..n_slots_
    DFlash2DraftParams       * d_dp_  = nullptr;
    DFlash2DraftNParams      * d_dpn_ = nullptr;
    DFlash2BatchCommitParams * d_bcp_ = nullptr;
    const uint16_t           * d_taps_base_ = nullptr;
    const uint16_t           * d_batch_taps_base_ = nullptr;
    hipGraphExec_t             commit_graph_exec_ = nullptr;
    hipGraphExec_t             commit_batch_graph_exec_ = nullptr;
    hipGraphExec_t             draft_nslot_graph_exec_[MAX_SLOTS + 1] = {};
    int                        commit_graph_captures_ = 0;
    int                        draft_graph_captures_  = 0;
};

// Unified speculative drafter facade: auto-detects DFlash 2 vs DSpark from the
// `--mtp` path and exposes unified multi-slot speculative drafting for BOTH.
class SpecDrafter {
public:
    enum Kind { NONE = 0, DSPARK = 1, DFLASH2 = 2 };
    static constexpr int MAX_SLOTS = DF2_MAX_SLOTS;

    struct Checkpoint {
        Kind kind = NONE;
        DSparkDrafter::Checkpoint  dspark;
        DFlash2Drafter::Checkpoint dflash2;
    };

    static size_t estimate_vram_bytes(const std::string & mtp_path, int n_slots = 1,
                                      int draft_ctx_cap = DSparkDrafter::DEFAULT_DRAFT_CTX);

    bool init(const std::string & mtp_path, const ModelWeights & w, int max_ctx,
              int vocab, hipStream_t stream,
              int draft_ctx_cap = DSparkDrafter::DEFAULT_DRAFT_CTX,
              int n_slots = 1);

    void reset();
    void reset_slot(int slot);
    void rewind_slot(int slot, int new_len);
    void commit(const uint16_t * d_feats, int n, int start);
    void commit_slot(int slot, const uint16_t * d_feats, int n, int start, int row_off = 0);
    void commit_batch(const uint16_t * d_feats, int n_rows, const int * slots,
                      const int * pos, const int * src_rows = nullptr,
                      uint32_t rnn_mask = 0);
    void note_tokens(const int32_t * ids, int n);
    DSparkDraft draft(int32_t anchor, int P);
    DSparkDraft draft_slot(int slot, int32_t anchor, int P, int out_buf = 0);
    bool draft_nslot(int n_active, const int * slots,
                     const int32_t * anchors, const int * pos,
                     DSparkDraft * outs);

    Kind kind() const { return kind_; }
    bool is_dflash2() const { return kind_ == DFLASH2; }
    bool is_dspark() const { return kind_ == DSPARK; }
    const char * kind_name() const {
        return kind_ == DFLASH2 ? "dflash2" : (kind_ == DSPARK ? "dspark" : "none");
    }
    bool supports_multi_slot() const { return (kind_ == DFLASH2 || kind_ == DSPARK) && num_slots() > 1; }
    int num_slots() const;
    int length() const;
    int slot_length(int slot) const;
    int ctx() const;
    int vocab() const;
    size_t vram_bytes() const;
    int short_rows() const;
    int cand_k() const { return kind_ == DFLASH2 ? DFlash2Drafter::SEL_TOP_K : 1024; }
    int commit_graph_captures() const;
    int draft_graph_captures() const;

    bool save_checkpoint(Checkpoint & out) const;
    bool restore_checkpoint(const Checkpoint & ckpt);
    bool save_slot_checkpoint(int slot, Checkpoint & out) const;
    bool restore_slot_checkpoint(int slot, const Checkpoint & ckpt);

    double debug_gemv_check();
    double debug_shortlist_check();
    const int32_t * debug_cand_idx() const;
    const float   * debug_cand_val() const;
    void debug_base_copy(float * host_out) const;

private:
    Kind kind_ = NONE;
    std::unique_ptr<DSparkDrafter>  dspark_;
    std::unique_ptr<DFlash2Drafter> dflash2_;
};

} // namespace inkling
