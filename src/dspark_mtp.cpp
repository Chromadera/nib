// Step 8A: DSpark MTP drafter host side — safetensors loader (tiny JSON header
// parser), GPU weight repacking, shortlist head, draft-context commit and the
// greedy draft block.

#include "dspark_mtp.h"
#include "dspark_mtp_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "win_compat.h"

namespace inkling {
namespace {

// ---------------------------------------------------------------------------
// Minimal safetensors header reader: the JSON is a flat object of
//   "name": {"dtype": "BF16", "shape": [..], "data_offsets": [a, b]}
// ---------------------------------------------------------------------------
struct STTensor {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t a = 0, b = 0;
    uint64_t bytes() const { return b - a; }
};

struct STReader {
    std::string json;
    std::vector<STTensor> tensors;
    size_t pos = 0;

    void ws() {
        while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\n' || json[pos] == '\t' || json[pos] == '\r')) {
            ++pos;
        }
    }
    bool eat(char c) {
        ws();
        if (pos < json.size() && json[pos] == c) { ++pos; return true; }
        return false;
    }
    std::string str() {
        ws();
        if (pos >= json.size() || json[pos] != '"') throw std::runtime_error("mtp: expected string");
        ++pos;
        std::string out;
        while (pos < json.size() && json[pos] != '"') out.push_back(json[pos++]);
        if (pos >= json.size()) throw std::runtime_error("mtp: unterminated string");
        ++pos;
        return out;
    }
    int64_t num() {
        ws();
        bool neg = false;
        if (pos < json.size() && json[pos] == '-') { neg = true; ++pos; }
        int64_t v = 0;
        while (pos < json.size() && json[pos] >= '0' && json[pos] <= '9') v = v * 10 + (json[pos++] - '0');
        return neg ? -v : v;
    }
    std::vector<int64_t> iarray() {
        std::vector<int64_t> out;
        if (!eat('[')) throw std::runtime_error("mtp: expected array");
        ws();
        if (eat(']')) return out;
        for (;;) {
            out.push_back(num());
            ws();
            if (eat(']')) break;
            if (!eat(',')) throw std::runtime_error("mtp: expected , or ] in array");
        }
        return out;
    }
    void parse() {
        if (!eat('{')) throw std::runtime_error("mtp: header is not an object");
        ws();
        if (eat('}')) return;
        for (;;) {
            const std::string name = str();
            if (!eat(':')) throw std::runtime_error("mtp: expected :");
            if (!eat('{')) throw std::runtime_error("mtp: expected tensor object");
            if (name == "__metadata__") {
                // {"format": "pt", ...}: skip a flat object of string values
                ws();
                if (!eat('}')) {
                    for (;;) {
                        (void)str();
                        if (!eat(':')) throw std::runtime_error("mtp: expected : in metadata");
                        (void)str();
                        ws();
                        if (eat('}')) break;
                        if (!eat(',')) throw std::runtime_error("mtp: expected , in metadata");
                    }
                }
                ws();
                if (eat('}')) break;
                if (!eat(',')) throw std::runtime_error("mtp: expected , or } after metadata");
                continue;
            }
            STTensor t;
            t.name = name;
            ws();
            if (!eat('}')) {
                for (;;) {
                    const std::string key = str();
                    if (!eat(':')) throw std::runtime_error("mtp: expected : after key");
                    if (key == "dtype") t.dtype = str();
                    else if (key == "shape") t.shape = iarray();
                    else if (key == "data_offsets") {
                        std::vector<int64_t> v = iarray();
                        if (v.size() != 2) throw std::runtime_error("mtp: bad data_offsets");
                        t.a = (uint64_t)v[0];
                        t.b = (uint64_t)v[1];
                    } else {
                        throw std::runtime_error("mtp: unknown tensor key " + key);
                    }
                    ws();
                    if (eat('}')) break;
                    if (!eat(',')) throw std::runtime_error("mtp: expected , or }");
                }
            }
            tensors.push_back(std::move(t));
            ws();
            if (eat('}')) break;
            if (!eat(',')) throw std::runtime_error("mtp: expected , or } between tensors");
        }
    }
    const STTensor & at(const std::string & name) const {
        for (const auto & t : tensors) {
            if (t.name == name) return t;
        }
        throw std::runtime_error("mtp.safetensors: missing tensor " + name);
    }
};

struct MappedFile {
    const uint8_t * data = nullptr;
    size_t size = 0;
    void * base = nullptr;

    bool open(const std::string & path) {
        const int fd = nib_open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        nib_stat_t st;
        if (nib_fstat(fd, &st) != 0 || st.st_size <= 16) { nib_close(fd); return false; }
        size = (size_t)st.st_size;
        void * p = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        nib_close(fd);
        if (p == MAP_FAILED) return false;
        base = p;
        data = static_cast<const uint8_t *>(p);
        return true;
    }
    ~MappedFile() {
        if (base) munmap(base, size);
    }
};

// bf16 host helpers
inline float h_bf2f(uint16_t h) {
    const uint32_t u = (uint32_t)h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

} // namespace

DSparkDrafter::~DSparkDrafter() {
    for (int k = 0; k <= MAX_SLOTS; ++k) {
        for (hipGraphExec_t ex : draft_nslot_execs_[k]) {
            if (ex) (void)hipGraphExecDestroy(ex);
        }
        draft_nslot_execs_[k].clear();
    }
    if (commit_graph_exec_) {
        (void)hipGraphExecDestroy(commit_graph_exec_);
        commit_graph_exec_ = nullptr;
    }
    if (commit_batch_graph_exec_) {
        (void)hipGraphExecDestroy(commit_batch_graph_exec_);
        commit_batch_graph_exec_ = nullptr;
    }
    for (void * p : allocs_) {
        if (p) (void)hipFree(p);
    }
    allocs_.clear();
}

size_t DSparkDrafter::estimate_vram_bytes(int n_slots, int draft_ctx_cap) {
    const int ns = std::max(1, std::min(MAX_SLOTS, n_slots));
    const int ctx = std::max(BLOCK, std::min(DRAFT_CTX, draft_ctx_cap > 0 ? draft_ctx_cap : DEFAULT_DRAFT_CTX));
    // Base weights (3 layers SoA Q8 + BF16 staging + fold_w/fold_b + shortlist head + 1-slot ctx@8192)
    const size_t base_1slot = 1150ull * 1024ull * 1024ull;
    const size_t per_slot_local = 2ull * (2ull * (size_t)(WINDOW + BLOCK) * N_KV * 2ull + (size_t)WINDOW * 4ull);
    const size_t per_slot_global = (size_t)ctx * (2ull * N_KV + 2ull * N_HEAD_KV * 4ull * 2ull);
    const size_t per_slot_scratch = 8ull * 1024ull * 1024ull;
    const size_t extra_ctx_slot0 = (ctx > DEFAULT_DRAFT_CTX)
        ? (size_t)(ctx - DEFAULT_DRAFT_CTX) * (2ull * N_KV + 2ull * N_HEAD_KV * 4ull * 2ull)
        : 0ull;
    return base_1slot + extra_ctx_slot0 + (size_t)(ns - 1) * (per_slot_local + per_slot_global + per_slot_scratch);
}

static void * dsg_alloc(std::vector<void *> & allocs, size_t bytes, size_t & total, hipStream_t stream) {
    void * p = nullptr;
    const size_t b = (bytes + 255) & ~size_t(255);
    if (hipMalloc(&p, b) != hipSuccess) {
        throw std::runtime_error("DSparkDrafter: hipMalloc failed");
    }
    // hipMalloc'd VRAM is not guaranteed to be clean (issue #1).  Ordered on the
    // drafter (= engine) stream, never the legacy null stream.
    if (hipMemsetAsync(p, 0, b, stream) != hipSuccess) {
        (void)hipFree(p);
        throw std::runtime_error("DSparkDrafter: hipMemsetAsync failed");
    }
    allocs.push_back(p);
    total += b;
    return p;
}

bool DSparkDrafter::init(const std::string & mtp_path, const ModelWeights & w, int max_ctx,
                         int vocab, hipStream_t stream, int draft_ctx_cap, int n_slots) {
    w_ = &w;
    stream_ = stream;
    vocab_ = vocab;
    n_slots_ = std::max(1, std::min(MAX_SLOTS, n_slots));
    for (int s = 0; s < MAX_SLOTS; ++s) slot_length_[s] = 0;
    if (draft_ctx_cap <= 0 || draft_ctx_cap > DRAFT_CTX) draft_ctx_cap = DRAFT_CTX;
    ctx_ = std::max(BLOCK, std::min(max_ctx, draft_ctx_cap));

    MappedFile f;
    if (!f.open(mtp_path)) {
        std::fprintf(stderr, "[dspark] cannot open %s\n", mtp_path.c_str());
        return false;
    }
    uint64_t hlen = 0;
    std::memcpy(&hlen, f.data, 8);
    if (hlen > f.size - 8 || hlen < 2) {
        std::fprintf(stderr, "[dspark] bad safetensors header length\n");
        return false;
    }
    STReader hdr;
    hdr.json.assign(reinterpret_cast<const char *>(f.data + 8), (size_t)hlen);
    try {
        hdr.parse();
    } catch (const std::exception & e) {
        std::fprintf(stderr, "[dspark] safetensors header parse failed: %s\n", e.what());
        return false;
    }
    const uint8_t * data = f.data + 8 + hlen;
    auto src = [&](const std::string & name, std::initializer_list<int64_t> shape) -> const uint8_t * {
        const STTensor & t = hdr.at(name);
        if (t.dtype != "BF16") throw std::runtime_error("mtp: " + name + " is not BF16");
        if (!std::equal(t.shape.begin(), t.shape.end(), shape.begin(), shape.end())) {
            throw std::runtime_error("mtp: unexpected shape of " + name);
        }
        return data + t.a;
    };

    inter_ = (int)hdr.at("layers.0.mlp.gate_proj.weight").shape.at(0);
    const int64_t H = N_EMBD;

    try {
        // ---- alpha = bf16(softmax(fuse_weight, -1)) ------------------------
        {
            const uint8_t * fw = src("fuse_weight", {4, 4});
            const uint16_t * fwh = reinterpret_cast<const uint16_t *>(fw);
            uint16_t host[16];
            for (int r = 0; r < 4; ++r) {
                float m = -INFINITY;
                float fv[4];
                for (int c = 0; c < 4; ++c) { fv[c] = h_bf2f(fwh[r * 4 + c]); m = std::max(m, fv[c]); }
                float e[4], s = 0.0f;
                for (int c = 0; c < 4; ++c) s += (e[c] = std::exp(fv[c] - m));
                for (int c = 0; c < 4; ++c) {
                    const float v = e[c] / s;
                    uint32_t u;
                    std::memcpy(&u, &v, 4);
                    u += 0x7fffu + ((u >> 16) & 1u);
                    host[r * 4 + c] = (uint16_t)(u >> 16);
                }
            }
            uint16_t * d = static_cast<uint16_t *>(dsg_alloc(allocs_, sizeof(host), vram_bytes_, stream_));
            if (hipMemcpyAsync(d, host, sizeof(host), hipMemcpyHostToDevice, stream_) != hipSuccess) {
                throw std::runtime_error("mtp: alpha upload failed");
            }
            alpha_ = d;
        }

        // ---- one reusable BF16 staging buffer for the row-concatenations ----
        const size_t max_rows = (size_t)2 * inter_;
        uint16_t * stage = static_cast<uint16_t *>(dsg_alloc(allocs_, max_rows * H * 2, vram_bytes_, stream_));

        auto upload_bf16 = [&](const std::string & name, std::initializer_list<int64_t> shape) {
            const STTensor & t = hdr.at(name);
            if (t.dtype != "BF16") throw std::runtime_error("mtp: " + name + " is not BF16");
            const size_t bytes = (size_t)t.bytes();
            uint16_t * d = static_cast<uint16_t *>(dsg_alloc(allocs_, bytes, vram_bytes_, stream_));
            if (hipMemcpyAsync(d, data + t.a, bytes, hipMemcpyHostToDevice, stream_) != hipSuccess) {
                throw std::runtime_error("mtp: upload of " + name + " failed");
            }
            return d;
        };

        // rows of {name, nrows} concatenated along rows at `stage`, then repacked
        auto repack = [&](std::initializer_list<std::pair<const char *, int64_t>> parts, int64_t K,
                          SoaQ8Matrix & out) {
            int64_t rows = 0;
            for (const auto & [name, nr] : parts) {
                const uint8_t * s = src(name, {nr, K});
                if (hipMemcpyAsync(stage + rows * K, s, (size_t)(nr * K * 2),
                                   hipMemcpyHostToDevice, stream_) != hipSuccess) {
                    throw std::runtime_error(std::string("mtp: stage failed for ") + name);
                }
                rows += nr;
            }
            out.rows = (int)rows;
            out.K = (int)K;
            out.qs = static_cast<int8_t *>(dsg_alloc(allocs_, (size_t)rows * K, vram_bytes_, stream_));
            out.d  = static_cast<__half *>(dsg_alloc(allocs_, (size_t)rows * (K / 32) * 2, vram_bytes_, stream_));
            launch_dspark_repack_q8(stage, (int)rows, (int)K, out.qs, out.d, stream_);
        };

        std::string names[3][8];
        for (int l = 0; l < 3; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const std::string a = p + "self_attn.";
            Layer & L = layers_[l];
            L.local = (l != 1);
            L.in_norm     = upload_bf16(p + "input_layernorm.weight", {H});
            L.post_norm   = upload_bf16(p + "post_attention_layernorm.weight", {H});
            L.ctx_norm    = upload_bf16(p + "dflare_norm.weight", {H});
            L.q_norm      = upload_bf16(a + "q_norm.weight", {HEAD_DIM});
            L.k_norm      = upload_bf16(a + "k_norm.weight", {HEAD_DIM});
            L.k_norm_ctx  = upload_bf16(a + "k_norm_ctx.weight", {HEAD_DIM});
            names[l][0] = a + "q_proj.weight";
            names[l][1] = a + "k_proj.weight";
            names[l][2] = a + "v_proj.weight";
            names[l][3] = a + "o_proj.weight";
            names[l][4] = p + "mlp.gate_proj.weight";
            names[l][5] = p + "mlp.up_proj.weight";
            names[l][6] = p + "mlp.down_proj.weight";
            names[l][7] = a + "k_proj_ctx.weight";
            repack({{names[l][0].c_str(), N_Q}, {names[l][1].c_str(), N_KV}, {names[l][2].c_str(), N_KV}},
                   H, L.qkv);
            repack({{names[l][3].c_str(), H}}, N_Q, L.wo);
            repack({{names[l][4].c_str(), inter_}, {names[l][5].c_str(), inter_}}, H, L.gate_up);
            repack({{names[l][6].c_str(), H}}, inter_, L.w_down);
            names[l][1] = a + "k_proj_ctx.weight";
            names[l][2] = a + "v_proj_ctx.weight";
            repack({{names[l][1].c_str(), N_KV}, {names[l][2].c_str(), N_KV}}, H, L.wkv_ctx);
        }

        final_norm_ = upload_bf16("norm.weight", {H});
        mask_embed_ = upload_bf16("mask_embed", {H});
        f_norm_     = upload_bf16("markov_head.dflare_norm.weight", {H});
        rnn_w_      = upload_bf16("markov_head.rnn_proj.weight", {3 * RANK, 2 * RANK + 2 * H});
        rnn_b_      = upload_bf16("markov_head.rnn_proj.bias", {3 * RANK});
        w1_         = upload_bf16("markov_head.markov_w1.weight",
                                  {hdr.at("markov_head.markov_w1.weight").shape.at(0), RANK});
        const uint16_t * hw = upload_bf16("markov_head.hidden_out.weight", {H, RANK});
        const uint16_t * hb = upload_bf16("markov_head.hidden_out.bias", {H});

        // ---- fold_w / fold_b (FP64 on the GPU) -----------------------------
        fold_w_ = static_cast<uint16_t *>(dsg_alloc(allocs_, (size_t)vocab_ * RANK * 2, vram_bytes_, stream_));
        fold_b_ = static_cast<uint16_t *>(dsg_alloc(allocs_, (size_t)vocab_ * 2, vram_bytes_, stream_));
        launch_dspark_fold_head(w.lm_head, hw, hb, vocab_, fold_w_, fold_b_, stream_);
        if (std::getenv("INKLING_MTP_NO_FOLD") != nullptr) {
            (void)hipMemsetAsync(fold_b_, 0, (size_t)vocab_ * 2, stream_);
            (void)hipMemsetAsync(fold_w_, 0, (size_t)vocab_ * RANK * 2, stream_);
        }

        // ---- per-slot draft context caches (0..n_slots_-1) -----------------
        for (int l = 0; l < 3; ++l) {
            Layer & L = layers_[l];
            L.ctx_ptrs = DSparkLayerCtxPtrs{};
            for (int s = 0; s < n_slots_; ++s) {
                if (L.local) {
                    const size_t slots = (size_t)WINDOW + BLOCK;
                    L.ctx_ptrs.k[s]   = static_cast<int8_t *>(dsg_alloc(allocs_, slots * N_KV * 2, vram_bytes_, stream_));
                    L.ctx_ptrs.v[s]   = static_cast<int8_t *>(dsg_alloc(allocs_, slots * N_KV * 2, vram_bytes_, stream_));
                    L.ctx_ptrs.pos[s] = static_cast<int32_t *>(dsg_alloc(allocs_, (size_t)WINDOW * 4, vram_bytes_, stream_));
                } else {
                    const size_t slots = (size_t)ctx_;
                    L.ctx_ptrs.k[s]  = static_cast<int8_t *>(dsg_alloc(allocs_, slots * N_KV, vram_bytes_, stream_));
                    L.ctx_ptrs.d[s]  = static_cast<__half *>(dsg_alloc(allocs_, slots * N_HEAD_KV * 4 * 2, vram_bytes_, stream_));
                    L.ctx_ptrs.v[s]  = static_cast<int8_t *>(dsg_alloc(allocs_, slots * N_KV, vram_bytes_, stream_));
                    L.ctx_ptrs.vd[s] = static_cast<__half *>(dsg_alloc(allocs_, slots * N_HEAD_KV * 4 * 2, vram_bytes_, stream_));
                }
            }
        }

        // ---- shortlist head (shared union across slots) --------------------
        {
            std::vector<uint32_t> ranks;
            {
                std::vector<std::string> candidates;
                // Windows paths use backslashes; mtp_dir must derive from either.
                const size_t slash = mtp_path.find_last_of("/\\");
                const std::string mtp_dir = (slash == std::string::npos) ? std::string() : mtp_path.substr(0, slash + 1);
                candidates.push_back(mtp_dir + "draft_shortlist.bin");
                candidates.push_back("models/draft_shortlist.bin");

#ifdef _WIN32
                char exe_buf[4096];
                const DWORD exe_len = GetModuleFileNameA(nullptr, exe_buf,
                                                         (DWORD)sizeof(exe_buf) - 1);
                if (exe_len > 0) {
                    exe_buf[exe_len] = '\0';
                    const std::string exe_path(exe_buf);
                    const size_t eslash = exe_path.find_last_of("/\\");
#else
                char exe_buf[4096];
                const ssize_t exe_len = ::readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
                if (exe_len > 0) {
                    exe_buf[exe_len] = '\0';
                    const std::string exe_path(exe_buf);
                    const size_t eslash = exe_path.find_last_of('/');
#endif
                    if (eslash != std::string::npos) {
                        const std::string exe_dir = exe_path.substr(0, eslash + 1);
                        candidates.push_back(exe_dir + "draft_shortlist.bin");
                        candidates.push_back(exe_dir + "models/draft_shortlist.bin");
                        candidates.push_back(exe_dir + "../models/draft_shortlist.bin");
                        candidates.push_back(exe_dir + "../share/nib/draft_shortlist.bin");
                    }
                }

                FILE * fp = nullptr;
                for (const auto & cand : candidates) {
                    fp = std::fopen(cand.c_str(), "rb");
                    if (fp) break;
                }
                if (!fp) {
                    std::string msg = "mtp: cannot open draft_shortlist.bin (place it next to mtp.safetensors; searched:";
                    for (const auto & cand : candidates) msg += " " + cand;
                    msg += ")";
                    throw std::runtime_error(msg);
                }
                ranks.resize(65536);
                const size_t got = std::fread(ranks.data(), 4, ranks.size(), fp);
                std::fclose(fp);
                if (got != ranks.size()) throw std::runtime_error("mtp: short list is not 65536 entries");
            }
            short_in_.assign((size_t)vocab_, 0);
            std::vector<int32_t> list;
            int taken = 0;
            for (uint32_t t : ranks) {
                if (taken < 32768 && t < (uint32_t)vocab_ && !short_in_[t]) {
                    short_in_[t] = 1;
                    ++taken;
                }
            }
            for (int t = 199990; t < vocab_; ++t) short_in_[t] = 1; // <|unused|>, <|endoftext|>, added
            for (int t = 0; t < vocab_; ++t) {
                if (short_in_[t]) list.push_back(t);
            }
            short_K_ = (int)list.size();
            short_base_list_ = list;
            const int rows = short_K_ + MAX_CTX_ROWS;
            short_head_.rows = rows;
            short_head_.K = N_EMBD;
            short_head_.qs = static_cast<int8_t *>(dsg_alloc(allocs_, (size_t)rows * N_EMBD, vram_bytes_, stream_));
            short_head_.d  = static_cast<__half *>(dsg_alloc(allocs_, (size_t)rows * (N_EMBD / 32) * 2, vram_bytes_, stream_));
            short_map_ = static_cast<int32_t *>(dsg_alloc(allocs_, (size_t)rows * 4, vram_bytes_, stream_));
            short_ids_ = static_cast<int32_t *>(dsg_alloc(allocs_, (size_t)rows * 4, vram_bytes_, stream_));
            if (hipMemsetAsync(short_map_, 0, (size_t)rows * 4, stream_) != hipSuccess) {
                throw std::runtime_error("mtp: short map memset failed");
            }
            if (hipMemcpyAsync(short_ids_, list.data(), list.size() * 4, hipMemcpyHostToDevice, stream_) != hipSuccess) {
                throw std::runtime_error("mtp: short ids upload failed");
            }
            launch_dspark_gather_q8(w.lm_head, short_ids_, short_K_, short_head_.qs, short_head_.d,
                                    0, short_map_, stream_);
            base_ = static_cast<float *>(dsg_alloc(allocs_, (size_t)n_slots_ * GAMMA * rows * 4, vram_bytes_, stream_));
            launch_dspark_fill(base_, (int64_t)n_slots_ * GAMMA * rows, -INFINITY, stream_);
        }

        // ---- per-call scratch sized for n_slots_ ---------------------------
        auto raw = [&](size_t bytes) { return dsg_alloc(allocs_, bytes, vram_bytes_, stream_); };
        const size_t ns = (size_t)n_slots_;
        res_        = static_cast<uint16_t *>(raw(ns * BLOCK * H * 2));
        xn_         = static_cast<uint16_t *>(raw(ns * BLOCK * H * 2));
        h_pred_     = static_cast<uint16_t *>(raw(ns * GAMMA * H * 2));
        q_          = static_cast<uint16_t *>(raw(ns * BLOCK * N_Q * 2));
        attn_o_     = static_cast<uint16_t *>(raw(ns * BLOCK * N_Q * 2));
        delta_      = static_cast<float *>(raw(ns * BLOCK * H * 4));
        act_        = static_cast<uint16_t *>(raw(ns * BLOCK * inter_ * 2));
        qkv_out_    = static_cast<float *>(raw(ns * BLOCK * (N_Q + 2 * N_KV) * 4));
        gu_out_     = static_cast<float *>(raw(ns * BLOCK * 2 * inter_ * 4));
        f_rnn_      = static_cast<uint16_t *>(raw(ns * H * 2));
        xin_        = static_cast<uint16_t *>(raw((size_t)BLOCK * H * 2));
        kv_commit_  = static_cast<float *>(raw((size_t)BLOCK * 2 * N_KV * 4));
        cand_val_   = static_cast<float *>(raw(ns * GAMMA * 1024 * 4));
        cand_idx_   = static_cast<int32_t *>(raw(ns * GAMMA * 1024 * 4));
        cand_logits_= static_cast<float *>(raw(ns * GAMMA * 1024 * 4));
        state_      = static_cast<uint16_t *>(raw(ns * (GAMMA + 1) * RANK * 2));
        latent_     = static_cast<uint16_t *>(raw(ns * RANK * 2));
        picks_      = static_cast<uint64_t *>(raw(ns * GAMMA * 8));
        part_       = static_cast<float *>(raw(ns * GAMMA * 3 * RANK * 4));
        tokens_     = static_cast<int32_t *>(raw((size_t)MAX_SLOTS * GAMMA * 4));
        conf_       = static_cast<float *>(raw((size_t)MAX_SLOTS * GAMMA * 4));
        const int64_t ws_local = dspark_attention_ws_floats(WINDOW + BLOCK);
        const int64_t ws_global = dspark_attention_ws_floats(ctx_);
        attn_ws_    = static_cast<float *>(raw(ns * (size_t)std::max(ws_local, ws_global) * 4));
        topk_ws_    = static_cast<float *>(raw(256));

        d_dp_  = static_cast<DSparkDraftParams *>(dsg_alloc(allocs_, sizeof(DSparkDraftParams), vram_bytes_, stream_));
        d_dpn_ = static_cast<DSparkDraftNParams *>(dsg_alloc(allocs_, sizeof(DSparkDraftNParams), vram_bytes_, stream_));
        d_bcp_ = static_cast<DSparkBatchCommitParams *>(dsg_alloc(allocs_, sizeof(DSparkBatchCommitParams), vram_bytes_, stream_));
        if (hipStreamSynchronize(stream_) != hipSuccess) {
            throw std::runtime_error("mtp: init stream sync failed");
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "[dspark] init failed: %s\n", e.what());
        return false;
    }

    // Build global-layer nkeys bucket schedule (shared across n_active = 1..n_slots_)
    draft_buckets_.clear();
    {
        int nb = 1024;
        while (nb < ctx_) nb <<= 1;
        for (int b = 1024; b < nb; b <<= 1) draft_buckets_.push_back(std::min(b, ctx_));
        draft_buckets_.push_back(std::min(nb, ctx_));
        if (draft_buckets_.back() != ctx_) draft_buckets_.push_back(ctx_);
    }

    reset();
    if (hipStreamSynchronize(stream_) != hipSuccess) return false;
    if (std::getenv("INKLING_MTP_NO_GRAPH") == nullptr) {
        capture_draft_nslot_graphs(1);
    }
    std::printf("[dspark] drafter ready: layers=3 inter=%d ctx=%d slots=%d short_K=%d vocab=%d vram=%.0f MiB\n",
                inter_, ctx_, n_slots_, short_K_, vocab_, (double)vram_bytes_ / 1048576.0);
    std::fflush(stdout);
    return true;
}

void DSparkDrafter::reset() {
    for (int s = 0; s < n_slots_; ++s) {
        for (int l = 0; l < 3; ++l) {
            if (layers_[l].ctx_ptrs.pos[s]) {
                (void)hipMemsetAsync(layers_[l].ctx_ptrs.pos[s], 0xFF, (size_t)WINDOW * 4, stream_);
            }
        }
        slot_length_[s] = 0;
    }
    if (f_rnn_) {
        (void)hipMemsetAsync(f_rnn_, 0, (size_t)n_slots_ * N_EMBD * 2, stream_);
    }
    set_context_rows(0);
}

void DSparkDrafter::reset_slot(int slot) {
    if (slot < 0 || slot >= n_slots_) return;
    for (int l = 0; l < 3; ++l) {
        if (layers_[l].ctx_ptrs.pos[slot]) {
            (void)hipMemsetAsync(layers_[l].ctx_ptrs.pos[slot], 0xFF, (size_t)WINDOW * 4, stream_);
        }
    }
    if (f_rnn_) {
        (void)hipMemsetAsync(f_rnn_ + (size_t)slot * N_EMBD, 0, (size_t)N_EMBD * 2, stream_);
    }
    slot_length_[slot] = 0;
    bool any_active = false;
    for (int s = 0; s < n_slots_; ++s) {
        if (slot_length_[s] > 0) { any_active = true; break; }
    }
    if (!any_active) {
        set_context_rows(0);
    }
}

void DSparkDrafter::rewind_slot(int slot, int new_len) {
    if (slot < 0 || slot >= n_slots_) return;
    if (new_len <= 0) {
        reset_slot(slot);
        return;
    }
    if (new_len >= slot_length_[slot]) return;
    for (int l = 0; l < 3; ++l) {
        if (layers_[l].ctx_ptrs.pos[slot]) {
            launch_dspark_rewind_ctx_pos(layers_[l].ctx_ptrs.pos[slot], new_len, stream_);
        }
    }
    slot_length_[slot] = new_len;
}

void DSparkDrafter::set_context_rows(int rows) {
    if (rows >= short_E_) return;
    for (size_t i = (size_t)rows; i < short_extra_.size(); ++i) {
        short_in_[(size_t)short_extra_[i]] = 0;
    }
    short_extra_.resize((size_t)rows);
    short_E_ = rows;
    // the dropped rows' base logits back to -inf (the GEMV/GEMM only writes the rows in use)
    const int total_rows = n_slots_ * GAMMA;
    for (int i = 0; i < total_rows; ++i) {
        launch_dspark_fill(base_ + (size_t)i * short_head_.rows + short_K_ + rows,
                           MAX_CTX_ROWS - rows, -INFINITY, stream_);
    }
}

bool DSparkDrafter::save_slot_checkpoint(int slot, Checkpoint & out) const {
    if (slot < 0 || slot >= n_slots_) return false;
    if (slot_length_[slot] <= 0 || ctx_ <= 0 || f_rnn_ == nullptr) return false;

    size_t total_bytes = 0;
    for (int l = 0; l < 3; ++l) {
        const Layer & L = layers_[l];
        if (L.local) {
            const size_t slots = (size_t)WINDOW + BLOCK;
            total_bytes += 2 * slots * N_KV * 2 + (size_t)WINDOW * 4;
        } else {
            const size_t slots = (size_t)ctx_;
            total_bytes += 2 * slots * N_KV + 2 * slots * N_HEAD_KV * 4 * 2;
        }
    }
    out.layers_blob.resize(total_bytes);
    out.f_rnn.resize((size_t)N_EMBD);

    size_t off = 0;
    for (int l = 0; l < 3; ++l) {
        const Layer & L = layers_[l];
        if (L.local) {
            const size_t kv_bytes = ((size_t)WINDOW + BLOCK) * N_KV * 2;
            const size_t pos_bytes = (size_t)WINDOW * 4;
            if (hipMemcpyAsync(out.layers_blob.data() + off, L.ctx_ptrs.k[slot], kv_bytes, hipMemcpyDeviceToHost, stream_) != hipSuccess) return false;
            off += kv_bytes;
            if (hipMemcpyAsync(out.layers_blob.data() + off, L.ctx_ptrs.v[slot], kv_bytes, hipMemcpyDeviceToHost, stream_) != hipSuccess) return false;
            off += kv_bytes;
            if (hipMemcpyAsync(out.layers_blob.data() + off, L.ctx_ptrs.pos[slot], pos_bytes, hipMemcpyDeviceToHost, stream_) != hipSuccess) return false;
            off += pos_bytes;
        } else {
            const size_t kv_bytes = (size_t)ctx_ * N_KV;
            const size_t d_bytes  = (size_t)ctx_ * N_HEAD_KV * 4 * 2;
            if (hipMemcpyAsync(out.layers_blob.data() + off, L.ctx_ptrs.k[slot], kv_bytes, hipMemcpyDeviceToHost, stream_) != hipSuccess) return false;
            off += kv_bytes;
            if (hipMemcpyAsync(out.layers_blob.data() + off, L.ctx_ptrs.d[slot], d_bytes, hipMemcpyDeviceToHost, stream_) != hipSuccess) return false;
            off += d_bytes;
            if (hipMemcpyAsync(out.layers_blob.data() + off, L.ctx_ptrs.v[slot], kv_bytes, hipMemcpyDeviceToHost, stream_) != hipSuccess) return false;
            off += kv_bytes;
            if (hipMemcpyAsync(out.layers_blob.data() + off, L.ctx_ptrs.vd[slot], d_bytes, hipMemcpyDeviceToHost, stream_) != hipSuccess) return false;
            off += d_bytes;
        }
    }
    if (hipMemcpyAsync(out.f_rnn.data(), f_rnn_ + (size_t)slot * N_EMBD, (size_t)N_EMBD * 2, hipMemcpyDeviceToHost, stream_) != hipSuccess) return false;
    if (hipStreamSynchronize(stream_) != hipSuccess) return false;

    out.length = slot_length_[slot];
    out.ctx = ctx_;
    out.short_E = short_E_;
    out.short_extra = short_extra_;
    return true;
}

bool DSparkDrafter::restore_slot_checkpoint(int slot, const Checkpoint & ckpt) {
    if (slot < 0 || slot >= n_slots_) return false;
    if (ckpt.length <= 0 || ckpt.ctx != ctx_ || f_rnn_ == nullptr) return false;
    if (ckpt.short_E < 0 || (int)ckpt.short_extra.size() != ckpt.short_E) return false;

    size_t total_bytes = 0;
    for (int l = 0; l < 3; ++l) {
        const Layer & L = layers_[l];
        if (L.local) {
            const size_t slots = (size_t)WINDOW + BLOCK;
            total_bytes += 2 * slots * N_KV * 2 + (size_t)WINDOW * 4;
        } else {
            const size_t slots = (size_t)ctx_;
            total_bytes += 2 * slots * N_KV + 2 * slots * N_HEAD_KV * 4 * 2;
        }
    }
    if (ckpt.layers_blob.size() != total_bytes || ckpt.f_rnn.size() != (size_t)N_EMBD) {
        return false;
    }

    // Check if any OTHER slot is currently active (shared union shortlist must not shrink)
    bool other_active = false;
    for (int s = 0; s < n_slots_; ++s) {
        if (s != slot && slot_length_[s] > 0) { other_active = true; break; }
    }
    if (!other_active && ckpt.short_E <= short_E_ &&
        (int)short_extra_.size() >= ckpt.short_E &&
        std::equal(ckpt.short_extra.begin(), ckpt.short_extra.end(), short_extra_.begin())) {
        set_context_rows(ckpt.short_E);
    } else if (!ckpt.short_extra.empty()) {
        note_tokens(ckpt.short_extra.data(), (int)ckpt.short_extra.size());
    }

    size_t off = 0;
    for (int l = 0; l < 3; ++l) {
        const Layer & L = layers_[l];
        if (L.local) {
            const size_t kv_bytes = ((size_t)WINDOW + BLOCK) * N_KV * 2;
            const size_t pos_bytes = (size_t)WINDOW * 4;
            if (hipMemcpyAsync(L.ctx_ptrs.k[slot], ckpt.layers_blob.data() + off, kv_bytes, hipMemcpyHostToDevice, stream_) != hipSuccess) return false;
            off += kv_bytes;
            if (hipMemcpyAsync(L.ctx_ptrs.v[slot], ckpt.layers_blob.data() + off, kv_bytes, hipMemcpyHostToDevice, stream_) != hipSuccess) return false;
            off += kv_bytes;
            if (hipMemcpyAsync(L.ctx_ptrs.pos[slot], ckpt.layers_blob.data() + off, pos_bytes, hipMemcpyHostToDevice, stream_) != hipSuccess) return false;
            off += pos_bytes;
        } else {
            const size_t kv_bytes = (size_t)ctx_ * N_KV;
            const size_t d_bytes  = (size_t)ctx_ * N_HEAD_KV * 4 * 2;
            if (hipMemcpyAsync(L.ctx_ptrs.k[slot], ckpt.layers_blob.data() + off, kv_bytes, hipMemcpyHostToDevice, stream_) != hipSuccess) return false;
            off += kv_bytes;
            if (hipMemcpyAsync(L.ctx_ptrs.d[slot], ckpt.layers_blob.data() + off, d_bytes, hipMemcpyHostToDevice, stream_) != hipSuccess) return false;
            off += d_bytes;
            if (hipMemcpyAsync(L.ctx_ptrs.v[slot], ckpt.layers_blob.data() + off, kv_bytes, hipMemcpyHostToDevice, stream_) != hipSuccess) return false;
            off += kv_bytes;
            if (hipMemcpyAsync(L.ctx_ptrs.vd[slot], ckpt.layers_blob.data() + off, d_bytes, hipMemcpyHostToDevice, stream_) != hipSuccess) return false;
            off += d_bytes;
        }
    }
    if (hipMemcpyAsync(f_rnn_ + (size_t)slot * N_EMBD, ckpt.f_rnn.data(), (size_t)N_EMBD * 2, hipMemcpyHostToDevice, stream_) != hipSuccess) return false;
    if (hipStreamSynchronize(stream_) != hipSuccess) return false;
    slot_length_[slot] = ckpt.length;
    return true;
}

bool DSparkDrafter::save_checkpoint(Checkpoint & out) const {
    return save_slot_checkpoint(0, out);
}

bool DSparkDrafter::restore_checkpoint(const Checkpoint & ckpt) {
    return restore_slot_checkpoint(0, ckpt);
}

void DSparkDrafter::note_tokens(const int32_t * ids, int n) {
    if (n <= 0) return;
    std::vector<int32_t> add;
    for (int i = 0; i < n; ++i) {
        const int32_t t = ids[i];
        if (t >= 0 && t < vocab_ && !short_in_[(size_t)t] && short_E_ + (int)add.size() < MAX_CTX_ROWS) {
            short_in_[(size_t)t] = 1;
            add.push_back(t);
        }
    }
    if (add.empty()) return;
    const int row = short_K_ + short_E_;
    if (hipMemcpyAsync(short_ids_, add.data(), add.size() * 4, hipMemcpyHostToDevice, stream_) != hipSuccess) {
        std::fprintf(stderr, "[dspark] note_tokens: id upload failed\n");
        return;
    }
    launch_dspark_gather_q8(w_->lm_head, short_ids_, (int)add.size(), short_head_.qs,
                            short_head_.d, row, short_map_, stream_);
    short_extra_.insert(short_extra_.end(), add.begin(), add.end());
    short_E_ += (int)add.size();
}

void DSparkDrafter::run_commit_piece(int slot, const uint16_t * feats, int n, int start, bool last,
                                     const DSparkDraftParams * dp) {
    for (int l = 0; l < 3; ++l) {
        Layer & L = layers_[l];
        launch_dspark_mix_rmsnorm(feats, n, alpha_ + 4 * l, L.ctx_norm, xin_, stream_,
                                  dp, dp ? 1 : 0);
        launch_dspark_gemv(L.wkv_ctx, xin_, N_EMBD, /*x_bf16=*/true, n, kv_commit_, 2 * N_KV,
                           stream_, dp, dp ? 2 : 0);
        launch_dspark_ctx_kv_store_slot(kv_commit_, n, start, L.local ? WINDOW : ctx_, L.k_norm_ctx,
                                        L.local, slot, L.ctx_ptrs, stream_, dp);
    }
    if (last) {
        if (dp != nullptr) {
            // dp mode 2: single row row_off + ncommit - 1 -> f_rnn_[dp->slot]
            launch_dspark_mix_rmsnorm(feats, 1, alpha_ + 12,
                                      f_norm_, f_rnn_, stream_, dp, 2);
        } else {
            launch_dspark_mix_rmsnorm(feats + (size_t)(n - 1) * 4 * N_EMBD, 1, alpha_ + 12,
                                      f_norm_, f_rnn_ + (size_t)slot * N_EMBD, stream_, nullptr, 0);
        }
    }
}

void DSparkDrafter::commit_slot(int slot, const uint16_t * d_feats, int n, int start, int row_off) {
    if (slot < 0 || slot >= n_slots_ || n <= 0 || d_feats == nullptr) return;
    if (n <= BLOCK) {
        if (d_feats != d_taps_base_) {
            if (commit_graph_exec_ != nullptr) {
                (void)hipGraphExecDestroy(commit_graph_exec_);
                commit_graph_exec_ = nullptr;
            }
            d_taps_base_ = d_feats;
        }
        if (commit_graph_exec_ == nullptr && std::getenv("INKLING_MTP_NO_GRAPH") == nullptr &&
            d_dp_ != nullptr) {
            // Single one-time capture serving ALL slots and ALL row_off offsets (0 recaptures!)
            if (hipStreamSynchronize(stream_) == hipSuccess) {
                DSparkDraftParams dummy{};
                dummy.ncommit = 1;
                dummy.pos     = start;
                dummy.slot    = slot;
                dummy.row_off = row_off;
                launch_dspark_set_params(d_dp_, dummy, stream_);
                (void)hipStreamSynchronize(stream_);
                hipGraph_t g = nullptr;
                if (hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal) == hipSuccess) {
                    run_commit_piece(slot, d_feats, BLOCK, start, /*last=*/true, d_dp_);
                    if (hipStreamEndCapture(stream_, &g) == hipSuccess) {
                        if (hipGraphInstantiate(&commit_graph_exec_, g, nullptr, nullptr, 0) != hipSuccess) {
                            commit_graph_exec_ = nullptr;
                        } else {
                            ++commit_graph_captures_;
                        }
                        (void)hipGraphDestroy(g);
                    }
                }
            }
        }
        if (commit_graph_exec_ != nullptr) {
            DSparkDraftParams p{};
            p.ncommit = n;
            p.pos     = start;
            p.slot    = slot;
            p.row_off = row_off;
            launch_dspark_set_params(d_dp_, p, stream_);
            hipError_t ge = hipGraphLaunch(commit_graph_exec_, stream_);
            if (ge != hipSuccess) {
                std::fprintf(stderr, "[dspark] commit_slot(%d) graph launch failed: %s\n",
                             slot, hipGetErrorString(ge));
                std::abort();
            }
            slot_length_[slot] = start + n;
            return;
        }
    }
    // Chunked path for prefill (n > BLOCK) or when graphs are disabled
    const uint16_t * base = d_feats + (size_t)row_off * 4 * N_EMBD;
    for (int r0 = 0; r0 < n; r0 += BLOCK) {
        const int k = std::min(BLOCK, n - r0);
        run_commit_piece(slot, base + (size_t)r0 * 4 * N_EMBD, k, start + r0, r0 + k == n, nullptr);
    }
    slot_length_[slot] = start + n;
}

void DSparkDrafter::commit(const uint16_t * d_feats, int n, int start) {
    commit_slot(0, d_feats, n, start, 0);
}

void DSparkDrafter::run_commit_batch_piece(const uint16_t * feats,
                                           const DSparkBatchCommitParams * bcp) {
    for (int l = 0; l < 3; ++l) {
        Layer & L = layers_[l];
        launch_dspark_mix_rmsnorm_batch(feats, alpha_ + 4 * l, L.ctx_norm, xin_, bcp,
                                        /*rnn_update=*/false, stream_);
        launch_dspark_gemv_batch_commit(L.wkv_ctx, xin_, N_EMBD, kv_commit_, 2 * N_KV,
                                        bcp, stream_);
        launch_dspark_ctx_kv_store_batch(kv_commit_, L.local ? WINDOW : ctx_, L.k_norm_ctx,
                                         L.local, L.ctx_ptrs, bcp, stream_);
    }
    launch_dspark_mix_rmsnorm_batch(feats, alpha_ + 12, f_norm_, f_rnn_, bcp,
                                    /*rnn_update=*/true, stream_);
}

void DSparkDrafter::commit_batch(const uint16_t * d_feats, int n_rows, const int * slots,
                                 const int * pos, const int * src_rows, uint32_t rnn_mask) {
    if (n_rows <= 0 || d_feats == nullptr || slots == nullptr || pos == nullptr) return;
    if (n_rows == 1) {
        // Note: commit_slot always updates f_rnn_[slots[0]], matching single-slot semantics.
        commit_slot(slots[0], d_feats, 1, pos[0], src_rows ? src_rows[0] : 0);
        return;
    }
    if (d_feats != d_batch_taps_base_) {
        if (commit_batch_graph_exec_ != nullptr) {
            (void)hipGraphExecDestroy(commit_batch_graph_exec_);
            commit_batch_graph_exec_ = nullptr;
        }
        d_batch_taps_base_ = d_feats;
    }
    if (commit_batch_graph_exec_ == nullptr && std::getenv("INKLING_MTP_NO_GRAPH") == nullptr &&
        d_bcp_ != nullptr) {
        if (hipStreamSynchronize(stream_) == hipSuccess) {
            DSparkBatchCommitParams dummy{};
            dummy.n_rows = 1;
            dummy.rnn_mask = 1u;
            dummy.slot[0] = (slots[0] >= 0 && slots[0] < n_slots_) ? slots[0] : 0;
            dummy.pos[0] = pos[0];
            dummy.src_row[0] = src_rows ? src_rows[0] : 0;
            launch_dspark_set_batch_commit_params(d_bcp_, dummy, stream_);
            (void)hipStreamSynchronize(stream_);
            hipGraph_t g = nullptr;
            if (hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal) == hipSuccess) {
                run_commit_batch_piece(d_feats, d_bcp_);
                if (hipStreamEndCapture(stream_, &g) == hipSuccess) {
                    if (hipGraphInstantiate(&commit_batch_graph_exec_, g, nullptr, nullptr, 0) != hipSuccess) {
                        commit_batch_graph_exec_ = nullptr;
                    } else {
                        ++commit_graph_captures_;
                    }
                    (void)hipGraphDestroy(g);
                }
            }
        }
    }

    if (commit_batch_graph_exec_ != nullptr) {
        for (int r0 = 0; r0 < n_rows; r0 += BLOCK) {
            const int k = std::min(BLOCK, n_rows - r0);
            DSparkBatchCommitParams p{};
            int valid = 0;
            uint32_t mask = 0u;
            for (int j = 0; j < k; ++j) {
                const int s = slots[r0 + j];
                if (s < 0 || s >= n_slots_) continue;
                p.slot[valid]    = s;
                p.pos[valid]     = pos[r0 + j];
                p.src_row[valid] = src_rows ? src_rows[r0 + j] : (r0 + j);
                if ((rnn_mask >> (r0 + j)) & 1u) mask |= (1u << valid);
                ++valid;
            }
            if (valid <= 0) continue;
            p.n_rows   = valid;
            p.rnn_mask = mask;
            launch_dspark_set_batch_commit_params(d_bcp_, p, stream_);
            hipError_t ge = hipGraphLaunch(commit_batch_graph_exec_, stream_);
            if (ge != hipSuccess) {
                std::fprintf(stderr, "[dspark] commit_batch graph launch failed: %s\n",
                             hipGetErrorString(ge));
                std::abort();
            }
            for (int j = 0; j < valid; ++j) {
                slot_length_[p.slot[j]] = p.pos[j] + 1;
            }
        }
        return;
    }

    // Fallback when graphs are disabled
    for (int j = 0; j < n_rows; ++j) {
        const int s = slots[j];
        if (s < 0 || s >= n_slots_) continue;
        const int sr = src_rows ? src_rows[j] : j;
        const bool is_last = ((rnn_mask >> j) & 1u) != 0u;
        run_commit_piece(s, d_feats + (size_t)sr * 4 * N_EMBD, 1, pos[j], is_last, nullptr);
        slot_length_[s] = pos[j] + 1;
    }
}

static void dsg_report(const char * tag, hipStream_t stream, const uint16_t * p, int n) {
    std::vector<uint16_t> h((size_t)n);
    (void)hipStreamSynchronize(stream);
    (void)hipMemcpy(h.data(), p, (size_t)n * 2, hipMemcpyDeviceToHost);
    double ss = 0.0, mx = 0.0;
    for (int i = 0; i < n; ++i) {
        const float v = h_bf2f(h[(size_t)i]);
        ss += (double)v * v;
        mx = std::max(mx, (double)std::fabs(v));
    }
    std::printf("  [mtp-norm] %-10s rms=%.4f max=%.4f (first=%.4f %.4f %.4f)\n", tag,
                std::sqrt(ss / n), mx, h_bf2f(h[0]), h_bf2f(h[1]), h_bf2f(h[2]));
}

void DSparkDrafter::debug_base_copy(float * host_out) const {
    (void)hipStreamSynchronize(stream_);
    for (int r = 0; r < GAMMA; ++r) {
        (void)hipMemcpy(host_out + (size_t)r * 1024, cand_val_ + (size_t)r * 1024, 1024 * 4,
                        hipMemcpyDeviceToHost);
    }
}

double DSparkDrafter::debug_gemv_check() {
    const int m = 8;
    std::vector<uint16_t> hx((size_t)m * N_EMBD);
    for (int r = 0; r < m; ++r) {
        for (int i = 0; i < N_EMBD; ++i) {
            const float v = std::sin((float)(i + 13 * r)) * 1.7f + 0.3f * (float)((i * 7 + r) % 5);
            uint32_t u;
            std::memcpy(&u, &v, 4);
            u += 0x7fffu + ((u >> 16) & 1u);
            hx[(size_t)r * N_EMBD + i] = (uint16_t)(u >> 16);
        }
    }
    uint16_t * dx = static_cast<uint16_t *>(dsg_alloc(allocs_, (size_t)m * N_EMBD * 2, vram_bytes_, stream_));
    float * ym = static_cast<float *>(dsg_alloc(allocs_, (size_t)m * VOCAB_UNPADDED * 4, vram_bytes_, stream_));
    float * y1 = static_cast<float *>(dsg_alloc(allocs_, (size_t)VOCAB_UNPADDED * 4, vram_bytes_, stream_));
    (void)hipMemcpyAsync(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice, stream_);
    SoaQ8Matrix head = w_->lm_head;
    launch_dspark_gemv(head, dx, N_EMBD, true, m, ym, VOCAB_UNPADDED, stream_);
    double worst = 0.0;
    for (int r = 0; r < m; ++r) {
        std::vector<float> xf((size_t)N_EMBD);
        for (int i = 0; i < N_EMBD; ++i) xf[(size_t)i] = h_bf2f(hx[(size_t)r * N_EMBD + i]);
        float * dxf = static_cast<float *>(dsg_alloc(allocs_, (size_t)N_EMBD * 4, vram_bytes_, stream_));
        (void)hipMemcpyAsync(dxf, xf.data(), xf.size() * 4, hipMemcpyHostToDevice, stream_);
        launch_soa_q8_gemv(head, dxf, y1, stream_);
        std::vector<float> hm((size_t)VOCAB_UNPADDED), h1((size_t)VOCAB_UNPADDED);
        (void)hipMemcpy(hm.data(), ym + (size_t)r * VOCAB_UNPADDED, hm.size() * 4, hipMemcpyDeviceToHost);
        (void)hipMemcpy(h1.data(), y1, h1.size() * 4, hipMemcpyDeviceToHost);
        for (size_t i = 0; i < hm.size(); ++i) {
            worst = std::max(worst, (double)std::fabs((double)hm[i] - (double)h1[i]));
        }
    }
    std::printf("[dspark] gemv differential (m=8 rows vs engine 1-row GEMV): max |d| = %.6g\n", worst);
    std::fflush(stdout);
    return worst;
}

// Verify that the shortlist head's row i really is lm_head row short_map[i].
double DSparkDrafter::debug_shortlist_check() {
    const int m = 1;
    std::vector<uint16_t> hx((size_t)N_EMBD);
    for (int i = 0; i < N_EMBD; ++i) {
        const float v = std::sin((float)i * 0.37f) * 1.1f;
        uint32_t u;
        std::memcpy(&u, &v, 4);
        u += 0x7fffu + ((u >> 16) & 1u);
        hx[(size_t)i] = (uint16_t)(u >> 16);
    }
    uint16_t * dx = static_cast<uint16_t *>(dsg_alloc(allocs_, (size_t)N_EMBD * 2, vram_bytes_, stream_));
    float * ys = static_cast<float *>(dsg_alloc(allocs_, (size_t)short_head_.rows * 4, vram_bytes_, stream_));
    float * yl = static_cast<float *>(dsg_alloc(allocs_, (size_t)VOCAB_UNPADDED * 4, vram_bytes_, stream_));
    std::vector<float> xf((size_t)N_EMBD);
    for (int i = 0; i < N_EMBD; ++i) xf[(size_t)i] = h_bf2f(hx[(size_t)i]);
    float * dxf = static_cast<float *>(dsg_alloc(allocs_, (size_t)N_EMBD * 4, vram_bytes_, stream_));
    (void)hipMemcpyAsync(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice, stream_);
    (void)hipMemcpyAsync(dxf, xf.data(), xf.size() * 4, hipMemcpyHostToDevice, stream_);
    SoaQ8Matrix hv = short_head_;
    hv.rows = short_K_;
    launch_dspark_gemv(hv, dx, N_EMBD, true, m, ys, short_head_.rows, stream_);
    launch_soa_q8_gemv(w_->lm_head, dxf, yl, stream_);
    (void)hipStreamSynchronize(stream_);
    std::vector<float> hs((size_t)short_head_.rows), hl((size_t)VOCAB_UNPADDED);
    std::vector<int32_t> map((size_t)short_head_.rows);
    (void)hipMemcpy(hs.data(), ys, hs.size() * 4, hipMemcpyDeviceToHost);
    (void)hipMemcpy(hl.data(), yl, hl.size() * 4, hipMemcpyDeviceToHost);
    (void)hipMemcpy(map.data(), short_map_, map.size() * 4, hipMemcpyDeviceToHost);
    double worst = 0.0;
    int bad_row = -1;
    for (int i = 0; i < short_K_; ++i) {
        const int id = map[(size_t)i];
        const double d = std::fabs((double)hs[(size_t)i] - (double)hl[(size_t)id]);
        if (d > worst) { worst = d; bad_row = i; }
    }
    std::printf("[dspark] shortlist head differential vs lm_head: max |d| = %.6g (row %d, id %d, short_K=%d)\n",
                worst, bad_row, bad_row >= 0 ? map[(size_t)bad_row] : -1, short_K_);
    std::fflush(stdout);
    return worst;
}

void DSparkDrafter::run_draft_nslot_body(int n_active, DSparkDraftNParams val, int nkeys_cap,
                                         const DSparkDraftNParams * dpn) {
    const int B_tot = n_active * BLOCK;
    const int G_tot = n_active * GAMMA;

    launch_dspark_embed_block_nslot(w_->tok_embd, w_->tok_norm, mask_embed_, layers_[0].in_norm,
                                    n_active, val, res_, xn_, picks_, stream_, dpn);
    for (int l = 0; l < 3; ++l) {
        Layer & L = layers_[l];
        launch_dspark_gemv(L.qkv, xn_, N_EMBD, /*x_bf16=*/true, B_tot, qkv_out_, N_Q + 2 * N_KV,
                           stream_);
        launch_dspark_qkv_rope_nslot(qkv_out_, L.q_norm, L.k_norm, n_active, val, L.local, ctx_,
                                     L.ctx_ptrs, q_, stream_, dpn);
        const int nkeys = L.local ? (WINDOW + BLOCK) : nkeys_cap;
        const int n_chunks = dspark_attention_chunks(nkeys);
        const int chunk = dspark_attention_chunk_len(nkeys);
        launch_dspark_attention_nslot(q_, n_active, val, nkeys_cap, L.local,
                                      L.local ? WINDOW : ctx_, L.ctx_ptrs, attn_ws_, attn_o_,
                                      stream_, dpn, n_chunks, chunk);
        launch_dspark_gemv(L.wo, attn_o_, N_Q, /*x_bf16=*/true, B_tot, delta_, N_EMBD, stream_);
        launch_dspark_add_rmsnorm(res_, delta_, L.post_norm, xn_, B_tot, stream_);
        launch_dspark_gemv(L.gate_up, xn_, N_EMBD, /*x_bf16=*/true, B_tot, gu_out_, 2 * inter_,
                           stream_);
        launch_dspark_silu_mul(gu_out_, B_tot, inter_, act_, stream_);
        launch_dspark_gemv(L.w_down, act_, inter_, /*x_bf16=*/true, B_tot, delta_, N_EMBD, stream_);
        const uint16_t * nxt = (l < 2) ? layers_[l + 1].in_norm : final_norm_;
        launch_dspark_add_rmsnorm(res_, delta_, nxt, xn_, B_tot, stream_);
    }

    // Prediction rows 1..7 per active slot -> shortlist head + Top-1024 + Markov head.
    // For n_active == 1, xn_ + N_EMBD is already contiguous (zero extra copy, 0% solo regression).
    const uint16_t * h_pred = nullptr;
    if (n_active == 1) {
        h_pred = xn_ + (size_t)N_EMBD;
    } else {
        launch_dspark_gather_pred_rows(xn_, h_pred_, n_active, stream_);
        h_pred = h_pred_;
    }

    const int head_rows = short_K_ + (dpn ? MAX_CTX_ROWS : short_E_);
    const int32_t * d_head_rows = dpn ? &dpn->head_rows : nullptr;
    launch_dspark_gemv_shortlist(short_head_, h_pred, N_EMBD, G_tot, base_, short_head_.rows,
                                 head_rows, d_head_rows, stream_);
    launch_dspark_topk_candidates(base_, G_tot, short_K_ + short_E_, short_map_,
                                  cand_val_, cand_idx_, topk_ws_, stream_, d_head_rows,
                                  short_head_.rows);
    launch_dspark_markov_pre_nslot(rnn_w_, h_pred, f_rnn_, n_active, val, GAMMA, part_,
                                   stream_, dpn);
    for (int i = 0; i < GAMMA; ++i) {
        launch_dspark_markov_step_nslot(i, rnn_w_, rnn_b_, w1_, part_, picks_, cand_idx_,
                                        n_active, val, state_, latent_, stream_, dpn);
        launch_dspark_markov_logits_nslot(i, fold_w_, fold_b_, cand_val_, cand_idx_, latent_,
                                          n_active, GAMMA, cand_logits_, picks_, stream_);
    }
    launch_dspark_markov_finish_nslot(cand_idx_, cand_logits_, picks_, n_active, val,
                                      tokens_, conf_, stream_, dpn);
}

// Capture the whole draft_nslot(n_active) pipeline as one static hipGraphExec_t
// per global-layer nkeys bucket. Every per-call dynamic value (slot[], anchor[],
// pos[], out_buf[], nkeys_global[], head_rows) is read from d_dpn_.
void DSparkDrafter::capture_draft_nslot_graphs(int n_active) {
    if (d_dpn_ == nullptr || n_active < 1 || n_active > n_slots_) return;
    if (!draft_nslot_execs_[n_active].empty()) return;
    if (hipStreamSynchronize(stream_) != hipSuccess) return;

    DSparkDraftNParams dummy{};
    for (int i = 0; i < n_active; ++i) {
        dummy.slot[i]         = i;
        dummy.out_buf[i]      = i;
        dummy.nkeys_global[i] = BLOCK;
    }
    dummy.head_rows = short_K_;
    launch_dspark_set_params_n(d_dpn_, dummy, stream_);
    if (hipStreamSynchronize(stream_) != hipSuccess) return;

    std::vector<hipGraphExec_t> execs;
    execs.reserve(draft_buckets_.size());
    for (int cap : draft_buckets_) {
        hipGraph_t g = nullptr;
        if (hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal) != hipSuccess) {
            std::fprintf(stderr, "[dspark] draft_nslot(%d) graph capture begin failed (bucket %d)\n",
                         n_active, cap);
            for (hipGraphExec_t ex : execs) if (ex) (void)hipGraphExecDestroy(ex);
            return;
        }
        run_draft_nslot_body(n_active, dummy, cap, d_dpn_);
        if (hipStreamEndCapture(stream_, &g) != hipSuccess) {
            std::fprintf(stderr, "[dspark] draft_nslot(%d) graph capture end failed (bucket %d)\n",
                         n_active, cap);
            for (hipGraphExec_t ex : execs) if (ex) (void)hipGraphExecDestroy(ex);
            return;
        }
        hipGraphExec_t ex = nullptr;
        if (hipGraphInstantiate(&ex, g, nullptr, nullptr, 0) != hipSuccess) {
            std::fprintf(stderr, "[dspark] draft_nslot(%d) graph instantiate failed (bucket %d)\n",
                         n_active, cap);
            (void)hipGraphDestroy(g);
            for (hipGraphExec_t e2 : execs) if (e2) (void)hipGraphExecDestroy(e2);
            return;
        }
        (void)hipGraphDestroy(g);
        execs.push_back(ex);
        ++draft_graph_captures_;
    }
    draft_nslot_execs_[n_active] = std::move(execs);
    if (n_active == 1) {
        std::printf("[dspark] captured %zu static solo draft HIP graphs (slot-agnostic)\n",
                    draft_nslot_execs_[1].size());
        std::fflush(stdout);
    }
}

DSparkDraft DSparkDrafter::draft_slot(int slot, int32_t anchor, int P, int out_buf) {
    if (slot < 0 || slot >= n_slots_ || anchor < 0 || anchor >= vocab_) {
        std::fprintf(stderr, "[dspark] bad slot %d or anchor %d (n_slots=%d, vocab=%d)\n",
                     slot, anchor, n_slots_, vocab_);
        return {};
    }
    out_buf = std::max(0, std::min((int)MAX_SLOTS - 1, out_buf));
    const bool dbg = std::getenv("INKLING_MTP_DEBUG_K") != nullptr;

    DSparkDraftNParams p{};
    p.slot[0]         = slot;
    p.anchor[0]       = anchor;
    p.pos[0]          = P;
    p.out_buf[0]      = out_buf;
    p.nkeys_global[0] = std::min(P + BLOCK, ctx_);
    p.head_rows       = short_K_ + short_E_;

    if (!dbg && std::getenv("INKLING_MTP_NO_GRAPH") == nullptr &&
        draft_nslot_execs_[1].empty()) {
        capture_draft_nslot_graphs(1);
    }
    if (!dbg && !draft_nslot_execs_[1].empty()) {
        int idx = (int)draft_nslot_execs_[1].size() - 1;
        for (size_t i = 0; i < draft_buckets_.size(); ++i) {
            if (draft_buckets_[i] >= p.nkeys_global[0]) { idx = (int)i; break; }
        }
        launch_dspark_set_params_n(d_dpn_, p, stream_);
        {
            hipError_t ge = hipGraphLaunch(draft_nslot_execs_[1][(size_t)idx], stream_);
            if (std::getenv("INKLING_MTP_GRAPH_SYNC") != nullptr) {
                hipError_t se = hipStreamSynchronize(stream_);
                std::fprintf(stderr, "[dspark] draft_slot(%d) graph bucket=%d idx=%d launch=%d sync=%d (%s)\n",
                             slot, p.nkeys_global[0], idx, (int)ge, (int)se, hipGetErrorString(se));
                std::fflush(stderr);
            }
            if (ge != hipSuccess) {
                std::fprintf(stderr, "[dspark] draft_slot(%d) graph launch failed: %s\n",
                             slot, hipGetErrorString(ge));
                std::abort();
            }
        }
        DSparkDraft d;
        d.tokens = tokens_ + (size_t)out_buf * GAMMA;
        d.conf   = conf_   + (size_t)out_buf * GAMMA;
        return d;
    }

    run_draft_nslot_body(1, p, p.nkeys_global[0], nullptr);
    static bool dbg_once = dbg;
    if (dbg_once) {
        dbg_once = false;
        dsg_report("res[0]", stream_, res_, N_EMBD);
        dsg_report("attn_o[0]", stream_, attn_o_, N_Q);
        dsg_report("act[0]", stream_, act_, inter_);
        dsg_report("xn[0]", stream_, xn_, N_EMBD);
        dsg_report("xn[1]", stream_, xn_ + N_EMBD, N_EMBD);
        (void)hipStreamSynchronize(stream_);
        float cv[8];
        int32_t ci[8];
        float base_row[8];
        (void)hipMemcpy(cv, cand_val_, sizeof(cv), hipMemcpyDeviceToHost);
        (void)hipMemcpy(ci, cand_idx_, sizeof(ci), hipMemcpyDeviceToHost);
        (void)hipMemcpy(base_row, base_, sizeof(base_row), hipMemcpyDeviceToHost);
        std::printf("[mtp-dbg] slot=%d rows=%d head0: base[0..7]=", slot, short_K_ + short_E_);
        for (int i = 0; i < 8; ++i) std::printf("%.3f ", base_row[i]);
        std::printf("| top cands (val,id):");
        for (int i = 0; i < 8; ++i) std::printf(" (%.3f,%d)", cv[i], ci[i]);
        std::printf("\n");
        std::fflush(stdout);
    }
    DSparkDraft d;
    d.tokens = tokens_ + (size_t)out_buf * GAMMA;
    d.conf   = conf_   + (size_t)out_buf * GAMMA;
    return d;
}

DSparkDraft DSparkDrafter::draft(int32_t anchor, int P) {
    return draft_slot(0, anchor, P, 0);
}

bool DSparkDrafter::draft_nslot(int n_active, const int * slots,
                                const int32_t * anchors, const int * pos,
                                DSparkDraft * outs) {
    if (n_active < 1 || n_active > n_slots_ || !slots || !anchors || !pos || !outs) {
        std::fprintf(stderr, "[dspark] draft_nslot: bad n_active=%d (n_slots=%d)\n",
                     n_active, n_slots_);
        return false;
    }
    DSparkDraftNParams p{};
    int max_nkeys = BLOCK;
    for (int i = 0; i < n_active; ++i) {
        if (slots[i] < 0 || slots[i] >= n_slots_ || anchors[i] < 0 || anchors[i] >= vocab_) {
            std::fprintf(stderr, "[dspark] draft_nslot: bad slot[%d]=%d or anchor=%d\n",
                         i, slots[i], anchors[i]);
            return false;
        }
        for (int j = 0; j < i; ++j) {
            if (slots[j] == slots[i]) {
                std::fprintf(stderr, "[dspark] draft_nslot: duplicate slot %d\n", slots[i]);
                return false;
            }
        }
        const int nk = std::min(pos[i] + BLOCK, ctx_);
        p.slot[i]         = slots[i];
        p.anchor[i]       = anchors[i];
        p.pos[i]          = pos[i];
        p.out_buf[i]      = i;
        p.nkeys_global[i] = nk;
        if (nk > max_nkeys) max_nkeys = nk;
        outs[i].tokens = tokens_ + (size_t)i * GAMMA;
        outs[i].conf   = conf_   + (size_t)i * GAMMA;
    }
    p.head_rows = short_K_ + short_E_;

    const bool dbg = std::getenv("INKLING_MTP_DEBUG_K") != nullptr;
    if (!dbg && std::getenv("INKLING_MTP_NO_GRAPH") == nullptr &&
        draft_nslot_execs_[n_active].empty()) {
        capture_draft_nslot_graphs(n_active);
    }
    if (!dbg && !draft_nslot_execs_[n_active].empty()) {
        int idx = (int)draft_nslot_execs_[n_active].size() - 1;
        for (size_t i = 0; i < draft_buckets_.size(); ++i) {
            if (draft_buckets_[i] >= max_nkeys) { idx = (int)i; break; }
        }
        launch_dspark_set_params_n(d_dpn_, p, stream_);
        hipError_t ge = hipGraphLaunch(draft_nslot_execs_[n_active][(size_t)idx], stream_);
        if (ge != hipSuccess) {
            std::fprintf(stderr, "[dspark] draft_nslot(%d) graph launch failed: %s\n",
                         n_active, hipGetErrorString(ge));
            std::abort();
        }
        return true;
    }

    run_draft_nslot_body(n_active, p, max_nkeys, nullptr);
    return true;
}

} // namespace inkling
