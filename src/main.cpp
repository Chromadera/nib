#include "bpe_tokenizer.hpp"
#include "dflash2_mtp.h"
#include "engine.hpp"
#include "server.hpp"
#include "sparse_global.h"
#include "vision_encoder.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <numeric>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>

using namespace inkling;

// Step 7F A/B switch parser: off/-1 = shipped kernel, auto/0 = MOE_V3_AUTO,
// alt/1 = MOE_V3_ALT, alt2/2 = MOE_V3_ALT2 (wo only).
static bool parse_v3_variant(const std::string & v, bool allow_alt2, bool allow_ship, int32_t * out) {
    if (v == "off"   || v == "-1") { *out = -1; return true; }
    if (v == "auto"  || v == "0")  { *out =  0; return true; }
    if (v == "alt"   || v == "1")  { *out =  1; return true; }
    if (allow_alt2 && (v == "alt2" || v == "2")) { *out = 2; return true; }
    if (v == "cache" || v == "3")  { *out =  3; return true; }
    if (allow_ship && (v == "ship"  || v == "4")) { *out = 4; return true; }
    if (allow_ship && (v == "ship3" || v == "5")) { *out = 5; return true; }
    return false;
}

static bool parse_v1v2v3(const std::string & v, int32_t * out) {
    if (v == "v1" || v == "0") { *out = 0; return true; }
    if (v == "v2" || v == "1") { *out = 1; return true; }
    if (v == "v3" || v == "2") { *out = 2; return true; }
    if (v == "v4" || v == "3") { *out = 3; return true; }
    if (v == "def" || v == "-1") { *out = -1; return true; }
    return false;
}

static bool parse_meta_fmt(const std::string & v, int32_t * out) {
    if (v == "q8") { *out = 0; return true; }
    if (v == "q4") { *out = 1; return true; }
    return false;
}

// --fp8-prefill / INKLING_FP8_PREFILL: off|0 = FP16 WMMA prefill, moe|1 = NVFP4 MoE on FP8 WMMA.
static bool parse_fp8_prefill(const std::string & v, int32_t * out) {
    if (v == "off" || v == "0") { *out = FP8_PREFILL_OFF; return true; }
    if (v == "moe" || v == "1") { *out = FP8_PREFILL_MOE; return true; }
    return false;
}

// INKLING_FP8_MIN_M: FP8 prefill engages for micro-batches with M > min_m (0 .. FP8_MAX_UBATCH).
static bool parse_fp8_min_m(const char * v, int32_t * out) {
    char * end = nullptr;
    const long x = std::strtol(v, &end, 10);
    if (end == v || *end != '\0' || x < 0 || x > FP8_MAX_UBATCH) return false;
    *out = (int32_t)x;
    return true;
}

// --ubatch / INKLING_UBATCH: prefill micro-batch size (512 default, 1024 opt-in).
static bool parse_ubatch(const char * v, int32_t * out) {
    char * end = nullptr;
    const long x = std::strtol(v, &end, 10);
    if (end == v || *end != '\0') return false;
    if (x != MAX_UBATCH && x != FP8_MAX_UBATCH) return false;
    *out = (int32_t)x;
    return true;
}

static std::vector<int32_t> load_token_ids_file(const std::string & path) {
    std::ifstream f(path);
    std::vector<int32_t> ids;
    int32_t x;
    while (f >> x) ids.push_back(x);
    return ids;
}

static double compute_nll_from_logits(
        const float * logits, int n_tokens, const int32_t * target_ids, int start_pos, int count) {
    double nll = 0.0;
    for (int i = start_pos; i < start_pos + count; ++i) {
        const float * row = logits + (size_t)i * VOCAB_UNPADDED;
        float maxv = row[0];
        for (int v = 1; v < VOCAB_UNPADDED; ++v) {
            if (row[v] > maxv) maxv = row[v];
        }
        double sum_exp = 0.0;
        for (int v = 0; v < VOCAB_UNPADDED; ++v) {
            sum_exp += std::exp((double)(row[v] - maxv));
        }
        const int32_t tgt = target_ids[i + 1];
        double log_prob = (double)(row[tgt] - maxv) - std::log(sum_exp);
        nll -= log_prob;
    }
    return nll;
}

#ifndef NIB_VERSION
#define NIB_VERSION "0.5.2"
#endif
#ifndef NIB_GIT_SHA
#define NIB_GIT_SHA "unknown"
#endif
#ifndef NIB_GPU_TARGET
#define NIB_GPU_TARGET "gfx1100"
#endif

static void print_usage(const char * argv0) {
    std::fprintf(stderr,
        "Nib v%s (%s)\n"
        "Usage: %s <mode> [options]\n"
        "Modes:\n"
        "  bench    -m <gguf> [-c <max_ctx=262144>] [-d 0,8192,32768] [-p 512] [-n 128] [-r 3] [--kv-type q8_0|q4_1|q4_0] [--sparse-pages 0|112|192|224] [--sparse-meta q8|q4] [--no-graph]\n"
        "           [--wo-v3 off|auto|alt2|cache] [--moe-gu-v3 off|auto|alt|cache|ship|ship3] [--moe-dn-v3 off|auto|alt|cache] [--moe-fused-v3 off|auto|cache]\n"
        "  ppl      -m <gguf> -t <token_ids.txt> [-c 512] [--kv-type q8_0|q4_1|q4_0] [--sparse-pages 0|112|192|224] [--sparse-meta q8|q4] [--decode-ub1] [--no-graph]\n"
        "  oracle   -m <gguf> -t <token_ids.txt> -o <out_logits.bin> [--kv-type q8_0|q4_1|q4_0] [--sparse-pages 0|112|192|224] [--sparse-meta q8|q4] [--decode-ub1]\n"
        "  gen      -m <gguf> --prompt-file <text.txt> [-n 32] [-c 262144] [--kv-type q8_0|q4_1|q4_0] [--sparse-pages 0|112|192|224] [--sparse-meta q8|q4] [--no-graph]\n"
        "           [--mtp models/mtp.safetensors] [--spec-threshold 0.8] [--draft-ctx 8192] [--no-verify-batch]\n"
        "  vision   -m <gguf> --mmproj <mmproj.gguf> --image <img.png> [--prompt <text>] [-c 262144] [-d 0] [-n 256] [--kv-type q8_0|q4_1|q4_0] [--sparse-pages 0|112|192|224] [--sparse-meta q8|q4] [--bench-vision 5] [--dump-embeds <path>] [--no-graph]\n"
        "  serve    -m <gguf> [--host 127.0.0.1] [--port 4444] [--model-name inkling-2-mini] [--slots 4] [-c 262848] [--strict-slot-ctx] [--max-slot-ctx N] [--kv-type q8_0|q4_1|q4_0] [--sparse-pages 0|112|192|224] [--sparse-meta q8|q4]\n"
        "           [--default-temp 1.0] [--default-top-p 1.0] [--default-top-k 0] [--default-min-p 0.0] [--mtp models/mtp.safetensors] [--spec-threshold 0.8] [--draft-ctx 8192] [--mmproj <mmproj.gguf> | --no-vision] [--no-graph]\n"
        "           [--cache-ram <MiB>] [--cache-ram-min-tokens 512]\n"
        "  selftest -m <gguf> [--kv-type q8_0|q4_1|q4_0] [--sparse-pages 0|112|192|224] [--sparse-meta q8|q4] [--mtp models/mtp.safetensors] [--bench-mtp] [--cpu-embd] [--fp8-prefill]\n"
        "  --version  Print Nib version and target GPU architecture\n"
        "VRAM options (bench / gen / vision / serve):\n"
        "  --cpu-embd | --no-cpu-embd   token_embd.weight (~469 MiB) in pinned GPU-mapped host RAM instead of VRAM\n"
        "                               (off by default; on < 22 GiB GPUs it is auto-enabled with --mtp + vision;\n"
        "                               selftest / ppl / oracle honour it only when given explicitly)\n"
        "  --vision-keep-scratch        keep the ViT workspace resident between images (default: freed after each encode)\n"
        "Host-RAM prompt cache (serve):\n"
        "  --cache-ram <MiB>            keep evicted conversations' KV state in host RAM (default 0 = off): when a\n"
        "                               slot's cached prefix is about to be overwritten it is copied to RAM, and a\n"
        "                               later request continuing it restores the KV instead of re-prefilling\n"
        "                               (~17 KiB/token q8_0 / ~10 KiB q4_1, plus up to ~131 MiB SWA/short-conv state)\n"
        "  --cache-ram-min-tokens <N>   smallest prefix worth offloading / restoring (default 512)\n"
        "  On GPUs with < 22 GiB VRAM, an unset --kv-type defaults to q4_1 and an unset -c is capped to keep\n"
        "  >= 768 MiB (>= ~1 GiB with vision) VRAM free; explicit flags are always respected.\n"
        "FP8 prefill & ubatch (every mode):\n"
        "  --ubatch <512|1024>          prefill micro-batch size (default 512; env INKLING_UBATCH=512|1024;\n"
        "                               1024 raises MoE/dense arithmetic intensity on RDNA3/4 at +~250 MiB VRAM)\n"
        "  --fp8-prefill [off|moe] | --no-fp8-prefill\n"
        "                               RDNA4 gfx1200/gfx1201 only: NVFP4 MoE GEMMs of prefill micro-batches\n"
        "                               with M > 256 tokens on FP8 WMMA (default off; env INKLING_FP8_PREFILL,\n"
        "                               INKLING_FP8_MIN_M=0..1024; CLI wins).  selftest --fp8-prefill gates\n"
        "                               a ubatch-sized FP8 vs FP16 prefill.\n"
        "PRISM v3 VQ4+LDLQ MoE overlay (every mode):\n"
        "  --prism-overlay <file.prism_vq4>\n"
        "                               replace all 24L GGUF MoE experts with a PRISM v3 VQ4+LDLQ overlay\n"
        "                               (env INKLING_PRISM_OVERLAY; CLI wins; dense weights/tokenizer come from -m)\n"
        "  --prism-vram-experts <0..128>\n"
        "                               number of PRISM experts resident in GPU VRAM (default 128 = 100%% GPU;\n"
        "                               <128 enables zero-repack hybrid GPU + AVX-512/AVX2 CPU offload;\n"
        "                               env INKLING_PRISM_VRAM_EXPERTS; CLI wins)\n",
        NIB_VERSION, NIB_GPU_TARGET, argv0);
}


// ============================================================================
// VRAM-aware defaults for tight (< 22 GiB) RDNA3/RDNA4 cards (e.g. 20 GB RX 7900 XT)
// ============================================================================
// On >= 22 GiB GPUs nothing changes except an explicit --cpu-embd.  Below that,
// and only for flags the user did not pass explicitly:
//   * --kv-type      -> q4_1
//   * --cpu-embd     -> on when both MTP and vision are loaded, or when the
//                       projected free VRAM after load is < 1 GiB
//   * -c / --ctx-size -> largest ctx (multiple of 1024 per slot) whose projected
//                       footprint leaves >= kHeadroom free (more with vision: the
//                       worst-case transient ViT workspace + 512 MiB)
// Footprint = weights (GGUF size, minus tok_embd if on host) + MTP (file + 96 MiB)
// + mmproj weights + engine KV/scratch (InklingEngine::estimate_state_bytes) +
// ~0.42 GiB HIP runtime / code objects / graphs (measured ~0.41 GiB on RX 7900 XT).
namespace {

constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
constexpr double kMiB = 1024.0 * 1024.0;

static size_t file_size_or_zero(const std::string & p) {
    struct stat st;
    if (p.empty() || ::stat(p.c_str(), &st) != 0 || st.st_size <= 0) return 0;
    return (size_t)st.st_size;
}

struct VramProfileIn {
    std::string mode;
    std::string model_path;
    std::string mtp_path;
    std::string mmproj_path;
    bool        vision_on     = false;
    bool        explicit_ctx  = false;
    bool        explicit_kv   = false;
    int         cpu_embd_flag = -1;  // -1 unset, 0 --no-cpu-embd, 1 --cpu-embd
    int         draft_ctx     = DSparkDrafter::DEFAULT_DRAFT_CTX;
};

static const char * kv_name_of(KVType t) {
    return (t == KV_Q4_1) ? "q4_1" : (t == KV_Q4_0) ? "q4_0" : "q8_0";
}

static void apply_vram_profile(EngineConfig & cfg, const VramProfileIn & in) {
    if (in.cpu_embd_flag >= 0) cfg.cpu_embd = (in.cpu_embd_flag == 1);

    size_t dev_free = 0, dev_total = 0;
    if (hipSetDevice(0) != hipSuccess || hipMemGetInfo(&dev_free, &dev_total) != hipSuccess || dev_total == 0) {
        (void)hipGetLastError();
        return;
    }
    const size_t kTightBelow = (size_t)22 * 1024 * 1024 * 1024;
    if (dev_total >= kTightBelow) return;   // 24 GB XTX / 32 GB R9700 & up: zero behavioural change

    std::printf("[vram] tight GPU: %.2f GiB total, %.2f GiB free -> VRAM-aware defaults for unset flags\n",
                (double)dev_total / kGiB, (double)dev_free / kGiB);
    cfg.report_state_estimate = true;

    if (!in.explicit_kv && cfg.kv_type != KV_Q4_1) {
        cfg.kv_type = KV_Q4_1;
        std::printf("[vram]   --kv-type not set -> q4_1 (5.0 bits/val, ~40%% of q8_0 KV bytes; PPL-neutral on this model)\n");
    }

    const bool   mtp_on       = !in.mtp_path.empty();
    const size_t file_b       = file_size_or_zero(in.model_path);
    if (file_b == 0) {
        std::printf("[vram]   cannot stat model '%s'; keeping -c %d\n", in.model_path.c_str(), cfg.max_ctx);
        return;
    }
    const size_t tok_embd_b   = (size_t)VOCAB_PADDED * N_EMBD + (size_t)VOCAB_PADDED * (N_EMBD / 32) * sizeof(__half);
    const size_t est_gpu_full = estimate_gguf_gpu_weight_bytes(in.model_path, false);
    const size_t est_gpu_host = estimate_gguf_gpu_weight_bytes(in.model_path, true);
    const size_t model_b      = (est_gpu_full > 0) ? est_gpu_full : file_b;
    const size_t model_b_host = (est_gpu_host > 0) ? est_gpu_host : (model_b > tok_embd_b ? model_b - tok_embd_b : 0);
    if (model_b > dev_total) {
        std::printf("[vram]   WARNING: model weights (%.2f GiB) exceed total GPU VRAM (%.2f GiB) — "
                    "a >=20 GiB GPU (e.g. Radeon AI PRO R9700 32 GB / RX 7900 XT 20 GB / XTX 24 GB) is required "
                    "for full resident weights.\n",
                    (double)model_b / kGiB, (double)dev_total / kGiB);
    }
    const int    n_slots_est = std::max(1, std::min(cfg.n_slots, (int)MAX_CONCURRENT_SLOTS));
    const size_t mtp_b       = mtp_on
        ? SpecDrafter::estimate_vram_bytes(in.mtp_path, n_slots_est, in.draft_ctx)
        : 0;
    const size_t vis_w_b    = in.vision_on ? file_size_or_zero(in.mmproj_path) : 0;
    const size_t vis_ws_b   = in.vision_on ? VisionEncoder().estimate_max_encode_bytes() : 0;
    const size_t runtime_b  = (size_t)(0.42 * kGiB);   // measured ~0.41 GiB on RX 7900 XT / WSL2 (MTP + vision + graphs)
    const size_t headroom_b = in.vision_on
        ? std::max((size_t)768 * 1024 * 1024, vis_ws_b + (size_t)512 * 1024 * 1024)
        : (size_t)768 * 1024 * 1024;

    // Free VRAM projected after loading everything with `c` and `host_embd`.
    auto projected_free = [&](const EngineConfig & c, bool host_embd) -> double {
        const double used = (double)(host_embd ? model_b_host : model_b) + (double)mtp_b + (double)vis_w_b
                          + (double)runtime_b + (double)InklingEngine::estimate_state_bytes(c, mtp_on);
        return (double)dev_free - used;
    };

    if (in.cpu_embd_flag < 0 && mtp_on && in.vision_on && !cfg.cpu_embd) {
        cfg.cpu_embd = true;
        std::printf("[vram]   --cpu-embd not set, MTP + vision both loaded -> tok_embd in pinned host RAM (+%.1f MiB VRAM)\n",
                    (double)tok_embd_b / kMiB);
    }

    const int     n_slots = n_slots_est;
    const int32_t step    = 1024 * n_slots;          // slot_ctx stays a multiple of 1024 (16 KV pages)
    const int32_t floor_c = std::max(step, 8192);

    if (!in.explicit_ctx) {
        auto fit_ctx = [&](bool host_embd) -> int32_t {
            EngineConfig c = cfg;
            const int32_t hi = (cfg.max_ctx / step) * step;
            for (int32_t ctx = hi; ctx >= floor_c; ctx -= step) {
                c.max_ctx = ctx;
                if (projected_free(c, host_embd) >= (double)headroom_b) return ctx;
            }
            return 0;
        };
        int32_t ctx = fit_ctx(cfg.cpu_embd);
        if (ctx == 0 && !cfg.cpu_embd && in.cpu_embd_flag < 0) {
            cfg.cpu_embd = true;
            std::printf("[vram]   even -c %d does not keep %.0f MiB free -> --cpu-embd auto-enabled\n",
                        floor_c, (double)headroom_b / kMiB);
            ctx = fit_ctx(true);
        }
        if (ctx == 0) {
            ctx = floor_c;
            std::printf("[vram]   WARNING: projected footprint exceeds VRAM even at -c %d; expect OOM or GTT spill "
                        "(drop --mtp / vision, or free VRAM held by other processes)\n", ctx);
        }
        if (ctx != cfg.max_ctx) {
            std::printf("[vram]   -c not set -> auto -c %d (%d slot%s x %d)\n",
                        ctx, n_slots, n_slots > 1 ? "s" : "", n_slots > 1 ? ctx / n_slots : ctx);
            cfg.max_ctx = ctx;
        }
    } else {
        double pf = projected_free(cfg, cfg.cpu_embd);
        if (pf < 1024.0 * kMiB && !cfg.cpu_embd && in.cpu_embd_flag < 0) {
            cfg.cpu_embd = true;
            std::printf("[vram]   explicit -c %d leaves only ~%.0f MiB free -> --cpu-embd auto-enabled (+%.1f MiB)\n",
                        cfg.max_ctx, pf / kMiB, (double)tok_embd_b / kMiB);
            pf = projected_free(cfg, true);
        }
        if (pf < (double)headroom_b) {
            std::printf("[vram]   WARNING: explicit -c %d projects only ~%.0f MiB free VRAM (< %.0f MiB target); "
                        "risk of OOM / PCIe GTT spill\n", cfg.max_ctx, pf / kMiB, (double)headroom_b / kMiB);
        }
    }

    std::printf("[vram]   profile: -c %d | kv=%s | cpu_embd=%s | mtp=%s | vision=%s | projected free after load ~%.0f MiB "
                "(target >= %.0f MiB%s)\n",
                cfg.max_ctx, kv_name_of(cfg.kv_type), cfg.cpu_embd ? "on" : "off",
                mtp_on ? "on" : "off", in.vision_on ? "on" : "off",
                projected_free(cfg, cfg.cpu_embd) / kMiB, (double)headroom_b / kMiB,
                in.vision_on ? ", incl. worst-case ViT workspace" : "");
    std::fflush(stdout);
}

} // namespace

// ============================================================================
// Step 8A: DSpark / DFlash 2 MTP speculative generation loop
// ============================================================================
namespace {

struct MtpSession {
    InklingEngine * eng = nullptr;
    SpecDrafter   * drafter = nullptr;
    float           threshold = 0.8f;
    bool            threshold_explicit = false;
    bool            active = false;

    // telemetry
    long   rounds = 0;
    long   accepted = 0;
    long   m_sum = 0;
    long   tokens = 0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    long   draft_calls = 0;
    long   verify_calls = 0;

    double tok_per_round() const {
        return rounds > 0 ? (1.0 + (double)accepted / (double)rounds) : 0.0;
    }
    double avg_accepted() const { return rounds > 0 ? (double)accepted / (double)rounds : 0.0; }
    double avg_m() const { return rounds > 0 ? (double)m_sum / (double)rounds : 0.0; }
};

bool mtp_session_init(MtpSession & s, const std::string & mtp_path, InklingEngine & eng,
                      float threshold, bool verbose,
                      int draft_ctx = DSparkDrafter::DEFAULT_DRAFT_CTX,
                      bool threshold_explicit = false) {
    static SpecDrafter holder;  // one drafter per process (see mtp_session_init callers)
    s.eng = &eng;
    s.threshold = threshold;
    s.threshold_explicit = threshold_explicit;
    s.drafter = &holder;
    int vocab = VOCAB_UNPADDED;
    if (!s.drafter->init(mtp_path, eng.weights(), eng.max_ctx(), vocab, eng.stream(), draft_ctx, eng.num_slots())) {
        return false;
    }
    if (!eng.enable_mtp_io()) return false;
    eng.set_tap_hook([&s](const uint16_t * taps, const int32_t * toks, int n, int start) {
        s.drafter->commit(taps, n, start);
        if (toks != nullptr) s.drafter->note_tokens(toks, n);
    });
    s.active = true;
    if (verbose) {
        const double mtp_gib = (double)s.drafter->vram_bytes() / (1024.0 * 1024.0 * 1024.0);
        const double tot_gib = (double)(eng.total_vram_bytes() + s.drafter->vram_bytes()) / (1024.0 * 1024.0 * 1024.0);
        std::printf("[mtp] %s drafter online (slots=%d, threshold=%.2f, ctx=%d, head=%d rows, mtp=%.2f GiB, vram=%.2f GiB total)\n",
                    s.drafter->kind_name(), s.drafter->num_slots(), threshold, s.drafter->ctx(),
                    s.drafter->short_rows(), mtp_gib, tot_gib);
        std::fflush(stdout);
    }
    return true;
}

// Greedy speculative generation of `n_gen` tokens from `anchor` at position
// eng.current_pos().  Appends emissions to `out` (and streams them via `emit`).
bool mtp_generate(MtpSession & s, int32_t anchor, int n_gen, std::vector<int32_t> & out,
                  const std::function<void(int32_t)> & emit, double * gen_ms) {
    InklingEngine & eng = *s.eng;
    hipEvent_t ev0 = nullptr, ev1 = nullptr, ev2 = nullptr;
    (void)hipEventCreate(&ev0);
    (void)hipEventCreate(&ev1);
    (void)hipEventCreate(&ev2);
    int emitted = 0;
    std::vector<int32_t> round_tokens(8);
    auto t_start = std::chrono::steady_clock::now();
    while (emitted < n_gen) {
        const int32_t cur_anchor = anchor;
        if (emit) emit(cur_anchor);
        out.push_back(cur_anchor);
        ++emitted;
        if (emitted >= n_gen) break;
        s.drafter->note_tokens(&cur_anchor, 1);

        const int P = eng.current_pos();
        // ---- draft --------------------------------------------------------
        (void)hipEventRecord(ev0, eng.stream());
        DSparkDraft d = s.drafter->draft(cur_anchor, P);
        (void)hipEventRecord(ev1, eng.stream());
        (void)hipStreamSynchronize(eng.stream());
        float draft_ms = 0.0f;
        (void)hipEventElapsedTime(&draft_ms, ev0, ev1);
        s.draft_ms += draft_ms;
        ++s.draft_calls;

        int32_t drafts[8] = {0};
        float conf_f[7] = {0.0f};
        (void)hipMemcpy(conf_f, d.conf, sizeof(float) * 7, hipMemcpyDeviceToHost);
        (void)hipMemcpy(drafts, d.tokens, sizeof(int32_t) * 7, hipMemcpyDeviceToHost);

        // ---- confidence-gated exact verify width (m in 2..8) --------------
        const float eff_thresh = (s.drafter->is_dflash2() && !s.threshold_explicit)
            ? 0.75f : s.threshold;
        int lead = 0;
        while (lead < 7 && conf_f[lead] > eff_thresh) ++lead;
        const int m = std::max(2, std::min(8, lead + 1));
        round_tokens[0] = cur_anchor;
        for (int r = 1; r < m; ++r) round_tokens[(size_t)r] = drafts[r - 1];

        // ---- target verify ------------------------------------------------
        (void)hipEventRecord(ev1, eng.stream());
        if (!eng.verify_step(round_tokens.data(), m, P)) {
            (void)hipEventDestroy(ev0);
            (void)hipEventDestroy(ev1);
            (void)hipEventDestroy(ev2);
            return false;
        }
        (void)hipEventRecord(ev2, eng.stream());
        (void)hipStreamSynchronize(eng.stream());
        float verify_ms = 0.0f;
        (void)hipEventElapsedTime(&verify_ms, ev1, ev2);
        s.verify_ms += verify_ms;
        ++s.verify_calls;

        const int32_t * target = eng.host_target_ids();
        if (std::getenv("INKLING_MTP_DEBUG") != nullptr && s.rounds < 4) {
            {
                const int ck = s.drafter->cand_k();
                std::vector<int32_t> cand((size_t)7 * ck);
                std::vector<float> cval((size_t)7 * ck);
                (void)hipMemcpy(cand.data(), s.drafter->debug_cand_idx(), cand.size() * 4, hipMemcpyDeviceToHost);
                (void)hipMemcpy(cval.data(), s.drafter->debug_cand_val(), cval.size() * 4, hipMemcpyDeviceToHost);
                int in0 = -1, in1 = -1;
                for (int k = 0; k < ck; ++k) {
                    if (cand[(size_t)k] == target[0]) in0 = k;
                    if (cand[(size_t)ck + k] == target[1]) in1 = k;
                }
                std::printf("  [mtp-dbg] target0=%d in_cands=%d (val %.3f) | target1=%d in_cands=%d | base_max0=%.3f\n",
                            target[0], in0, in0 >= 0 ? cval[(size_t)in0] : 0.0f, target[1], in1,
                            *std::max_element(cval.begin(), cval.begin() + ck));
            }
            std::printf("  [mtp-dbg] P=%d m=%d conf=[", P, m);
            for (int i = 0; i < 7; ++i) std::printf("%.3f%s", conf_f[i], i < 6 ? " " : "");
            std::printf("] drafts=[");
            for (int i = 0; i < 7; ++i) std::printf("%d%s", drafts[i], i < 6 ? " " : "");
            std::printf("] target=[");
            for (int i = 0; i < m; ++i) std::printf("%d%s", target[i], i < m - 1 ? " " : "");
            std::printf("]\n");
            std::fflush(stdout);
        }
        int acc = 0;
        while (acc < m - 1 && target[acc] == drafts[acc]) ++acc;
        const int32_t next = target[acc];
        const int commit = acc + 1;
        eng.verify_rollback(P, commit, m);
        s.drafter->commit(eng.taps(), commit, P);

        for (int r = 0; r < acc; ++r) {
            if (emitted >= n_gen) break;
            if (emit) emit(drafts[r]);
            out.push_back(drafts[r]);
            ++emitted;
            s.drafter->note_tokens(&drafts[r], 1);
        }
        ++s.rounds;
        s.accepted += acc;
        s.m_sum += m;
        s.tokens += commit;
        anchor = next;
    }
    auto t_end = std::chrono::steady_clock::now();
    if (gen_ms) *gen_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    (void)hipEventDestroy(ev0);
    (void)hipEventDestroy(ev1);
    (void)hipEventDestroy(ev2);
    return true;
}

void mtp_print_stats(const MtpSession & s, int n_tokens, double ms) {
    if (s.rounds == 0) return;
    const double tps = (ms > 0.0) ? (double)n_tokens / (ms / 1000.0) : 0.0;
    std::printf("[mtp] %d tokens in %.2f ms = %.2f tok/s | rounds=%ld avg_accepted=%.2f tok/round=%.2f avg_m=%.2f\n",
                n_tokens, ms, tps, s.rounds, s.avg_accepted(), s.tok_per_round(), s.avg_m());
    std::printf("[mtp] per round: draft=%.2f ms verify=%.2f ms (%.2f ms/tok wall) | verify m: %ld calls\n",
                s.draft_ms / (double)s.draft_calls, s.verify_ms / (double)s.verify_calls,
                (ms > 0.0 && n_tokens > 0) ? ms / (double)n_tokens : 0.0, s.verify_calls);
    std::fflush(stdout);
}

} // namespace


// ============================================================================
// Step 8A selftest: exactness of the speculative verify / rollback / generation
// ============================================================================
namespace {

struct SelftestResult {
    int failures = 0;
};

void st_fail(SelftestResult & r, const char * what) {
    std::printf("  [FAIL] %s\n", what);
    ++r.failures;
}

int32_t st_argmax(const float * logits, int n) {
    int32_t best = 0;
    for (int i = 1; i < n; ++i) {
        if (logits[i] > logits[best]) best = i;
    }
    return best;
}

bool st_logits_equal(const std::vector<float> & a, const std::vector<float> & b, double * maxdiff) {
    if (a.size() != b.size()) return false;
    double md = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs((double)a[i] - (double)b[i]);
        if (d > md) md = d;
    }
    if (maxdiff) *maxdiff = md;
    return md == 0.0;
}

// Prefill the fixture prompt on a fresh state (and a fresh drafter context).
bool st_prefill_fixture(InklingEngine & eng, SpecDrafter * dr, const std::vector<int32_t> & prompt,
                        std::vector<float> * logits) {
    eng.reset_state();
    if (dr) dr->reset();
    return eng.prefill(prompt, false, logits);
}

// Issue #4: the exact GPU full-vocab sampler against the analytic distribution
// of the same logit row (row 0 of the engine's logits buffer = `logits`, the
// softcapped row the last decode step produced).  Fixed seeds -> deterministic.
//   * Z, p(excl) and the kept set must match the host's double-precision softmax.
//   * N bonus draws (no exclusion) must follow p:            chi-square gate.
//   * N residual draws (excl = argmax) must never return the excluded token and
//     must follow p(x) / (1 - p(argmax)), x != argmax:     chi-square gate.
//   * a min_p run must never leave { x : p(x) >= min_p * p_max }.
int run_selftest_sampler(InklingEngine & eng, const std::vector<float> & logits) {
    const int V = VOCAB_UNPADDED;
    if ((int)logits.size() < V) return 1;
    int failures = 0;
    const int32_t amax = (int32_t)(std::max_element(logits.begin(), logits.begin() + V) - logits.begin());

    // T = 1.5 flattens the row so the tail actually gets exercised.
    const float temp = 1.5f;
    const float inv_t = 1.0f / temp;
    const double mx = (double)logits[(size_t)amax];
    std::vector<double> p((size_t)V);
    double z = 0.0;
    for (int x = 0; x < V; ++x) {
        p[(size_t)x] = std::exp(((double)logits[(size_t)x] - mx) * (double)inv_t);
        z += p[(size_t)x];
    }
    for (double & v : p) v /= z;

    auto chi_square = [&](const std::vector<int> & cnt, int n, int32_t excl, double & chi, int & dof) {
        // Bins: every token with expected count >= 5, plus one pooled tail bin.
        const double pe = (excl >= 0) ? p[(size_t)excl] : 0.0;
        const double norm = 1.0 / (1.0 - pe);
        chi = 0.0;
        dof = -1;
        double tail_e = 0.0;
        long long tail_o = 0;
        for (int x = 0; x < V; ++x) {
            if (x == excl) continue;
            const double e = (double)n * p[(size_t)x] * norm;
            if (e >= 5.0) {
                const double d = (double)cnt[(size_t)x] - e;
                chi += d * d / e;
                ++dof;
            } else {
                tail_e += e;
                tail_o += cnt[(size_t)x];
            }
        }
        if (tail_e >= 5.0) {
            const double d = (double)tail_o - tail_e;
            chi += d * d / tail_e;
            ++dof;
        }
    };

    const int n_draw = 20000;
    for (int mode = 0; mode < 2; ++mode) {
        const int32_t excl = (mode == 0) ? -1 : amax;
        std::vector<int> cnt((size_t)V, 0);
        int bad = 0;
        double z_rel = 0.0, pd_err = 0.0;
        for (int i = 0; i < n_draw; ++i) {
            int32_t tok = -1;
            float st[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            const uint64_t seed = 0x9E3779B97F4A7C15ull * (uint64_t)(i + 1) + (uint64_t)mode;
            if (!eng.sample_rows_full_to_host(1, inv_t, 0.0f, &excl, seed, &tok, st)) { ++bad; break; }
            if (tok < 0 || tok >= V || tok == excl) { ++bad; continue; }
            ++cnt[(size_t)tok];
            if (i == 0) {
                z_rel = std::fabs((double)st[1] / z - 1.0);
                if (excl >= 0) pd_err = std::fabs((double)st[2] / (double)st[1] - p[(size_t)excl]);
            }
        }
        double chi = 0.0;
        int dof = 0;
        chi_square(cnt, n_draw, excl, chi, dof);
        // ~6 sigma above the chi-square mean (dof) for a deterministic, non-flaky gate.
        const double lim = (double)dof + 6.0 * std::sqrt(2.0 * (double)std::max(dof, 1));
        const bool ok = (bad == 0) && (chi <= lim) && (z_rel < 1e-4) && (pd_err < 1e-5);
        std::printf("[selftest] sampler %-8s T=%.1f: %d draws, bad=%d, chi2=%.1f (dof=%d, gate %.1f), |Z/Z_ref-1|=%.2e, |p(excl)-ref|=%.2e, p(argmax)=%.4f -> %s\n",
                    (mode == 0) ? "bonus" : "residual", temp, n_draw, bad, chi, dof, lim, z_rel, pd_err,
                    p[(size_t)amax], ok ? "PASS" : "FAIL");
        if (!ok) ++failures;
    }

    // min_p: no draw may fall outside the kept set.
    {
        const float min_p = 0.05f;
        int out_of_set = 0, bad = 0;
        for (int i = 0; i < 4000; ++i) {
            int32_t tok = -1;
            float st[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            const int32_t excl = -1;
            if (!eng.sample_rows_full_to_host(1, inv_t, min_p, &excl, 0xA5A5ull + (uint64_t)i, &tok, st) ||
                tok < 0 || tok >= V) { ++bad; continue; }
            if (p[(size_t)tok] < (double)min_p * p[(size_t)amax] * (1.0 - 1e-5)) ++out_of_set;
        }
        const bool ok = (bad == 0 && out_of_set == 0);
        std::printf("[selftest] sampler min_p=%.2f: 4000 draws, bad=%d, outside kept set=%d -> %s\n",
                    min_p, bad, out_of_set, ok ? "PASS" : "FAIL");
        if (!ok) ++failures;
    }

    // Heterogeneous batch sampler: 4 items with distinct (inv_t, min_p, seed) must
    // match 4 independent solo draws bit-for-bit (batch-invariance of seeded sampling).
    {
        const int32_t  rows[4]  = { 0, 0, 0, 0 };
        const float    invts[4] = { 1.0f / 0.6f, 1.0f / 1.0f, 1.0f / 1.5f, 1.0f / 2.0f };
        const float    minps[4] = { 0.0f, 0.05f, 0.0f, 0.10f };
        const uint64_t seeds[4] = { 0x1111222233334444ull, 0x5555666677778888ull,
                                    0x9999AAAABBBBCCCCull, 0xDDDDEEEEFFFF0001ull };
        int32_t b_tok[4] = { -1, -1, -1, -1 };
        float   b_st[16] = {};
        int mismatches = 0;
        bool ok = eng.sample_batch_rows_full_to_host(4, rows, invts, minps, seeds, b_tok, b_st);
        if (ok) {
            for (int k = 0; k < 4; ++k) {
                int32_t s_tok = -1;
                float   s_st[4] = {};
                const int32_t excl = -1;
                if (!eng.sample_rows_full_to_host(1, invts[k], minps[k], &excl, seeds[k], &s_tok, s_st) ||
                    s_tok != b_tok[k] || s_st[1] != b_st[4 * k + 1]) {
                    ++mismatches;
                }
            }
        }
        ok = ok && (mismatches == 0);
        std::printf("[selftest] sampler batch(4x heterogeneous): mismatches=%d -> %s\n",
                    mismatches, ok ? "PASS" : "FAIL");
        if (!ok) ++failures;
    }
    std::fflush(stdout);
    return failures;
}

// FP8 prefill gate (selftest --fp8-prefill): one ubatch-sized text prompt prefilled with every GEMM on
// FP16 WMMA and with the NVFP4 MoE on FP8 WMMA; the last-row logits must agree (cos >= 0.997,
// identical argmax, all finite — E4M3's 3-bit mantissa across 24 MoE layers yields cos ~0.9985 on
// NVFP4-All, matching Test 11's single-layer 0.9984 budget while catching any scale/layout defect).
// Leaves the engine with FP8 prefill enabled.
int run_selftest_fp8_prefill(InklingEngine & eng, int32_t min_m) {
    const int M = eng.prefill_ubatch();
    if (!rdna4_fp8_prefill_supported()) {
        std::printf("[selftest] FP8 prefill gate: SKIP (needs an RDNA4 GPU and a gfx1200/gfx1201 build)\n");
        return 0;
    }
    if (min_m >= M) {
        std::printf("[selftest] FP8 prefill gate: SKIP (INKLING_FP8_MIN_M=%d: FP8 never engages at M=%d)\n", min_m, M);
        return 0;
    }
    static const char * kText =
        "The lighthouse keeper climbed the spiral stairs at dusk, counting the iron steps as his father had "
        "taught him. Below, the harbour emptied of fishing boats one by one, their lanterns swinging like "
        "slow pendulums. He trimmed the wick, polished the great lens, and wrote the weather in the log: wind "
        "from the north-east, falling barometer, a long swell rolling in from the open sea.\n\n"
        "In the coastal observatory across the bay, three surveyors compared tide tables from the previous "
        "decade against the copper gauge bolted to the granite jetty. Autumn storms had shifted the sandbar "
        "forty yards south, narrowing the eastern channel that merchant steamers relied on before winter fogs "
        "settled over the estuary. Every Tuesday a clerk sent updated soundings to the harbour master by "
        "telegraph, along with notes on driftwood, buoys that had slipped their moorings, and the migration "
        "of grey seals onto the outer skerries.\n\n"
        "Farther inland, the railway line followed an old Roman road through limestone valleys where apple "
        "orchards bordered terraced pastures. The morning freight carried crates of cider, slate tiles from "
        "the quarry near Penrith, and sacks of winter wheat bound for the granaries in Bristol. At each small "
        "station the fireman stepped down with a long-spouted oil can while the guard exchanged mail pouches "
        "with the postmaster and checked the brass pressure gauge on the brake van.\n\n"
        "During the late nineteenth century, advances in marine chronometers transformed navigation across "
        "open oceans. Watchmakers balanced brass and steel rims to cancel thermal expansion, while jewel "
        "bearings cut friction in the escapement so that a ship six weeks out of port could still determine "
        "its longitude within a couple of nautical miles. Naval hydrographers paired those instruments with "
        "sextant observations at local noon, compiling charts whose depth contours remained accurate for "
        "generations of captains.\n\n"
        "Meanwhile, botanists cataloguing alpine meadows documented how snowmelt timing governs the sequence "
        "of spring blooms. Saxifrages and gentians emerge within days of bare ground appearing along south-"
        "facing ridges, whereas north-facing hollows hold packed drifts well into July. Pollinators track "
        "that moving wave of nectar up the mountainside, linking lowland orchards to high scree slopes in a "
        "seasonal circuit that depends heavily on night-time frost frequency.\n\n"
        "In the municipal archive, librarians restored nineteenth-century architectural drawings on linen "
        "paper using wheat-starch paste and fine Japanese tissue. The folios showed proposed bridges, water "
        "pumping stations, public markets, and cast-iron conservatories—half of them built and still standing, "
        "the other half abandoned after council debates over municipal bonds. Marginalia in faint graphite "
        "recorded the engineers' second thoughts about masonry foundations on clay riverbanks.\n\n"
        "Modern radio telescopes detect faint hydrogen emission lines from galaxies billions of light-years "
        "away by linking dozens of parabolic dishes across continents into a single virtual aperture. Atomic "
        "clocks stamp every waveform with picosecond precision so correlators can align signals recorded in "
        "Chile, South Africa, and northern Europe. When astronomers reconstruct the interference pattern, they "
        "obtain angular resolution fine enough to map cold gas clouds orbiting active galactic nuclei.\n\n"
        "Back in the kitchen of the dockside bakery, the night shift weighed rye flour, warm water, and "
        "sourdough starter into oak troughs before midnight. By four in the morning the brick ovens had been "
        "raked clear of ash, and loaves scored with diagonal slashes went in on long wooden peels. Steam "
        "hissed through the damper vents, turning the crusts mahogany brown just as the first ferry whistle "
        "echoed across the water.\n\n"
        "Geologists drilling sediment cores from the floor of an ancient glacial lake read past climates in "
        "millimetre-thin varves: pale silt layers deposited during summer meltwater surges alternating with "
        "dark organic bands laid down under winter ice. Trapped pollen grains reveal when birch and pine gave "
        "way to oak woodland, and microscopic volcanic glass shards pin down exact eruption dates across "
        "distant basins. Each core tube is split lengthwise, photographed under polarized light, and sampled "
        "at intervals corresponding to single decades.\n\n"
        "Along the shipyard slipway, apprentices steamed oak planks in a long cedar box until the timber "
        "bent smoothly around the curved frames of a thirty-foot cutter. Copper rivets were driven through "
        "pre-drilled holes and peened over roves while the wood was still hot, locking the strakes tight "
        "before the caulking mallet drove spun cotton and pine pitch into the seams. When the hull finally "
        "slid down tallowed timbers into the tide, not a drop seeped into the bilge.\n\n"
        "In computational fluid dynamics, simulating turbulent flow over an airfoil requires balancing mesh "
        "resolution against memory bandwidth. Boundary layers near the leading edge demand thin prismatic "
        "cells to capture shear stress accurately, while the wake far downstream can use coarser hexahedral "
        "blocks. Adaptive refinement schemes monitor vorticity gradients between timesteps, subdividing cells "
        "only where eddies form and coarsening regions where the flow returns to laminar equilibrium.\n\n"
        "By sunrise the wind had veered west and the clouds broke into silver bands above the headland. The "
        "keeper extinguished the lamp, drew the linen curtains across the glass to shield the Fresnel prisms "
        "from direct sun, and descended to the stone courtyard where the supply boat was already tying up "
        "beside the crane with fresh coal, salt pork, and a bundle of newspapers from the mainland.\n";
    BpeTokenizer bpe;
    bpe.init(eng.tokenizer());
    const std::vector<int32_t> para = bpe.encode(kText, /*parse_special=*/false);
    if (para.empty()) {
        std::printf("[selftest] FP8 prefill gate: FAIL (tokenizer produced no tokens)\n");
        return 1;
    }
    std::vector<int32_t> prompt;
    prompt.reserve(M);
    while ((int)prompt.size() < M) {
        prompt.insert(prompt.end(), para.begin(), para.end());
    }
    prompt.resize(M);

    std::vector<float> l16, l8;
    eng.set_fp8_prefill(FP8_PREFILL_OFF);
    eng.reset_state();
    const bool ok16 = eng.prefill(prompt, false, &l16);
    eng.set_fp8_prefill(FP8_PREFILL_MOE);
    eng.reset_state();
    const bool ok8 = eng.prefill(prompt, false, &l8);
    eng.reset_state();
    if (!ok16 || !ok8 || (int)l16.size() < VOCAB_UNPADDED || (int)l8.size() < VOCAB_UNPADDED) {
        std::printf("[selftest] FP8 prefill gate: FAIL (prefill failed)\n");
        return 1;
    }
    int nonfinite = 0;
    double dot = 0.0, n16 = 0.0, n8 = 0.0, max_diff = 0.0;
    for (int v = 0; v < VOCAB_UNPADDED; ++v) {
        if (!std::isfinite(l16[v]) || !std::isfinite(l8[v])) {
            ++nonfinite;
            continue;
        }
        dot += (double)l16[v] * l8[v];
        n16 += (double)l16[v] * l16[v];
        n8  += (double)l8[v] * l8[v];
        max_diff = std::max(max_diff, std::fabs((double)l16[v] - (double)l8[v]));
    }
    const double cos_sim = dot / (std::sqrt(n16 * n8) + 1e-12);
    const int32_t a16 = st_argmax(l16.data(), VOCAB_UNPADDED);
    const int32_t a8  = st_argmax(l8.data(), VOCAB_UNPADDED);
    const bool pass = nonfinite == 0 && cos_sim >= 0.997 && a16 == a8;
    std::printf("[SELFTEST] FP8 vs FP16 prefill (M=%d, min_m=%d): argmax fp16=%d fp8=%d | max_diff=%.5f | "
                "cos_sim=%.7f | non-finite=%d -> %s\n",
                M, min_m, a16, a8, max_diff, cos_sim, nonfinite, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

// Host-RAM prompt cache gate.  Every restored state must continue exactly like a cold
// prefill of the same tokens on that slot.  The reference cold run is repeated once as a
// determinism control: a restored run may not drift more than two cold runs drift from
// each other (0 on a deterministic build).  The prompt is longer than the SWA ring when
// the slot allows it (ring wrap), and the generated tail written after the prompt end is
// longer than the ring slack (swa_cap - SWA_WINDOW) so it overwrites ring rows the
// prompt end still needs.  Cases, for slot 0 and (with --slots >= 2) the last slot:
//   full     : snapshot of prompt+tail taken on s0, restored into a dirty slot
//   rewind   : in-place rewind of prompt+tail to the prompt-end ring checkpoint
//   at-prompt: the s0 snapshot restored at its attached prompt-end ring (tail dropped)
//   increment: a restored snapshot extended by the tail and re-saved incrementally
//              (reusing the restored Global chunks), then restored again
int run_selftest_slot_snapshot(InklingEngine & eng) {
    const int n_slots = eng.num_slots();
    const int dst = n_slots - 1;
    eng.reset_state();
    const int lim = std::min(eng.slot_ctx_limit(0, 1), eng.slot_ctx_limit(dst, 1));
    const int L = std::min(1800, (lim - 64) * 2 / 3);
    const int G = std::min(640, lim - 64 - L);
    if (L < 64 || G < 1) {
        std::printf("[selftest] slot snapshot gate: SKIP (slot context %d too small)\n", lim);
        return 0;
    }
    uint32_t lcg = 0x9e3779b9u;
    auto next_tok = [&]() { lcg = lcg * 1664525u + 1013904223u; return (int32_t)(1000 + (lcg >> 8) % 150000); };
    std::vector<int32_t> prompt((size_t)L), tail((size_t)G), junk((size_t)(L / 2));
    for (auto & t : prompt) t = next_tok();
    for (auto & t : tail) t = next_tok();
    for (auto & t : junk) t = next_tok();
    std::vector<int32_t> full = prompt;
    full.insert(full.end(), tail.begin(), tail.end());
    const int n_dec = 8;
    const int32_t probe = 77;

    auto prefill = [&](int slot, const std::vector<int32_t> & toks) {
        for (size_t off = 0; off < toks.size();) {
            const int n = (int)std::min<size_t>((size_t)eng.prefill_ubatch(), toks.size() - off);
            if (!eng.prefill_slot_chunk(slot, toks.data() + off, n, false)) return false;
            off += (size_t)n;
        }
        return true;
    };
    auto decode_seq = [&](int slot, std::vector<float> & first, std::vector<int32_t> & seq) {
        seq.clear();
        int32_t tok = probe;
        for (int i = 0; i < n_dec; ++i) {
            tok = eng.decode_slot_single(slot, tok, i == 0 ? &first : nullptr);
            seq.push_back(tok);
            if (tok < 0) return false;
        }
        return true;
    };
    auto max_diff = [](const std::vector<float> & a, const std::vector<float> & b) {
        double m = 0.0;
        for (size_t i = 0; i < a.size() && i < b.size(); ++i) m = std::max(m, std::fabs((double)a[i] - (double)b[i]));
        return (a.size() == b.size()) ? m : 1e30;
    };
    using clk = std::chrono::steady_clock;
    auto ms_since = [](clk::time_point t) {
        return std::chrono::duration<double, std::milli>(clk::now() - t).count();
    };

    // s0: prompt -> prompt-end ring -> tail -> full snapshot (+ the prompt-end ring attached).
    InklingEngine::SlotSnapshot snap;
    eng.reset_slot(0, 1);
    bool ok0 = prefill(0, prompt);
    auto t0 = clk::now();
    ok0 = ok0 && eng.save_slot_ring(0, snap.prompt_ring);
    const double ring_ms = ms_since(t0);
    // Same copy into page-locked memory (what the server's prompt-end checkpoints use).
    double ring_pinned_ms = 0.0;
    {
        InklingEngine::SlotRingState pinned_ring;
        const auto tp = clk::now();
        ok0 = ok0 && eng.save_slot_ring(0, pinned_ring, /*pinned=*/true);
        ring_pinned_ms = ms_since(tp);
        if (ok0 && !pinned_ring.pinned()) std::printf("[selftest] slot snapshot: hipHostMalloc failed, pinned ring fell back to pageable\n");
    }
    ok0 = ok0 && prefill(0, tail);
    InklingEngine::SlotRingState pring = std::move(snap.prompt_ring);
    t0 = clk::now();
    ok0 = ok0 && eng.save_slot_snapshot(0, snap);
    const double save_ms = ms_since(t0);
    if (!ok0 || snap.pos != L + G || snap.bytes() != eng.slot_snapshot_bytes(L + G) ||
        pring.pos != L || pring.bytes != eng.slot_ring_bytes(L)) {
        std::printf("[selftest] slot snapshot gate: FAIL (prefill / save)\n");
        return 1;
    }
    snap.prompt_ring = std::move(pring);
    // Raw bandwidth reference: ONE contiguous D2H of the same size into pinned memory.
    // If the ring copy above is much slower, the cost is per-call overhead of the
    // ~200-400 strided copies, not PCIe.
    {
        const size_t nb = snap.prompt_ring.bytes;
        void * d = nullptr;
        void * h = nullptr;
        if (hipMalloc(&d, nb) == hipSuccess && hipHostMalloc(&h, nb, hipHostMallocDefault) == hipSuccess) {
            (void)hipMemcpy(h, d, nb, hipMemcpyDeviceToHost); // warm-up
            const auto tb = clk::now();
            (void)hipMemcpy(h, d, nb, hipMemcpyDeviceToHost);
            const double bms = ms_since(tb);
            std::printf("[selftest] slot snapshot: contiguous pinned D2H of %.1f MiB: %.2f ms (%.1f GB/s)\n",
                        (double)nb / (1024.0 * 1024.0), bms, (double)nb / (bms * 1e6));
        } else {
            (void)hipGetLastError();
            std::printf("[selftest] slot snapshot: contiguous D2H reference skipped (allocation failed)\n");
        }
        if (h) (void)hipHostFree(h);
        if (d) (void)hipFree(d);
    }
    std::printf("[selftest] slot snapshot: %d+%d tok, snapshot %.1f MiB in %.1f ms, prompt-end ring %.1f MiB in "
                "%.1f ms pageable / %.1f ms pinned [%s]\n",
                L, G, (double)(snap.bytes() - snap.prompt_ring.bytes) / (1024.0 * 1024.0), save_ms,
                (double)snap.prompt_ring.bytes / (1024.0 * 1024.0), ring_ms, ring_pinned_ms,
                eng.cache_xfer_packed() ? "packed transfers" : "per-region copies (staging unavailable)");

    // Runs cold(ref) twice, then `restore` (which must leave the slot at ref.size()),
    // and compares the next n_dec greedy steps.
    auto run_case = [&](const char * label, int slot, const std::vector<int32_t> & ref,
                        const std::function<bool()> & restore) {
        std::vector<float> ref_a, ref_b, got;
        std::vector<int32_t> seq_a, seq_b, seq_got;
        // Prefill the reference with the same ubatch boundaries as the restored state
        // (prompt, then tail): different chunking changes the numerics slightly.
        auto pref = [&]() {
            return (ref.size() == full.size()) ? (prefill(slot, prompt) && prefill(slot, tail))
                                               : prefill(slot, ref);
        };
        bool ok = true;
        eng.reset_slot(slot, 1);
        ok = ok && pref() && decode_seq(slot, ref_a, seq_a);
        eng.reset_slot(slot, 1);
        ok = ok && pref() && decode_seq(slot, ref_b, seq_b);
        const auto tr = clk::now();
        ok = ok && restore();
        const double rest_ms = ms_since(tr);
        ok = ok && eng.slot_pos(slot) == (int32_t)ref.size() && decode_seq(slot, got, seq_got);
        const double noise = ok ? max_diff(ref_a, ref_b) : 0.0;
        const double diff  = ok ? max_diff(ref_a, got) : 0.0;
        const bool pass = ok && seq_got == seq_a && diff <= noise;
        std::printf("[SELFTEST] Slot snapshot %-9s -> s%d (%zu tok, restore %.1f ms): "
                    "%d-step greedy %s | max_diff=%.3g (cold-vs-cold %.3g)%s -> %s\n",
                    label, slot, ref.size(), rest_ms, n_dec,
                    (ok && seq_got == seq_a) ? "match" : "MISMATCH", diff, noise,
                    (ok && diff == 0.0) ? " bit-exact" : "", pass ? "PASS" : "FAIL");
        return pass ? 0 : 1;
    };

    int failures = 0;
    std::vector<int> targets = { 0 };
    if (dst != 0) targets.push_back(dst);
    for (int slot : targets) {
        failures += run_case("full", slot, full, [&]() {
            eng.reset_slot(slot, 1);
            return prefill(slot, junk) && eng.restore_slot_snapshot(slot, 1, snap); // over a dirty slot
        });
        failures += run_case("rewind", slot, prompt, [&]() {
            InklingEngine::SlotRingState r;
            eng.reset_slot(slot, 1);
            return prefill(slot, prompt) && eng.save_slot_ring(slot, r, /*pinned=*/true) && prefill(slot, tail) &&
                   eng.rewind_slot_to_ring(slot, r);
        });
        failures += run_case("at-prompt", slot, prompt, [&]() {
            eng.reset_slot(slot, 1);
            return prefill(slot, junk) && eng.restore_slot_snapshot(slot, 1, snap, /*at_prompt=*/true);
        });
        // Incremental re-offload: restore a prompt snapshot, extend it, snapshot again
        // reusing the restored Global chunks (only the tail rows are copied), restore that.
        double inc_ms = 0.0;
        bool inc_size_ok = true;
        failures += run_case("increment", slot, full, [&]() {
            InklingEngine::SlotSnapshot sp, s2;
            eng.reset_slot(slot, 1);
            if (!prefill(slot, prompt) || !eng.save_slot_snapshot(slot, sp)) return false;
            eng.reset_slot(slot, 1);
            if (!prefill(slot, junk) || !eng.restore_slot_snapshot(slot, 1, sp) || !prefill(slot, tail)) return false;
            const auto ti = clk::now();
            if (!eng.save_slot_snapshot(slot, s2, &sp.global, L)) return false;
            inc_ms = ms_since(ti);
            inc_size_ok = sp.global.chunks.empty() && s2.pos == L + G && s2.bytes() == eng.slot_snapshot_bytes(L + G);
            eng.reset_slot(slot, 1);
            return inc_size_ok && prefill(slot, junk) && eng.restore_slot_snapshot(slot, 1, s2);
        });
        std::printf("[selftest] slot snapshot: incremental save of %d new rows into s%d snapshot: %.1f ms%s\n",
                    G, slot, inc_ms, inc_size_ok ? "" : " (SIZE/REUSE CHECK FAILED)");
    }
    eng.reset_state();
    return failures;
}

SelftestResult run_selftest_mtp(InklingEngine & eng, SpecDrafter & dr, float threshold, bool bench,
                                bool threshold_explicit = false) {
    SelftestResult res;
    const std::vector<int32_t> prompt = { 1, 100, 200, 300, 400 };
    const int32_t probe = 77;
    const int32_t tok[MAX_VERIFY_TOKENS] = {
        11, 22, 33, 44, 55, 66, 77, 88, 99, 111, 122, 133, 144, 155, 166, 177
    };

    // ---- (0) drafter GEMV differential ------------------------------------
    (void)dr.debug_gemv_check();
    (void)dr.debug_shortlist_check();
    {
        // anchor sensitivity: the block input must depend on the anchor token
        std::vector<float> l0(N_EMBD);
        const size_t ncand = (size_t)7 * (size_t)dr.cand_k();
        std::vector<float> b0(ncand), b1(ncand);
        (void)hipStreamSynchronize(eng.stream());
        (void)dr.draft(100, 5);
        (void)dr.debug_base_copy(b0.data());
        (void)dr.draft(101, 5);
        (void)dr.debug_base_copy(b1.data());
        double md = 0.0;
        for (size_t i = 0; i < b0.size(); ++i) md = std::max(md, (double)std::fabs((double)b0[i] - (double)b1[i]));
        (void)l0;
        std::printf("[selftest] draft anchor sensitivity (100 vs 101): max |d(logit)| = %.6g\n", md);
        // context sensitivity: same anchor, empty vs populated draft context
        (void)dr.draft(100, 5);
        (void)dr.debug_base_copy(b0.data());
        dr.reset();
        (void)dr.draft(100, 5);
        (void)dr.debug_base_copy(b1.data());
        double mc = 0.0;
        for (size_t i = 0; i < b0.size(); ++i) mc = std::max(mc, (double)std::fabs((double)b0[i] - (double)b1[i]));
        std::printf("[selftest] draft context sensitivity (populated vs reset): max |d(logit)| = %.6g\n", mc);
    }
    {
        std::vector<float> tn(N_EMBD), on(N_EMBD);
        (void)hipMemcpy(tn.data(), eng.weights().tok_norm, tn.size() * 4, hipMemcpyDeviceToHost);
        (void)hipMemcpy(on.data(), eng.weights().output_norm, on.size() * 4, hipMemcpyDeviceToHost);
        double a = 0.0, b = 0.0;
        for (int i = 0; i < N_EMBD; ++i) { a += (double)tn[(size_t)i] * tn[(size_t)i]; b += (double)on[(size_t)i] * on[(size_t)i]; }
        std::printf("[selftest] tok_norm rms=%.4f  output_norm rms=%.4f\n",
                    std::sqrt(a / N_EMBD), std::sqrt(b / N_EMBD));
    }

    // ---- (A) verify(m) == m sequential decode steps ------------------------
    if (std::getenv("INKLING_ST_A1") != nullptr) {
        std::vector<float> ref_logits;
        if (!st_prefill_fixture(eng, nullptr, prompt, nullptr)) { st_fail(res, "prefill"); return res; }
        const int P1 = eng.current_pos();
        const int32_t ra = eng.decode_step(tok[0], &ref_logits);
        if (!st_prefill_fixture(eng, nullptr, prompt, nullptr)) { st_fail(res, "prefill"); return res; }
        if (!eng.verify_step(tok, 1, P1)) { st_fail(res, "verify_step"); return res; }
        std::vector<float> vlog;
        eng.verify_logits_to_host(1, vlog);
        double md = 0.0;
        const bool eq = st_logits_equal(vlog, ref_logits, &md);
        std::printf("  [A1] m=1: argmax %d vs %d, max |d(logit)| = %.6g\n", eng.host_target_ids()[0], ra, md);
        (void)eq;
    }
    {
        std::printf("[selftest] A: verify(m) vs sequential decode (argmax + bit-exact logits)\n");
        for (int m : {2, 4, 8, 16}) {
            std::vector<std::vector<float>> ref_logits((size_t)m);
            std::vector<int32_t> ref_arg((size_t)m, -1);
            if (!st_prefill_fixture(eng, nullptr, prompt, nullptr)) { st_fail(res, "prefill"); return res; }
            const int P = eng.current_pos();
            for (int r = 0; r < m; ++r) {
                ref_arg[(size_t)r] = eng.decode_step(tok[r], &ref_logits[(size_t)r]);
            }
            if (!st_prefill_fixture(eng, nullptr, prompt, nullptr)) { st_fail(res, "prefill"); return res; }
            if (!eng.verify_step(tok, m, P)) { st_fail(res, "verify_step"); return res; }
            const int32_t * tgt = eng.host_target_ids();
            std::vector<float> vlog;
            eng.verify_logits_to_host(m, vlog);
            bool ok = true;
            for (int r = 0; r < m; ++r) {
                if (tgt[r] != ref_arg[(size_t)r]) {
                    std::printf("  [FAIL] m=%d row %d: verify argmax %d != decode %d\n", m, r, tgt[r], ref_arg[(size_t)r]);
                    ok = false;
                }
                std::vector<float> row(vlog.begin() + (size_t)r * VOCAB_UNPADDED,
                                       vlog.begin() + (size_t)(r + 1) * VOCAB_UNPADDED);
                double md = 0.0;
                if (!st_logits_equal(row, ref_logits[(size_t)r], &md)) {
                    std::printf("  [FAIL] m=%d row %d: logits differ (max |d| = %.6g)\n", m, r, md);
                    ok = false;
                }
            }
            if (ok) std::printf("  [ok]   m=%d: %d rows bit-identical to sequential decode\n", m, m);
            if (!ok) ++res.failures;
        }
    }

    // ---- (B) verify_rollback(commit) == decode after `commit` tokens -------
    {
        std::printf("[selftest] B: verify_rollback(commit) vs decode (bit-exact next-step logits)\n");
        for (int m : {2, 4, 8, 16}) {
            bool all_ok = true;
            for (int commit = 1; commit <= m; ++commit) {
                std::vector<float> ref_logits;
                std::vector<std::vector<float>> ref_hists;
                if (!st_prefill_fixture(eng, nullptr, prompt, nullptr)) { st_fail(res, "prefill"); return res; }
                const int P = eng.current_pos();
                for (int r = 0; r < commit; ++r) (void)eng.decode_step(tok[r], nullptr);
                ref_hists.resize((size_t)N_LAYER_SLOTS);
                for (int sl = 0; sl < N_LAYER_SLOTS; ++sl) eng.debug_dump_hist(sl, ref_hists[(size_t)sl]);
                (void)eng.decode_step(probe, &ref_logits);
                if (!st_prefill_fixture(eng, nullptr, prompt, nullptr)) { st_fail(res, "prefill"); return res; }
                if (!eng.verify_step(tok, m, P)) { st_fail(res, "verify_step"); return res; }
                eng.verify_rollback(P, commit, m);
                if (eng.current_pos() != P + commit) {
                    std::printf("  [FAIL] m=%d commit=%d: cur_pos %d != %d\n", m, commit, eng.current_pos(), P + commit);
                    all_ok = false;
                    continue;
                }
                std::vector<float> test_logits;
                (void)eng.decode_step(probe, &test_logits);
                double md = 0.0;
                if (!st_logits_equal(ref_logits, test_logits, &md)) {
                    std::printf("  [FAIL] m=%d commit=%d: next-step logits differ (max |d| = %.6g)\n", m, commit, md);
                    all_ok = false;
                }
            }
            if (all_ok) std::printf("  [ok]   m=%d: rollback exact for commit = 1..%d\n", m, m);
            if (!all_ok) ++res.failures;
        }
    }

    // ---- (C) 64-token greedy parity: plain decode vs MTP ------------------
    {
        std::printf("[selftest] C: 64-token greedy parity (non-MTP vs --mtp)\n");
        std::vector<float> logits;
        if (!st_prefill_fixture(eng, nullptr, prompt, &logits)) { st_fail(res, "prefill"); return res; }
        int32_t cur = st_argmax(logits.data(), VOCAB_UNPADDED);
        std::vector<int32_t> ref;
        for (int i = 0; i < 64; ++i) {
            ref.push_back(cur);
            cur = eng.decode_step(cur, nullptr);
            if (cur < 0) break;
        }
        MtpSession mtp;
        mtp.eng = &eng;
        mtp.drafter = &dr;
        mtp.threshold = threshold;
        mtp.threshold_explicit = threshold_explicit;
        mtp.active = true;
        if (!st_prefill_fixture(eng, &dr, prompt, &logits)) { st_fail(res, "prefill"); return res; }
        cur = st_argmax(logits.data(), VOCAB_UNPADDED);
        dr.reset();
        std::vector<int32_t> got;
        double gen_ms = 0.0;
        if (!mtp_generate(mtp, cur, (int)ref.size(), got, nullptr, &gen_ms)) { st_fail(res, "mtp_generate"); return res; }
        int mismatch = -1;
        for (size_t i = 0; i < ref.size() && i < got.size(); ++i) {
            if (ref[i] != got[i]) { mismatch = (int)i; break; }
        }
        if (got.size() != ref.size()) {
            std::printf("  [FAIL] token count %zu != %zu\n", got.size(), ref.size());
            ++res.failures;
        } else if (mismatch >= 0) {
            std::printf("  [FAIL] mismatch at token %d: non-MTP %d vs MTP %d\n", mismatch, ref[(size_t)mismatch],
                        got[(size_t)mismatch]);
            ++res.failures;
        } else {
            std::printf("  [ok]   all %zu tokens identical\n", ref.size());
        }
        mtp_print_stats(mtp, (int)got.size(), gen_ms);
    }

    // ---- (E) 2-slot fused verify_step_2slot + verify_rollback_2slot -------
    if (eng.num_slots() >= 2) {
        std::printf("[selftest] E: verify_step_2slot(4+4) & verify_rollback_2slot vs independent decode\n");
        const std::vector<int32_t> prompt0 = { 1, 100, 200, 300, 400 };
        const std::vector<int32_t> prompt1 = { 1, 150, 250, 350, 450, 550, 650 };
        const int32_t tok0[4] = { 11, 22, 33, 44 };
        const int32_t tok1[4] = { 55, 66, 77, 88 };
        const int32_t prb0 = 91, prb1 = 92;

        eng.reset_state();
        if (!eng.prefill_slot_chunk(0, prompt0.data(), (int)prompt0.size(), false, nullptr) ||
            !eng.prefill_slot_chunk(1, prompt1.data(), (int)prompt1.size(), false, nullptr)) {
            st_fail(res, "prefill_slot_chunk");
            return res;
        }
        const int P0 = eng.slot_pos(0);
        const int P1 = eng.slot_pos(1);
        std::vector<std::vector<float>> ref0(4), ref1(4);
        int32_t arg0[4], arg1[4];
        for (int r = 0; r < 4; ++r) arg0[r] = eng.decode_slot_single(0, tok0[r], &ref0[(size_t)r]);
        for (int r = 0; r < 4; ++r) arg1[r] = eng.decode_slot_single(1, tok1[r], &ref1[(size_t)r]);

        eng.reset_state();
        (void)eng.prefill_slot_chunk(0, prompt0.data(), (int)prompt0.size(), false, nullptr);
        (void)eng.prefill_slot_chunk(1, prompt1.data(), (int)prompt1.size(), false, nullptr);
        if (!eng.verify_step_2slot(0, tok0, 4, P0, 1, tok1, 4, P1)) {
            st_fail(res, "verify_step_2slot");
            return res;
        }
        const int32_t * tgt = eng.host_target_ids();
        std::vector<float> vlog;
        eng.verify_logits_to_host(8, vlog);
        bool ok_v = true;
        for (int r = 0; r < 4; ++r) {
            std::vector<float> row0(vlog.begin() + (size_t)r * VOCAB_UNPADDED,
                                    vlog.begin() + (size_t)(r + 1) * VOCAB_UNPADDED);
            std::vector<float> row1(vlog.begin() + (size_t)(4 + r) * VOCAB_UNPADDED,
                                    vlog.begin() + (size_t)(5 + r) * VOCAB_UNPADDED);
            double md0 = 0.0, md1 = 0.0;
            if (tgt[r] != arg0[r] || !st_logits_equal(row0, ref0[(size_t)r], &md0)) {
                std::printf("  [FAIL] s0 row %d: argmax %d vs %d, max |d| = %.6g\n", r, tgt[r], arg0[r], md0);
                ok_v = false;
            }
            if (tgt[4 + r] != arg1[r] || !st_logits_equal(row1, ref1[(size_t)r], &md1)) {
                std::printf("  [FAIL] s1 row %d: argmax %d vs %d, max |d| = %.6g\n", r, tgt[4 + r], arg1[r], md1);
                ok_v = false;
            }
        }
        if (ok_v) std::printf("  [ok]   verify_step_2slot(4+4): all 8 rows bit-identical to independent decode\n");
        else ++res.failures;

        bool ok_rb = true;
        for (int c0 = 1; c0 <= 4; ++c0) {
            for (int c1 = 1; c1 <= 4; ++c1) {
                std::vector<float> rlog0, rlog1, tlog0, tlog1;
                eng.reset_state();
                (void)eng.prefill_slot_chunk(0, prompt0.data(), (int)prompt0.size(), false, nullptr);
                (void)eng.prefill_slot_chunk(1, prompt1.data(), (int)prompt1.size(), false, nullptr);
                for (int r = 0; r < c0; ++r) (void)eng.decode_slot_single(0, tok0[r], nullptr);
                for (int r = 0; r < c1; ++r) (void)eng.decode_slot_single(1, tok1[r], nullptr);
                (void)eng.decode_slot_single(0, prb0, &rlog0);
                (void)eng.decode_slot_single(1, prb1, &rlog1);

                eng.reset_state();
                (void)eng.prefill_slot_chunk(0, prompt0.data(), (int)prompt0.size(), false, nullptr);
                (void)eng.prefill_slot_chunk(1, prompt1.data(), (int)prompt1.size(), false, nullptr);
                (void)eng.verify_step_2slot(0, tok0, 4, P0, 1, tok1, 4, P1);
                eng.verify_rollback_2slot(0, P0, c0, 4, 1, P1, c1, 4);
                (void)eng.decode_slot_single(0, prb0, &tlog0);
                (void)eng.decode_slot_single(1, prb1, &tlog1);

                double md0 = 0.0, md1 = 0.0;
                if (!st_logits_equal(rlog0, tlog0, &md0) || !st_logits_equal(rlog1, tlog1, &md1)) {
                    std::printf("  [FAIL] rollback_2slot(c0=%d, c1=%d): max |d| s0=%.6g s1=%.6g\n",
                                c0, c1, md0, md1);
                    ok_rb = false;
                }
            }
        }
        if (ok_rb) std::printf("  [ok]   verify_rollback_2slot: exact for all 16 (commit0, commit1) pairs\n");
        else ++res.failures;

        // ---- (F) Multi-slot drafter parity (BOTH DFlash 2 and DSpark!) -----
        if (dr.supports_multi_slot() && dr.num_slots() >= 2) {
            std::printf("[selftest] F: %s draft_slot (non-zero slot) & draft_nslot vs independent draft_slot\n",
                        dr.kind_name());
            const int n_test = std::min(dr.num_slots(), eng.num_slots());
            const std::vector<int32_t> fp[MAX_CONCURRENT_SLOTS] = {
                prompt0,
                prompt1,
                { 1, 120, 220, 320 },
                { 1, 180, 280, 380, 480, 580 },
                { 1, 130, 230, 330, 430 },
                { 1, 160, 260, 360, 460, 560 },
                { 1, 140, 240, 340 },
                { 1, 170, 270, 370, 470, 570, 670 }
            };
            eng.reset_state();
            dr.reset();
            eng.set_slot_tap_hook([&](int s, const uint16_t * taps, int row_off,
                                      const int32_t * toks, int n, int start) {
                dr.commit_slot(s, taps, n, start, row_off);
                if (toks != nullptr) dr.note_tokens(toks, n);
            });
            for (int s = 0; s < n_test; ++s) {
                (void)eng.prefill_slot_chunk(s, fp[s].data(), (int)fp[s].size(), false, nullptr);
            }
            eng.clear_slot_tap_hook();

            // Verify non-zero slot (slot 1) draft_slot matches slot 0 when given identical prompt
            {
                DSparkDraft s1a = dr.draft_slot(1, 200, eng.slot_pos(1), 1);
                int32_t t1a[7] = {}, t0b[7] = {};
                float   c1a[7] = {}, c0b[7] = {};
                (void)hipMemcpy(t1a, s1a.tokens, sizeof(t1a), hipMemcpyDeviceToHost);
                (void)hipMemcpy(c1a, s1a.conf,   sizeof(c1a), hipMemcpyDeviceToHost);
                // Re-prefill prompt1 on slot 0 into a clean slot 0 (preserving shortlist)
                eng.reset_slot(0, 1);
                dr.reset_slot(0);
                eng.set_slot_tap_hook([&](int s, const uint16_t * taps, int row_off,
                                          const int32_t * toks, int n, int start) {
                    dr.commit_slot(s, taps, n, start, row_off);
                    if (toks != nullptr) dr.note_tokens(toks, n);
                });
                (void)eng.prefill_slot_chunk(0, prompt1.data(), (int)prompt1.size(), false, nullptr);
                eng.clear_slot_tap_hook();
                DSparkDraft s0b = dr.draft_slot(0, 200, eng.slot_pos(0), 0);
                (void)hipMemcpy(t0b, s0b.tokens, sizeof(t0b), hipMemcpyDeviceToHost);
                (void)hipMemcpy(c0b, s0b.conf,   sizeof(c0b), hipMemcpyDeviceToHost);
                bool ok_nz = true;
                double md_nz = 0.0;
                for (int i = 0; i < 7; ++i) {
                    if (t1a[i] != t0b[i]) ok_nz = false;
                    md_nz = std::max(md_nz, (double)std::fabs((double)c1a[i] - (double)c0b[i]));
                }
                if (ok_nz && md_nz <= 1e-6) {
                    std::printf("  [ok]   draft_slot(1) == draft_slot(0) on identical prompt: max |d(conf)| = %.6g\n", md_nz);
                } else {
                    std::printf("  [FAIL] draft_slot(1) vs draft_slot(0) mismatch (ok_tok=%d, max |d(conf)|=%.6g)\n",
                                (int)ok_nz, md_nz);
                    ++res.failures;
                }
                // Verify zero cross-slot contamination inside draft_nslot(2) on identical prompts (bit-exact!)
                {
                    const int eq_slots[2] = { 0, 1 };
                    const int32_t eq_anc[2] = { 200, 200 };
                    const int eq_pos[2] = { eng.slot_pos(0), eng.slot_pos(1) };
                    DSparkDraft eq_outs[2] = {};
                    if (!dr.draft_nslot(2, eq_slots, eq_anc, eq_pos, eq_outs)) {
                        st_fail(res, "draft_nslot(2 identical)");
                        return res;
                    }
                    int32_t et0[7] = {}, et1[7] = {};
                    float   ec0[7] = {}, ec1[7] = {};
                    (void)hipMemcpy(et0, eq_outs[0].tokens, sizeof(et0), hipMemcpyDeviceToHost);
                    (void)hipMemcpy(ec0, eq_outs[0].conf,   sizeof(ec0), hipMemcpyDeviceToHost);
                    (void)hipMemcpy(et1, eq_outs[1].tokens, sizeof(et1), hipMemcpyDeviceToHost);
                    (void)hipMemcpy(ec1, eq_outs[1].conf,   sizeof(ec1), hipMemcpyDeviceToHost);
                    bool ok_iso = true;
                    double md_iso = 0.0;
                    for (int i = 0; i < 7; ++i) {
                        if (et0[i] != et1[i]) ok_iso = false;
                        md_iso = std::max(md_iso, (double)std::fabs((double)ec0[i] - (double)ec1[i]));
                    }
                    if (ok_iso && md_iso == 0.0) {
                        std::printf("  [ok]   %s draft_nslot(2) slot isolation (identical prompts): bit-exact (max |d(conf)| = 0)\n",
                                    dr.kind_name());
                    } else {
                        std::printf("  [FAIL] %s draft_nslot(2) slot isolation mismatch (ok_tok=%d, max |d(conf)|=%.6g)\n",
                                    dr.kind_name(), (int)ok_iso, md_iso);
                        ++res.failures;
                    }
                }
                // Restore slot 0 to prompt0
                eng.reset_slot(0, 1);
                dr.reset_slot(0);
                eng.set_slot_tap_hook([&](int s, const uint16_t * taps, int row_off,
                                          const int32_t * toks, int n, int start) {
                    dr.commit_slot(s, taps, n, start, row_off);
                    if (toks != nullptr) dr.note_tokens(toks, n);
                });
                (void)eng.prefill_slot_chunk(0, prompt0.data(), (int)prompt0.size(), false, nullptr);
                eng.clear_slot_tap_hook();
            }

            // Reference independent draft_slot for all n_test slots
            int     slots_n[MAX_CONCURRENT_SLOTS] = {};
            int32_t anc_n[MAX_CONCURRENT_SLOTS]   = {};
            int     pos_n[MAX_CONCURRENT_SLOTS]   = {};
            int32_t ref_t[MAX_CONCURRENT_SLOTS][7] = {}, got_t[MAX_CONCURRENT_SLOTS][7] = {};
            float   ref_c[MAX_CONCURRENT_SLOTS][7] = {}, got_c[MAX_CONCURRENT_SLOTS][7] = {};
            for (int s = 0; s < n_test; ++s) {
                slots_n[s] = s;
                anc_n[s]   = (s + 1) * 100;
                pos_n[s]   = eng.slot_pos(s);
                DSparkDraft ds = dr.draft_slot(s, anc_n[s], pos_n[s], s);
                (void)hipMemcpy(ref_t[s], ds.tokens, sizeof(ref_t[s]), hipMemcpyDeviceToHost);
                (void)hipMemcpy(ref_c[s], ds.conf,   sizeof(ref_c[s]), hipMemcpyDeviceToHost);
            }

            // Check draft_nslot(k) for k = 2, 4, n_test:
            //   (1) Bit-exact permutation invariance: draft_nslot({0..k-1}) == draft_nslot({k-1..0})
            //       (proves 0 cross-slot contamination and exact slot indexing at every batch size).
            //   (2) High agreement vs solo GEMV draft_slot (expected tiny FP16 WMMA vs GEMV rounding
            //       can occasionally flip a near-tie autoregressive draft token on synthetic prompts).
            std::vector<int> test_ks = { 2 };
            if (n_test >= 4) test_ks.push_back(4);
            if (n_test > 4)  test_ks.push_back(n_test);
            int32_t wmma4_t[MAX_CONCURRENT_SLOTS][7] = {};
            float   wmma4_c[MAX_CONCURRENT_SLOTS][7] = {};
            bool    has_wmma4 = false;
            for (int k : test_ks) {
                if (k > n_test) continue;
                DSparkDraft outs_k[MAX_CONCURRENT_SLOTS] = {};
                if (!dr.draft_nslot(k, slots_n, anc_n, pos_n, outs_k)) {
                    st_fail(res, "draft_nslot");
                    return res;
                }
                for (int s = 0; s < k; ++s) {
                    (void)hipMemcpy(got_t[s], outs_k[s].tokens, sizeof(got_t[s]), hipMemcpyDeviceToHost);
                    (void)hipMemcpy(got_c[s], outs_k[s].conf,   sizeof(got_c[s]), hipMemcpyDeviceToHost);
                    if (k == 4) {
                        std::memcpy(wmma4_t[s], got_t[s], sizeof(got_t[s]));
                        std::memcpy(wmma4_c[s], got_c[s], sizeof(got_c[s]));
                    }
                }
                if (k == 4) has_wmma4 = true;
                // Reversed slot order check (same WMMA path -> must be bit-identical!)
                int rev_slots[MAX_CONCURRENT_SLOTS] = {};
                int32_t rev_anc[MAX_CONCURRENT_SLOTS] = {};
                int rev_pos[MAX_CONCURRENT_SLOTS] = {};
                DSparkDraft outs_rev[MAX_CONCURRENT_SLOTS] = {};
                for (int i = 0; i < k; ++i) {
                    const int s = k - 1 - i;
                    rev_slots[i] = slots_n[s];
                    rev_anc[i]   = anc_n[s];
                    rev_pos[i]   = pos_n[s];
                }
                if (!dr.draft_nslot(k, rev_slots, rev_anc, rev_pos, outs_rev)) {
                    st_fail(res, "draft_nslot(reversed)");
                    return res;
                }
                bool ok_perm = true;
                double md_perm = 0.0;
                for (int i = 0; i < k; ++i) {
                    const int s = k - 1 - i;
                    int32_t rt[7] = {};
                    float   rc[7] = {};
                    (void)hipMemcpy(rt, outs_rev[i].tokens, sizeof(rt), hipMemcpyDeviceToHost);
                    (void)hipMemcpy(rc, outs_rev[i].conf,   sizeof(rc), hipMemcpyDeviceToHost);
                    for (int r = 0; r < 7; ++r) {
                        if (rt[r] != got_t[s][r]) ok_perm = false;
                        md_perm = std::max(md_perm, (double)std::fabs((double)rc[r] - (double)got_c[s][r]));
                    }
                }
                int tok_match = 0;
                double mcdk_match = 0.0;
                for (int s = 0; s < k; ++s) {
                    bool prefix_same = true;
                    for (int i = 0; i < 7; ++i) {
                        if (ref_t[s][i] == got_t[s][i]) {
                            ++tok_match;
                            if (prefix_same) {
                                mcdk_match = std::max(mcdk_match, (double)std::fabs((double)ref_c[s][i] - (double)got_c[s][i]));
                            }
                        } else {
                            prefix_same = false;
                        }
                    }
                }
                const bool ok_wmma = (tok_match * 10 >= k * 7 * 9) && (mcdk_match <= 0.05);
                if (ok_perm && md_perm == 0.0 && ok_wmma) {
                    std::printf("  [ok]   %s draft_nslot(%d): permutation bit-exact (0 diff), WMMA vs GEMV %d/%d tok match, max |d(conf)|=%.6g\n",
                                dr.kind_name(), k, tok_match, k * 7, mcdk_match);
                } else {
                    std::printf("  [FAIL] %s draft_nslot(%d) mismatch (perm=%d md_perm=%.6g, wmma_match=%d/%d, max |d(conf)|=%.6g)\n",
                                dr.kind_name(), k, (int)ok_perm, md_perm, tok_match, k * 7, mcdk_match);
                    ++res.failures;
                }
            }
            // Non-contiguous slot subset test (e.g. slots {1, 3} when n_test >= 4):
            //   (1) Bit-exact agreement against draft_nslot(4) on slots 1 & 3 (0 diff, 14/14 tokens),
            //       proving true multi-slot subsetting/permutation invariance.
            //   (2) WMMA-vs-GEMV sanity check with the same near-tie tolerance as draft_nslot(4).
            if (n_test >= 4 && has_wmma4) {
                const int sub_slots[2] = { 1, 3 };
                const int32_t sub_anc[2] = { anc_n[1], anc_n[3] };
                const int sub_pos[2] = { pos_n[1], pos_n[3] };
                DSparkDraft sub_outs[2] = {};
                if (!dr.draft_nslot(2, sub_slots, sub_anc, sub_pos, sub_outs)) {
                    st_fail(res, "draft_nslot(subset {1,3})");
                    return res;
                }
                bool ok_exact = true;
                double md_exact = 0.0;
                int tok_match_sub = 0;
                double md_gemv_sub = 0.0;
                for (int i = 0; i < 2; ++i) {
                    const int s = sub_slots[i];
                    int32_t gt[7] = {};
                    float   gc[7] = {};
                    (void)hipMemcpy(gt, sub_outs[i].tokens, sizeof(gt), hipMemcpyDeviceToHost);
                    (void)hipMemcpy(gc, sub_outs[i].conf,   sizeof(gc), hipMemcpyDeviceToHost);
                    bool prefix_same = true;
                    for (int r = 0; r < 7; ++r) {
                        if (gt[r] != wmma4_t[s][r]) ok_exact = false;
                        md_exact = std::max(md_exact, (double)std::fabs((double)gc[r] - (double)wmma4_c[s][r]));
                        if (gt[r] == ref_t[s][r]) {
                            ++tok_match_sub;
                            if (prefix_same) {
                                md_gemv_sub = std::max(md_gemv_sub, (double)std::fabs((double)gc[r] - (double)ref_c[s][r]));
                            }
                        } else {
                            prefix_same = false;
                        }
                    }
                }
                const bool ok_wmma_sub = (tok_match_sub * 10 >= 14 * 9) && (md_gemv_sub <= 0.05);
                if (ok_exact && md_exact == 0.0 && ok_wmma_sub) {
                    std::printf("  [ok]   %s draft_nslot({1,3} non-contiguous): bit-exact vs draft_nslot(4) (14/14, 0 diff), WMMA vs GEMV %d/14 tok match, max |d(conf)|=%.6g\n",
                                dr.kind_name(), tok_match_sub, md_gemv_sub);
                } else {
                    std::printf("  [FAIL] %s draft_nslot({1,3}) mismatch (exact=%d md_exact=%.6g, wmma_match=%d/14, max |d(conf)|=%.6g)\n",
                                dr.kind_name(), (int)ok_exact, md_exact, tok_match_sub, md_gemv_sub);
                    ++res.failures;
                }
            }
        }

        // ---- (G) N-slot verify_step_nslot + hetero m=1..4 + rollback (<= MAX_VERIFY_TOKENS=16) ----
        if (eng.num_slots() >= 4) {
            const int ns_g = eng.num_slots();
            const int m_uni = std::max(2, std::min(4, MAX_VERIFY_TOKENS / ns_g)); // 4 for s4, 2 for s8
            std::printf("[selftest] G: verify_step_nslot(%d slots, %dx%d=%d + hetero m=1..4) & verify_rollback_nslot\n",
                        ns_g, ns_g, m_uni, ns_g * m_uni);
            const std::vector<int32_t> pn[MAX_CONCURRENT_SLOTS] = {
                { 1, 100, 200, 300, 400 },
                { 1, 150, 250, 350, 450, 550, 650 },
                { 1, 120, 220, 320 },
                { 1, 180, 280, 380, 480, 580 },
                { 1, 130, 230, 330, 430 },
                { 1, 160, 260, 360, 460, 560 },
                { 1, 140, 240, 340 },
                { 1, 170, 270, 370, 470, 570, 670 }
            };
            const int32_t tkn[MAX_CONCURRENT_SLOTS][4] = {
                { 11, 22, 33, 44 },   { 55, 66, 77, 88 },
                { 99, 111, 122, 133 }, { 144, 155, 166, 177 },
                { 188, 199, 211, 222 }, { 233, 244, 255, 266 },
                { 277, 288, 299, 311 }, { 322, 333, 344, 355 }
            };
            const int32_t prbn[MAX_CONCURRENT_SLOTS] = { 91, 92, 93, 94, 95, 96, 97, 98 };
            int slotsn[MAX_CONCURRENT_SLOTS] = {};
            int msn[MAX_CONCURRENT_SLOTS]    = {};
            const int32_t * ptrsn[MAX_CONCURRENT_SLOTS] = {};
            for (int s = 0; s < ns_g; ++s) {
                slotsn[s] = s;
                msn[s]    = m_uni;
                ptrsn[s]  = tkn[s];
            }

            eng.reset_state();
            for (int s = 0; s < ns_g; ++s) {
                if (!eng.prefill_slot_chunk(s, pn[s].data(), (int)pn[s].size(), false, nullptr)) {
                    st_fail(res, "prefill_slot_chunk(n)");
                    return res;
                }
            }
            int posn[MAX_CONCURRENT_SLOTS] = {};
            for (int s = 0; s < ns_g; ++s) posn[s] = eng.slot_pos(s);
            std::vector<std::vector<float>> refn[MAX_CONCURRENT_SLOTS];
            int32_t argn[MAX_CONCURRENT_SLOTS][4] = {};
            for (int s = 0; s < ns_g; ++s) {
                refn[s].resize(4);
                for (int r = 0; r < 4; ++r) {
                    argn[s][r] = eng.decode_slot_single(s, tkn[s][r], &refn[s][(size_t)r]);
                }
            }

            eng.reset_state();
            for (int s = 0; s < ns_g; ++s) {
                (void)eng.prefill_slot_chunk(s, pn[s].data(), (int)pn[s].size(), false, nullptr);
            }
            if (!eng.verify_step_nslot(ns_g, slotsn, ptrsn, msn, posn)) {
                st_fail(res, "verify_step_nslot(n)");
                return res;
            }
            const int32_t * tgtn = eng.host_target_ids();
            std::vector<float> vlogn;
            eng.verify_logits_to_host(ns_g * m_uni, vlogn);
            bool ok_vn = true;
            for (int s = 0; s < ns_g; ++s) {
                for (int r = 0; r < m_uni; ++r) {
                    const int idx = s * m_uni + r;
                    std::vector<float> row(vlogn.begin() + (size_t)idx * VOCAB_UNPADDED,
                                           vlogn.begin() + (size_t)(idx + 1) * VOCAB_UNPADDED);
                    double md = 0.0;
                    if (tgtn[idx] != argn[s][r] || !st_logits_equal(row, refn[s][(size_t)r], &md)) {
                        std::printf("  [FAIL] s%d row %d: argmax %d vs %d, max |d| = %.6g\n",
                                    s, r, tgtn[idx], argn[s][r], md);
                        ok_vn = false;
                    }
                }
            }
            if (ok_vn) std::printf("  [ok]   verify_step_nslot(%dx%d=%d): all %d rows bit-identical to independent decode\n",
                                   ns_g, m_uni, ns_g * m_uni, ns_g * m_uni);
            else ++res.failures;

            // Always test 4x4=16 explicitly even when ns_g > 4 (tests non-0 subset {1,3,5,7} too!)
            if (ns_g > 4) {
                const int sub4[4] = { 1, 3, 5, 7 };
                const int ms4[4]  = { 4, 4, 4, 4 };
                const int32_t * ptr4[4] = { tkn[1], tkn[3], tkn[5], tkn[7] };
                const int pos4[4] = { posn[1], posn[3], posn[5], posn[7] };
                eng.reset_state();
                for (int i = 0; i < 4; ++i) {
                    (void)eng.prefill_slot_chunk(sub4[i], pn[sub4[i]].data(), (int)pn[sub4[i]].size(), false, nullptr);
                }
                if (!eng.verify_step_nslot(4, sub4, ptr4, ms4, pos4)) {
                    st_fail(res, "verify_step_nslot(4x4=16 subset)");
                    return res;
                }
                const int32_t * tgt4 = eng.host_target_ids();
                eng.verify_logits_to_host(16, vlogn);
                bool ok4 = true;
                for (int i = 0; i < 4; ++i) {
                    const int s = sub4[i];
                    for (int r = 0; r < 4; ++r) {
                        const int idx = i * 4 + r;
                        std::vector<float> row(vlogn.begin() + (size_t)idx * VOCAB_UNPADDED,
                                               vlogn.begin() + (size_t)(idx + 1) * VOCAB_UNPADDED);
                        double md = 0.0;
                        if (tgt4[idx] != argn[s][r] || !st_logits_equal(row, refn[s][(size_t)r], &md)) {
                            std::printf("  [FAIL] 4x4 subset s%d row %d: argmax %d vs %d, max |d| = %.6g\n",
                                        s, r, tgt4[idx], argn[s][r], md);
                            ok4 = false;
                        }
                    }
                }
                if (ok4) std::printf("  [ok]   verify_step_nslot(4x4=16 on slots {1,3,5,7}): all 16 rows bit-identical\n");
                else ++res.failures;
            }

            // Heterogeneous ms including m = 1, bounded so total <= MAX_VERIFY_TOKENS (16)
            int ms_het[MAX_CONCURRENT_SLOTS] = {};
            int cm_het[MAX_CONCURRENT_SLOTS] = {};
            int tot_het = 0;
            for (int s = 0; s < ns_g; ++s) {
                ms_het[s] = (ns_g <= 4) ? ((s % 4) + 1) : ((s % 3 == 0) ? 1 : ((s % 3 == 1) ? 2 : 3));
                cm_het[s] = (ms_het[s] == 1) ? 1 : (ms_het[s] - 1);
                tot_het  += ms_het[s];
            }
            while (tot_het > MAX_VERIFY_TOKENS) {
                for (int s = ns_g - 1; s >= 0 && tot_het > MAX_VERIFY_TOKENS; --s) {
                    if (ms_het[s] > 1) {
                        --ms_het[s];
                        cm_het[s] = std::min(cm_het[s], ms_het[s]);
                        --tot_het;
                    }
                }
            }
            eng.reset_state();
            for (int s = 0; s < ns_g; ++s) {
                (void)eng.prefill_slot_chunk(s, pn[s].data(), (int)pn[s].size(), false, nullptr);
            }
            if (!eng.verify_step_nslot(ns_g, slotsn, ptrsn, ms_het, posn)) {
                st_fail(res, "verify_step_nslot(hetero m=1..4)");
                return res;
            }
            eng.verify_logits_to_host(tot_het, vlogn);
            bool ok_het = true;
            int roff = 0;
            for (int s = 0; s < ns_g; ++s) {
                for (int r = 0; r < ms_het[s]; ++r) {
                    const int idx = roff + r;
                    std::vector<float> row(vlogn.begin() + (size_t)idx * VOCAB_UNPADDED,
                                           vlogn.begin() + (size_t)(idx + 1) * VOCAB_UNPADDED);
                    double md = 0.0;
                    if (!st_logits_equal(row, refn[s][(size_t)r], &md)) {
                        std::printf("  [FAIL] hetero s%d(m=%d) row %d: max |d| = %.6g\n",
                                    s, ms_het[s], r, md);
                        ok_het = false;
                    }
                }
                roff += ms_het[s];
            }
            if (ok_het) std::printf("  [ok]   verify_step_nslot(hetero m=1..4, tot=%d): all rows bit-identical\n", tot_het);
            else ++res.failures;

            int cm_cases[3][MAX_CONCURRENT_SLOTS] = {};
            for (int s = 0; s < ns_g; ++s) {
                cm_cases[0][s] = (s % m_uni) + 1;
                cm_cases[1][s] = m_uni - (s % m_uni);
                cm_cases[2][s] = cm_het[s];
            }
            bool ok_rbn = true;
            for (int ci = 0; ci < 3; ++ci) {
                const int * cur_ms = (ci == 2) ? ms_het : msn;
                std::vector<float> rlog[MAX_CONCURRENT_SLOTS], tlog[MAX_CONCURRENT_SLOTS];
                eng.reset_state();
                for (int s = 0; s < ns_g; ++s) {
                    (void)eng.prefill_slot_chunk(s, pn[s].data(), (int)pn[s].size(), false, nullptr);
                    for (int r = 0; r < cm_cases[ci][s]; ++r) {
                        (void)eng.decode_slot_single(s, tkn[s][r], nullptr);
                    }
                    (void)eng.decode_slot_single(s, prbn[s], &rlog[s]);
                }

                eng.reset_state();
                for (int s = 0; s < ns_g; ++s) {
                    (void)eng.prefill_slot_chunk(s, pn[s].data(), (int)pn[s].size(), false, nullptr);
                }
                (void)eng.verify_step_nslot(ns_g, slotsn, ptrsn, cur_ms, posn);
                eng.verify_rollback_nslot(ns_g, slotsn, posn, cm_cases[ci], cur_ms);
                for (int s = 0; s < ns_g; ++s) {
                    (void)eng.decode_slot_single(s, prbn[s], &tlog[s]);
                    double md = 0.0;
                    if (!st_logits_equal(rlog[s], tlog[s], &md)) {
                        std::printf("  [FAIL] rollback_nslot case %d s%d: max |d| = %.6g\n", ci, s, md);
                        ok_rbn = false;
                    }
                }
            }
            if (ok_rbn) std::printf("  [ok]   verify_rollback_nslot(%d): exact across heterogeneous commit & m=1..4 vectors\n", ns_g);
            else ++res.failures;
            std::printf("  [info] graph captures: commit=%d draft=%d verify_nslot=%d (cache=%zu)\n",
                        dr.commit_graph_captures(), dr.draft_graph_captures(),
                        eng.verify_nslot_graph_captures(), eng.verify_nslot_graph_cache_size());
        }
        eng.reset_state();
    }

    // ---- (D) timing breakdown for Step 8B ---------------------------------
    if (bench) {
        std::printf("[selftest] D: verify(m) / draft timing breakdown (%s)\n", dr.kind_name());
        std::vector<float> logits;
        if (!st_prefill_fixture(eng, nullptr, prompt, &logits)) { st_fail(res, "prefill"); return res; }
        const int32_t tokv[MAX_VERIFY_TOKENS] = {
            11, 22, 33, 44, 55, 66, 77, 88, 99, 111, 122, 133, 144, 155, 166, 177
        };
        for (int m : {1, 2, 4, 8, 16}) {
            const int reps = (m == 1) ? 16 : (m == 2 ? 8 : 4);
            (void)eng.verify_step(tokv, m, eng.current_pos()); // warm
            hipEvent_t e0, e1;
            (void)hipEventCreate(&e0);
            (void)hipEventCreate(&e1);
            (void)hipEventRecord(e0, eng.stream());
            for (int i = 0; i < reps; ++i) {
                (void)eng.verify_step(tokv, m, eng.current_pos());
            }
            (void)hipEventRecord(e1, eng.stream());
            (void)hipStreamSynchronize(eng.stream());
            float ms = 0.0f;
            (void)hipEventElapsedTime(&ms, e0, e1);
            std::printf("  verify m=%d: %.3f ms/call (%.3f ms per row)\n", m, ms / reps, ms / reps / m);
            (void)hipEventDestroy(e0);
            (void)hipEventDestroy(e1);
        }
        {
            const int reps = 8;
            (void)dr.draft(1000, eng.current_pos());
            hipEvent_t e0, e1;
            (void)hipEventCreate(&e0);
            (void)hipEventCreate(&e1);
            (void)hipEventRecord(e0, eng.stream());
            for (int i = 0; i < reps; ++i) (void)dr.draft(1000 + i, eng.current_pos());
            (void)hipEventRecord(e1, eng.stream());
            (void)hipStreamSynchronize(eng.stream());
            float ms = 0.0f;
            (void)hipEventElapsedTime(&ms, e0, e1);
            std::printf("  draft_1slot: %.3f ms/call (ctx=%d)\n", ms / reps, dr.ctx());
            (void)hipEventDestroy(e0);
            (void)hipEventDestroy(e1);
        }
        if (dr.supports_multi_slot() && dr.num_slots() >= 2) {
            for (int ns : {2, 3, 4, 6, 8}) {
                if (ns > dr.num_slots()) continue;
                const int reps = 8;
                const int slots[8] = {0, 1, 2, 3, 4, 5, 6, 7};
                int32_t anc[8] = {1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000};
                int pos[8] = {};
                for (int s = 0; s < 8; ++s) pos[s] = eng.current_pos();
                DSparkDraft outs[8] = {};
                (void)dr.draft_nslot(ns, slots, anc, pos, outs);
                hipEvent_t e0, e1;
                (void)hipEventCreate(&e0);
                (void)hipEventCreate(&e1);
                (void)hipEventRecord(e0, eng.stream());
                for (int i = 0; i < reps; ++i) {
                    for (int s = 0; s < ns; ++s) anc[s] = (s + 1) * 1000 + i;
                    (void)dr.draft_nslot(ns, slots, anc, pos, outs);
                }
                (void)hipEventRecord(e1, eng.stream());
                (void)hipStreamSynchronize(eng.stream());
                float ms = 0.0f;
                (void)hipEventElapsedTime(&ms, e0, e1);
                std::printf("  draft_%dslot: %.3f ms/call (%.3f ms per slot)\n", ns, ms / reps, ms / reps / (float)ns);
                (void)hipEventDestroy(e0);
                (void)hipEventDestroy(e1);
            }
        }
        if (eng.num_slots() >= 2) {
            const int pairs[][2] = { {2, 4}, {4, 4}, {6, 2}, {8, 2} };
            for (const auto & pr : pairs) {
                const int ns = pr[0];
                const int m_each = pr[1];
                if (ns > eng.num_slots()) continue;
                const int reps = 6;
                eng.reset_state();
                const int slots[8] = {0, 1, 2, 3, 4, 5, 6, 7};
                int ms_arr[8] = {};
                for (int s = 0; s < ns; ++s) ms_arr[s] = m_each;
                const int32_t tks[8][4] = {
                    {11, 22, 33, 44}, {55, 66, 77, 88}, {99, 111, 122, 133}, {144, 155, 166, 177},
                    {188, 199, 211, 222}, {233, 244, 255, 266}, {277, 288, 299, 311}, {322, 333, 344, 355}
                };
                const int32_t * ptrs[8] = {tks[0], tks[1], tks[2], tks[3], tks[4], tks[5], tks[6], tks[7]};
                for (int s = 0; s < ns; ++s) {
                    (void)eng.prefill_slot_chunk(s, prompt.data(), (int)prompt.size(), false, nullptr);
                }
                int pos[8] = {};
                for (int s = 0; s < ns; ++s) pos[s] = eng.slot_pos(s);
                (void)eng.verify_step_nslot(ns, slots, ptrs, ms_arr, pos);
                for (int s = 0; s < ns; ++s) pos[s] = eng.slot_pos(s);
                hipEvent_t e0, e1;
                (void)hipEventCreate(&e0);
                (void)hipEventCreate(&e1);
                (void)hipEventRecord(e0, eng.stream());
                for (int i = 0; i < reps; ++i) {
                    (void)eng.verify_step_nslot(ns, slots, ptrs, ms_arr, pos);
                    for (int s = 0; s < ns; ++s) pos[s] = eng.slot_pos(s);
                }
                (void)hipEventRecord(e1, eng.stream());
                (void)hipStreamSynchronize(eng.stream());
                float ms = 0.0f;
                (void)hipEventElapsedTime(&ms, e0, e1);
                const int tot = ns * m_each;
                std::printf("  verify_%dslot(%dx%d=%d): %.3f ms/call (%.3f ms per row, %.3f ms per slot)\n",
                            ns, ns, m_each, tot, ms / reps, ms / reps / (float)tot, ms / reps / (float)ns);
                (void)hipEventDestroy(e0);
                (void)hipEventDestroy(e1);
            }
            eng.reset_state();
        }
    }
    return res;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }
    std::string mode = argv[1];
    if (mode == "--version" || mode == "-V" || mode == "-v" || mode == "version") {
        const NibDeviceInfo & dev_info = nib_device_info(0);
        const bool has_gpu = (dev_info.gcn_arch[0] != '\0' && std::strcmp(dev_info.gcn_arch, "unknown") != 0);
        if (std::strcmp(NIB_GIT_SHA, "unknown") != 0 && NIB_GIT_SHA[0] != '\0') {
            if (has_gpu) {
                std::printf("nib %s (built: %s, runtime: %s [%s], git %s)\n",
                            NIB_VERSION, NIB_GPU_TARGET, dev_info.gcn_arch, dev_info.name, NIB_GIT_SHA);
            } else {
                std::printf("nib %s (%s, git %s)\n", NIB_VERSION, NIB_GPU_TARGET, NIB_GIT_SHA);
            }
        } else {
            if (has_gpu) {
                std::printf("nib %s (built: %s, runtime: %s [%s])\n",
                            NIB_VERSION, NIB_GPU_TARGET, dev_info.gcn_arch, dev_info.name);
            } else {
                std::printf("nib %s (%s)\n", NIB_VERSION, NIB_GPU_TARGET);
            }
        }
        return 0;
    }
    if (mode == "--help" || mode == "-h" || mode == "help") {
        print_usage(argv[0]);
        return 0;
    }
    if (!nib_check_runtime_device(NIB_GPU_TARGET)) {
        return 1;
    }
    const char * env_model  = std::getenv("NIB_MODEL");
    const char * env_mmproj = std::getenv("NIB_MMPROJ");
    std::string model_path  = (env_model && env_model[0])   ? env_model  : "models/Inkling-2-Mini-NVFP4-Mixed.gguf";
    std::string mmproj_path = (env_mmproj && env_mmproj[0]) ? env_mmproj : "models/mmproj-Inkling-2-Mini-Q8_0.gguf";
    std::string image_path;
    std::string prompt_text = "Describe this image in detail.";
    std::string prompt_file;
    std::string dump_embeds_path;
    std::string tokens_path;
    std::string out_path;
    std::string mtp_path;
    std::string serve_host = "127.0.0.1";
    int serve_port = 4444;
    std::string serve_model_name = "inkling-2-mini";
    bool no_vision = false;
    bool serve_strict_slot_ctx = false;
    int32_t serve_max_slot_ctx = 0;
    long long serve_cache_ram_mib = 0;
    int serve_cache_ram_min_tokens = 512;
    float serve_default_temp = 1.0f;
    float serve_default_top_p = 1.0f;
    float serve_default_min_p = 0.0f;
    int serve_default_top_k = 0;
    float spec_threshold = 0.8f;
    bool explicit_spec_threshold = false;
    int draft_ctx = DSparkDrafter::DEFAULT_DRAFT_CTX;
    bool bench_mtp = false;
    bool explicit_no_verify_batch = false;
    bool explicit_slots = false;
    EngineConfig cfg;
    std::vector<int> depths = { 0 };
    int n_prompt     = 512;
    int n_gen        = 128;
    int n_reps       = 3;
    int bench_vision = 0;
    bool decode_ub1  = false;
    bool explicit_ctx = false;
    bool explicit_kv  = false;
    int  cpu_embd_flag = -1;          // -1 unset, 0 --no-cpu-embd, 1 --cpu-embd
    bool vision_keep_scratch = false;

    // FP8 prefill & ubatch: the environment sets the default, the command line overrides it.
    if (const char * ev = std::getenv("INKLING_FP8_PREFILL"); ev != nullptr && ev[0] != '\0') {
        if (!parse_fp8_prefill(ev, &cfg.fp8_prefill)) {
            std::fprintf(stderr, "Invalid INKLING_FP8_PREFILL='%s' (expected 0, 1, off or moe)\n", ev);
            return 1;
        }
    }
    if (const char * ev = std::getenv("INKLING_FP8_MIN_M"); ev != nullptr && ev[0] != '\0') {
        if (!parse_fp8_min_m(ev, &cfg.fp8_min_m)) {
            std::fprintf(stderr, "Invalid INKLING_FP8_MIN_M='%s' (expected an integer in 0..%d)\n", ev, FP8_MAX_UBATCH);
            return 1;
        }
    }
    if (const char * ev = std::getenv("INKLING_UBATCH"); ev != nullptr && ev[0] != '\0') {
        if (!parse_ubatch(ev, &cfg.prefill_ubatch)) {
            std::fprintf(stderr, "Invalid INKLING_UBATCH='%s' (expected %d or %d)\n", ev, MAX_UBATCH, FP8_MAX_UBATCH);
            return 1;
        }
    }

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-m" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--mmproj" && i + 1 < argc) mmproj_path = argv[++i];
        else if (a == "--image" && i + 1 < argc) image_path = argv[++i];
        else if (a == "--prompt" && i + 1 < argc) prompt_text = argv[++i];
        else if (a == "--prompt-file" && i + 1 < argc) prompt_file = argv[++i];
        else if (a == "--sparse-pages" && i + 1 < argc) {
            const char * raw = argv[++i];
            char * endp = nullptr;
            const long v = std::strtol(raw, &endp, 10);
            constexpr int kMaxSparsePages = SPARSE_MAX_SELECTED - 2; // 254 (matches sparse_clamp_pages)
            if (endp == raw || *endp != '\0' || v < 0 ||
                (v > 0 && (v < SPARSE_MIN_PAGES || v > kMaxSparsePages))) {
                std::fprintf(stderr,
                    "Invalid --sparse-pages '%s': must be 0 (dense) or between %d and %d "
                    "(SPARSE_MAX_SELECTED=%d reserves 2 sentinel slots)\n",
                    raw, SPARSE_MIN_PAGES, kMaxSparsePages, SPARSE_MAX_SELECTED);
                return 1;
            }
            cfg.sparse_pages = (int32_t)v;
        }
        else if (a == "--dump-embeds" && i + 1 < argc) dump_embeds_path = argv[++i];
        else if (a == "--bench-vision" && i + 1 < argc) bench_vision = std::atoi(argv[++i]);
        else if (a == "-t" && i + 1 < argc) tokens_path = argv[++i];
        else if (a == "-o" && i + 1 < argc) out_path = argv[++i];
        else if ((a == "-c" || a == "--ctx-size") && i + 1 < argc) { cfg.max_ctx = std::atoi(argv[++i]); explicit_ctx = true; }
        else if (a == "--cpu-embd") cpu_embd_flag = 1;
        else if (a == "--no-cpu-embd") cpu_embd_flag = 0;
        else if (a == "--vision-keep-scratch") vision_keep_scratch = true;
        else if (a == "--ubatch") {
            if (i + 1 >= argc || !parse_ubatch(argv[i + 1], &cfg.prefill_ubatch)) {
                std::fprintf(stderr, "Invalid --ubatch '%s' (expected %d or %d)\n",
                             (i + 1 < argc) ? argv[i + 1] : "", MAX_UBATCH, FP8_MAX_UBATCH);
                return 1;
            }
            ++i;
        }
        else if (a == "--fp8-prefill") {
            // Optional value: a bare --fp8-prefill means moe; a non-flag argument must parse cleanly.
            cfg.fp8_prefill = FP8_PREFILL_MOE;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                if (!parse_fp8_prefill(argv[i + 1], &cfg.fp8_prefill)) {
                    std::fprintf(stderr, "Invalid --fp8-prefill '%s' (expected 0, 1, off or moe)\n", argv[i + 1]);
                    return 1;
                }
                ++i;
            }
        }
        else if (a == "--no-fp8-prefill") cfg.fp8_prefill = FP8_PREFILL_OFF;
        else if (a == "--kv-type" && i + 1 < argc) {
            explicit_kv = true;
            std::string kt = argv[++i];
            if (kt == "q8_0") cfg.kv_type = KV_Q8_0;
            else if (kt == "q4_1") cfg.kv_type = KV_Q4_1;
            else if (kt == "q4_0") cfg.kv_type = KV_Q4_0;
            else {
                std::fprintf(stderr, "Unknown --kv-type '%s' (expected q8_0, q4_1, or q4_0)\n", kt.c_str());
                return 1;
            }
        }
        else if (a == "-p" && i + 1 < argc) {
            if (mode == "vision") prompt_text = argv[++i];
            else n_prompt = std::atoi(argv[++i]);
        }
        else if (a == "-n" && i + 1 < argc) n_gen = std::atoi(argv[++i]);
        else if (a == "-r" && i + 1 < argc) n_reps = std::atoi(argv[++i]);
        else if (a == "--no-graph") cfg.use_hip_graph = false;
        else if (a == "--verify-batch") cfg.verify_batch = 1;
        else if (a == "--no-verify-batch") { cfg.verify_batch = 0; explicit_no_verify_batch = true; }
        else if (a == "--decode-ub1") decode_ub1 = true;
        else if (a == "--wo-v3" && i + 1 < argc) {
            if (!parse_v3_variant(argv[++i], /*allow_alt2=*/true, /*allow_ship=*/false, &cfg.wo_v3)) {
                std::fprintf(stderr, "Unknown --wo-v3 value '%s' (off|auto|alt2)\n", argv[i]);
                return 1;
            }
        }
        else if (a == "--moe-gu-v3" && i + 1 < argc) {
            if (!parse_v3_variant(argv[++i], /*allow_alt2=*/false, /*allow_ship=*/true, &cfg.moe_gu_v3)) {
                std::fprintf(stderr, "Unknown --moe-gu-v3 value '%s' (off|auto|alt)\n", argv[i]);
                return 1;
            }
        }
        else if (a == "--moe-dn-v3" && i + 1 < argc) {
            if (!parse_v3_variant(argv[++i], /*allow_alt2=*/false, /*allow_ship=*/false, &cfg.moe_dn_v3)) {
                std::fprintf(stderr, "Unknown --moe-dn-v3 value '%s' (off|auto|alt)\n", argv[i]);
                return 1;
            }
        }
        else if (a == "--moe-fused-v3" && i + 1 < argc) {
            if (!parse_v3_variant(argv[++i], /*allow_alt2=*/false, /*allow_ship=*/false, &cfg.moe_fused_v3)) {
                std::fprintf(stderr, "Unknown --moe-fused-v3 value '%s' (off|auto)\n", argv[i]);
                return 1;
            }
        }
        else if (a == "-d" && i + 1 < argc) {
            depths.clear();
            std::stringstream ss(argv[++i]);
            std::string item;
            while (std::getline(ss, item, ',')) {
                if (!item.empty()) depths.push_back(std::atoi(item.c_str()));
            }
        }
        else if (a == "--fa-swa" && i + 1 < argc) {
            if (!parse_v1v2v3(argv[++i], &cfg.fa_swa_v3)) {
                std::fprintf(stderr, "Unknown --fa-swa value '%s' (v1|v2|v3|v4)\n", argv[i]);
                return 1;
            }
        }
        else if (a == "--fa-select" && i + 1 < argc) {
            if (!parse_v1v2v3(argv[++i], &cfg.fa_select_v3)) {
                std::fprintf(stderr, "Unknown --fa-select value '%s' (v1|v2|v3|v4)\n", argv[i]);
                return 1;
            }
        }
        else if (a == "--fa-global" && i + 1 < argc) {
            if (!parse_v1v2v3(argv[++i], &cfg.fa_global_v3)) {
                std::fprintf(stderr, "Unknown --fa-global value '%s' (v1|v2|v3|v4)\n", argv[i]);
                return 1;
            }
        }
        else if (a == "--sparse-meta" && i + 1 < argc) {
            if (!parse_meta_fmt(argv[++i], &cfg.sparse_meta)) {
                std::fprintf(stderr, "Unknown --sparse-meta value '%s' (q8|q4)\n", argv[i]);
                return 1;
            }
        }
        else if (a == "--mtp" && i + 1 < argc) mtp_path = argv[++i];
        else if (a == "--spec-threshold" && i + 1 < argc) { spec_threshold = (float)std::atof(argv[++i]); explicit_spec_threshold = true; }
        else if (a == "--draft-ctx" && i + 1 < argc) draft_ctx = std::atoi(argv[++i]);
        else if (a == "--bench-mtp") bench_mtp = true;
        else if (a == "--fa-q-lds" && i + 1 < argc) cfg.fa_q_lds = std::atoi(argv[++i]);
        else if (a == "--fa-cached" && i + 1 < argc) cfg.fa_cached = std::atoi(argv[++i]);
        else if (a == "--fa-swa-splits" && i + 1 < argc) cfg.fa_swa_splits = std::atoi(argv[++i]);
        else if (a == "--fa-sel-chunks" && i + 1 < argc) cfg.fa_sel_chunks = std::atoi(argv[++i]);
        else if (a == "--fa-glob-splits" && i + 1 < argc) cfg.fa_glob_splits = std::atoi(argv[++i]);
        else if (a == "--moe-ship-fused" && i + 1 < argc) cfg.moe_ship_fused = std::atoi(argv[++i]);
        else if (a == "--moe-q8-fused" && i + 1 < argc) cfg.moe_q8_fused = std::atoi(argv[++i]);
        else if (a == "--b-v3" && i + 1 < argc) cfg.b_v3 = std::atoi(argv[++i]);
        else if (a == "--mix-fast" && i + 1 < argc) cfg.mix_fast = std::atoi(argv[++i]);
        else if (a == "--qkv-grid" && i + 1 < argc) cfg.qkv_grid = std::atoi(argv[++i]);
        else if (a == "--c-v3" && i + 1 < argc) cfg.c_v3 = std::atoi(argv[++i]);
        // Step 7I-1 super-fusions (0 = shipped path, 1 = fused).
        else if (a == "--fuse-wob" && i + 1 < argc) cfg.fuse_wob = std::atoi(argv[++i]);
        else if (a == "--fuse-woc" && i + 1 < argc) cfg.fuse_woc = std::atoi(argv[++i]);
        else if (a == "--fuse-mix-qkv" && i + 1 < argc) cfg.fuse_mix_qkv = std::atoi(argv[++i]);
        else if (a == "--fuse-a-qkv" && i + 1 < argc) cfg.fuse_a_qkv = std::atoi(argv[++i]);
        else if (a == "--fuse-minmax" && i + 1 < argc) cfg.fuse_minmax = std::atoi(argv[++i]);
        // Step 7J: v_dot2_f32_f16 + __half2 LDS weight-stream kernels.
        else if (a == "--fdot2-moe" && i + 1 < argc) cfg.fdot2_moe = std::atoi(argv[++i]);
        else if (a == "--fdot2-qkv" && i + 1 < argc) cfg.fdot2_qkv = std::atoi(argv[++i]);
        else if (a == "--fdot2-wo" && i + 1 < argc) cfg.fdot2_wo = std::atoi(argv[++i]);
        else if (a == "--fdot2-wo-shape" && i + 1 < argc) cfg.fdot2_wo_shape = std::atoi(argv[++i]);
        else if (a == "--fdot2-lm" && i + 1 < argc) cfg.fdot2_lm = std::atoi(argv[++i]);
        else if (a == "--fdot2-q8moe" && i + 1 < argc) cfg.fdot2_q8moe = std::atoi(argv[++i]);
        else if (a == "--fdot2" && i + 1 < argc) {
            // Only lm_head_fdot2 wins *and* passes the PPL gate, so the
            // umbrella toggles exactly that.  --fdot2-wo / -moe / -qkv / -q8moe
            // remain individually selectable for the A/B table.
            const int v = std::atoi(argv[++i]);
            cfg.fdot2_lm = v ? 1 : 0;
            cfg.fdot2_wo = 0;
            cfg.fdot2_moe = 0;
            cfg.fdot2_qkv = 0;
            cfg.fdot2_q8moe = 0;
        }
        else if (a == "--qkv-super" && i + 1 < argc) {
            if (!parse_v1v2v3(argv[++i], &cfg.qkv_super_v3)) {
                std::fprintf(stderr, "Unknown --qkv-super value '%s' (v2|v3)\n", argv[i]);
                return 1;
            }
        }
        else if (a == "--host" && i + 1 < argc) serve_host = argv[++i];
        else if (a == "--port" && i + 1 < argc) serve_port = std::atoi(argv[++i]);
        else if (a == "--model-name" && i + 1 < argc) serve_model_name = argv[++i];
        else if (a == "--slots" && i + 1 < argc) {
            cfg.n_slots = std::atoi(argv[++i]);
            explicit_slots = true;
        }
        else if (a == "--strict-slot-ctx") serve_strict_slot_ctx = true;
        else if (a == "--max-slot-ctx" && i + 1 < argc) serve_max_slot_ctx = std::atoi(argv[++i]);
        else if (a == "--cache-ram" && i + 1 < argc) {
            serve_cache_ram_mib = std::atoll(argv[++i]);
            if (serve_cache_ram_mib < 0) {
                std::fprintf(stderr, "--cache-ram expects a size in MiB (0 = off)\n");
                return 1;
            }
        }
        else if (a == "--cache-ram-min-tokens" && i + 1 < argc) {
            serve_cache_ram_min_tokens = std::max(1, std::atoi(argv[++i]));
        }
        else if (a == "--default-temp" && i + 1 < argc) serve_default_temp = (float)std::atof(argv[++i]);
        else if (a == "--default-top-p" && i + 1 < argc) serve_default_top_p = (float)std::atof(argv[++i]);
        else if (a == "--default-min-p" && i + 1 < argc) serve_default_min_p = (float)std::atof(argv[++i]);
        else if (a == "--default-top-k" && i + 1 < argc) serve_default_top_k = std::atoi(argv[++i]);
        else if (a == "--no-vision") no_vision = true;
        else if (a == "--prism-overlay") {
            if (i + 1 >= argc || argv[i + 1][0] == '\0') {
                std::fprintf(stderr, "Missing path for --prism-overlay\n");
                return 1;
            }
            ::setenv("INKLING_PRISM_OVERLAY", argv[++i], 1);
        }
        else if (a == "--prism-vram-experts") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing integer count for --prism-vram-experts (expected 0..%d)\n", N_EXPERT);
                return 1;
            }
            const char * raw = argv[++i];
            char * endp = nullptr;
            const long v = std::strtol(raw, &endp, 10);
            if (endp == raw || *endp != '\0' || v < 0 || v > N_EXPERT) {
                std::fprintf(stderr, "Invalid --prism-vram-experts '%s' (expected an integer in 0..%d)\n", raw, N_EXPERT);
                return 1;
            }
            ::setenv("INKLING_PRISM_VRAM_EXPERTS", raw, 1);
        }
    }

    cfg.swa_cap = std::max(cfg.swa_cap, SWA_WINDOW + cfg.prefill_ubatch);

    if (mode == "serve" && !explicit_slots) {
        cfg.n_slots = 4; // Default: 4 concurrent slots (65,536 ctx/slot when concurrent, 262k solo)
    }

    if (!mtp_path.empty() && cfg.verify_batch == 0 && !explicit_no_verify_batch) {
        cfg.verify_batch = 1;   // Step 8C: batched m-token verify is the default for MTP
    }

    if (mode == "selftest" || mode == "ppl" || mode == "oracle") {
        // explicit only: selftest checks the repack, ppl / oracle need the VRAM for all-row logits
        if (cpu_embd_flag >= 0) cfg.cpu_embd = (cpu_embd_flag == 1);
    } else if (mode == "serve" || mode == "gen" || mode == "bench" || mode == "vision") {
        VramProfileIn vin;
        vin.mode          = mode;
        vin.model_path    = model_path;
        vin.mtp_path      = mtp_path;
        vin.mmproj_path   = mmproj_path;
        vin.vision_on     = (mode == "vision") ||
                            (mode == "serve" && !no_vision && file_size_or_zero(mmproj_path) > 0);
        vin.explicit_ctx  = explicit_ctx;
        vin.explicit_kv   = explicit_kv;
        vin.cpu_embd_flag = cpu_embd_flag;
        vin.draft_ctx     = draft_ctx;
        apply_vram_profile(cfg, vin);
    }

    if (mode == "selftest") {
        InklingEngine eng;
        cfg.max_ctx = 4096;
        if (!eng.init(model_path, cfg, /*verify_repack=*/true)) return 1;
        std::vector<int32_t> prompt = { 1, 100, 200, 300, 400 };
        std::vector<float> logits_pf, logits_dec;
        eng.prefill(prompt, false, &logits_pf);
        int32_t next_pf = (int32_t)(std::max_element(logits_pf.begin(), logits_pf.end()) - logits_pf.begin());

        // Compare prefill vs token-by-token decode!
        eng.reset_state();
        int32_t next_dec = 0;
        for (size_t i = 0; i < prompt.size(); ++i) {
            next_dec = eng.decode_step(prompt[i], (i + 1 == prompt.size()) ? &logits_dec : nullptr);
        }
        float max_diff = 0.0f;
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int v = 0; v < VOCAB_UNPADDED; ++v) {
            float d = std::fabs(logits_pf[v] - logits_dec[v]);
            if (d > max_diff) max_diff = d;
            dot += (double)logits_pf[v] * logits_dec[v];
            na  += (double)logits_pf[v] * logits_pf[v];
            nb  += (double)logits_dec[v] * logits_dec[v];
        }
        double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
        std::printf("[SELFTEST] Prefill vs Decode (5 tokens): next_pf=%d next_dec=%d | max_diff=%.5f | cos_sim=%.7f\n",
                    next_pf, next_dec, max_diff, cos_sim);
        int failures = (cos_sim > 0.999) ? 0 : 1;
        failures += run_selftest_sampler(eng, logits_dec);
        if (cfg.fp8_prefill != FP8_PREFILL_OFF) {
            failures += run_selftest_fp8_prefill(eng, cfg.fp8_min_m);
        }
        failures += run_selftest_slot_snapshot(eng);
        if (!mtp_path.empty()) {
            SpecDrafter dr;
            if (!eng.enable_mtp_io()) { std::fprintf(stderr, "enable_mtp_io failed\n"); return 1; }
            if (!dr.init(mtp_path, eng.weights(), eng.max_ctx(), VOCAB_UNPADDED, eng.stream(), draft_ctx, eng.num_slots())) return 1;
            eng.set_tap_hook([&dr](const uint16_t * taps, const int32_t * toks, int n, int start) {
                dr.commit(taps, n, start);
                if (toks != nullptr) dr.note_tokens(toks, n);
            });
            SelftestResult r = run_selftest_mtp(eng, dr, spec_threshold, bench_mtp, explicit_spec_threshold);
            failures += r.failures;
        }
        return failures > 0 ? (failures == 1 && cos_sim <= 0.999 ? 2 : 3) : 0;
    }

    if (mode == "bench") {
        int max_d = 0;
        for (int d : depths) max_d = std::max(max_d, d);
        if (cfg.max_ctx < max_d + n_prompt + n_gen + 64) {
            cfg.max_ctx = max_d + n_prompt + n_gen + 64;
        }
        InklingEngine eng;
        if (!eng.init(model_path, cfg, false)) return 1;
        MtpSession mtp;
        if (!mtp_path.empty()) {
            if (!mtp_session_init(mtp, mtp_path, eng, spec_threshold, true, draft_ctx, explicit_spec_threshold)) return 1;
        }
        std::printf("[fuses] wo_v3=%d moe_gu_v3=%d moe_dn_v3=%d moe_fused_v3=%d | 7H: moe_ship=%d q8_fused=%d b_v3=%d c_v3=%d\n",
                    cfg.wo_v3, cfg.moe_gu_v3, cfg.moe_dn_v3, cfg.moe_fused_v3,
                    cfg.moe_ship_fused, cfg.moe_q8_fused, cfg.b_v3, cfg.c_v3);
        std::printf("[fuses] 7I-1: wob=%d woc=%d mix_qkv=%d a_qkv=%d minmax=%d\n",
                    cfg.fuse_wob, cfg.fuse_woc, cfg.fuse_mix_qkv, cfg.fuse_a_qkv, cfg.fuse_minmax);
        std::printf("[fuses] 7K: fa_swa=%d fa_global=%d fa_select=%d meta=%s q_lds=%d cached=%d\n",
                    cfg.fa_swa_v3, cfg.fa_global_v3, cfg.fa_select_v3,
                    (cfg.sparse_meta == 1) ? "q4" : "q8", cfg.fa_q_lds, cfg.fa_cached);

        // Warmup both prefill & decode paths once
        {
            std::vector<int32_t> warm(64, 42);
            eng.prefill(warm, false, nullptr);
            eng.benchmark_decode_steps(42, 8, nullptr);
            eng.reset_state();
        }

        std::printf("\n| depth | pp%d (tok/s) | tg%d (tok/s) |\n", n_prompt, n_gen);
        std::printf("|------:|--------------:|-------------:|\n");
        std::fflush(stdout);

        std::sort(depths.begin(), depths.end());
        eng.reset_state();
        if (mtp.active) {
            // One rep per depth (the drafter's context is a sequential state, so
            // rewinding for repeated reps is not possible without a re-commit).
            std::printf("\n| depth | tg%d MTP (tok/s) | avg_acc | avg_m | draft ms | verify ms |\n", n_gen);
            std::printf("|------:|-----------------:|--------:|------:|---------:|----------:|\n");
            std::fflush(stdout);
            for (int depth : depths) {
                if (depth > eng.current_pos()) {
                    const int need = depth - eng.current_pos();
                    std::vector<int32_t> fill((size_t)need);
                    for (int i = 0; i < need; ++i) fill[(size_t)i] = 100 + ((eng.current_pos() + i) % 10000);
                    if (!eng.prefill(fill, false, nullptr)) return 1;
                }
                std::vector<float> logits;
                std::vector<int32_t> anchor_seed = {300};
                if (!eng.prefill(anchor_seed, false, &logits)) return 1;
                const int32_t anchor = (int32_t)(std::max_element(logits.begin(), logits.end()) - logits.begin());
                std::vector<int32_t> out;
                double gen_ms = 0.0;
                if (!mtp_generate(mtp, anchor, n_gen, out, nullptr, &gen_ms)) return 1;
                std::printf("| %5d | %16.2f | %7.2f | %5.2f | %8.2f | %9.2f |\n",
                            depth, (double)out.size() / (gen_ms / 1000.0),
                            mtp.avg_accepted(), mtp.avg_m(),
                            mtp.draft_ms / (double)mtp.draft_calls,
                            mtp.verify_ms / (double)mtp.verify_calls);
                std::fflush(stdout);
                mtp.rounds = 0; mtp.accepted = 0; mtp.m_sum = 0;
                mtp.draft_ms = 0.0; mtp.verify_ms = 0.0;
                mtp.draft_calls = 0; mtp.verify_calls = 0;
            }
            return 0;
        }
        for (int depth : depths) {
            if (depth > eng.current_pos()) {
                const int need = depth - eng.current_pos();
                std::vector<int32_t> fill(need);
                for (int i = 0; i < need; ++i) fill[i] = 100 + ((eng.current_pos() + i) % 10000);
                eng.prefill(fill, false, nullptr);
            }
            std::vector<double> pp_tps, tg_tps;
            for (int rep = 0; rep < n_reps; ++rep) {
                eng.rewind_pos_for_bench(depth);
                std::vector<int32_t> pchunk(n_prompt);
                for (int i = 0; i < n_prompt; ++i) pchunk[i] = 200 + (i % 10000);
                double pp_ms = (n_prompt > 0) ? eng.benchmark_prefill_chunk(pchunk) : 0.0;
                double tg_ms = eng.benchmark_decode_steps(300, n_gen, nullptr);
                if (n_prompt > 0) pp_tps.push_back((double)n_prompt / (pp_ms / 1000.0));
                tg_tps.push_back((double)n_gen    / (tg_ms / 1000.0));
            }
            eng.rewind_pos_for_bench(depth);
            auto mean_std = [](const std::vector<double> & v) {
                if (v.empty()) return std::make_pair(0.0, 0.0);
                double m = std::accumulate(v.begin(), v.end(), 0.0) / v.size();
                double s = 0.0;
                for (double x : v) s += (x - m) * (x - m);
                s = (v.size() > 1) ? std::sqrt(s / (v.size() - 1)) : 0.0;
                return std::make_pair(m, s);
            };
            auto pp = mean_std(pp_tps);
            auto tg = mean_std(tg_tps);
            std::printf("| %5d | %8.2f ± %5.2f | %6.2f ± %4.2f |\n",
                        depth, pp.first, pp.second, tg.first, tg.second);
            std::fflush(stdout);
        }
        return 0;
    }

    if (mode == "gen") {
        const std::string & pf = prompt_file.empty() ? tokens_path : prompt_file;
        if (pf.empty()) {
            std::fprintf(stderr, "gen mode requires --prompt-file <text.txt>\n");
            return 1;
        }
        std::ifstream f(pf, std::ios::binary);
        if (!f) {
            std::fprintf(stderr, "Cannot open prompt file '%s'\n", pf.c_str());
            return 1;
        }
        const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());

        InklingEngine eng;
        if (!eng.init(model_path, cfg, false)) return 1;

        BpeTokenizer bpe;
        bpe.init(eng.tokenizer());
        const auto toks = bpe.encode(text);
        std::printf("[gen] prompt: %zu bytes -> %zu tokens | n_gen=%d | kv=%s | sparse_pages=%d | max_ctx=%d\n",
                    text.size(), toks.size(), n_gen,
                    (cfg.kv_type == KV_Q4_1) ? "q4_1" : (cfg.kv_type == KV_Q4_0) ? "q4_0" : "q8_0",
                    cfg.sparse_pages, cfg.max_ctx);
        std::fflush(stdout);
        if (toks.size() < 1 || (int)toks.size() + n_gen + 8 > cfg.max_ctx) {
            std::fprintf(stderr, "[gen] prompt+generation (%zu + %d + 8) exceeds max_ctx=%d\n",
                         toks.size(), n_gen, cfg.max_ctx);
            return 1;
        }

        MtpSession mtp;
        if (!mtp_path.empty()) {
            if (!mtp_session_init(mtp, mtp_path, eng, spec_threshold, true, draft_ctx, explicit_spec_threshold)) return 1;
        }

        std::vector<float> logits;
        auto tp0 = std::chrono::steady_clock::now();
        if (!eng.prefill(toks, false, &logits)) return 1;
        const double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        int32_t cur_tok = (int32_t)(std::max_element(logits.begin(), logits.end()) - logits.begin());
        std::printf("[gen] prefill: %zu tokens in %.2f s (%.1f tok/s) | first next token id=%d\n",
                    toks.size(), pf_ms / 1000.0, (double)toks.size() / (pf_ms / 1000.0), cur_tok);
        std::printf("--- GEN OUTPUT ---\n");
        std::fflush(stdout);

        std::vector<int32_t> produced;
        auto td0 = std::chrono::steady_clock::now();
        auto emit = [&bpe](int32_t t) {
            const std::string piece = bpe.decode_token(t, /*skip_special=*/false);
            std::fwrite(piece.data(), 1, piece.size(), stdout);
            std::fflush(stdout);
        };
        if (mtp.active) {
            double gen_ms = 0.0;
            if (!mtp_generate(mtp, cur_tok, n_gen, produced, emit, &gen_ms)) return 1;
            const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
            std::printf("\n--- END (%zu tokens generated in %.2f ms | final pos=%d) ---\n",
                        produced.size(), dec_ms, eng.current_pos());
            mtp_print_stats(mtp, (int)produced.size(), gen_ms);
            std::printf("[gen] token ids:");
            for (int32_t t : produced) std::printf(" %d", t);
            std::printf("\n");
            return 0;
        }
        for (int step = 0; step < n_gen; ++step) {
            produced.push_back(cur_tok);
            emit(cur_tok);
            if (step + 1 < n_gen) {
                cur_tok = eng.decode_step(cur_tok, nullptr);
                if (cur_tok < 0) break;
            }
        }
        const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        std::printf("\n--- END (%zu tokens generated in %.2f ms | final pos=%d) ---\n",
                    produced.size(), dec_ms, eng.current_pos());
        std::printf("[gen] token ids:");
        for (int32_t t : produced) std::printf(" %d", t);
        std::printf("\n");
        return 0;
    }

    if (mode == "tokenize") {
        InklingEngine eng;
        cfg.max_ctx = 2048;
        if (!eng.init(model_path, cfg, false)) return 1;
        BpeTokenizer bpe;
        bpe.init(eng.tokenizer());
        std::ifstream tf(tokens_path);
        if (!tf) { std::fprintf(stderr, "Cannot open text file '%s'\n", tokens_path.c_str()); return 1; }
        std::string txt((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());
        auto ids = bpe.encode(txt);
        std::ofstream of(out_path.empty() ? "tokens.txt" : out_path);
        for (size_t i = 0; i < ids.size(); ++i) {
            if (i) of << ' ';
            of << ids[i];
        }
        of << '\n';
        std::printf("[tokenize] %zu chars -> %zu tokens written to %s\n", txt.size(), ids.size(),
                    out_path.empty() ? "tokens.txt" : out_path.c_str());
        return 0;
    }

    if (mode == "ppl" || mode == "oracle") {
        cfg.need_all_logits_buf = (mode == "ppl"); // oracle only scores the last row
        auto toks = load_token_ids_file(tokens_path);
        if (toks.size() < 2) {
            std::fprintf(stderr, "Need >=2 token IDs in '%s'\n", tokens_path.c_str());
            return 1;
        }
        const int min_ctx = (mode == "ppl") ? (512 + 64) : ((int)toks.size() + 64);
        if (cfg.max_ctx < min_ctx) cfg.max_ctx = min_ctx;
        InklingEngine eng;
        if (!eng.init(model_path, cfg, false)) return 1;

        if (mode == "oracle") {
            std::vector<float> logits;
            if (decode_ub1) {
                for (size_t i = 0; i < toks.size(); ++i) {
                    eng.decode_step(toks[i], (i + 1 == toks.size()) ? &logits : nullptr);
                }
            } else {
                eng.prefill(toks, false, &logits);
            }
            if (!out_path.empty()) {
                std::ofstream of(out_path, std::ios::binary);
                of.write((const char *)logits.data(), logits.size() * sizeof(float));
            }
            // Print top-5 tokens & logits
            std::vector<int> idx(VOCAB_UNPADDED);
            std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(),
                              [&](int a, int b) { return logits[a] > logits[b]; });
            std::printf("Top-5 logits after %zu tokens (%s):\n", toks.size(), decode_ub1 ? "decode_ub1" : "prefill");
            for (int k = 0; k < 5; ++k) {
                std::printf("  #%d: id=%d logit=%.6f\n", k + 1, idx[k], logits[idx[k]]);
            }
            return 0;
        }

        // Exact llama-perplexity chunked PPL evaluation (c=512, second half of each chunk scored!)
        const int n_ctx_chunk = 512;
        const int n_chunks = (int)toks.size() / n_ctx_chunk;
        double total_nll = 0.0;
        int total_count = 0;
        for (int c = 0; c < n_chunks; ++c) {
            eng.reset_state();
            std::vector<int32_t> chunk(toks.begin() + c * n_ctx_chunk, toks.begin() + (c + 1) * n_ctx_chunk);
            std::vector<float> logits;
            if (decode_ub1) {
                logits.resize((size_t)n_ctx_chunk * VOCAB_UNPADDED);
                std::vector<float> row;
                for (int i = 0; i < n_ctx_chunk; ++i) {
                    eng.decode_step(chunk[i], &row);
                    std::memcpy(logits.data() + (size_t)i * VOCAB_UNPADDED, row.data(), (size_t)VOCAB_UNPADDED * sizeof(float));
                }
            } else {
                eng.prefill(chunk, /*compute_all_logits=*/true, &logits);
            }
            if (const char * dlp = std::getenv("INKLING_DUMP_ALL_LOGITS")) {
                if (dlp[0] != '\0') {
                    std::ofstream lof(dlp, (c == 0) ? std::ios::binary : (std::ios::binary | std::ios::app));
                    lof.write(reinterpret_cast<const char *>(logits.data()), logits.size() * sizeof(float));
                }
            }
            // Match llama-perplexity: evaluate positions [n_ctx_chunk/2 .. n_ctx_chunk - 2] predicting [n_ctx_chunk/2 + 1 .. n_ctx_chunk - 1]
            const int first = n_ctx_chunk / 2;
            const int cnt   = n_ctx_chunk - 1 - first;
            double chunk_nll = compute_nll_from_logits(logits.data(), n_ctx_chunk, chunk.data(), first, cnt);
            total_nll   += chunk_nll;
            total_count += cnt;
            std::printf("[%d] PPL = %.4f (running = %.4f)\n",
                        c + 1, std::exp(chunk_nll / cnt), std::exp(total_nll / total_count));
            std::fflush(stdout);
        }
        std::printf("Final PPL (%d chunks, %d tokens, %s) = %.4f\n",
                    n_chunks, total_count, decode_ub1 ? "decode_ub1" : "prefill_ub512",
                    std::exp(total_nll / total_count));
        return 0;
    }

    if (mode == "vision") {
        if (image_path.empty()) {
            std::fprintf(stderr, "vision mode requires --image <path>\n");
            return 1;
        }
        const int prefill_depth = depths.empty() ? 0 : depths[0];
        if (cfg.max_ctx < prefill_depth + n_gen + 2048) {
            cfg.max_ctx = prefill_depth + n_gen + 2048;
        }

        InklingEngine eng;
        if (!eng.init(model_path, cfg, false)) return 1;

        MtpSession mtp;
        if (!mtp_path.empty()) {
            if (!mtp_session_init(mtp, mtp_path, eng, spec_threshold, true, draft_ctx, explicit_spec_threshold)) return 1;
        }

        VisionEncoder vision;
        if (!vision.init(mmproj_path, eng.stream())) return 1;
        vision.set_keep_scratch(vision_keep_scratch);

        BpeTokenizer bpe;
        bpe.init(eng.tokenizer());

        // Encode image (with optional benchmark repetitions)
        VisionEncodeResult vres;
        std::vector<float> host_embeds;
        const bool want_host = !dump_embeds_path.empty();

        if (!vision.encode_image_file(image_path, vres, want_host ? &host_embeds : nullptr)) {
            return 1;
        }
        const double total_vram_gib = (double)(eng.total_vram_bytes() + vision.vram_bytes()) / (1024.0 * 1024.0 * 1024.0);
        std::printf("[vision] encoded %s (%dx%d -> grid %dx%d -> %d merged tokens) | preproc=%.2f ms | gpu=%.2f ms | total_vram=%.2f GiB (llm=%.2f + vision=%.2f)\n",
                    image_path.c_str(), vres.img_w, vres.img_h, vres.grid_w, vres.grid_h, vres.n_tokens,
                    vres.preproc_ms, vres.gpu_ms, total_vram_gib,
                    (double)eng.total_vram_bytes() / (1024.0 * 1024.0 * 1024.0),
                    (double)vision.vram_bytes() / (1024.0 * 1024.0 * 1024.0));
        {
            size_t fr = 0, tot = 0;
            (void)hipMemGetInfo(&fr, &tot);
            std::printf("[vision] ViT workspace %.1f MiB (%s) | embeds out %.1f MiB | vision resident %.1f MiB | device free %.1f MiB\n",
                        (double)vision.last_workspace_bytes() / (1024.0 * 1024.0),
                        vision.keep_scratch() ? "kept resident" : "released after encode",
                        (double)vision.output_bytes() / (1024.0 * 1024.0),
                        (double)vision.vram_bytes() / (1024.0 * 1024.0),
                        (double)fr / (1024.0 * 1024.0));
        }

        if (bench_vision > 0) {
            // Synthetic microbenchmark: keep the arena resident so the loop times the
            // ViT, not hipMalloc/hipFree churn; restore the policy afterwards.
            const bool prev_keep = vision.keep_scratch();
            vision.set_keep_scratch(true);
            std::vector<double> gpu_times;
            for (int r = 0; r < bench_vision; ++r) {
                VisionEncodeResult tmp;
                if (!vision.encode_image_file(image_path, tmp, nullptr)) return 1;
                gpu_times.push_back(tmp.gpu_ms);
            }
            double mean = std::accumulate(gpu_times.begin(), gpu_times.end(), 0.0) / gpu_times.size();
            double var  = 0.0;
            for (double x : gpu_times) var += (x - mean) * (x - mean);
            double sd = (gpu_times.size() > 1) ? std::sqrt(var / (gpu_times.size() - 1)) : 0.0;
            std::printf("[vision-bench] %d reps (warmed): gpu_encode = %.2f ± %.2f ms (%.1f img/s)\n",
                        bench_vision, mean, sd, 1000.0 / mean);
            vision.set_keep_scratch(prev_keep);
        }

        if (!dump_embeds_path.empty()) {
            std::ofstream of(dump_embeds_path, std::ios::binary);
            of.write(reinterpret_cast<const char *>(host_embeds.data()), host_embeds.size() * sizeof(float));
            std::printf("[vision] dumped %zu floats ([%d, %d]) to %s\n",
                        host_embeds.size(), vres.n_tokens, N_EMBD, dump_embeds_path.c_str());
        }

        // Optional long-context depth fill BEFORE the multimodal user turn
        if (prefill_depth > 0) {
            std::vector<int32_t> fill(prefill_depth);
            for (int i = 0; i < prefill_depth; ++i) fill[i] = 100 + (i % 10000);
            auto tf0 = std::chrono::steady_clock::now();
            if (!eng.prefill(fill, false, nullptr)) return 1;
            double fill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tf0).count();
            std::printf("[vision] prefilled context depth=%d tokens in %.2f s (%.1f tok/s)\n",
                        prefill_depth, fill_s, (double)prefill_depth / fill_s);
        }

        // Exact Inkling 2 Mini multimodal chat sequence (thinking effort = 0):
        //   <|message_system|><|content_text|>Thinking effort level: 0<|end_message|>
        //   <|message_user|><|content_image|>[IMAGE_EMBEDS]<|end_message|>
        //   <|message_user|><|content_text|>{prompt}<|end_message|>
        //   <|message_model|><|content_text|>
        const std::string pre_str  = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_image|>";
        const std::string post_str = "<|end_message|><|message_user|><|content_text|>" + prompt_text + "<|end_message|><|message_model|><|content_text|>";
        auto pre_toks  = bpe.encode(pre_str);
        auto post_toks = bpe.encode(post_str);

        const int32_t id_end_sampling = bpe.token_id("<|content_model_end_sampling|>");
        const int32_t id_end_message  = bpe.token_id("<|end_message|>");
        const int32_t id_eot          = bpe.token_id("<|endoftext|>");

        auto tp0 = std::chrono::steady_clock::now();
        if (!eng.prefill(pre_toks, false, nullptr)) return 1;
        if (!eng.prefill_embeds(vres.d_embeds, vres.n_tokens, false, nullptr)) return 1;
        std::vector<float> logits;
        if (!eng.prefill(post_toks, false, &logits)) return 1;
        double mm_prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        const int total_mm_toks = (int)pre_toks.size() + vres.n_tokens + (int)post_toks.size();

        int32_t cur_tok = (int32_t)(std::max_element(logits.begin(), logits.end()) - logits.begin());

        std::printf("\n--- MODEL RESPONSE (pos=%d, mm_prefill=%d toks in %.2f ms = %.1f tok/s) ---\n",
                    eng.current_pos(), total_mm_toks, mm_prefill_ms, (double)total_mm_toks / (mm_prefill_ms / 1000.0));
        std::fflush(stdout);

        auto td0 = std::chrono::steady_clock::now();
        if (mtp.active) {
            std::vector<int32_t> produced;
            auto emit = [&](int32_t t) {
                if (t == id_end_sampling || t == id_end_message || t == id_eot) return;
                const std::string piece = bpe.decode_token(t, /*skip_special=*/false);
                std::fwrite(piece.data(), 1, piece.size(), stdout);
                std::fflush(stdout);
            };
            double gen_ms = 0.0;
            if (!mtp_generate(mtp, cur_tok, n_gen, produced, emit, &gen_ms)) return 1;
            const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
            std::printf("\n--- END (%zu tokens generated in %.2f ms | final pos=%d) ---\n",
                        produced.size(), dec_ms, eng.current_pos());
            mtp_print_stats(mtp, (int)produced.size(), gen_ms);
            return 0;
        }
        int gen_count = 0;
        for (int step = 0; step < n_gen; ++step) {
            if (cur_tok == id_end_sampling || cur_tok == id_end_message || cur_tok == id_eot) {
                break;
            }
            std::string piece = bpe.decode_token(cur_tok, /*skip_special=*/false);
            std::fwrite(piece.data(), 1, piece.size(), stdout);
            std::fflush(stdout);
            gen_count++;
            if (step + 1 < n_gen) {
                cur_tok = eng.decode_step(cur_tok, nullptr);
                if (cur_tok < 0) break;
            }
        }
        double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        std::printf("\n--- END (%d tokens generated in %.2f ms = %.2f tok/s | final pos=%d) ---\n",
                    gen_count, dec_ms, (gen_count > 1) ? ((double)(gen_count - 1) / (dec_ms / 1000.0)) : 0.0,
                    eng.current_pos());
        return 0;
    }

    if (mode == "serve") {
        InklingEngine eng;
        if (!eng.init(model_path, cfg, false)) return 1;

        BpeTokenizer bpe;
        bpe.init(eng.tokenizer());

        MtpSession mtp;
        SpecDrafter * drafter_ptr = nullptr;
        if (!mtp_path.empty()) {
            if (!mtp_session_init(mtp, mtp_path, eng, spec_threshold, true, draft_ctx, explicit_spec_threshold)) return 1;
            drafter_ptr = mtp.drafter;
        }

        VisionEncoder vision;
        VisionEncoder * vision_ptr = nullptr;
        if (!no_vision && !mmproj_path.empty()) {
            std::ifstream vf(mmproj_path);
            if (vf.good()) {
                vf.close();
                if (!vision.init(mmproj_path, eng.stream())) {
                    std::fprintf(stderr, "[serve] warning: failed to init vision encoder from '%s'; continuing text-only\n",
                                 mmproj_path.c_str());
                } else {
                    vision.set_keep_scratch(vision_keep_scratch);
                    vision_ptr = &vision;
                }
            } else {
                std::fprintf(stderr, "[serve] note: mmproj '%s' not found; starting text-only\n",
                             mmproj_path.c_str());
            }
        }

        ServerConfig scfg;
        scfg.host = serve_host;
        scfg.port = serve_port;
        scfg.model_name = serve_model_name;
        scfg.spec_threshold = spec_threshold;
        scfg.spec_threshold_explicit = explicit_spec_threshold;
        scfg.mtp_enabled = (drafter_ptr != nullptr);
        scfg.vision_enabled = (vision_ptr != nullptr);
        scfg.kv_type_name = (cfg.kv_type == KV_Q4_1) ? "q4_1" : (cfg.kv_type == KV_Q4_0) ? "q4_0" : "q8_0";
        scfg.sparse_pages = cfg.sparse_pages;
        scfg.n_slots = eng.num_slots();
        scfg.strict_slot_ctx = serve_strict_slot_ctx;
        scfg.max_slot_ctx = serve_max_slot_ctx;
        scfg.cache_ram_bytes = (size_t)serve_cache_ram_mib * 1024 * 1024;
        scfg.cache_ram_min_tokens = serve_cache_ram_min_tokens;
        scfg.default_temperature = serve_default_temp;
        scfg.default_top_p = serve_default_top_p;
        scfg.default_min_p = serve_default_min_p;
        scfg.default_top_k = serve_default_top_k;

        return run_http_server(eng, bpe, drafter_ptr, vision_ptr, scfg);
    }

    print_usage(argv[0]);
    return 1;
}
