// hotrod: Ruby's plug-in point over the fast Qwen4 engine (docs/engine-slot.md). Compiled against the fast engine's own copy of the model
// classes; ../register.cpp, in the server, registers it.
#include "policy.h"
#include "../../../src/engine/engine.h"
#include "gguf_file.h"
#include "config.h"
#include "qwen35.h"
#include "fit.h"
#include "fast.h"
#include "mtp_head.h"
#include "spec_ctl.h"
#include "device.h"
#include "../fast/room.h"
#include <cstring>
#include <chrono>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <hip/hip_runtime.h>
using namespace g9;

// the fast steps of a pass, switched on around forward_n for its width (qwen35.hip, qwen4_host.inc, stage.hip)
namespace g9 {
extern thread_local int lab_wide, lab_count, join_width, join_calls, lab_pair, lab_calls, trial18, count18, live40, n40, flag20, calls20, n43, pair33, n25, tail33, seen33;
extern thread_local bool private_width_eight, full330;
extern thread_local int redo330;
}

namespace {

// these two files only: the fast steps read their weights in an order of their own
constexpr const char * Q4_PRINT = "25504330ba88feb8";      // Qwen4-35B-A3B UD-Q4_K_XL
constexpr const char * AGNES_PRINT = "4849aeae09ecd1d0";   // Agnes 3.1 Flash Q4_K_M: the same layers, eight of them repeated, and a guesser in the file
const char * const Q4_ENV[][2] = {
    {"G9_Q4_CHAIN", "0"}, {"G9_Q4_W2_DENSE", "0"}, {"G9_Q4_ROUTER_PACKED", "0"}, {"G9_Q4_PLAIN_DENSE", "0"}, {"G9_Q4_R27_TILE32", "0"},
    {"G9_R11_PACK", "1"}, {"G9_R13_GDN", "1"}, {"G9_R19_IC", "1"}, {"G9_R20_GDN", "1"}, {"G9_R22_SEG", "1"}, {"G9_R17_COMMIT", "1"}, {"G9_R25_ASM", "1"},
    {"G9_Q4_W2_PAIR", "1"}, {"G9_Q4_RESIDENT_VERIFY", "1"}, {"G9_Q4_W2_R27", "0"}, {"G9_Q4_W2_Q5_GU", "1"}, {"G9_Q4_W2_Q6_DOWN", "0"}, {"G9_DRAFT_SHORTLIST", "1"},
    {"G9_PRIVATE_R22_EIGHT", "1"}, {"G9_PRIVATE_R25_LATE", "1"}, {"G9_LAB_ARM18", "2"}, {"G9_LAB_JOIN", "1"}, {"G9_R27_HC", "1"}, {"G9_HC_UH", "2"},
    {"G9_Q906_LONG_MEMORY", "1"}, {"G9_RERANK245", "trial"}, {"G9_Q906_PLE", "1"}, {"G9_Q906_BIND", "1"}, {"G9_LAB_VOCAB_MASK", "0x3c"},
    {"G9_ROUTE212", "measure"}, {"G9_ROUTE212_WIDTHS", "234568"}, {"G9_SHORT330", "1"}, {"JOINT_K32", "1"}, {"G9_MIX_DUO", "all"}, {"G9_MIX_JOIN", "1"},
    {"G9_EXPERT_JOIN", "1"}, {"G9_X7", "1"}, {"G9_LINE80", "1"}, {"G9_LINEQ", "1"}, {"G9_MIX8", "1"}, {"JOINT_PLE_LATE", "2"}, {"G9_X7_W", "1234568"},
    {"G9_Q5_WAVES", "0"}, {"G9_LINEQ_W", "234568"}, {"G9_LINE80_W", "234568"}, {"G9_LINE80_IN", "30"}, {"G9_COMBINE4", "1"}, {"G9_LINE_GUESS", "1"},
    {"G9_DRAFT_NEAR", "1"}, {"G9_MVF2", "8"},
};
struct Steps {
    const bool on;
    Steps(bool on_, int n) : on(on_ && n >= 2 && n <= 8 && n != 7) {
        if (!on) return;
        static constexpr unsigned route[9] = {0, 0, 9, 9, 17, 33, 35, 0, 23};   // 1 joined GDN, 2 wide, 4 eight rows, 8 pairs, 32 long experts
        const unsigned b = route[n];
        private_width_eight = b & 4;
        join_width = (b & 1) && n != 8 ? n : 0;
        trial18 = b & 32 ? n : 0;
        lab_pair = b & 8 ? n : 0;
        live40 = n; flag20 = n >= 4 ? n : 0; pair33 = n == 2;
        lab_wide = b & 2 ? n : 0;
        zero();
    }
    ~Steps() { if (on) { private_width_eight = false; join_width = trial18 = lab_pair = live40 = flag20 = pair33 = lab_wide = 0; zero(); } }
    static void zero() { join_calls = count18 = lab_calls = n40 = calls20 = n43 = n25 = lab_count = 0; }
};

struct Img { int at, nx, ny; };

class Q4 final : public g9plug::Engine, public g9plug::ImageReader, public g9plug::Writers, public g9plug::Pipeline {
    static constexpr int NM = Qwen35::NMAX, CAP = 2 * NM;
    struct Slot {
        std::vector<int32_t> hist;    // the tokens the state holds (image rows: the server's negative ids)
        std::vector<Img> imgs;
        // what the drafter has not seen: np rows of h, and the tokens after all but the last of them
        int np = 0;
        const float * ph = nullptr;
        std::vector<int32_t> kt;
        DevBuf hb;
        SpecCtl ctl;
        Policy rule;
        int guessed = -1;             // the last step's guesses, until the rule has seen how many were right
        std::vector<int32_t> run;     // the last step's tokens
        int col = 0, ng = 0;
        int32_t md0 = -1, first = -1;
        bool judge = false, lone = false;   // judge: the last drafts wait for ctl.seen
        int kept = 0, row = 0;        // row: its first row in the last step it was in
        float best = 0; double lead = 0;   // the scores its next token was chosen from
    };
public:
    // why the fast steps cannot run here; empty: they can. Without them the engine runs Ruby's own kernels
    static std::string no_fast(const g9plug::Want & w, bool guesses, bool separate) {
        const auto set = [](const char * v) { const char * e = getenv(v); return e && *e && strcmp(e, "0"); };
        if (getenv("G9_HOTROD_FAST") && !atoi(getenv("G9_HOTROD_FAST"))) return "G9_HOTROD_FAST=0";
        const bool agnes = w.print == AGNES_PRINT;
        if (w.print != Q4_PRINT && !agnes) return "this file is laid out differently (" + w.print + ") from the two they are for: Qwen4-35B-A3B UD-Q4_K_XL (" + Q4_PRINT + ") and Agnes 3.1 Flash Q4_K_M (" + AGNES_PRINT + "). "
            "Newer uploads have the same name: `ruby pull qwen4` downloads the right one";
        if (!agnes && !(guesses && separate)) return "they need the separate MTP head file (docs/mtp-head.md) and --mtp 1 or more";
        if (agnes && (!guesses || separate)) return "they need the MTP head in the file, and --mtp 1 or more";
        if (set("G9_SPLIT")) return "G9_SPLIT";
        if (set("G9_KV_HOST")) return "G9_KV_HOST";
        hipDeviceProp_t p{};
        G9_CK(hipGetDeviceProperties(&p, w.card.id));
        if (w.card.id != 0) return "the card must be the first the server sees (ROCR_VISIBLE_DEVICES)";
        if (p.multiProcessorCount != 60 || p.warpSize != 64 || p.totalGlobalMem < (30ull << 30)) return "they are for a card with 60 compute units and 32 GB (MI50)";
        return "";
    }
    Q4(const g9plug::Want & w, int n_ctx) : dev_(w.card.id) {
        G9_CK(hipSetDevice(dev_));
        f_.open(w.path);
        mc_ = load_config(f_);
        ms_ = settings(f_, mc_, w, mtp_);
        std::string no = no_fast(w, ms_.depth > 0, !mtp_.empty());
        if (no.empty()) no = no_room(w, n_ctx);
        fast_ = no.empty();
        if (fast_ && w.print == AGNES_PRINT) { setenv("G9_LINE80_LAYERS", "48", 1); setenv("G9_LINE80_IN", "36", 0); fast_apply(); }   // the model classes know Qwen4s files only, and turn G9_FASTs switches on for no other
        if (fast_) for (const auto & v : Q4_ENV) setenv(v[0], v[1], 0);
        fprintf(stderr, "hotrod: fast steps %s%s\n", fast_ ? "on" : "off: ", no.c_str());
        rule_ = fast_ && ms_.depth > 0 && !(getenv("G9_HOTROD_RULE") && !atoi(getenv("G9_HOTROD_RULE")));
        if (rule_ && !getenv("G9_MTP_VOCAB")) ms_.vocab = 0;   // the rule was learned on guesses out of the whole vocabulary
        QwenOptions o;
        o.n_ctx = n_ctx; o.load_mtp = ms_.depth > 0; o.mtp_path = ms_.depth > 0 ? mtp_ : ""; o.kv_q8 = w.kv_q8; o.n_slots = w.slots;
        o.fit_draft_vocab = ms_.vocab;
        m_ = std::make_unique<Qwen35>(f_, mc_.qwen, o);
        mtp_on_ = ms_.depth > 0 && m_->has_mtp();
        rule_ = rule_ && mtp_on_;
        HW_ = m_->h_width(); V_ = m_->n_vocab();
        S_.resize(w.slots);
        for (Slot & s : S_) if (mtp_on_) s.hb.alloc((size_t) CAP * HW_ * 4);
        pair2_ = w.slots >= 2 && mtp_on_ && m_->can_verify_batch(2, 2);
        pair3_ = pair2_ && m_->can_verify_batch(2, 3);
        const auto off = [](const char * v) { const char * e = getenv(v); return e && *e && !atoi(e); };
        pipe_ = w.slots >= 2 && mtp_on_ && m_->split() && !off("G9_PIPE_MTP") && !off("G9_SPLIT_PIPE") && m_->enable_pipe_verify();
        for (int s = w.slots - 1; s >= 0; --s) { m_->use_slot(s); m_->reset(); }
        G9_CK(hipStreamSynchronize(m_->stream()));
        if (fast_) reserve(w);
    }

    // ---- room for the fast steps (fast/room.h)
    static constexpr size_t MiB = (size_t) 1 << 20;
    // left free for what still comes in the first chats: kernel code, their scratch, the prompt's weight buffers, the output head in
    // another order (0.42 GB, for replies that are sampled)
    static size_t keep() { const char * e = getenv("G9_HOTROD_KEEP_MB"); return (size_t) (e ? std::max(0, atoi(e)) : 768) * MiB; }
    // before the model loads, because the fast steps decide how it is stored. The fit's figure has the same spare as for Ruby's own engine
    std::string no_room(const g9plug::Want & w, int n_ctx) const {
        const FitPlan p = fit_qwen(f_, mc_.qwen, ms_.depth > 0, w.kv_q8, 0, ms_.depth > 0 ? mtp_ : "");
        const size_t need = p.need(n_ctx, w.slots) + short330::room();
        if (need <= p.free) return "";
        char b[256];
        const size_t per = p.per_token + p.per_token_all, over = (need - p.free + per - 1) / per;
        const int most = (size_t) n_ctx > over + 4096 ? (int) (n_ctx - over) / 1024 * 1024 : 0;
        const int k = snprintf(b, sizeof b, "no room for them at --ctx %d: with their %.1f GB it needs %.1f GB, and %.1f is free", n_ctx, short330::room() / 1e9, need / 1e9, p.free / 1e9);
        if (most && k > 0) snprintf(b + k, sizeof b - k, "; --ctx %d or less", most);
        return b;
    }
    void reserve(const g9plug::Want & w) {
        if (!short330::reserve()) throw std::runtime_error("no block of " + std::to_string(short330::room() / MiB) + " MiB for the fast steps (a shorter --ctx gives them room, G9_HOTROD_FAST=0 does without)");
        const size_t whole = line_room(), free = device_free_bytes();
        const char * e = getenv("G9_HOTROD_LINES_MB");
        size_t n = line_share(free, whole, keep(), w.pictures, w.pictures_first, w.pictures_least);
        if (pictures_squeeze(free, w.pictures, w.pictures_least, w.pictures_first)) setenv("G9_VISION_GPU_KEEP_MB", std::to_string(g9plug::VISION_LEAST_MB).c_str(), 0);
        if (e) n = std::min(n, (size_t) std::max(0, atoi(e)) * MiB);
        if (!line_reserve(n)) n = 0;
        fprintf(stderr, "hotrod: room: %.2f GB for the word scores, %.2f of %.2f GB for the line copy of the weights%s; %.2f GB left free\n",
                short330::room() / 1e9, n / 1e9, whole / 1e9, n < whole ? " (less --ctx gives it more; the same replies, a little slower)" : "", device_free_bytes() / 1e9);
    }
    ~Q4() override { hipSetDevice(dev_); S_.clear(); m_.reset(); if (pin_) hipHostFree(pin_); }

    static MtpSettings settings(const GGUFFile & f, const ModelConfig & mc, const g9plug::Want & w, std::string & path) {
        MtpSettings ms{};
        const MtpHead hd = resolve_mtp_head(w.path, f, mc.qwen, w.mtp_file);
        const char * v = getenv("G9_MTP_VOCAB"), * g = getenv("G9_MTP_GAP");
        const int drafts = w.drafts < 0 && w.print == AGNES_PRINT ? 4 : w.drafts;   // the head lookup knows no default for a head inside Agnes's file
        fprintf(stderr, "qwen4: %s\n", mtp_settings(hd, mc.qwen.has_mtp || !hd.path.empty(), drafts, g ? (float) atof(g) : -1.f, v ? atoi(v) : -1, true, true, ms).c_str());
        if (ms.depth > NM - 1) ms.depth = NM - 1;
        path = ms.depth > 0 ? hd.path : "";
        if (!path.empty() && hd.lead_shift > 0) setenv("G9_LEAD_SHIFT", std::to_string(hd.lead_shift).c_str(), 0);
        return ms;
    }

    g9plug::Info info() const override {
        g9plug::Info i;
        i.n_vocab = V_; i.n_embd = mc_.qwen.n_embd; i.n_ctx = m_->n_ctx(); i.slots = (int) S_.size();
        i.chunk = std::max(NM, m_->pchunk());
        i.equal = true;
        if (S_.size() == 1) i.run = 8;   // prefill() cuts them again, into the same pieces
        i.rows = NM; i.batch = std::min<int>(S_.size(), Qwen35::BMAX);
        if (m_->split() && S_.size() == 2) i.batch = 1;   // no shared pass with guesses on a split: two chats take turns, each with all of its own
        i.drafts = mtp_on_ ? NM - 1 : 0; i.top = 64; i.saves = true;
        return i;
    }
    void begin_thread() override { G9_CK(hipSetDevice(dev_)); }

    // ---- prompts
    void read(int s, const int32_t * t, int n, bool last) override {
        const Clock c(*this, "read", n);
        struct Table { const Q4 & q; const double t = Qwen35::table_ms(); ~Table() { if (q.trace_) fprintf(stderr, "n-gram rows %.1f ms\n", Qwen35::table_ms() - t); } } table{*this};
        Slot & S = on(s);
        settle(S);
        if (m_->pchunk() > 0 && n > NM) lg_ = m_->prefill(t, n, mtp_on_);
        else for (int a = 0; a < n;) {
            const int k = std::min(NM, n - a);
            m_->forward_n(t + a, k);
            m_->commit(k);
            if (mtp_on_) {
                copy(m_->hcat(), m_->hpend(), 1);
                if (k > 1) copy(m_->hcat() + HW_, m_->h_n(0), k - 1);
                copy(m_->hpend(), m_->h_n(k - 1), 1);
                m_->mtp_fill(m_->hcat(), t + a, k, m_->n_past() - k);
            }
            lg_ = m_->logits_n(k - 1);
            a += k;
        }
        S.hist.insert(S.hist.end(), t, t + n);
        done(S, last);
    }
    void read_image(int s, const int32_t * ids, const float * rows, int nx, int ny, bool last) override {
        Slot & S = on(s);
        settle(S);
        const int at = (int) S.hist.size();
        lg_ = m_->prefill_embd(rows, nx, ny, mtp_on_);
        S.hist.insert(S.hist.end(), ids, ids + nx * ny);
        S.imgs.push_back({at, nx, ny});
        done(S, last);
    }

    // ---- writing
    struct Clock {   // G9_HOTROD_TRACE=1: when a call began and how long it took
        const Q4 & q; const char * w; const int n; const double t = now();
        Clock(const Q4 & q_, const char * w_, int n_) : q(q_), w(w_), n(n_) {}
        ~Clock() { if (q.trace_) fprintf(stderr, "call %s %d at %.0f took %.0f us\n", w, n, t, now() - t); }
    };
    void writers(int n) override { nw_ = n; }
    static double now() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    void step(const g9plug::Run * r, int nr, int top) override {
        const double t0 = trace_ ? now() : 0;
        rest_ = t0 - end_;
        run(r, nr, top);
        if (trace_) { end_ = now(); pass_ = end_ - t0; }
    }
    void run(const g9plug::Run * r, int nr, int top) {
        int C = 0, rows = 0;
        short_ = 0;   // also before a step for two: logits() would put the last short step's rows over its scores
        for (int i = 0; i < nr; ++i) {
            Slot & S = S_[r[i].slot];
            S.row = rows; rows += r[i].n;
            S.run.assign(r[i].tok, r[i].tok + r[i].n);
            S.first = S.run[0];
            C = std::max(C, r[i].n);
            if (S.np > 0 && S.ph != S.hb.as<float>()) { m_->use_slot(r[i].slot); copy(S.hb.as<float>(), S.ph, S.np); S.ph = S.hb.as<float>(); }
        }
        if (pipe_ && nr > 1 && C > 1) { far(0, r, nr); home(0, top); return; }   // guesses of several chats on a split: one group of the two
        place_.clear();
        int cols;
        if (nr == 1) {
            m_->use_slot(r[0].slot);
            {
                Steps fast(fast_, r[0].n);
                full330 = top < 1 || top > 2;
                m_->forward_n(r[0].tok, r[0].n);
                if (fast.on && !full330) short_ = r[0].n;   // only the two best of each row are there
                full330 = false;
            }
            lg_ = m_->logits_n(0); hr_ = mtp_on_ ? m_->h_n(0) : nullptr;
            how_ = ONE; cols = r[0].n;
            S_[r[0].slot].col = 0;
            for (int k = 0; k < r[0].n; ++k) place_.push_back(k);
        } else if (C == 1) {
            int sl[Qwen35::BMAX]; int32_t tk[Qwen35::BMAX];
            if (nr > Qwen35::BMAX) throw std::runtime_error("qwen4: more chats in a step than it takes");
            for (int i = 0; i < nr; ++i) { sl[i] = r[i].slot; tk[i] = r[i].tok[0]; S_[sl[i]].col = i; place_.push_back(i); }
            lg_ = m_->decode_batch(sl, tk, nr); hr_ = mtp_on_ ? m_->h_dec(0) : nullptr;
            how_ = PLAIN; cols = nr;
        } else {
            if (nr != 2 || C > 3 || !pair2_ || (C == 3 && !pair3_)) throw std::runtime_error("qwen4: these guesses do not fit in one pass");
            int sl[2]; std::vector<int32_t> in;
            for (int i = 0; i < 2; ++i) {
                sl[i] = r[i].slot; S_[sl[i]].col = i * C;
                for (int k = 0; k < C; ++k) in.push_back(r[i].tok[std::min(k, r[i].n - 1)]);
                for (int k = 0; k < r[i].n; ++k) place_.push_back(i * C + k);
            }
            m_->verify_batch(sl, 2, in.data(), C);
            lg_ = m_->logits_n(0); hr_ = mtp_on_ ? m_->h_n(0) : nullptr;
            how_ = PAIR; cols = 2 * C;
        }
        K_ = 0;
        cols_ = cols;
        if (short_) take_top(2, cols); else if (top > 0) take_top(std::min(top, 64), cols);
    }
    // ---- a layer split over two cards, two groups of chats in flight (Qwen35::pipe_far / pipe_home)
    int pipe_rows() const override { return pipe_ ? Qwen35::BMAX : 0; }
    int pipe_lanes() const override { return pipe_ ? Qwen35::BMAX / 2 : 0; }
    void far(int g, const g9plug::Run * r, int nr) override {
        Group & G = grp_[g];
        G = Group();
        int sl[Qwen35::BMAX]; std::vector<int32_t> in;
        for (int i = 0; i < nr; ++i) G.C = std::max(G.C, r[i].n);
        if (nr < 1 || nr * G.C > Qwen35::BMAX) throw std::runtime_error("qwen4: these guesses do not fit in one pass");
        int rows = 0;
        for (int i = 0; i < nr; ++i) {
            Slot & S = S_[r[i].slot];
            S.row = rows; rows += r[i].n;
            S.run.assign(r[i].tok, r[i].tok + r[i].n);
            S.first = S.run[0]; S.col = i * G.C;
            sl[i] = r[i].slot; G.slots.push_back(sl[i]);
            if (S.np > 0 && S.ph != S.hb.as<float>()) { m_->use_slot(sl[i]); copy(S.hb.as<float>(), S.ph, S.np); S.ph = S.hb.as<float>(); }
            for (int k = 0; k < G.C; ++k) in.push_back(r[i].tok[std::min(k, r[i].n - 1)]);   // the last again where another chat has more: never kept
            for (int k = 0; k < r[i].n; ++k) G.place.push_back(S.col + k);
        }
        m_->pipe_far(g, sl, nr, in.data(), G.C);
    }
    void home(int g, int top) override {
        m_->pipe_home(g);
        lg_ = m_->logits_n(0); hr_ = m_->h_n(0);
        how_ = PAIR; short_ = 0; K_ = 0;
        place_ = grp_[g].place; cols_ = (int) grp_[g].slots.size() * grp_[g].C;
        if (top > 0) take_top(std::min(top, 64), cols_);
    }
    void commit(int s, int n) override {
        Slot & S = S_[s];
        if (rule_ && n > 0) lead(S, S.row + n - 1);   // before another chat's step takes the rows
        if (how_ == PLAIN) { if (n != 1) throw std::runtime_error("qwen4: a plain step is kept whole"); m_->use_slot(s); }
        else if (how_ == PAIR) { if (n < 1) throw std::runtime_error("qwen4: a paired step keeps its first token"); m_->commit_col(s, S.col, n); m_->use_slot(s); }
        else { m_->use_slot(s); if (n == 0) m_->drop_n(); else m_->commit(n); }
        S.kept = n; S.guessed = (int) S.run.size() - 1;
        if (trace_) {   // G9_HOTROD_TRACE=1: each round: chat's length, us in the pass, us in the rest since the last one, guesses, kept, then word and lead of each
            fprintf(stderr, "round %d %.0f %.0f %d %d", (int) S.hist.size(), pass_, rest_, S.guessed, n - 1);
            for (int i = 0; i <= S.guessed; ++i) fprintf(stderr, " %d %a", S.run[i], i ? (double) lead_[i - 1] : 0.);
            fputc('\n', stderr);
        }
        if (n == 0) return;
        S.hist.insert(S.hist.end(), S.run.begin(), S.run.begin() + n);
        for (int k = 1; k < n; ++k) S.ctl.tok(S.run[k]);
        if (!mtp_on_) return;
        const float * h = hr_ + (size_t) S.col * HW_;
        if (S.np == 0 && S_.size() == 1 && how_ == ONE) { S.ph = h; S.kt.assign(S.run.begin() + 1, S.run.begin() + n); S.np = n; return; }
        float * b = S.hb.as<float>();
        if (S.np == 0) S.kt.clear();
        else {
            if (S.np + n > CAP) {   // the drafter catches up on all but the last
                m_->mtp_fill(b, S.kt.data(), std::min(S.np - 1, NM), m_->n_past() - n - S.np + 1);
                const int k = std::min(S.np - 1, NM);
                for (int i = k; i < S.np; ++i) copy(b + (size_t) (i - k) * HW_, b + (size_t) i * HW_, 1);
                S.kt.erase(S.kt.begin(), S.kt.begin() + k);
                S.np -= k;
            }
            S.kt.push_back(S.run[0]);
        }
        copy(b + (size_t) S.np * HW_, h, n);
        S.kt.insert(S.kt.end(), S.run.begin() + 1, S.run.begin() + n);
        S.ph = b; S.np += n;
    }

    void logits(int row, float * out) override { if (short_) take_top(3, cols_); m_->row_to_host(lg_ + (size_t) place(row) * V_, out); }
    void top(int row, int k, int32_t * ids, float * vals) override {
        if (K_ < k) take_top(k, cols_);
        const int c = place(row);
        std::copy_n(&ids_[(size_t) c * K_], k, ids); std::copy_n(&vals_[(size_t) c * K_], k, vals);
    }

    // ---- guesses: as g9-gen --mtp makes them
    int draft(int s, int32_t y, int32_t * out, int max) override {
        Slot & S = S_[s];
        judge(S, y);
        S.ctl.tok(y);
        S.ng = 0; S.md0 = -1;
        const bool pair = pipe_ ? nw_ > 1 : nw_ == 2 && pair2_;
        if (pipe_ && nw_ > 1) max = std::min(max, Qwen35::BMAX / nw_ - 1);   // the columns of one pass
        if (!mtp_on_ || S.np == 0 || max < 1 || (nw_ > 1 && !pair)) return 0;
        if (pair) max = std::min(max, pair3_ || pipe_ ? 2 : 1);   // two chats in one step: what it has columns for
        if (rule_) {
            if (S.guessed >= 0) { S.rule.seen(S.guessed, std::max(0, S.kept - 1)); S.guessed = -1; }
            S.hist.push_back(y);
            const int c = S.rule.start(S.hist, S.best, S.lead, out, max);
            S.hist.pop_back();
            if (c) { S.judge = false; return c; }
        }
        m_->use_slot(s);
        if (S.np > NM) {
            const int k = S.np - NM;
            m_->mtp_fill(S.ph, S.kt.data(), k, m_->n_past() - S.np + 1);
            S.ph += (size_t) k * HW_; S.kt.erase(S.kt.begin(), S.kt.begin() + k); S.np -= k;
        }
        std::vector<int32_t> pt = S.kt;
        pt.push_back(y);
        const int np = S.np, nh = (int) S.hist.size();
        int32_t nd[NM];
        int ng = pair || rule_ ? 0 : S.ctl.lookup([&](int i) { return i < nh ? S.hist[i] : y; }, nh + 1, nd, std::min({max, NM - 1, lookmax()}));
        m_->mtp_vocab = rule_ ? ms_.vocab : S.ctl.draft_vocab();
        int32_t t[2]; float v[2];
        tail33 = fast_ && np > 1 ? np : 0; seen33 = 0;
        const float * l = m_->mtp(S.ph, pt.data(), np, m_->n_past() - np + 1, true);
        tail33 = seen33 = 0;
        S.np = 0; S.kt.clear();
        m_->topk_rows(l, 0, 1, 2, t, v, m_->mtp_nlog());
        S.md0 = out[0] = t[0]; S.judge = true;
        ng = S.ctl.take(ng, nd, S.md0);
        if (ng > 0) { S.ng = ng; std::copy_n(nd, ng, out); return ng; }
        if (rule_) {
            const int most = max >= 7 ? 7 : max == 6 ? 5 : max;   // the fast steps take no pass of seven words
            float lead[7] = {v[0] - v[1]};
            int d = 1;
            while (d < most && S.rule.more(out, lead, d)) {
                l = m_->mtp(m_->mtp_h(), &out[d - 1], 1, m_->n_past() + d, true);
                m_->topk_rows(l, 0, 1, 2, t, v, m_->mtp_nlog());
                lead[d] = v[0] - v[1]; out[d++] = t[0];
            }
            if (trace_) { std::copy_n(lead, 7, lead_); }
            return d;
        }
        const int depth = pair ? (pair3_ || pipe_ ? 2 : 1) : S.ctl.mtp_depth();
        const float gap = pair ? 1.0f : ms_.gap;
        int d = 1;
        while (d < depth && d < max && (gap <= 0 || v[0] - v[1] >= gap)) {
            l = m_->mtp(m_->mtp_h(), &out[d - 1], 1, m_->n_past() + d, true);
            m_->topk_rows(l, 0, 1, 2, t, v, m_->mtp_nlog());
            out[d++] = t[0];
        }
        return d;
    }

    // ---- going back
    void go_back(int s, int n) override {
        if (n != 0) throw std::runtime_error("qwen4: goes back to saved places only");
        if (fast_) ple_forget();
        if (pipe_) m_->pipe_drop();   // what an error left in flight
        m_->drop_n();
        Slot & S = on(s);
        m_->reset(); m_->set_n_past(0); m_->set_pos_off(0);
        S.hist.clear(); S.imgs.clear(); S.kt.clear(); S.judge = false;
        S.np = mtp_on_ ? 1 : 0; S.ph = m_->hpend();   // reset() clears it
    }
    size_t save_bytes(int s) const override {
        m_->use_slot(s);
        size_t n = 0;
        for (const StateRegion & r : m_->state_regions()) n += r.bytes;
        return n;
    }
    void save(int s, void * dst) override {
        const Clock c(*this, "save", (int) (save_bytes(s) >> 10));
        Slot & S = on(s);
        settle(S);
        m_->prepare_checkpoint();
        move((uint8_t *) dst, nullptr);
    }
    void load(int s, const void * src, size_t bytes, int n) override {
        Slot & S = on(s);
        if (bytes != save_bytes(s) || n > (int) S.hist.size()) throw std::runtime_error("qwen4: not a state of this chat");
        move(nullptr, (const uint8_t *) src);
        S.hist.resize(n);
        m_->set_n_past(n);
        m_->restore_checkpoint_prefix(S.hist.data(), n);
        int po = 0;
        while (!S.imgs.empty() && S.imgs.back().at + S.imgs.back().nx * S.imgs.back().ny > n) S.imgs.pop_back();
        for (const Img & i : S.imgs) po += std::max(i.nx, i.ny) - i.nx * i.ny;
        m_->set_pos_off(po);
        S.kt.clear(); S.judge = false;
        S.np = mtp_on_ ? 1 : 0; S.ph = m_->hpend();
    }

private:
    enum How { READ, ONE, PLAIN, PAIR };
    Slot & on(int s) { m_->use_slot(s); return S_[s]; }
    static int lookmax() { static const int n = getenv("G9_LOOKUP_MAX") ? atoi(getenv("G9_LOOKUP_MAX")) : 4; return n; }
    void copy(float * d, const float * s, int rows) { if (d != s) G9_CK(hipMemcpyAsync(d, s, (size_t) rows * HW_ * 4, hipMemcpyDeviceToDevice, m_->stream())); }
    int place(int row) const { if (row < 0 || row >= (int) place_.size()) throw std::runtime_error("qwen4: no such row"); return place_[row]; }
    void take_top(int k, int cols) {
        if (short_ && k > 2) { redo330 = short_; short_ = 0; }
        K_ = k; ids_.resize((size_t) cols * k); vals_.resize((size_t) cols * k);
        for (int a = 0; a < cols;) { const int n = std::min(cols - a, std::max(1, 512 / k)); m_->topk_rows(lg_ + (size_t) a * V_, V_, n, k, &ids_[(size_t) a * k], &vals_[(size_t) a * k]); a += n; }
    }
    void lead(Slot & S, int row) { int32_t t[2]; float v[2]; top(row, 2, t, v); S.best = v[0]; S.lead = (double) v[0] - v[1]; }
    void judge(Slot & S, int32_t y) {
        if (!S.judge) return;
        S.judge = false;
        const int a = std::max(0, S.kept - 1);
        S.ctl.seen(S.md0, (a > 0 ? S.run[1] : y) == S.md0, S.ng, a);
    }
    // the drafter has seen every token the state holds, and hpend() is the last one's row
    void settle(Slot & S) {
        S.judge = false;
        if (!mtp_on_ || S.np == 0) return;
        const float * h = S.ph;
        for (int k; S.np > 1; h += (size_t) k * HW_, S.np -= k) {
            k = std::min(S.np - 1, NM);
            m_->mtp_fill(h, S.kt.data(), k, m_->n_past() - S.np + 1);
            S.kt.erase(S.kt.begin(), S.kt.begin() + k);
        }
        copy(m_->hpend(), h, 1);
        S.ph = m_->hpend(); S.kt.clear();
    }
    void done(Slot & S, bool last) {
        S.np = mtp_on_ ? 1 : 0; S.ph = m_->hpend(); S.kt.clear();
        how_ = READ; short_ = 0; place_.assign(1, 0); cols_ = 1; K_ = 0;
        if (last) {
            S.ctl = SpecCtl(); S.ctl.init(ms_.depth, ms_.spec, ms_.vocab);
            S.ctl.toks(S.hist.begin(), S.hist.end()); S.judge = false;
            if (rule_) { S.rule.init(S.hist); S.guessed = -1; lead(S, 0); }
            G9_CK(hipStreamSynchronize(m_->stream()));
        }
    }
    void move(uint8_t * dst, const uint8_t * src) {
        const auto v = m_->state_regions();
        size_t n = 0, a = 0;
        for (const StateRegion & r : v) n += r.bytes;
        if (n > pinb_) { if (pin_) hipHostFree(pin_); pin_ = nullptr; G9_CK(hipHostMalloc(&pin_, n, 0)); pinb_ = n; }
        uint8_t * p = (uint8_t *) pin_;
        if (src) memcpy(p, src, n);
        for (const StateRegion & r : v) {
            const hipStream_t st = r.s ? r.s : m_->stream();
            G9_CK(src ? hipMemcpyAsync(r.dev, p + a, r.bytes, hipMemcpyHostToDevice, st) : hipMemcpyAsync(p + a, r.dev, r.bytes, hipMemcpyDeviceToHost, st));
            a += r.bytes;
        }
        for (const StateRegion & r : v) if (r.s) G9_CK(hipStreamSynchronize(r.s));
        G9_CK(hipStreamSynchronize(m_->stream()));
        if (dst) {
            std::thread t[3];
            const size_t q = n / 4;
            for (int i = 0; i < 3; ++i) t[i] = std::thread([=] { memcpy(dst + i * q, p + i * q, q); });
            memcpy(dst + 3 * q, p + 3 * q, n - 3 * q);
            for (auto & x : t) x.join();
        }
    }

    const int dev_;
    bool fast_ = false, rule_ = false;
    int short_ = 0;
    const bool trace_ = getenv("G9_HOTROD_TRACE") && atoi(getenv("G9_HOTROD_TRACE"));
    double pass_ = 0, rest_ = 0, end_ = 0;
    float lead_[7] = {};
    GGUFFile f_;
    ModelConfig mc_;
    MtpSettings ms_{};
    std::string mtp_;
    std::unique_ptr<Qwen35> m_;
    std::vector<Slot> S_;
    struct Group { std::vector<int> slots, place; int C = 2; };   // C: the columns a chat in the pass (at least two)
    Group grp_[2];
    bool mtp_on_ = false, pair2_ = false, pair3_ = false, pipe_ = false;
    int HW_ = 0, V_ = 0, nw_ = 1, K_ = 0, cols_ = 0;
    How how_ = READ;
    const float * lg_ = nullptr, * hr_ = nullptr;
    std::vector<int> place_;
    std::vector<int32_t> ids_;
    std::vector<float> vals_;
    void * pin_ = nullptr;
    size_t pinb_ = 0;
};

} // namespace

g9plug::Offer q4fast_check(const g9plug::Want & w) {
    g9plug::Offer o;
    if (w.card.isa.rfind("gfx906", 0) != 0) { o.no = "gfx906 cards only, this one is " + w.card.isa; return o; }
    if (w.slots > 8) { o.no = "8 chats at most"; return o; }
    GGUFFile f;
    f.open(w.path);
    ModelConfig mc = load_config(f);
    if (!mc.qwen.qwen4) { o.no = "Qwen4 files only"; return o; }
    hipSetDevice(w.card.id);
    std::string mtp;
    const MtpSettings ms = Q4::settings(f, mc, w, mtp);
    // no --ctx: one that leaves the fast steps their word scores (fast/room.h)
    fit_extra = !w.ctx_given && Q4::no_fast(w, ms.depth > 0, !mtp.empty()).empty() ? short330::room() : 0;
    o.n_ctx = fit_qwen_ctx(f, mc.qwen, ms.depth > 0, w.kv_q8, 0, mtp, w.n_ctx, w.ctx_given, w.slots, w.path);
    fit_extra = 0;
    return o;
}
std::unique_ptr<g9plug::Engine> q4fast_load(const g9plug::Want & w, const g9plug::Offer & o) { return std::make_unique<Q4>(w, o.n_ctx); }
