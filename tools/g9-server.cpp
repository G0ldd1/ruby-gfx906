// g9-server MODEL.gguf [--host H] [--port P] [--ctx N] [--mtp D] [--mtp-file F] [--alias NAME] [--no-think]
//                 [--kv q8_0] [--api-key KEY | --api-key-file F] [--slots N] [--batch-max B] [--mmproj F]
// Listens on 127.0.0.1 unless --host says otherwise; with an API key every route but /health needs "Authorization: Bearer KEY".
// OpenAI-compatible HTTP server on ruby: GET /health, GET /metrics, GET /v1/models, POST /v1/chat/completions (streaming SSE and
// not). Chat template, tool calls and the reasoning split come from llama.cpp common/chat (Jinja + its output parser
// + its streaming diffs), so they behave as in llama-server. --slots N (default 1): up to N requests decode at once,
// each in its own slot with its own KV cache of --ctx tokens (so N x the KV memory), batched in steps of at most
// --batch-max (default 4) columns; more wait. Throughput is best at up to 4 slots. A slot keeps its tokens; a request
// sharing a prefix continues from it, else the longest saved checkpoint of the slot's recurrent state (taken after
// each prompt) is restored. --mtp D: a request running alone decodes with MTP (greedy at temperature 0, sampled MTP
// above); one that shares the GPU with other slots decodes plainly. --mmproj F: image input (OpenAI image_url
// content parts, data: URLs): the vision encoder runs in the request's thread (a repeated image comes from
// Vision's encoder cache, keyed by the file's SHA-256), the image rows go through
// our prefill (Qwen35::prefill_embd); an image's rows take hash-derived negative ids in the slot's tokens, so a
// later request with the same image reuses them like text.
// Inkling 2 Mini files (arch inkling2_loop) run on InkEngine: one sequence at a time (requests queue), the prompt in
// chunks (Inkling::forward), plain sampling; prefix reuse and checkpoints (conv states + SWA rings, ~0.2 GB each)
// as a Qwen slot. --mtp, --slots > 1 and --mmproj are refused.
#include "httplib.h"
#include <nlohmann/json.hpp>
#include "chat.h"
#include "common.h"
#include "gguf_file.h"
#include "config.h"
#include "qwen35.h"
#include "inkling.h"
#include "text.h"
#include "ckpt.h"
#include "vision.h"
#include "g9-stream.h"
#include "fit.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <thread>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include <cmath>
#include <random>

using namespace g9;
using json = nlohmann::ordered_json;
using clk = std::chrono::steady_clock;

// an image in a prompt: its rows are T[at .. at + nx * ny) (negative ids), embd holds them (n_embd floats each)
struct ImgSpan {
    int at = 0, nx = 0, ny = 0;
    std::shared_ptr<const std::vector<float>> embd;
};
struct GenReq {
    SamplerParams sp;
    int max_tokens = 4096;
    std::vector<std::string> stop;
    std::vector<ImgSpan> imgs;   // in order
    std::vector<int32_t> keep;   // sorted: control tokens printed into the reply (the template's preserved tokens)
    std::shared_ptr<const common_chat_params> grammar;   // tools with tool_choice auto: its lazy tool-call grammar
};

// RFC 4648 base64 (padding optional, whitespace skipped); throws on other characters
static std::string b64_decode(const std::string & s) {
    std::string out;
    out.reserve(s.size() * 3 / 4);
    uint32_t acc = 0; int nb = 0;
    for (unsigned char c : s) {
        int v;
        if (c >= 'A' && c <= 'Z') v = c - 'A'; else if (c >= 'a' && c <= 'z') v = c - 'a' + 26;
        else if (c >= '0' && c <= '9') v = c - '0' + 52; else if (c == '+' || c == '-') v = 62; else if (c == '/' || c == '_') v = 63;
        else if (c == '=') break; else if (isspace(c)) continue; else throw std::runtime_error("bad base64 in an image data URL");
        acc = (acc << 6) | (uint32_t) v; nb += 6;
        if (nb >= 8) { nb -= 8; out.push_back((char) ((acc >> nb) & 0xFF)); }
    }
    return out;
}
struct GenOut {
    std::string text, finish = "stop";
    int n_prompt = 0, n_gen = 0, n_reused = 0, cycles = 0, accepted = 0;
    double t_prompt = 0, t_gen = 0;
};

// length of the valid UTF-8 prefix of s (a piece may end inside a multi-byte character)
static size_t utf8_ok(const std::string & s) {
    size_t i = s.size(), back = 0;
    while (i > 0 && back < 4) {
        const unsigned char c = (unsigned char) s[i - 1];
        if ((c & 0xC0) != 0x80) {   // a lead byte (or ASCII): is its sequence complete?
            const size_t need = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
            return back + 1 >= need ? s.size() : i - 1;
        }
        --i; ++back;
    }
    return s.size();
}

// the request's sampling distribution over the K largest logits (sorted, largest first): llama.cpp's chain order
// top_k -> top_p -> min_p (on the raw logits' softmax) -> temp -> softmax. Returns (id, p) of the kept tokens.
static std::vector<std::pair<int32_t, float>> sample_dist(const int32_t * ids, const float * v, int K, const SamplerParams & sp) {
    int n = sp.top_k > 0 ? std::min(K, sp.top_k) : K;
    std::vector<double> p(n);
    auto soft = [&](double t) { double s = 0; for (int i = 0; i < n; ++i) { p[i] = std::exp((v[i] - v[0]) / t); s += p[i]; } for (int i = 0; i < n; ++i) p[i] /= s; };
    if (sp.top_p < 1.f) { soft(1.0); double c = 0; int k = 0; while (k < n) { c += p[k++]; if (c >= sp.top_p) break; } n = std::max(1, k); }
    if (sp.min_p > 0.f) { soft(1.0); int k = 1; while (k < n && p[k] >= sp.min_p * p[0]) ++k; n = k; }
    soft(std::max(1e-6, (double) sp.temp));
    std::vector<std::pair<int32_t, float>> r(n);
    for (int i = 0; i < n; ++i) r[i] = {ids[i], (float) p[i]};
    return r;
}
static int32_t draw(const std::vector<std::pair<int32_t, float>> & d, std::mt19937 & rng, int32_t skip = -1) {
    double tot = 0;
    for (auto & e : d) if (e.first != skip) tot += e.second;
    if (tot <= 0) return d[0].first;
    double u = std::uniform_real_distribution<double>(0.0, tot)(rng);
    for (auto & e : d) { if (e.first == skip) continue; u -= e.second; if (u <= 0) return e.first; }
    for (auto it = d.rbegin(); it != d.rend(); ++it) if (it->first != skip) return it->first;
    return d[0].first;
}

// One request: the HTTP thread that made it waits here and streams its text; the engine thread fills it in.
struct Job {
    std::vector<int32_t> T;
    GenReq r;
    std::mutex mu;
    std::condition_variable cv;
    std::string text;               // text so far that is safe to show (no half stop string or UTF-8 character)
    bool fin = false, fresh = false;
    std::atomic<bool> cancel{false};
    GenOut out;
    std::string err;
};

// What the HTTP handlers use: the Qwen engine (slots, MTP, images) or the Inkling one.
struct GenEngine {
    virtual ~GenEngine() = default;
    std::unique_ptr<Text> tx;
    virtual int n_slots() const = 0;
    virtual int n_embd() const = 0;
    virtual bool kv_host() const { return false; }
    // run one request: on_text(text so far, final) as text arrives (in the calling thread); it returns false to cancel
    virtual GenOut generate(const std::vector<int32_t> & T, const GenReq & r, const std::function<bool(const std::string &, bool)> & on_text) = 0;
};

// The model and its slots. One engine thread owns the GPU and runs a scheduler loop:
// - a new request takes the idle slot whose tokens share the longest prefix with its prompt (else the least recently
//   used one), restores that slot's longest checkpoint if the state went past the shared prefix, and prefills the rest
//   (the other slots wait for that prefill);
// - every step, the active slots decode together (decode_batch, at most --batch-max columns a call; per column the
//   arithmetic is decode()'s, so a greedy request gives the same tokens alone or batched);
// - a request that has run alone since its prompt uses MTP (greedy, or sampled MTP when temperature > 0). Once it
//   shares a step with another slot it decodes plainly to the end (its MTP state is no longer current). MTP is lossless,
//   so greedy output is the same either way.
class Engine : public GenEngine {
public:
    bool kv_host() const override { return m_->kv_host(); }
    Engine(const std::string & path, int n_ctx, int mtp_d, const std::string & mtp_file, bool kv_q8, int n_slots, int bmax)
        : mtp_d_(mtp_d), n_ctx_(n_ctx), bmax_(std::max(1, std::min(bmax, (int) Qwen35::BMAX))) {
        tx = std::make_unique<Text>(path);
        f_.open(path);
        mc_ = load_config(f_);
        if (mc_.arch != Arch::QWEN35) throw std::runtime_error("g9-server: only qwen35 so far");
        if (n_slots < 1) n_slots = 1;
        QwenOptions o; o.n_ctx = n_ctx; o.load_mtp = mtp_d > 0; o.mtp_path = mtp_file; o.kv_q8 = kv_q8; o.n_slots = n_slots;
        m_ = std::make_unique<Qwen35>(f_, mc_.qwen, o);
        if (mtp_d_ > 0 && !m_->has_mtp()) { fprintf(stderr, "g9-server: no MTP head: --mtp off\n"); mtp_d_ = 0; }
        S_.resize(n_slots);
        const int nv = std::max(1, 4 / n_slots);   // checkpoints a slot kept in VRAM (~160 MB each); the rest go to host RAM
        for (int s = 0; s < n_slots; ++s) {        // each slot's state buffers keep their addresses, so a store per slot
            m_->use_slot(s);
            S_[s].ck = std::make_unique<CheckpointStore>(m_->state_regions(), nv, ((size_t) 4 << 30) / n_slots);
        }
        m_->use_slot(0);
        warmup();
        th_ = std::thread([this] { loop(); });
    }
    // G9_WARMUP (default 1): at load, a dummy prefill on slot 0 down both of start()'s paths (GEMM prefill of a long
    // prompt, forward_n chunks + the MTP pairs of a short one), then reset. The first prefill in a process pays one-time
    // costs (kernel code objects loaded on first launch, some per prefill length; library and buffer first use). Measured
    // (same binary, G9_WARMUP 0 / 1, 4 fresh requests of 64-160 tokens + 128 generated): Qwen4-35B-A3B request 1 2.27 ->
    // 1.17 s (mtp 1: 2.40 -> 0.97 s; later requests 0.9-1.1 s), Qwen3.8-27B IQ3_XXS 5.33 -> 4.03 s (later 3.9 s); decode
    // tok/s and the greedy text unchanged; the warm-up adds 1.2-1.5 s (Qwen4) / 2.1 s (Qwen3.8) to the load. Without it a
    // client timing the whole first reply saw ~50 tok/s.
    void warmup() {
        if (getenv("G9_WARMUP") && atoi(getenv("G9_WARMUP")) == 0) return;
        const auto t0 = clk::now();
        Qwen35 & m = *m_;
        const hipStream_t st = m.stream();
        const int NM = Qwen35::NMAX;
        std::vector<int32_t> w(160);   // the GEMM prefill: a typical first prompt (its kernels depend on the length)
        for (size_t i = 0; i < w.size(); ++i) w[i] = 1000 + (int32_t) (i * 7 % 997);
        m.reset();
        if (m.pchunk() > 0) { m.prefill(w.data(), (int) w.size(), mtp_d_ > 0); m.reset(); }
        for (int a = 0; a < 2 * NM; a += NM) {   // forward_n, as feed_text without the GEMM prefill
            m.forward_n(&w[a], NM);
            m.commit(NM);
            if (mtp_d_ > 0) {
                const int HW = m.h_width();
                G9_CK(hipMemcpyAsync(m.hcat(), m.hpend(), HW * 4, hipMemcpyDeviceToDevice, st));
                G9_CK(hipMemcpyAsync(m.hcat() + HW, m.h_n(0), (size_t) (NM - 1) * HW * 4, hipMemcpyDeviceToDevice, st));
                G9_CK(hipMemcpyAsync(m.hpend(), m.h_n(NM - 1), HW * 4, hipMemcpyDeviceToDevice, st));
                m.mtp(m.hcat(), &w[a], NM, a, false);
            }
        }
        S_[0].ck->save(std::vector<int32_t>(w.begin(), w.begin() + 2 * NM), st);   // start(): the checkpoint
        m.forward_n(&w[2 * NM], 1);                                                // the prompt's last token
        m.commit(1);
        {   // the first token: pick (greedy) and the sampled draw's top-K
            int32_t y; float v;
            m.topk_rows(m.logits_n(0), 0, 1, 1, &y, &v);
            std::vector<int32_t> ki(64); std::vector<float> kv(64);
            m.topk_rows(m.logits_n(0), 0, 1, 64, ki.data(), kv.data());
        }
        m.decode(w[2 * NM + 1]);                                                   // a plain decode step
        G9_CK(hipStreamSynchronize(st));
        S_[0].ck->clear();
        m.reset();
        fprintf(stderr, "g9-server: warm-up prefill %.2f s (G9_WARMUP=0 skips)\n", std::chrono::duration<double>(clk::now() - t0).count());
    }
    ~Engine() {
        { std::lock_guard<std::mutex> lk(qm_); stop_ = true; }
        qcv_.notify_all();
        if (th_.joinable()) th_.join();
    }
    int n_slots() const override { return (int) S_.size(); }
    int n_embd() const override { return mc_.qwen.n_embd; }

    GenOut generate(const std::vector<int32_t> & T, const GenReq & r, const std::function<bool(const std::string &, bool)> & on_text) override {
        if (T.empty()) throw std::runtime_error("empty prompt");
        if ((int) T.size() + 8 > n_ctx_) throw std::runtime_error("prompt longer than the context (" + std::to_string(n_ctx_) + ")");
        auto j = std::make_shared<Job>();
        j->T = T; j->r = r;
        { std::lock_guard<std::mutex> lk(qm_); q_.push_back(j); }
        qcv_.notify_one();
        for (;;) {
            std::string t;
            bool fin;
            {
                std::unique_lock<std::mutex> lk(j->mu);
                j->cv.wait(lk, [&] { return j->fresh || j->fin; });
                t = j->text; fin = j->fin; j->fresh = false;
            }
            if (fin) break;
            if (!j->cancel && !on_text(t, false)) j->cancel = true;
        }
        if (!j->err.empty()) throw std::runtime_error(j->err);
        on_text(j->out.text, true);
        return j->out;
    }

private:
    struct Slot {
        std::vector<int32_t> cur;                 // the tokens the slot's state holds (its n_past)
        std::unique_ptr<CheckpointStore> ck;
        std::shared_ptr<Job> job;                 // the request it runs, or none
        uint64_t used = 0;                        // last use (least recently used goes first)
        // the request's decoding state
        int mode = 0;                             // 0 plain sampling, 1 greedy MTP, 2 sampled MTP
        bool mtp_live = false;                    // MTP state current: ran alone since the prompt
        size_t mtp_n = 0;                         // leading tokens of cur whose MTP state (MTP KV, pending h) is current
        bool done = false;
        int32_t y = -1;                           // the last token emitted, not yet fed
        const float * ph = nullptr;               // MTP: the hidden state the next draft starts from
        std::vector<int32_t> pt;                  // MTP: tokens since ph
        std::unique_ptr<Sampler> smp;
        std::mt19937 rng;
        int max_new = 0;
        size_t maxstop = 0;
        clk::time_point t1;
    };

    void publish(Job & j, const std::string & t, bool fin) {
        { std::lock_guard<std::mutex> lk(j.mu); if (fin) j.fin = true; else { j.text = t; j.fresh = true; } }
        j.cv.notify_one();
    }

    // emit token t for slot S; false: the request is done
    bool emit(Slot & S, int32_t t) {
        Job & j = *S.job;
        GenOut & out = j.out;
        if (S.done) return false;
        if (j.cancel) { out.finish = "cancelled"; S.done = true; return false; }
        if (tx->is_eog(t)) { out.finish = "stop"; S.done = true; return false; }
        out.text += tx->piece(t, std::binary_search(j.r.keep.begin(), j.r.keep.end(), t));
        ++out.n_gen;
        for (auto & s : j.r.stop) {
            const size_t from = out.text.size() > s.size() + 64 ? out.text.size() - s.size() - 64 : 0;
            const size_t p = s.empty() ? std::string::npos : out.text.find(s, from);
            if (p != std::string::npos) { out.text.resize(p); out.finish = "stop"; S.done = true; return false; }
        }
        if (out.n_gen >= S.max_new) { out.finish = "length"; S.done = true; }
        // hold back a possible stop-string start and an unfinished UTF-8 character
        const size_t safe = utf8_ok(out.text.substr(0, out.text.size() - std::min(out.text.size(), S.maxstop ? S.maxstop - 1 : 0)));
        publish(j, out.text.substr(0, safe), false);
        return !S.done;
    }

    void finish(int s) {
        Slot & S = S_[s];
        Job & j = *S.job;
        j.out.t_gen = std::chrono::duration<double>(clk::now() - S.t1).count();
        const GenOut & o = j.out;
        fprintf(stderr, "g9-server: slot %d: prompt %d (%d reused), %d generated (%s), %.1f tok/s, %s%s",
                s, o.n_prompt, o.n_reused, o.n_gen, o.finish.c_str(), o.t_gen > 0 ? o.n_gen / o.t_gen : 0.0,
                S.mode == 0 ? "plain" : S.mode == 1 ? "greedy" : "sampled", S.mode && !o.cycles ? " (MTP off: shared)" : "");
        if (o.cycles) fprintf(stderr, ", %d MTP cycles (%.2f drafts accepted a cycle)", o.cycles, (double) o.accepted / o.cycles);
        if (prof_ && pf_steps_) fprintf(stderr, "; engine since last: %d plain steps (mean width %.2f), decode %.1f ms, pick %.1f ms, emit %.1f ms a step",
                                        pf_steps_, (double) pf_cols_ / pf_steps_, pf_dec_ / pf_steps_, pf_pick_ / pf_steps_, pf_emit_ / pf_steps_);
        fprintf(stderr, "\n");
        pf_steps_ = pf_cols_ = 0; pf_dec_ = pf_pick_ = pf_emit_ = 0;
        publish(j, "", true);
        S.job.reset();
        S.smp.reset();
        S.used = ++tick_;
    }

    // the 64 best tokens of logits row `row` (device) that the tool-call grammar allows
    int allowed_row(Slot & S, const float * row, std::vector<int32_t> & ki, std::vector<float> & kv) {
        std::vector<float> lg(m_->n_vocab());
        G9_CK(hipMemcpy(lg.data(), row, lg.size() * 4, hipMemcpyDeviceToHost));
        ki.resize(64); kv.resize(64);
        return S.smp->topk_allowed(lg.data(), 64, ki.data(), kv.data());
    }
    // t if the grammar allows it, else the sampler's pick among the allowed tokens
    int32_t constrain(Slot & S, int32_t t, const float * row) {
        if (S.smp->allowed(t) || S.smp->release_if_cut(t)) return t;
        std::vector<int32_t> ki; std::vector<float> kv;
        const int n = allowed_row(S, row, ki, kv);
        return n ? S.smp->sample_topk(ki.data(), kv.data(), n) : t;
    }
    // sample_dist with the disallowed tokens taken out (sampled MTP: accept / draw from the constrained distribution)
    std::vector<std::pair<int32_t, float>> dist_for(Slot & S, const int32_t * ids, const float * v, int K, const float * row) {
        auto d = sample_dist(ids, v, K, S.job->r.sp);
        if (!S.smp->constrained() || (!S.smp->allowed(ids[0]) && S.smp->release_if_cut(ids[0]))) return d;
        d.erase(std::remove_if(d.begin(), d.end(), [&](const std::pair<int32_t, float> & e) { return !S.smp->allowed(e.first); }), d.end());
        if (d.empty()) {
            std::vector<int32_t> ki; std::vector<float> kv;
            const int n = allowed_row(S, row, ki, kv);
            return n ? sample_dist(ki.data(), kv.data(), n, S.job->r.sp) : sample_dist(ids, v, K, S.job->r.sp);
        }
        float s = 0.f;
        for (auto & e : d) s += e.second;
        if (s > 0.f) for (auto & e : d) e.second /= s;
        return d;
    }

    // the next token from logits row `row` (device) for a slot decoding plainly
    int32_t pick(Slot & S, const float * row) {
        Qwen35 & m = *m_;
        if (S.mode == 1) { int32_t y; float v; m.topk_rows(row, 0, 1, 1, &y, &v); y = constrain(S, y, row); S.smp->accept(y); return y; }   // greedy, as the MTP verify
        const int K = S.smp->topk_needed();
        int32_t t;
        if (K) {
            std::vector<int32_t> ki(K); std::vector<float> kv(K);
            m.topk_rows(row, 0, 1, K, ki.data(), kv.data());
            t = S.smp->sample_topk(ki.data(), kv.data(), K);
        } else {
            std::vector<float> lg(m.n_vocab());
            G9_CK(hipMemcpy(lg.data(), row, lg.size() * 4, hipMemcpyDeviceToHost));
            t = S.smp->sample(lg.data());
        }
        t = constrain(S, t, row);
        S.smp->accept(t);
        return t;
    }

    // a request on slot s: prefix reuse / checkpoint, prefill, the first token
    void start(int s) {
        Slot & S = S_[s];
        Job & j = *S.job;
        GenOut & out = j.out;
        const std::vector<int32_t> & T = j.T;
        const int N = (int) T.size();
        out.n_prompt = N;
        S.max_new = std::min(j.r.max_tokens, n_ctx_ - N - 8);
        S.maxstop = 0;
        for (auto & x : j.r.stop) S.maxstop = std::max(S.maxstop, x.size());
        S.done = false;
        Qwen35 & m = *m_;
        m.use_slot(s);
        const hipStream_t st = m.stream();
        const int E = mc_.qwen.n_embd, NM = Qwen35::NMAX;
        auto t0 = clk::now();
        // ---- prefix reuse
        size_t L = 0;
        while (L < S.cur.size() && L < T.size() && S.cur[L] == T[L]) ++L;
        // restore a checkpoint when the state went past the shared prefix, covers all of T, is stale after an error, or
        // (MTP) the slot decoded plainly past mtp_n: its MTP KV has no rows for those tokens, so prefill them again
        const bool mtp_stale = mtp_d_ > 0 && L > S.mtp_n;
        if (L < S.cur.size() || L >= (size_t) N || m.n_past() != (int) S.cur.size() || mtp_stale) {
            std::vector<int32_t> pre(T.begin(), T.begin() + std::min<size_t>(mtp_stale ? std::min(L, S.mtp_n) : L, N - 1));
            const size_t rr = S.ck->restore_longest(pre, st);
            if (rr == 0) m.reset();
            m.set_n_past((int) rr);
            m.restore_checkpoint_prefix(T.data(), (int) rr);
            int po = 0;   // RoPE position offset of T[0 .. rr): each image before rr advances max(nx, ny), not nx * ny
            for (auto & im : j.r.imgs) if (im.at + im.nx * im.ny <= (int) rr) po += std::max(im.nx, im.ny) - im.nx * im.ny;
            m.set_pos_off(po);
            S.cur.assign(T.begin(), T.begin() + rr);
            L = rr;
        }
        out.n_reused = (int) L;
        // ---- prefill T[L..N): forward_n chunks (+ MTP pairs); checkpoint after N - 1 tokens
        int nl = 0;
        auto feed_text = [&](int a, int e) {
            if (m.pchunk() > 0 && e - a > NM && !getenv("G9_PREFILL_N")) { m.prefill(&T[a], e - a, mtp_d_ > 0); return; }   // GEMM prefill
            while (a < e) {
                const int n = std::min(NM, e - a);
                m.forward_n(&T[a], n);
                m.commit(n);
                if (mtp_d_ > 0) {
                    const int HW = m.h_width();   // qwen4exp: the hc-wide residual
                    G9_CK(hipMemcpyAsync(m.hcat(), m.hpend(), HW * 4, hipMemcpyDeviceToDevice, st));
                    if (n > 1) G9_CK(hipMemcpyAsync(m.hcat() + HW, m.h_n(0), (size_t) (n - 1) * HW * 4, hipMemcpyDeviceToDevice, st));
                    G9_CK(hipMemcpyAsync(m.hpend(), m.h_n(n - 1), HW * 4, hipMemcpyDeviceToDevice, st));
                    m.mtp(m.hcat(), &T[a], n, a, false);
                }
                nl = n; a += n;
            }
        };
        auto feed = [&](int a, int e) {   // T[a, e): text runs and whole images
            for (auto & im : j.r.imgs) {
                const int b = im.at, z = im.at + im.nx * im.ny;
                if (z <= a || b >= e) continue;
                if (b < a || z > e) throw std::runtime_error("internal: a prefill range cuts an image");
                if (a < b) feed_text(a, b);
                m.prefill_embd(im.embd->data(), im.nx, im.ny, mtp_d_ > 0);
                nl = 1;
                a = z;
            }
            if (a < e) feed_text(a, e);
        };
        if ((int) L < N - 1) {
            feed((int) L, N - 1);
            m.prepare_checkpoint();
            S.ck->save(std::vector<int32_t>(T.begin(), T.end() - 1), st);
        }
        feed(N - 1, N);
        S.cur = T;
        S.mtp_n = mtp_d_ > 0 ? T.size() : 0;
        const float * row = m.logits_n(nl - 1);
        G9_CK(hipStreamSynchronize(st));   // the stream is non-blocking: the prefill is done here, not just queued (prompt ms / decode tok/s)
        S.t1 = clk::now();
        out.t_prompt = std::chrono::duration<double>(S.t1 - t0).count();
        // ---- the first token
        S.mode = mtp_d_ > 0 && j.r.sp.temp <= 0.f ? 1 : mtp_d_ > 0 && !getenv("G9_NO_SMTP") ? 2 : 0;
        S.smp = std::make_unique<Sampler>(j.r.sp, m.n_vocab());
        if (j.r.grammar) S.smp->set_tool_grammar(*tx, *j.r.grammar);
        S.mtp_live = S.mode != 0;
        S.ph = m.hpend();
        int32_t y;
        if (S.mode == 2) {
            S.rng.seed(j.r.sp.seed == 0xFFFFFFFFu ? std::random_device{}() : j.r.sp.seed);
            const int K = std::min(64, j.r.sp.top_k > 0 ? j.r.sp.top_k : 64);
            std::vector<int32_t> ki(K); std::vector<float> kv(K);
            m.topk_rows(row, 0, 1, K, ki.data(), kv.data());
            y = draw(dist_for(S, ki.data(), kv.data(), K, row), S.rng);
            S.smp->accept(y);
        } else {
            y = pick(S, row);
        }
        S.pt.assign(1, y);
        S.y = y;
        emit(S, y);
    }

    // one MTP cycle for slot s (greedy: mode 1, sampled: mode 2), the only active slot
    void mtp_cycle(int s) {
        Slot & S = S_[s];
        Job & j = *S.job;
        GenOut & out = j.out;
        Qwen35 & m = *m_;
        m.use_slot(s);
        const int D = mtp_d_, NM = Qwen35::NMAX, V = m.n_vocab();
        if (m.n_past() + D + 1 >= n_ctx_) { out.finish = "length"; S.done = true; return; }
        std::vector<int32_t> d(NM), in(NM), ys(NM);
        std::vector<float> vs(NM);
        const int np = (int) S.pt.size();
        const float * lgd = m.mtp(S.ph, S.pt.data(), np, m.n_past() - np + 1, true);
        m.topk_rows(lgd, 0, 1, 1, &d[0], &vs[0]);
        for (int k = 1; k < D; ++k) {
            lgd = m.mtp(m.mtp_h(), &d[k - 1], 1, m.n_past() + k, true);
            m.topk_rows(lgd, 0, 1, 1, &d[k], &vs[0]);
        }
        in[0] = S.y;
        for (int k = 0; k < D; ++k) in[k + 1] = d[k];
        m.forward_n(in.data(), D + 1);
        int a = 0;
        int32_t nxt = -1;
        if (S.mode == 1) {
            m.topk_rows(m.logits_n(0), V, D + 1, 1, ys.data(), vs.data());
            const float * L = m.logits_n(0);
            for (; a < D; ++a) {
                ys[a] = constrain(S, ys[a], L + (size_t) a * V);
                if (d[a] != ys[a]) break;
                S.smp->accept(d[a]);
            }
            nxt = a < D ? ys[a] : constrain(S, ys[D], L + (size_t) D * V);
            S.smp->accept(nxt);
        } else {   // sampled MTP: accept draft k with p(draft), else draw from p without it
            const int K = std::min(64, j.r.sp.top_k > 0 ? j.r.sp.top_k : 64);
            std::vector<int32_t> ki((size_t) (D + 1) * K);
            std::vector<float> kv((size_t) (D + 1) * K);
            m.topk_rows(m.logits_n(0), V, D + 1, K, ki.data(), kv.data());
            for (; a < D; ++a) {
                const auto pd = dist_for(S, ki.data() + (size_t) a * K, kv.data() + (size_t) a * K, K, m.logits_n(0) + (size_t) a * V);
                float p = 0.f;
                for (auto & e : pd) if (e.first == d[a]) p = e.second;
                if (std::uniform_real_distribution<float>(0.f, 1.f)(S.rng) < p) { S.smp->accept(d[a]); continue; }   // accepted
                nxt = draw(pd, S.rng, d[a]);
                break;
            }
            if (nxt < 0) nxt = draw(dist_for(S, ki.data() + (size_t) a * K, kv.data() + (size_t) a * K, K, m.logits_n(0) + (size_t) a * V), S.rng);
            S.smp->accept(nxt);
        }
        m.commit(a + 1);
        S.cur.push_back(S.y);
        for (int k = 0; k < a; ++k) S.cur.push_back(d[k]);
        S.mtp_n = S.cur.size();
        ++out.cycles; out.accepted += a;
        for (int k = 0; k < a; ++k) if (!emit(S, d[k])) break;
        S.y = nxt;
        if (!S.done) emit(S, nxt);
        S.ph = m.h_n(0);
        S.pt.assign(d.begin(), d.begin() + a); S.pt.push_back(nxt);
    }

    // one plain decode step for the given slots (decode_batch in chunks of at most bmax_)
    void plain_step(const std::vector<int> & act) {
        Qwen35 & m = *m_;
        const int V = m.n_vocab();
        for (size_t c0 = 0; c0 < act.size(); c0 += bmax_) {
            const int B = (int) std::min(act.size() - c0, (size_t) bmax_);
            std::vector<int> sl(act.begin() + c0, act.begin() + c0 + B);
            std::vector<int32_t> tk(B);
            for (int b = 0; b < B; ++b) tk[b] = S_[sl[b]].y;
            const auto c0t = clk::now();
            const float * rows;
            if (B == 1) { m.use_slot(sl[0]); rows = m.decode(tk[0]); }
            else rows = m.decode_batch(sl.data(), tk.data(), B);
            if (prof_) G9_CK(hipStreamSynchronize(m.stream()));
            const auto c1t = clk::now();
            // the next tokens: one top-k over all B rows (one sync), K = the most any slot needs (greedy: 1);
            // a sampler that needs the full logits picks on its own
            int K = 1;
            for (int b = 0; b < B; ++b) { const Slot & S = S_[sl[b]]; if (S.mode != 1) K = std::max(K, S.smp->topk_needed()); }
            std::vector<int32_t> ki((size_t) B * K);
            std::vector<float> kv((size_t) B * K);
            m.topk_rows(rows, V, B, K, ki.data(), kv.data());
            std::vector<int32_t> nt(B);
            for (int b = 0; b < B; ++b) {
                Slot & S = S_[sl[b]];
                const int k = S.mode == 1 ? 1 : S.smp->topk_needed();
                if (S.mode == 1) { nt[b] = constrain(S, ki[(size_t) b * K], rows + (size_t) b * V); S.smp->accept(nt[b]); }
                else if (k > 0) { nt[b] = constrain(S, S.smp->sample_topk(&ki[(size_t) b * K], &kv[(size_t) b * K], k), rows + (size_t) b * V); S.smp->accept(nt[b]); }
                else nt[b] = pick(S, rows + (size_t) b * V);
            }
            const auto c2t = clk::now();
            for (int b = 0; b < B; ++b) {
                Slot & S = S_[sl[b]];
                S.cur.push_back(S.y);
                S.mtp_live = false;
                S.y = nt[b];
                if (emit(S, nt[b]) && (int) S.cur.size() + 1 >= n_ctx_) { S.job->out.finish = "length"; S.done = true; }
            }
            if (prof_) {
                const auto c3t = clk::now();
                auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
                ++pf_steps_; pf_cols_ += B; pf_dec_ += ms(c0t, c1t); pf_pick_ += ms(c1t, c2t); pf_emit_ += ms(c2t, c3t);
            }
        }
    }

    void loop() {
        for (;;) {
            // ---- admit waiting requests into idle slots
            std::vector<int> started;
            {
                std::unique_lock<std::mutex> lk(qm_);
                auto busy = [&] { for (auto & S : S_) if (S.job) return true; return false; };
                qcv_.wait(lk, [&] { return stop_ || !q_.empty() || busy(); });
                if (stop_) return;
                while (!q_.empty()) {
                    int best = -1; size_t bl = 0;
                    for (int s = 0; s < (int) S_.size(); ++s) {
                        if (S_[s].job) continue;
                        size_t L = 0;
                        const auto & c = S_[s].cur; const auto & T = q_.front()->T;
                        while (L < c.size() && L < T.size() && c[L] == T[L]) ++L;
                        if (best < 0 || L > bl || (L == bl && S_[s].used < S_[best].used)) { best = s; bl = L; }
                    }
                    if (best < 0) break;
                    S_[best].job = q_.front(); q_.pop_front();
                    started.push_back(best);
                }
            }
            for (int s : started) {
                try { start(s); }
                catch (const std::exception & e) { S_[s].job->err = e.what(); S_[s].done = true; S_[s].cur.clear(); S_[s].mtp_n = 0; }
            }
            // ---- one step for the active slots
            std::vector<int> act;
            for (int s = 0; s < (int) S_.size(); ++s) {
                if (S_[s].job && S_[s].done) finish(s);
                else if (S_[s].job) act.push_back(s);
            }
            if (act.empty()) continue;
            try {
                if (act.size() == 1 && S_[act[0]].mtp_live) mtp_cycle(act[0]);
                else plain_step(act);
            } catch (const std::exception & e) {
                for (int s : act) { S_[s].job->err = e.what(); S_[s].done = true; S_[s].cur.clear(); S_[s].mtp_n = 0; }
            }
            for (int s : act) if (S_[s].job && S_[s].done) finish(s);
        }
    }

    GGUFFile f_;
    ModelConfig mc_;
    std::unique_ptr<Qwen35> m_;
    std::vector<Slot> S_;
    int mtp_d_, n_ctx_, bmax_;
    uint64_t tick_ = 0;
    const bool prof_ = getenv("G9_SRV_PROF") != nullptr;   // step profile in the request log (syncs after decode)
    int pf_steps_ = 0, pf_cols_ = 0;
    double pf_dec_ = 0, pf_pick_ = 0, pf_emit_ = 0;
    std::mutex qm_;
    std::condition_variable qcv_;
    std::deque<std::shared_ptr<Job>> q_;
    bool stop_ = false;
    std::thread th_;
};

// Inkling 2 Mini: one sequence, requests in turn (the HTTP thread runs its request under the lock)
class InkEngine : public GenEngine {
public:
    InkEngine(const std::string & path, int n_ctx, bool kv_q8) : n_ctx_(n_ctx) {
        tx = std::make_unique<Text>(path);
        f_.open(path);
        mc_ = load_config(f_);
        InkOptions o; o.n_ctx = n_ctx; o.kv_q8 = kv_q8;
        if (getenv("G9_INK_UB")) o.n_ubatch = atoi(getenv("G9_INK_UB"));
        m_ = std::make_unique<Inkling>(f_, mc_.ink, o);
        ck_ = std::make_unique<CheckpointStore>(m_->state_regions(), 4, (size_t) 4 << 30);
    }
    int n_slots() const override { return 1; }
    int n_embd() const override { return mc_.ink.n_embd; }
    GenOut generate(const std::vector<int32_t> & T, const GenReq & r, const std::function<bool(const std::string &, bool)> & on_text) override {
        if (T.empty()) throw std::runtime_error("empty prompt");
        if ((int) T.size() + 8 > n_ctx_) throw std::runtime_error("prompt longer than the context (" + std::to_string(n_ctx_) + ")");
        if (!r.imgs.empty()) throw std::runtime_error("this model takes no images");
        std::lock_guard<std::mutex> lk(mu_);
        Inkling & m = *m_;
        GenOut out;
        const int N = (int) T.size();
        out.n_prompt = N;
        auto t0 = clk::now();
        // prefix reuse; else the longest checkpoint within the prefix T shares with the state (a checkpoint holds no
        // full-attention rows: those past the shared prefix may belong to another prompt now)
        size_t L = 0;
        while (L < cur_.size() && L < T.size() && cur_[L] == T[L]) ++L;
        if (L < cur_.size() || L >= (size_t) N || m.n_past() != (int) cur_.size()) {
            const std::vector<int32_t> pre(T.begin(), T.begin() + std::min<size_t>(L, N - 1));
            const size_t rr = ck_->restore_longest(pre, m.stream());
            if (rr == 0) m.reset();
            m.set_n_past((int) rr);
            cur_.assign(T.begin(), T.begin() + rr);
            L = rr;
        }
        out.n_reused = (int) L;
        try {
            auto feed = [&](int a, int e) {
                while (a < e) {
                    const int n = std::min(m.n_ubatch(), e - a);
                    m.forward(&T[a], n, false);
                    cur_.insert(cur_.end(), T.begin() + a, T.begin() + a + n);
                    a += n;
                }
            };
            // checkpoint after N - 1 tokens (the next turn shares the prompt, rarely the reply's rendering)
            if ((int) L < N - 1) { feed((int) L, N - 1); ck_->save(std::vector<int32_t>(T.begin(), T.end() - 1), m.stream()); }
            feed(std::max((int) L, N - 1), N);
            Sampler smp(r.sp, m.n_vocab());
            std::vector<float> lg(m.n_vocab());
            m.logits_to_host(lg.data());
            auto t1 = clk::now();
            out.t_prompt = std::chrono::duration<double>(t1 - t0).count();
            const int max_new = std::min(r.max_tokens, n_ctx_ - N - 8);
            size_t maxstop = 0;
            for (auto & x : r.stop) maxstop = std::max(maxstop, x.size());
            out.finish = "length";
            while (out.n_gen < max_new) {
                const int32_t y = smp.sample(lg.data());
                smp.accept(y);
                if (tx->is_eog(y)) { out.finish = "stop"; break; }
                out.text += tx->piece(y, true);   // Inkling's reply blocks are control tokens (Text::inkling_parse)
                ++out.n_gen;
                bool stopped = false;
                for (auto & s : r.stop) {
                    const size_t from = out.text.size() > s.size() + 64 ? out.text.size() - s.size() - 64 : 0;
                    const size_t p = s.empty() ? std::string::npos : out.text.find(s, from);
                    if (p != std::string::npos) { out.text.resize(p); stopped = true; break; }
                }
                if (stopped) { out.finish = "stop"; break; }
                if (out.n_gen >= max_new) break;
                const size_t safe = utf8_ok(out.text.substr(0, out.text.size() - std::min(out.text.size(), maxstop ? maxstop - 1 : 0)));
                if (!on_text(out.text.substr(0, safe), false)) { out.finish = "cancelled"; break; }
                m.decode(y);
                cur_.push_back(y);
                m.logits_to_host(lg.data());
            }
            out.t_gen = std::chrono::duration<double>(clk::now() - t1).count();
        } catch (...) {
            m.reset(); cur_.clear();   // the state is unknown after an error: the next request restores or starts over
            throw;
        }
        fprintf(stderr, "g9-server: prompt %d (%d reused) %.2f s, %d generated (%s), %.1f tok/s\n", out.n_prompt, out.n_reused, out.t_prompt,
                out.n_gen, out.finish.c_str(), out.t_gen > 0 ? out.n_gen / out.t_gen : 0.0);
        on_text(out.text, true);
        return out;
    }
private:
    GGUFFile f_;
    ModelConfig mc_;
    std::unique_ptr<Inkling> m_;
    std::unique_ptr<CheckpointStore> ck_;
    std::vector<int32_t> cur_;   // the tokens the state holds
    int n_ctx_;
    std::mutex mu_;
};

// GET /metrics (Prometheus text). llama.cpp's metric names where one exists, so dashboards made for llama-server
// work; ruby_* otherwise. Token and time counters grow when a request finishes.
struct Metrics {
    std::mutex mu;
    uint64_t req_ok = 0, req_err = 0, n_prompt = 0, n_reused = 0, n_gen = 0;
    double t_prompt = 0, t_gen = 0;
    std::atomic<int> inflight{0};
};
static Metrics g_met;
static GenOut gen_counted(GenEngine & eng, const std::vector<int32_t> & T, const GenReq & r,
                          const std::function<bool(const std::string &, bool)> & on_text) {
    struct In { In() { ++g_met.inflight; } ~In() { --g_met.inflight; } } in;
    try {
        GenOut o = eng.generate(T, r, on_text);
        std::lock_guard<std::mutex> lk(g_met.mu);
        ++g_met.req_ok; g_met.n_prompt += o.n_prompt - o.n_reused; g_met.n_reused += o.n_reused; g_met.n_gen += o.n_gen;
        g_met.t_prompt += o.t_prompt; g_met.t_gen += o.t_gen;
        return o;
    } catch (...) { std::lock_guard<std::mutex> lk(g_met.mu); ++g_met.req_err; throw; }
}

static std::string rand_id(const char * pre) {
    static std::atomic<uint64_t> n{0};
    char b[64]; snprintf(b, sizeof b, "%s%llx%llx", pre, (unsigned long long) time(nullptr), (unsigned long long) ++n);
    return b;
}

// Global sampling defaults from --temp/--top-p/--top-k/--min-p; <0 = built-in default.
static float g_cli_temp = -1.f, g_cli_top_p = -1.f, g_cli_min_p = -1.f;
static int g_cli_top_k = -1;

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: g9-server MODEL.gguf [--host H] [--port P] [--ctx N] [--mtp D] [--mtp-file F] [--alias NAME] [--no-think]\n"
                        "                 [--kv q8_0] [--api-key KEY | --api-key-file F] [--slots N] [--batch-max B] [--mmproj F]\n");
        return 1;
    }
    std::string host = "127.0.0.1", alias, mtp_file, api_key, mmproj;
    int port = 8080, n_ctx = 32768, mtp_d = 0, n_slots = 1, bmax = 4;
    bool think_default = true, kv_q8 = false, ctx_given = false;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() {
            if (i + 1 >= argc) { fprintf(stderr, "g9-server: %s needs a value\n", a.c_str()); exit(1); }
            return std::string(argv[++i]);
        };
        if (a == "--host") host = next();
        else if (a == "--api-key") api_key = next();
        else if (a == "--api-key-file") {   // keeps the key out of the process list
            const std::string p = next();
            FILE * f = fopen(p.c_str(), "rb");
            if (!f) { fprintf(stderr, "g9-server: cannot read %s\n", p.c_str()); return 1; }
            char buf[512]; const size_t n = fread(buf, 1, sizeof buf, f); fclose(f);
            api_key.assign(buf, n);
            while (!api_key.empty() && isspace((unsigned char) api_key.back())) api_key.pop_back();
            if (api_key.empty()) { fprintf(stderr, "g9-server: %s is empty\n", p.c_str()); return 1; }
        }
        else if (a == "--port") port = std::stoi(next());
        else if (a == "--ctx") { n_ctx = std::stoi(next()); ctx_given = true; }
        else if (a == "--mtp") mtp_d = std::stoi(next());
        else if (a == "--mtp-file") mtp_file = next();
        else if (a == "--alias") alias = next();
        else if (a == "--no-think") think_default = false;
        else if (a == "--kv") kv_q8 = next() == "q8_0";
        else if (a == "--slots") n_slots = std::max(1, std::stoi(next()));
        else if (a == "--batch-max") bmax = std::max(1, std::stoi(next()));
        else if (a == "--mmproj") mmproj = next();
        else if (a == "--temp") g_cli_temp = std::stof(next());
        else if (a == "--top-p") g_cli_top_p = std::stof(next());
        else if (a == "--top-k") g_cli_top_k = std::stoi(next());
        else if (a == "--min-p") g_cli_min_p = std::stof(next());
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 1; }
    }
    if (alias.empty()) { alias = argv[1]; alias = alias.substr(alias.find_last_of('/') + 1); }
    Arch arch = Arch::QWEN35;
    try {   // check the model fits before loading it; the default context shrinks to what fits
        vram_limit_from_env();
        GGUFFile ff;
        ff.open(argv[1]);
        const ModelConfig mc = load_config(ff);
        arch = mc.arch;
        if (arch != Arch::QWEN35 && arch != Arch::INKLING) throw std::runtime_error("unsupported architecture");
        if (arch == Arch::INKLING) {
            if (n_slots > 1 || !mmproj.empty()) throw std::runtime_error("Inkling: no --slots > 1 or --mmproj");
            if (mtp_d > 0) { fprintf(stderr, "g9-server: no MTP head: --mtp off\n"); mtp_d = 0; }
            n_ctx = fit_ctx(fit_ink(ff, mc.ink, getenv("G9_INK_UB") ? atoi(getenv("G9_INK_UB")) : InkOptions().n_ubatch, 4, kv_q8),
                            n_ctx, ctx_given, 1, argv[1]);
        }
        if (mc.arch == Arch::QWEN35)
            n_ctx = fit_ctx(fit_qwen(ff, mc.qwen, mtp_d > 0, kv_q8, std::max(1, 4 / n_slots), mtp_file), n_ctx, ctx_given, n_slots, argv[1]);
    } catch (const std::exception & e) { fprintf(stderr, "g9-server: %s\n", e.what()); return 1; }
    std::unique_ptr<GenEngine> engp;
    try {
        if (arch == Arch::INKLING) engp = std::make_unique<InkEngine>(argv[1], n_ctx, kv_q8);
        else engp = std::make_unique<Engine>(argv[1], n_ctx, mtp_d, mtp_file, kv_q8, n_slots, bmax);
    } catch (const std::exception & e) { fprintf(stderr, "g9-server: %s\n", e.what()); return 1; }
    GenEngine & eng = *engp;
    print_vram_use("g9-server");
    Text & tx = *eng.tx;
    const bool ink_chat = tx.inkling_chat();   // Inkling-family reply blocks and reasoning_effort (Text::inkling_parse)
    std::unique_ptr<Vision> vis;   // --mmproj: image input; encoding is serialised (one mtmd context)
    std::mutex vis_mu;
    if (!mmproj.empty()) vis = std::make_unique<Vision>(mmproj, tx);

    httplib::Server svr;
    if (!api_key.empty())   // every route but /health needs "Authorization: Bearer KEY" (compared in constant time)
        svr.set_pre_routing_handler([&](const httplib::Request & rq, httplib::Response & res) {
            if (rq.path == "/health") return httplib::Server::HandlerResponse::Unhandled;
            const std::string h = rq.get_header_value("Authorization"), want = "Bearer " + api_key;
            unsigned diff = (unsigned) (h.size() ^ want.size());
            for (size_t i = 0; i < want.size(); ++i) diff |= (unsigned) (unsigned char) want[i] ^ (unsigned) (i < h.size() ? (unsigned char) h[i] : 0);
            if (diff == 0) return httplib::Server::HandlerResponse::Unhandled;
            res.status = 401;
            res.set_content("{\"error\":{\"message\":\"invalid or missing API key\",\"type\":\"invalid_request_error\",\"code\":\"invalid_api_key\"}}",
                            "application/json");
            return httplib::Server::HandlerResponse::Handled;
        });
    else if (host != "127.0.0.1" && host != "localhost" && host != "::1")
        fprintf(stderr, "g9-server: warning: listening on %s with no --api-key; anyone who can reach this port can use it\n", host.c_str());
    svr.Get("/", [](const httplib::Request &, httplib::Response & res) { res.set_content("{\"status\":\"ok\"}", "application/json"); });
    svr.Get("/health", [](const httplib::Request &, httplib::Response & res) { res.set_content("{\"status\":\"ok\"}", "application/json"); });
    svr.Get("/metrics", [&](const httplib::Request &, httplib::Response & res) {
        std::string s;
        auto put = [&s](const char * name, const char * type, const char * help, double v) {
            char b[384];
            snprintf(b, sizeof b, "# HELP %s %s\n# TYPE %s %s\n%s %.10g\n", name, help, name, type, name, v);
            s += b;
        };
        {
            std::lock_guard<std::mutex> lk(g_met.mu);
            const Metrics & m = g_met;
            put("llamacpp:prompt_tokens_total", "counter", "Prompt tokens processed (a reused prefix is not counted).", (double) m.n_prompt);
            put("llamacpp:prompt_seconds_total", "counter", "Prompt processing time.", m.t_prompt);
            put("llamacpp:tokens_predicted_total", "counter", "Generated tokens.", (double) m.n_gen);
            put("llamacpp:tokens_predicted_seconds_total", "counter", "Generation time.", m.t_gen);
            put("llamacpp:prompt_tokens_seconds", "gauge", "Average prompt throughput (tokens/s).", m.t_prompt > 0 ? m.n_prompt / m.t_prompt : 0.0);
            put("llamacpp:predicted_tokens_seconds", "gauge", "Average generation throughput (tokens/s).", m.t_gen > 0 ? m.n_gen / m.t_gen : 0.0);
            put("ruby_prompt_tokens_reused_total", "counter", "Prompt tokens taken from the kept prefix instead of processed.", (double) m.n_reused);
            put("ruby_requests_total", "counter", "Finished requests.", (double) m.req_ok);
            put("ruby_request_errors_total", "counter", "Requests that ended with an error.", (double) m.req_err);
        }
        const int inf = g_met.inflight.load();
        put("llamacpp:requests_processing", "gauge", "Requests running.", std::min(inf, eng.n_slots()));
        put("llamacpp:requests_deferred", "gauge", "Requests waiting for a slot.", std::max(0, inf - eng.n_slots()));
        put("ruby_ctx_tokens", "gauge", "Context length of a slot.", n_ctx);
        put("ruby_slots", "gauge", "Slots.", eng.n_slots());
        put("ruby_kv_host", "gauge", "1 if the KV cache is in host RAM (--kv-host / G9_KV_HOST).", eng.kv_host() ? 1 : 0);
        size_t fr = 0, tot = 0;
        if (hipMemGetInfo(&fr, &tot) == hipSuccess) {
            put("ruby_vram_used_bytes", "gauge", "VRAM in use on the GPU.", (double) (tot - fr));
            put("ruby_vram_total_bytes", "gauge", "VRAM on the GPU.", (double) tot);
        }
        res.set_content(s, "text/plain; version=0.0.4");
    });
    svr.Get("/v1/models", [&](const httplib::Request &, httplib::Response & res) {
        json j = {{"object", "list"}, {"data", json::array({json{{"id", alias}, {"object", "model"}, {"created", (int64_t) time(nullptr)}, {"owned_by", "ruby"}}})}};
        res.set_content(j.dump(), "application/json");
    });
    svr.Post("/v1/chat/completions", [&](const httplib::Request & rq, httplib::Response & res) {
        json body;
        try { body = json::parse(rq.body); } catch (const std::exception & e) {
            res.status = 400; res.set_content(json{{"error", {{"message", std::string("bad json: ") + e.what()}, {"type", "invalid_request_error"}}}}.dump(), "application/json"); return;
        }
        // clients that send every field, unset ones as null: treat null as "not given"
        if (body.is_object()) for (auto it = body.begin(); it != body.end();) { if (it->is_null()) it = body.erase(it); else ++it; }
        // ---- template + parser (llama.cpp common/chat)
        auto cp = std::make_shared<common_chat_params>();
        auto pp = std::make_shared<common_chat_parser_params>();
        std::vector<int32_t> toks;
        GenReq g;
        bool stream = false;
        bool ink_tools = false;   // Inkling: read tool-call blocks (tools given, tool_choice not none)
        try {
            common_chat_templates_inputs in;
            std::vector<std::string> images;   // file bytes, in prompt order
            json msgs = body.at("messages");
            for (auto & msg : msgs) {
                if (!msg.contains("content") || !msg["content"].is_array()) continue;
                for (auto & part : msg["content"]) {
                    if (!part.is_object() || part.value("type", "") != "image_url") continue;
                    if (!vis) throw std::runtime_error("image input needs the server started with --mmproj");
                    const json & iu = part["image_url"];
                    const std::string url = iu.is_string() ? iu.get<std::string>() : iu.value("url", "");
                    const size_t comma = url.find(',');
                    if (url.rfind("data:", 0) != 0 || comma == std::string::npos || url.substr(0, comma).find(";base64") == std::string::npos)
                        throw std::runtime_error("image_url: only base64 data: URLs are supported");
                    images.push_back(b64_decode(url.substr(comma + 1)));
                    part = json{{"type", "media_marker"}, {"text", vis->marker()}};
                }
            }
            in.messages = common_chat_msgs_parse_oaicompat(common_json::parse(msgs.dump()));
            if (body.contains("tools") && !body["tools"].is_null()) in.tools = common_chat_tools_parse_oaicompat(common_json::parse(body["tools"].dump()));
            if (body.contains("tool_choice") && body["tool_choice"].is_string()) in.tool_choice = common_chat_tool_choice_parse_oaicompat(body["tool_choice"].get<std::string>());
            in.parallel_tool_calls = body.value("parallel_tool_calls", false);
            in.add_generation_prompt = true;
            in.use_jinja = true;
            in.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
            bool think = think_default;
            if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].contains("enable_thinking")) think = body["chat_template_kwargs"]["enable_thinking"].get<bool>();
            if (body.contains("enable_thinking")) think = body["enable_thinking"].get<bool>();
            in.enable_thinking = think;
            if (ink_chat) {   // the Inkling template reads reasoning_effort (none .. max or 0 .. 0.99), not enable_thinking
                json re;
                if (body.contains("reasoning_effort")) re = body["reasoning_effort"];
                if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].contains("reasoning_effort")) re = body["chat_template_kwargs"]["reasoning_effort"];
                if (re.is_null() && !think) re = 0;
                if (!re.is_null()) in.chat_template_kwargs["reasoning_effort"] = re.dump();
            }
            ink_tools = ink_chat && !in.tools.empty() && in.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE;
            *cp = common_chat_templates_apply(tx.templates(), in);
            *pp = common_chat_parser_params(*cp);
            pp->parser = cp->parser;
            // Print the template's preserved tokens into the reply, as llama-server does: Qwen4 has <think>, </think>,
            // <tool_call> and </tool_call> as control tokens, and without them the parser sees neither the end of the
            // reasoning nor the tool calls.
            for (auto & t : cp->preserved_tokens) { auto v = tx.tokenize(t, false, true); if (v.size() == 1) g.keep.push_back(v[0]); }
            std::sort(g.keep.begin(), g.keep.end());
            // G9_TOOL_GRAMMAR=0: sample tool calls unconstrained (as before)
            if (!ink_chat && cp->grammar_lazy && !cp->grammar.empty() && !(getenv("G9_TOOL_GRAMMAR") && atoi(getenv("G9_TOOL_GRAMMAR")) == 0)) g.grammar = cp;
            if (images.empty()) toks = tx.prompt_tokens(*cp);
            else {   // text tokens + image rows (encoded here, outside the engine thread)
                std::vector<VisionSeg> segs;
                const auto te = clk::now();
                int hits = 0;
                double encode_ms = 0;
                {
                    std::lock_guard<std::mutex> lk(vis_mu);
                    segs = vis->segments(*cp, images, eng.n_embd());
                    hits = vis->cache_hits;
                    encode_ms = vis->encode_ms;
                }
                const double ems = std::chrono::duration<double, std::milli>(clk::now() - te).count();
                for (auto & s : segs) {
                    if (!s.image) { toks.insert(toks.end(), s.toks.begin(), s.toks.end()); continue; }
                    ImgSpan im;
                    im.at = (int) toks.size(); im.nx = s.nx; im.ny = s.ny;
                    uint64_t h = 1469598103934665603ull;   // FNV-1a of the image id (SHA-256 hex), then one id a row
                    for (unsigned char c : s.id) { h ^= c; h *= 1099511628211ull; }
                    for (int k = 0; k < s.nx * s.ny; ++k)
                        toks.push_back(-1 - (int32_t) (((h + (uint64_t) k * 0x9E3779B97F4A7C15ull) >> 33) & 0x3FFFFFFF));
                    im.embd = std::make_shared<const std::vector<float>>(std::move(s.embd));
                    g.imgs.push_back(im);
                }
                fprintf(stderr, "g9-server: %zu image%s (%d from the encoder cache) in %.0f ms (%s encoder), %zu prompt tokens, encode %.1f ms\n",
                        images.size(), images.size() == 1 ? "" : "s", hits, ems, vis->encoder_backend(), toks.size(), encode_ms);
            }
            stream = body.value("stream", false);
            // Sampling defaults: --temp/--top-p/--top-k/--min-p override globally at startup;
            // unset flags keep the built-in defaults. Request parameters win.
            g.sp.temp = body.value("temperature", g_cli_temp >= 0 ? g_cli_temp : 0.6f);
            g.sp.top_p = body.value("top_p", g_cli_top_p >= 0 ? g_cli_top_p : 0.95f);
            g.sp.top_k = body.value("top_k", 20);
            g.sp.min_p = body.value("min_p", 0.0f);
            if (body.contains("seed") && body["seed"].is_number_integer()) g.sp.seed = body["seed"].get<uint32_t>();
            g.max_tokens = body.value("max_completion_tokens", body.value("max_tokens", 8192));
            if (body.contains("stop")) {
                if (body["stop"].is_string()) g.stop.push_back(body["stop"].get<std::string>());
                else if (body["stop"].is_array()) for (auto & s : body["stop"]) g.stop.push_back(s.get<std::string>());
            }
            for (auto & s : cp->additional_stops) g.stop.push_back(s);
        } catch (const std::exception & e) {
            res.status = 400; res.set_content(json{{"error", {{"message", e.what()}, {"type", "invalid_request_error"}}}}.dump(), "application/json"); return;
        }
        const std::string id = rand_id("chatcmpl-");
        const int64_t created = time(nullptr);
        auto parse = [pp, ink_chat, ink_tools](const std::string & text, bool partial) {
            if (ink_chat) return Text::inkling_parse(text, ink_tools, partial);
            return common_chat_parse(common_chat_input(text), partial, *pp);
        };
        // Inkling: where its last consumed <|end_message|> ends, so the final step never re-sends the delimiter
        std::function<size_t(const std::string &)> consumed;
        if (ink_chat) consumed = [ink_tools](const std::string & text) {
            size_t e; Text::inkling_parse(text, ink_tools, false, &e); return e;
        };
        auto usage = [](const GenOut & o) {
            return json{{"prompt_tokens", o.n_prompt}, {"completion_tokens", o.n_gen}, {"total_tokens", o.n_prompt + o.n_gen}};
        };
        auto timings = [](const GenOut & o) {
            json t = {{"prompt_n", o.n_prompt - o.n_reused}, {"cache_n", o.n_reused}, {"prompt_ms", o.t_prompt * 1e3},
                      {"predicted_n", o.n_gen}, {"predicted_ms", o.t_gen * 1e3}, {"predicted_per_second", o.t_gen > 0 ? o.n_gen / o.t_gen : 0.0}};
            if (o.cycles) t["draft_accepted_per_cycle"] = (double) o.accepted / o.cycles;
            return t;
        };
        if (!stream) {
            GenOut o;
            try { o = gen_counted(eng, toks, g, [](const std::string &, bool) { return true; }); }
            catch (const std::exception & e) { res.status = 500; res.set_content(json{{"error", {{"message", e.what()}}}}.dump(), "application/json"); return; }
            common_chat_msg msg;
            {   // same rescue as streaming; a half-read call is given as the text it was, not as a call
                StreamGuard guard;
                guard.consumed_end = consumed;
                guard.step(o.text, true, parse);
                msg = guard.prev; msg.role = "assistant";
                if (o.finish == "stop" && guard.unfinished_call()) { msg.tool_calls.clear(); msg.content = o.text; }
            }
            json mj = json::parse(msg.to_json_oaicompat().dump());
            mj["role"] = "assistant";
            if (mj.contains("tool_calls")) for (auto & tc : mj["tool_calls"]) if (!tc.contains("id") || tc["id"].get<std::string>().empty()) tc["id"] = rand_id("call_");
            const std::string fin = !msg.tool_calls.empty() ? "tool_calls" : o.finish;
            json j = {{"id", id}, {"object", "chat.completion"}, {"created", created}, {"model", alias},
                      {"choices", json::array({json{{"index", 0}, {"message", mj}, {"finish_reason", fin}}})},
                      {"usage", usage(o)}, {"timings", timings(o)}};
            res.set_content(j.dump(), "application/json");
            return;
        }
        res.set_header("Cache-Control", "no-cache");
        res.set_chunked_content_provider("text/event-stream", [&eng, toks, g, id, created, alias, parse, consumed, usage, timings](size_t, httplib::DataSink & sink) {
            // G9_SSE_PING: seconds of silence before a keep-alive comment (default 15, 0 off)
            const int ping = getenv("G9_SSE_PING") ? atoi(getenv("G9_SSE_PING")) : 15;
            KeepAlive ka([&sink](const char * p, size_t n) { return sink.write(p, n); }, std::chrono::seconds(ping));
            auto send = [&](const json & j) { return ka.write("data: " + j.dump() + "\n\n"); };
            auto chunk = [&](const json & delta, const json & fin) {
                return json{{"id", id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", alias},
                            {"choices", json::array({json{{"index", 0}, {"delta", delta}, {"finish_reason", fin}}})}};
            };
            send(chunk(json{{"role", "assistant"}, {"content", nullptr}}, nullptr));
            StreamGuard guard;
            guard.consumed_end = consumed;
            bool any_tool = false;
            auto push = [&](const std::string & text, bool final) {
                for (auto & d : guard.step(text, final, parse)) {
                    json delta = json::object();
                    if (!d.reasoning_content_delta.empty()) delta["reasoning_content"] = d.reasoning_content_delta;
                    if (!d.content_delta.empty()) delta["content"] = d.content_delta;
                    if (d.tool_call_index != std::string::npos) {
                        any_tool = true;
                        json tc = {{"index", d.tool_call_index}};
                        if (!d.tool_call_delta.id.empty() || !d.tool_call_delta.name.empty()) {   // a call's first delta: its id
                            tc["id"] = d.tool_call_delta.id.empty() ? rand_id("call_") : d.tool_call_delta.id; tc["type"] = "function";
                        }
                        json fn = json::object();
                        if (!d.tool_call_delta.name.empty()) fn["name"] = d.tool_call_delta.name;
                        fn["arguments"] = d.tool_call_delta.arguments;
                        tc["function"] = fn;
                        delta["tool_calls"] = json::array({tc});
                    }
                    if (!delta.empty() && !send(chunk(delta, nullptr))) return false;
                }
                return true;
            };
            GenOut o;
            try { o = gen_counted(eng, toks, g, push); }
            catch (const std::exception & e) { send(json{{"error", {{"message", e.what()}}}}); ka.stop(); sink.done(); return false; }
            if (o.finish == "stop" && guard.unfinished_call()) {
                fprintf(stderr, "g9-server: the model's tool call cannot be read to its end: stream ended with an error\n");
                send(json{{"error", {{"message", "server error: the model wrote a tool call that cannot be read to its end; do not run it, retry the request"},
                                     {"type", "server_error"}, {"code", 500}}}});
                ka.write("data: [DONE]\n\n");
                ka.stop();
                sink.done();
                return true;
            }
            json last = chunk(json::object(), any_tool ? std::string("tool_calls") : o.finish);
            last["usage"] = usage(o); last["timings"] = timings(o);
            send(last);
            ka.write("data: [DONE]\n\n");
            ka.stop();
            sink.done();
            return true;
        });
    });
    fprintf(stderr, "g9-server: %s on http://%s:%d (ctx %d a slot, %d slots, mtp %d)\n", alias.c_str(), host.c_str(), port, n_ctx, eng.n_slots(), mtp_d);
    // httplib sets SO_REUSEPORT only (Linux): a restart could not bind over the last server's TIME_WAIT connections,
    // and two servers could share one port. SO_REUSEADDR: rebind after a restart, a live listener still blocks it.
    svr.set_socket_options([](auto s) { int one = 1; setsockopt(s, SOL_SOCKET, SO_REUSEADDR, (const char *) &one, sizeof one); });
    if (!svr.listen(host, port)) { fprintf(stderr, "g9-server: cannot listen on %s:%d\n", host.c_str(), port); return 1; }
    return 0;
}
