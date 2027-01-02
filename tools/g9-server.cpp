// g9-server MODEL.gguf [--host H] [--port P] [--ctx N] [--mtp D] [--mtp-file F] [--alias NAME] [--no-think]
//                 [--kv q8_0|tq4] [--api-key KEY | --api-key-file F] [--slots N] [--batch-max B] [--mmproj F]
//                 [--video-fps F] [--video-max-frames N] [--video-dir DIR]
// Listens on 127.0.0.1 unless --host says otherwise; with an API key every route but /health needs "Authorization: Bearer KEY".
// OpenAI-compatible HTTP server on ruby: GET /health, GET /metrics, GET /v1/models, POST /v1/chat/completions, POST /v1/responses (streaming SSE and
// not). Chat template, tool calls and the reasoning split come from llama.cpp common/chat (Jinja + its output parser
// + its streaming diffs), so they behave as in llama-server. --slots N (default 1): up to N requests decode at once,
// each in its own slot with its own KV cache of --ctx tokens (so N x the KV memory), batched in steps of at most
// --batch-max columns (default 4; Qwen4: the slot count, up to 8); more wait. Throughput is best at up to 4 slots
// (Qwen4: up to 8). A slot keeps its tokens; a request
// sharing a prefix continues from it, else the longest saved checkpoint of the slot's recurrent state (taken after
// each prompt) is restored. --mtp D: a request running alone decodes with MTP (greedy at temperature 0, sampled MTP
// above); slots sharing the GPU take MTP cycles in turn or plain steps together, whichever is faster, and go on
// while another slot reads its prompt. --mmproj F: image input (OpenAI image_url content parts, data: URLs): the vision encoder runs in the request's thread (a repeated image comes from
// Vision's encoder cache, keyed by the file's SHA-256), the image rows go through
// our prefill (Qwen35::prefill_embd); an image's rows take hash-derived negative ids in the slot's tokens, so a
// later request with the same image reuses them like text. Video (video_url parts: a data: URL, or a file under
// --video-dir; Qwen3-VL style projectors, ffmpeg on PATH): frames sampled at --video-fps (default 2) up to
// --video-max-frames (default 64; per request "fps" / "max_frames" in the video_url object), fewer if the context is
// short, encoded in pairs with timestamps (src/text/video.h). /v1/models meta.video says whether video works.
// Inkling 2 Mini files (arch inkling2_loop) run on InkEngine: one sequence at a time (requests queue), the prompt in
// chunks (Inkling::forward), plain sampling; prefix reuse and checkpoints (conv states + SWA rings, ~0.2 GB each)
// as a Qwen slot. --slots N (2 .. 8): InkSlots, up to N requests decoding together (Inkling::decode_batch), each slot
// its own KV cache of --ctx tokens; each column of a batched step runs decode's kernels, so a reply is the one it would
// get alone. --mtp is refused. --mmproj (still images, any --slots): the rows
// enter at ordinary sequential positions after the input norm (Inkling::forward_rows); a span is reused whole (its
// image SHA-256 and row count) or recomputed.
#include "httplib.h"
#include <nlohmann/json.hpp>
#include "chat.h"
#include "g9-server-gauge.h"
#include "g9-native-runtime.h"
#include "responses-compact-codec.h"
#include "common.h"
#include "gguf_file.h"
#include "adapter.h"
#include "config.h"
#include "qwen35.h"
#include "inkling.h"
#include "../src/models/nemotron-cascade3/cascade.h"
#include "nemochonk.h"
#include "gemma4.h"
#include "flint.h"
#include "flint_spec.h"
#include "text.h"
#include "ckpt.h"
#include "base_cache.h"
#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <unistd.h>
#include "img_ident.h"
#include "vision.h"
#include "g9-stream.h"
#include "g9-rag.h"   // --embed / --rerank (embeddings and reranking, off by default)
#include "g9-api.h"
#include "g9-api-routes.h"
#include "response_state_http.h"
#include "response_turn.h"
#include "g9-responses-stream.h"
#include "g9-responses-ws.h"
#include "g9-tool-guard.h"   // strict schemas and checked tool batches
#include "g9-prompt-cache.h"
#include "g9-fim-vocab.h"
#include "g9-gemini.h"
#include "ruby-models-api.h"
#include "json-schema-to-grammar.h"
#include "fit.h"
#include "mtp_head.h"
#include "spec_ctl.h"
#include "read_order.h"
#include "../src/engine/engine.h"   // engines written for one file and card
#include "../src/engine/probe.h"
#include "../src/engine/check.h"
#include "lookup_lines.h"
#include "pipe_groups.h"
#include "suffix_ctl.h"
#include "dfl_ctl.h"
#include "../src/models/qwen4-35b-a3b/dflash2.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <atomic>
#include <sys/stat.h>
#include <condition_variable>
#include <deque>
#include <thread>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <list>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>
#include <cmath>
#include <glob.h>
#include <sys/resource.h>
#include <random>

using namespace g9;
using json = nlohmann::ordered_json;
using clk = std::chrono::steady_clock;
#include "g9-server-video.h"

// an image in a prompt: its rows are T[at .. at + nx * ny) (negative ids), embd holds them (n_embd floats each)
struct ImgSpan {
    int at = 0, nx = 0, ny = 0;   // rows nx * ny; seq: rows at ordinary sequential positions (Inkling), nx = rows, ny = 1
    bool seq = false;
    std::string id;               // the image file's SHA-256 (Vision), the span's full identity with at and its rows
    std::shared_ptr<const std::vector<float>> embd;
};
struct GenReq {
    g9cache::Scope scope;
    SamplerParams sp;
    int max_tokens = 4096;
    int logprobs = -1;           // >= 0: record each generated token's log-probability and this many alternatives
    std::vector<std::string> stop;
    g9fim::Controls fim;        // stop on FIM delimiters before detokenization
    bool plain_completion = false;
    std::vector<ImgSpan> imgs;   // in order
    int enc_hits = 0;            // images taken from Vision's encoder cache (encoder reuse; decoder-prefix reuse is GenOut)
    std::vector<int32_t> keep;   // sorted: control tokens printed into the reply (the template's preserved tokens)
    std::shared_ptr<const common_chat_params> grammar;   // tools with tool_choice auto: its lazy tool-call grammar
    // Inkling, tool_choice required: a text block, or a second thinking block, opens a tool block instead
    int32_t ink_call = -1, ink_text = -1, ink_think = -1;   // <|content_invoke_tool_json|>, <|content_text|>, <|content_thinking|>
    bool think_room = false, think_open = false;   // G9_THINK_ROOM: close the thinking early enough to leave room for the answer
    int think_max = 0;           // the client's own thinking budget (0: none)
    std::string think_msg;       // the sentence that closes the thinking (reasoning_budget_message, else G9_THINK_WRAP)
    int32_t think_start = -1, think_end = -1;
    // Muse Glimmer: the message the prompt left open (Rendered::prefilled_recipient), and what closes the reasoning at its
    // budget (with think_room, think_max): the sentence and the delimiters after it
    std::string gl_recipient;
    std::vector<int32_t> gl_wrap;
    int tool_prefix = 0;         // before a generation suffix the next turn can omit
    bool tool_grid = false;      // G9_TOOL_CHECKPOINT=2
    int sys_end = 0;             // --sys-checkpoint: prompt tokens of the system prompt and tools (0: none found)
    std::shared_ptr<std::atomic<bool>> gone;   // set once the client has left (KeepAlive)
    bool whole = false;          // no stream: nobody reads the text before the end, so the callback gets none until then
};
// How many tokens a reply can have after a prompt of n: the same for taking a request and for generating it.
static int room_left(int n_ctx, size_t n) { return n_ctx - (int) n - 8; }

// RFC 4648 base64 (padding optional, whitespace skipped); throws on other characters
std::string b64_decode(const std::string & s) {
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
struct TokLogprob {
    int32_t id = 0;
    float lp = 0.f;
    std::vector<std::pair<int32_t, float>> top;   // the most likely tokens, best first
};
struct GenOut {
    std::vector<TokLogprob> lps;   // GenReq::logprobs >= 0: one a generated token
    std::string text, finish = "stop";
    std::string stop_word;   // the request's stop string that ended the reply, if one did
    int n_prompt = 0, n_gen = 0, n_reused = 0, cycles = 0, accepted = 0;
    struct Drafts { int cycles = 0, tokens = 0, kept = 0; } by[3];   // cycles / accepted by who drafted: MTP head, prompt lookup, DFlash2
    int img_rows = 0, img_rows_reused = 0, enc_hits = 0;   // image rows in the prompt / in the reused decoder prefix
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

// logprobs: token t's log-probability under the model's raw logits (log-softmax, temperature 1, before any sampler or
// grammar), and the n most likely tokens with theirs
static TokLogprob token_logprob(const float * lg, int V, int32_t t, int n) {
    double mx = lg[0];
    for (int i = 1; i < V; ++i) mx = std::max(mx, (double) lg[i]);
    double s = 0;
    for (int i = 0; i < V; ++i) s += std::exp((double) lg[i] - mx);
    const double lse = mx + std::log(s);
    TokLogprob r;
    r.id = t;
    r.lp = (float) (lg[t] - lse);
    n = std::min(n, V);
    if (n > 0) {
        std::vector<int32_t> ix(V);
        for (int i = 0; i < V; ++i) ix[i] = i;
        std::partial_sort(ix.begin(), ix.begin() + n, ix.end(), [lg](int32_t a, int32_t b) { return lg[a] > lg[b]; });
        for (int i = 0; i < n; ++i) r.top.push_back({ix[i], (float) (lg[ix[i]] - lse)});
    }
    return r;
}
// The prompt's numbered lines (lookup_lines.h: Read, cat -n; also grep -n and diffs) without their numbers, tokenized on their
// own and put end to end with -1 between them: a second place for the long lookups. G9_LOOKUP_STRIP: 2 all of them, 1 numbered
// lines only, 0 off; default 2, with G9_LOOKUP_TRAIL=0 it is 1, as 2.2.2
static int lookup_strip_level() {
    static const int v = getenv("G9_LOOKUP_STRIP") ? atoi(getenv("G9_LOOKUP_STRIP")) : lookup_trail_on() ? 2 : 1;
    return v;
}
static std::vector<int32_t> lookup_strip(const Text & tx, const std::vector<int32_t> & T) {
    std::vector<int32_t> alt;
    if (lookup_strip_level() <= 0 || T.size() < 16) return alt;
    // every token's piece, from a table made once (tx.piece made a string a token: ~3 of this function's ~5 ms at 80K)
    static const std::vector<std::string> pc = [&] {
        std::vector<std::string> v(tx.n_vocab());
        for (int i = 0; i < (int) v.size(); ++i) v[i] = tx.piece(i);
        return v;
    }();
    std::string s;
    s.reserve(T.size() * 4);
    for (int32_t t : T) if (t >= 0) s += t < (int32_t) pc.size() ? pc[t] : tx.piece(t); else if (s.empty() || s.back() != '\n') s += '\n';   // an image's rows (negative ids) end a numbered run
    for (const std::string & seg : lookup_lines(s, lookup_strip_level())) {
        const std::vector<int32_t> v = tx.tokenize(seg, false, false);
        if (!alt.empty()) alt.push_back(-1);
        alt.insert(alt.end(), v.begin(), v.end());
    }
    return alt;
}

// One request: the HTTP thread that made it waits here and streams its text; the engine thread fills it in.
struct Job {
    std::unique_ptr<Sampler> resume_sampler;
    std::vector<int32_t> T;
    LookupIndex alt;                // the prompt's numbered lines without their numbers (lookup_strip), for LookupCtl
    const std::chrono::steady_clock::time_point t_in = std::chrono::steady_clock::now();
    GenReq r;
    bool gone() const { return r.gone && r.gone->load(std::memory_order_relaxed); }
    std::mutex mu;
    std::condition_variable cv;
    std::string text;               // text so far that is safe to show (no half stop string or UTF-8 character)
    bool fin = false, fresh = false;
    std::atomic<bool> cancel{false};
    GenOut out;
    std::string err;
    // G9_THINK_ROOM: the reply so far, and what the first part measured once the thinking was closed and the job continued
    std::vector<int32_t> ids;
    int think_budget = 0, n_think = 0, gen0 = 0, n_prompt0 = 0, n_reused0 = 0;
    bool in_think = false, wrap = false;
    double t_prompt0 = 0, t_gen0 = 0;
};

// Where a step of the engine thread that took too long spent its time (G9_SLOW_MS, default 250; 0: off). One log line:
// the n-gram table on the host, major page faults (pages read from the disk or swap), and the time tasks of this machine
// stood still for the disk or for memory (/proc/pressure). What is left is the GPU or this process's own work.
struct SlowWatch {
    using clk = std::chrono::steady_clock;
    static double lim() { static const double v = getenv("G9_SLOW_MS") ? atof(getenv("G9_SLOW_MS")) : 250; return v; }
    static double pressure(const char * f) {   // "some" total, ms
        double us = 0;
        if (FILE * p = fopen(f, "r")) { char l[256]; if (fgets(l, sizeof l, p)) if (const char * t = strstr(l, "total=")) us = atof(t + 6); fclose(p); }
        return us * 1e-3;
    }
    static double evicted() {   // ms the driver kept GPU queues stopped, every process of this machine
        double ms = 0;
        glob_t g{};
        if (glob("/sys/class/kfd/kfd/proc/*/stats_*/evicted_ms", 0, nullptr, &g) == 0)
            for (size_t i = 0; i < g.gl_pathc; ++i) if (FILE * p = fopen(g.gl_pathv[i], "r")) { double v = 0; if (fscanf(p, "%lf", &v) == 1) ms += v; fclose(p); }
        globfree(&g);
        return ms;
    }
    struct Snap { double tab = 0, io = 0, mem = 0, ev = 0; long flt = 0, me = 0; } a;
    clk::time_point t0 = clk::now();
    static Snap snap() {
        Snap s; s.tab = Qwen35::table_ms();
        rusage u{}; getrusage(RUSAGE_SELF, &u); s.flt = u.ru_majflt; getrusage(RUSAGE_THREAD, &u); s.me = u.ru_majflt;
        s.io = pressure("/proc/pressure/io"); s.mem = pressure("/proc/pressure/memory"); s.ev = evicted();
        return s;
    }
    Snap last = a;
    clk::time_point tl{};
    // before a step: the figures are read at most once a second (a slow step's own share is what grew since)
    void begin() { if (lim() <= 0) return; t0 = clk::now(); if (t0 - tl > std::chrono::seconds(1)) { last = snap(); tl = t0; } a.tab = Qwen35::table_ms(); }
    template <class F> void end(F what) {
        if (lim() <= 0) return;
        const double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        if (ms < lim()) return;
        const Snap b = snap();
        fprintf(stderr, "g9-server: slow step: %s, %.0f ms (n-gram table %.0f ms; major faults %ld, %ld in this thread; GPU queues stopped by the driver %.0f ms, all programs; machine waiting for disk %.0f ms, "
                "for memory %.0f ms in the last %.1f s)\n", std::string(what()).c_str(), ms, b.tab - a.tab, b.flt - last.flt, b.me - last.me, b.ev - last.ev, b.io - last.io, b.mem - last.mem,
                std::chrono::duration<double>(clk::now() - tl).count());
        last = b; tl = clk::now();
    }
};

// What the HTTP handlers use: the Qwen engine (slots, MTP, images) or the Inkling one.
struct GenEngine {
    virtual ~GenEngine() = default;
    std::unique_ptr<Text> tx;
    virtual int n_slots() const = 0;
    virtual int n_embd() const = 0;
    virtual bool kv_host() const { return false; }
    virtual json slots_json(int id_offset = 0) const { (void) id_offset; return json::array(); }
    // Native runtime snapshot. Multi-slot engines append their atomic gauges.
    virtual void native_slots(g9native::Slots & slots) const {
        slots.add(native_active_.load(std::memory_order_relaxed));
    }
protected:
    std::atomic<bool> native_active_{false};

public:
    // run one request: on_text(text so far, final) as text arrives (in the calling thread); it returns false to cancel
    virtual GenOut generate(const std::vector<int32_t> & T, const GenReq & r, const std::function<bool(const std::string &, bool)> & on_text) = 0;
};

// The model and its slots. One engine thread owns the GPU and runs a scheduler loop:
// - a new request takes the idle slot whose tokens share the longest prefix with its prompt (else the least recently
//   used one), restores that slot's longest checkpoint if the state went past the shared prefix, and prefills the rest
//   while the prefill runs, the other slots keep decoding: between its chunks and between a chunk's layers
//   (Qwen35::yield_fn) they get G9_DECODE_SHARE (0.5) of the GPU time. The chunks themselves stay as they are, so the
//   prompt's state is the same as without the others. A waiting request with less left to read than the running prefill
//   is read first, from that prefill's next chunk boundary;
// - every round, each active slot runs one MTP cycle in turn, or all decode one token together (decode_batch, at most
//   --batch-max columns a call), whichever gave more tokens a second lately (both are timed; the other way is tried again
//   for 4 rounds in 256). A slot alone always uses MTP. Every way gives decode()'s logits bit for bit and the sampler
//   draws once a token, so a request's text does not depend on what the other slots do;
// - tokens decoded plainly leave (hidden row, token) pairs the MTP head has not seen: they are kept (Slot::hb, pt) and fed
//   to it before the slot's next MTP cycle or its next turn.
// G9_SLOT_SCHED=0: the old way (a prefill holds every slot; MTP only for a request that never shared a step).
// --draft-vocab N (or G9_MTP_VOCAB, or the head file's ruby.mtp.draft_vocab): the MTP draft lm_head scores only ids
// 0 .. N - 1 (BPE merge order: the common ones); the verify scores the full vocabulary, so the output is the same, only the
// acceptance changes. 0: the full vocabulary. --mtp-gap G (or G9_MTP_GAP, or ruby.mtp.gap): adaptive depth for greedy MTP.
// main() sets both from mtp_settings() (mtp_head.h).
static int draft_vocab = 0;
static bool spec_on = true;   // MtpSettings::spec: off when the depth is a head file's
static float mtp_gap = 0;
// G9_PNXT_A (default 2; 0: off; layer split, one reply writing): the overlapped verifies of Qwen35::spec_far. While the far card runs verify k,
// the idle home card drafts on past k's drafts; when the first of those (the guess at the token after k) leads by
// G9_PNXT_A_GAP, verify k + 1 (it and at least one more draft, further ones while the last leads by G9_PNXT_C_GAP) starts on the
// far card at once. It only picks drafts: the replies are the same.
static const bool px_ov = !getenv("G9_PNXT_A") || atoi(getenv("G9_PNXT_A")) == 2;
static const double px_c_gap = getenv("G9_PNXT_C_GAP") ? atof(getenv("G9_PNXT_C_GAP")) : 2.0;
static const double px_a_gap = getenv("G9_PNXT_A_GAP") ? atof(getenv("G9_PNXT_A_GAP")) : 2.0;
// A launch pays when it hits often enough: the whole of verify k's drafts kept and the guess right. Its share of hits is followed
// over the reply (running means, rate G9_PNXT_A_EMA, from 0.5; one for a last draft that leads by the draft gap, one for the rest),
// also over the cycles that do not launch, whose guess is known all the same; no launch while it is under G9_PNXT_A_HIT (0: always).
static const double px_a_need = getenv("G9_PNXT_A_HIT") ? atof(getenv("G9_PNXT_A_HIT")) : 0.25;
static const double px_a_ema = getenv("G9_PNXT_A_EMA") ? atof(getenv("G9_PNXT_A_EMA")) : 0.1;
struct PxAStat { long cycles = 0, nod = 0, err = 0, gated = 0, launch = 0, hit = 0, miss = 0, cold = 0, cold_hit = 0; };
static PxAStat px_a_;
// --dflash FILE (or G9_DFLASH), default off: a DFlash2 drafter GGUF for Qwen4-35B-A3B on one card (or --cards): up to 7 drafts
// a pass beside the MTP head's; the verify is the same, so the text is too. Needs --mtp on. Inkling 2 Mini (one slot) takes its own
// drafter there (ink_dflash2.h), beside the drafts copied from the context.
static std::string dflash_path;
static std::vector<AdapterSpec> adapter_specs;
// --edit-checkpoint (or G9_EDIT_CHECKPOINT=1), default off: a prompt's prefill also keeps a checkpoint 128 .. 255 tokens before
// its end (CheckpointStore::prefill), so an edit to the last message re-prefills only the tail. It adds a prefill boundary,
// which changes Qwen4's greedy output against an unsplit prefill; off, the prefill boundaries are the release's.
static bool edit_checkpoint = false;
// --sys-checkpoint (or G9_SYS_CHECKPOINT=1), default off: a prompt's prefill also keeps a checkpoint where the system prompt
// and tools end (GenReq::sys_end), so a new conversation that shares them restores there and reads only its own messages.
// Like --edit-checkpoint it adds a prefill boundary (Qwen4's greedy text can differ from an unsplit prefill); every request
// with those system prompt and tools splits at the same place, restored or not, so restored and cold replies agree.
static bool sys_checkpoint = false;
// --chat-resume MB (or G9_CHAT_RESUME_MB), default 0 (off): pinned host RAM for conversations that slots let go
// (ConvArchive), so returning to an earlier chat restores its KV rows and recurrent state on any slot instead of reading
// its prompt again. G9_CHAT_RESUME_MIN (default 512): a conversation is kept only when its checkpoint holds at least this
// many tokens past what the new request shares with it.
static size_t chat_resume_mb = 0;
// G9_CKPT_HOST_MB (default 4096): pinned host RAM for one engine's recurrent-state checkpoints (each card's with --cards),
// shared out over its slots. 2.1.2: 4 GiB fixed, on top of any host KV and chat resume.
static size_t ckpt_host_bytes() {
    static const size_t b = (size_t) (getenv("G9_CKPT_HOST_MB") ? std::max(0, atoi(getenv("G9_CKPT_HOST_MB"))) : 4096) << 20;
    return b;
}
// G9_CKPT_DROP_PAST (default 1): before a prompt is read, a slot drops its checkpoints longer than the prefix it keeps (as
// --edit-checkpoint's prefill always did). The KV rows past that prefix are rewritten, so those checkpoints can never be
// restored correctly again: a chat that lost its slot left them holding the host budget until they were the oldest, pushing
// out checkpoints that could still be used, and one with the same token ids came back with stale bytes. 0: kept (2.1.2).
static bool ckpt_drop_past() { static const bool on = !getenv("G9_CKPT_DROP_PAST") || atoi(getenv("G9_CKPT_DROP_PAST")) != 0; return on; }
// G9_INK_GONE (default 1): Inkling (one slot and --slots) checks between prompt chunks whether the client has left; then it
// stops reading, keeps what it read (text prompts: the state and a checkpoint there, so a retry goes on from it) and ends the
// request as cancelled. 0: the prompt is read to its end (2.1.2).
static bool ink_gone() { static const bool on = !getenv("G9_INK_GONE") || atoi(getenv("G9_INK_GONE")) != 0; return on; }
struct ReadGone : std::runtime_error { ReadGone() : std::runtime_error("client gone") {} };
static size_t vision_vram = 0;   // --mmproj: what the vision model will take of the card, loaded after the engine
// G9_VISION_RESERVE_MB: what the reader gate subtracts above the projector file (default 512 MB).
static size_t vision_reserve_extra() {
    const char * e = getenv("G9_VISION_RESERVE_MB");
    return e ? (size_t) std::max(0, atoi(e)) * ((size_t) 1 << 20) : ((size_t) 512 << 20);
}
static int chat_resume_min = 512;
// --base-cache MB (or G9_BASE_CACHE_MB), default 0 (off), Qwen models and Muse Glimmer: host RAM for base prompts, the system prompt
// with the tools (BaseCache). Turns --sys-checkpoint on. A new chat with a kept one reads only its own messages, whatever other
// clients did meanwhile. --base-dir DIR also keeps them on the disk (--base-disk MB), across restarts; --base-card MB also in
// VRAM, given back after --base-card-idle seconds. --base-ram-idle: RAM given back too, when the prompt is on the disk.
static size_t base_mb = 0, base_card_mb = 0, base_disk_mb = 8192;
static int base_card_idle = 600, base_ram_idle = 0, base_min = 1024;   // base_min (G9_BASE_MIN): shorter ones are read
static std::string base_dir, base_key;
static bool base_per_card = false;   // --cards A,B: an engine a card, each with a directory of its own below base_dir

// The store of one engine; who: its name in the log. `state`: a checkpoint's bytes. several: rows or state on two cards.
static std::unique_ptr<BaseCache> make_base_cache(const char * who, size_t state, int dev, bool several) {
    BaseCache::Options o;
    o.ram = base_mb << 20; o.card = several ? 0 : base_card_mb << 20; o.disk = base_disk_mb << 20;
    if (several && base_card_mb > 0) fprintf(stderr, "g9-server: %s: --base-card: one card only, not used\n", who);
    o.card_idle = base_card_idle; o.ram_idle = base_ram_idle;
    o.device = dev; o.dir = base_dir; o.key = base_key;
    if (!o.dir.empty() && base_per_card) { (void) ::mkdir(o.dir.c_str(), 0700); o.dir += "/card" + std::to_string(dev); }
    std::unique_ptr<BaseCache> b;
    try { b = std::make_unique<BaseCache>(o, state); }
    catch (const std::runtime_error & e) {   // the directory cannot be used: said, and the server goes on without it
        fprintf(stderr, "g9-server: %s: %s: kept in RAM only\n", who, e.what());
        o.dir.clear();
        b = std::make_unique<BaseCache>(o, state);
    }
    fprintf(stderr, "g9-server: %s: base prompts: up to %zu MB of host RAM, %zu MB of the card%s; %zu found on the disk\n", who, base_mb, o.card >> 20,
            o.dir.empty() ? "" : ", and the disk", b->stats().on_disk);
    return b;
}
// T[0 .. n), the system prompt with the tools of a request whose prompt has been read: keep it. ck: the slot's checkpoints, taken while
// it was read; rows(n): the KV regions of n tokens
template <class Rows> static void keep_base_prompt(BaseCache & base, const char * who, const CheckpointStore & ck, const std::vector<int32_t> & T, int n, Rows && rows, hipStream_t st) {
    if (n < std::max(1, base_min) || n >= (int) T.size() || std::any_of(T.begin(), T.begin() + n, [](int32_t t) { return t < 0; })) return;
    if (base.touch(T, (size_t) n)) return;
    const void * state = nullptr;
    bool host = false;
    ck.each_prefix_of(T, (size_t) n - 1, (size_t) n, [&](size_t, const void * p, bool h) { state = p; host = h; });
    if (!state) return;   // the slot came here from a kept chat
    const auto ta = clk::now();
    const bool ok = base.put(T, (size_t) n, rows(n), state, host, st);
    const auto t = base.stats();
    fprintf(stderr, "g9-server: %s: base prompt: %s %d tokens in %.1f ms; %zu kept, %.0f MB in RAM, %.0f MB on the card\n", who, ok ? "kept" : "no room for", n,
            std::chrono::duration<double, std::milli>(clk::now() - ta).count(), t.entries, t.ram / 1048576.0, t.card / 1048576.0);
}
static const char * base_from(BaseCache::From f) {
    return f == BaseCache::From::card ? "the card, a base prompt" : f == BaseCache::From::ram ? "host RAM, a base prompt" : "the disk, a base prompt";
}

// Live per-slot telemetry for GET /slots (llama-server compatible, lock-free and per-Engine so --cards does not collide).
struct LiveSlot {
    std::atomic<bool> processing{false}, speculative{false};
    std::atomic<int> id_task{0}, n_ctx{0}, n_prompt_tokens{0}, n_prompt_cache{0}, n_prompt_processed{0}, n_decoded{0}, max_tokens{0};
};
static std::atomic<int> g_live_seq_{0};

// live prompt-read gauges for /metrics (ruby_prefill_*), a state a slot: g9-server-gauge.h
static g9gauge::Prefill g_pf;

// G9_SPEC_TRACE=FILE: for tuning the draft rules off the GPU. A request: "T" and its prompt, "A" and its lookup_strip tokens;
// a cycle: "C n_past lookup_drafts bucket drafts draft_ms cycle_ms accepted", each head draft's lead, "|", the tokens emitted
static FILE * spec_trace() {
    static FILE * const f = getenv("G9_SPEC_TRACE") ? fopen(getenv("G9_SPEC_TRACE"), "a") : nullptr;
    return f;
}

class Engine : public GenEngine {
public:
    bool kv_host() const override { return m_->kv_host(); }
    void set_slot_base(int b) { pf_off_ = b; }   // --cards: the slot ids of this card's gauges start at b
    Engine(const std::string & path, int n_ctx, int mtp_d, const std::string & mtp_file, int kv_type, int n_slots, int bmax, int dev = 0, int replicas = 1)
        : mtp_d_(mtp_d), n_ctx_(n_ctx), bmax_(std::max(1, std::min(bmax, (int) Qwen35::BMAX))) {
        tx = std::make_unique<Text>(path);
        G9_CK(hipSetDevice(dev));   // the llama backend init leaves another card current when several are visible
        f_.open(path);
        if (adapter_specs.empty()) adapter_from_env(f_);
        else apply_adapter_stack(f_, adapter_specs);
        mc_ = load_config(f_);
        if (mc_.arch != Arch::QWEN35) throw std::runtime_error("g9-server: only qwen35 so far");
        if (n_slots < 1) n_slots = 1;
        QwenOptions o; o.n_ctx = n_ctx; o.load_mtp = mtp_d > 0; o.mtp_path = mtp_file; o.kv_q8 = kv_type == 1; o.kv_type = kv_type; o.n_slots = n_slots; o.dflash_path = dflash_path;
        o.fit_draft_vocab = draft_vocab;
        o.replicas = replicas;
        o.fit_checkpoints = std::max(1, 4 / n_slots);
        m_ = std::make_unique<Qwen35>(f_, mc_.qwen, o);
        if (mtp_d_ > 0 && !m_->has_mtp()) { fprintf(stderr, "g9-server: no MTP head: --mtp off\n"); mtp_d_ = 0; }
        if (draft_vocab > 0) m_->mtp_vocab = draft_vocab;   // the draft lm_head scores only ids 0 .. N - 1 (the verify is exact)
        S_.resize(n_slots);
        live_ = std::make_unique<LiveSlot[]>(n_slots);
        for (int s = 0; s < n_slots; ++s) {
            live_[s].n_ctx.store(n_ctx, std::memory_order_relaxed);
            live_[s].speculative.store(mtp_d_ > 0, std::memory_order_relaxed);
            live_[s].processing.store(false, std::memory_order_relaxed);
            live_[s].n_prompt_cache.store(0, std::memory_order_relaxed);
        }
        // Opt in only on the tested single-card Qwen4 configuration, at any MTP depth of 2 or more (the shipped --mtp auto
        // is 4): the shared rounds cap each writer's drafts by the shared rows, the release scheduler keeps the configured
        // depth for the reader, solo, paired and mixed workloads. Requested but off: the log says why.
        if (const char *budget = getenv("G9_MTP_BUDGET"); budget && atoi(budget) == 1) {
            std::string why;
            auto need = [&](bool ok, const char *what) { if (!ok) why += (why.empty() ? "" : ", ") + std::string(what); };
            need(sched_, "slot scheduling is off");
            need(n_slots >= 3 && n_slots <= VerifyBatch::max_slots, "it needs 3 or 4 slots");
            need(bmax_ >= n_slots, "--batch-max is below the slot count");
            need(mtp_d_ >= 2, "it needs MTP at depth 2 or more");
            need(kv_type != 0, "it needs --kv q8_0 or --kv tq4");
            need(!m_->kv_host(), "host KV");
            need(!m_->has_dflash(), "the DFlash2 drafter");
            need(!m_->split() && !m_->tsplit() && !m_->rsplit(), "a split over cards");
            need(!getenv("G9_MTP_BATCH") || atoi(getenv("G9_MTP_BATCH")), "G9_MTP_BATCH=0");
            if (why.empty() && !m_->can_verify_batch(2, 2)) why = "the model has no batched verify here";
            need(!getenv("G9_WARMUP") || atoi(getenv("G9_WARMUP")), "G9_WARMUP=0");
            if (why.empty() && !m_->enable_verify_batch()) why = "the model has no batched verify here";
            budget_ = why.empty();
            if (budget_) fprintf(stderr, "g9-server: writer budget on (G9_MTP_BUDGET=1): 3 or 4 writers share %d verify rows, MTP depth %d otherwise\n",
                                 VerifyBatch::max_rows, mtp_d_);
            else fprintf(stderr, "g9-server: writer budget requested (G9_MTP_BUDGET=1) but off: %s\n", why.c_str());
        }
        if (const char * v = getenv("G9_PIPE_MTP"); !v || !*v || atoi(v) != 0) {   // on by default where it applies
            const bool piped = !getenv("G9_SPLIT_PIPE") || atoi(getenv("G9_SPLIT_PIPE")) != 0;
            pipe_mtp_ = sched_ && piped && mtp_d_ > 0 && n_slots >= 2 && m_->enable_pipe_verify();
            if (pipe_mtp_ || (v && *v)) fprintf(stderr, pipe_mtp_ ? "g9-server: MTP with two groups in flight on (G9_PIPE_MTP): 2 to 8 writers\n"
                                      : "g9-server: G9_PIPE_MTP=1 but off: it needs Qwen4 on a layer split, MTP, 2 or more slots, device KV and the slot scheduler\n");
        }
        const int nv = std::max(1, 4 / n_slots);   // checkpoints a slot kept in VRAM (~160 MB each); the rest go to host RAM
        for (int s = 0; s < n_slots; ++s) {        // each slot's state buffers keep their addresses, so a store per slot
            m_->use_slot(s);
            S_[s].ck = std::make_unique<CheckpointStore>(m_->state_regions(), nv, ckpt_host_bytes() / n_slots);
        }
        m_->use_slot(0);
        if (chat_resume_mb > 0 || base_mb > 0) {   // the KV rows must be plain prefixes on one card, the state copied on the model's stream
            bool one_card = !m_->seq_regions(1).empty();
            // G9_SPLIT_RESUME=1 (default 0, opt-in): a layer split too, each card's rows and state on that card's stream. Measured
            // (issue 37, 2 cards, 6 agents on 4 slots): 47.3 s instead of 94.9 s, the replies those of kept slots; but against
            // 2.1.2's re-read (4 pi sessions on 2 slots, greedy) KLD 6-7e-4, top-1 99.7 %, 15 of 16 tool calls valid: not the bar
            const bool split_ok = m_->split() && !m_->tsplit() && getenv("G9_SPLIT_RESUME") && atoi(getenv("G9_SPLIT_RESUME")) != 0;
            if (!split_ok) for (auto & r : m_->state_regions()) one_card = one_card && !r.s;
            // not on a layer split: a new server's first chat from the disk had other logprobs than the prompt read whole (up to 0.06)
            if (one_card && base_mb > 0 && !m_->split()) base_ = make_base_cache("base cache", S_[0].ck->bytes_per_checkpoint(), dev, false);
            else if (base_mb > 0) fprintf(stderr, "g9-server: --base-cache off: Qwen with host KV or on two cards\n");
            if (chat_resume_mb == 0) {}
            else if (one_card) {
                arch_ = std::make_unique<ConvArchive>(chat_resume_mb << 20, S_[0].ck->bytes_per_checkpoint());
                fprintf(stderr, "g9-server: chat resume: up to %zu MB of host RAM for conversations slots let go (%.0f MB state a checkpoint)\n",
                        chat_resume_mb, S_[0].ck->bytes_per_checkpoint() / 1048576.0);
            } else fprintf(stderr, "g9-server: chat resume off: host KV or a split (the KV rows are not one card's)\n");
        }
        warmup();
        for (int h : {0, 1}) { pl_ms_[h].assign(n_slots + 1, 0); pl_n_[h].assign(n_slots + 1, 0); }
        if (mtp_d_ > 0) for (auto & S : S_) S.hb.alloc((size_t) HBC * m_->h_width() * 4);
        // while a prompt is read: is its client still there (between two chunks, and between two layers on one card), and with
        // several slots the steps of the other chats
        const bool share = sched_ && n_slots > 1;
        // layer split, Qwen4, G9_SPLIT_HOP=1 (default 0, opt-in): its prefill yields at the hand-off (default: between chunks,
        // as in 2.1.2). Measured (issue 37): a 36K read 22.5 s instead of 25.2 s, but 4 agents 56.6 s instead of 52.4 s
        // and a reply beside 3 agents 87.3 tok/s instead of 95.7 (both with G9_SPLIT_FIFO=1)
        split_hop_ = share && m_->split() && mc_.qwen.qwen4 && getenv("G9_SPLIT_HOP") && atoi(getenv("G9_SPLIT_HOP")) != 0;
        m_->hop_yield = split_hop_;
        // layer split, slots shared, G9_SPLIT_FIFO (default 1; 0: shortest first, as in 2.1.2): the oldest waiting prompt
        // first, except while chats wait for a slot (fifo_now). Measured (issue 37, 2 cards, 2 rounds, against 0): 4 agents on
        // 4 slots 52.3 s instead of 59.0 s, a reply beside 3 agents 95.5 tok/s instead of 77.4, 6 agents on 4 slots 94.8 s
        // instead of 94.2, 4 pi sessions on 2 slots 184.6 s instead of 192.1; every reply the same, both rounds
        split_fifo_ = share && m_->split() && (!getenv("G9_SPLIT_FIFO") || atoi(getenv("G9_SPLIT_FIFO")) != 0);
        // G9_READ_TRAIN=1 (default 0, opt-in; see loop): measured (issue 37) no gain; a reply beside 3 agents 79.9 tok/s instead of 86.6
        split_train_ = share && m_->split() && getenv("G9_READ_TRAIN") && atoi(getenv("G9_READ_TRAIN")) != 0;
        // tensor split yields between chunks too (ts_run's Join keeps the outer ticket for calls fanned out inside the yield):
        // the other chats' steps and waiting prompts share the read, as on a row split
        m_->yield_fn = [this, share](bool in_chunk) { if (in_chunk) gone_mid(m_->slot()); else gone_edge(m_->slot(), *m_); if (share) breathe(in_chunk); };
        m_->yield_want = [this, share] { gone_mid(m_->slot()); return share && !decoding().empty(); };
        m_->chunk_done = [this] { mark_read(m_->slot(), m_->n_past()); g_pf.mark(pf_off_ + m_->slot(), m_->n_past()); };
        open_reader(o);
        G9_CK(hipGetDevice(&dev_));   // the model's card (a layer split: the home card)
        th_ = std::thread([this] { G9_CK(hipSetDevice(dev_)); loop(); });   // HIP's current card is per thread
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
                m.mtp_fill(m.hcat(), &w[a], NM, a);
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
        if (budget_) {
            // Exercise all packed target widths (4..8) before admitting requests.
            // The synthetic rows use warmup tokens and never enter a slot's history.
            const auto begin = clk::now();
            m.use_slot(1);
            m.reset();
            for (int total = 2; total <= 2 * VerifyBatch::max_drafts; ++total) {
                VerifyBatch batch;
                const int a = total / 2;
                batch.add(0, w[0], &w[1], a);
                batch.add(1, w[4], &w[5], total - a);
                m.forward_verify(batch);
                int keep[] = {1, total - a + 1};
                m.commit_verify(keep);
            }
            for (int s = 1; s >= 0; --s) { m.use_slot(s); m.reset(); }
            G9_CK(hipStreamSynchronize(st));
            fprintf(stderr, "g9-server: batched verify warm-up %.1f ms\n",
                    std::chrono::duration<double, std::milli>(clk::now() - begin).count());
        }
        fprintf(stderr, "g9-server: warm-up prefill %.2f s (G9_WARMUP=0 skips)\n", std::chrono::duration<double>(clk::now() - t0).count());
    }
    ~Engine() {
        { std::lock_guard<std::mutex> lk(qm_); stop_ = true; }
        qcv_.notify_all();
        if (th_.joinable()) th_.join();
        if (rth_.joinable()) {
            { std::lock_guard<std::mutex> lk(rmu_); rstop_ = true; }
            rcv_.notify_all();
            rth_.join();
            if (rd_slot_ >= 0) m_->take_back(rd_slot_, *rd_);
        }
    }
    int n_slots() const override { return (int) S_.size(); }
    int n_embd() const override { return mc_.qwen.n_embd; }

    GenOut generate(const std::vector<int32_t> & T, const GenReq & r, const std::function<bool(const std::string &, bool)> & on_text) override {
        if (T.empty()) throw std::runtime_error("empty prompt");
        if (room_left(n_ctx_, T.size()) < 1) throw std::runtime_error("prompt longer than the context (" + std::to_string(n_ctx_) + ")");
        for (auto & im : r.imgs) if (im.seq) throw std::runtime_error("internal: sequential image rows on the M-RoPE engine");
        auto j = std::make_shared<Job>();
        j->T = T; j->r = r;
        static const bool lk_on = !getenv("G9_LOOKUP") || atoi(getenv("G9_LOOKUP")) != 0;
        if (mtp_d_ > 0 && lk_on && lookup_strip_level() > 0 && (mc_.qwen.qwen4 || !mc_.qwen.moe)) {   // in this thread, before the queue: the engine never waits for it
            const auto ta = clk::now();
            if (lookup_trail_on()) j->alt.extend(lookup_strip(*tx, T)); else j->alt.tok = lookup_strip(*tx, T);   // off: no index
            if (getenv("G9_LOOKUP_LOG"))
                fprintf(stderr, "g9-server: lookup: %zu tokens of numbered lines without their numbers (%.1f ms)\n", j->alt.tok.size(),
                        std::chrono::duration<double, std::milli>(clk::now() - ta).count());
        }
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
    bool budget_ = false;
    bool pipe_mtp_ = false;                       // G9_PIPE_MTP: two groups in flight with drafts (layer split)
    struct Slot {
        g9cache::Scope scope;
        std::vector<int32_t> cur;                 // the tokens the slot's state holds (its n_past)
        std::unique_ptr<CheckpointStore> ck;
        std::set<int> grid;                       // lengths of the checkpoints G9_TOOL_CHECKPOINT=2 took
        std::shared_ptr<Job> job;                 // the request it runs, or none
        uint64_t used = 0;                        // last use (least recently used goes first)
        bool aside = false;                       // it holds a completion (/v1/completions), not a chat
        // the request's decoding state
        int mode = 0;                             // 0 plain sampling, 1 greedy MTP, 2 sampled MTP
        bool ready = false, reading = false;      // prompt read: decoding; its prefill is running
        size_t need = 0; int skips = 0;           // tokens left to read (estimate); times another prefill went first
        size_t over = 0;                          // tokens read ahead of this prompt since its reading began (read_order.h)
        bool dirty = false;                       // a read did not finish: the state is past cur, so the next read rewinds
        size_t kept = 0;                          // G9_READ_KEEP: the prefix a read stopped by its client kept (a checkpoint), 0: none
        bool bl_ok = false;                       // ph / pt complete: MTP can go on
        DevBuf hb;                                // HBC rows: the h of pt's pairs once the model's buffer is reused
        bool in_model = false;                    // ph points into the model's h_n rows (until another call)
        double mt_ms[2] = {0, 0}, mt_tok[2] = {0, 0}; int mt_n[2] = {0, 0};   // MTP cycles (alone, beside the reader): running mean time and tokens, cycles timed
        size_t mtp_n = 0;                         // leading tokens of cur whose MTP state (MTP KV, pending h) is current
        size_t prompt_n = 0;                      // the length of the prompt the slot read last (cur past it: its reply)
        bool done = false;
        int32_t y = -1;                           // the last token emitted, not yet fed
        const float * ph = nullptr;               // MTP: the hidden state the next draft starts from
        std::vector<int32_t> pt;                  // MTP: tokens since ph (pair i: row i of ph, pt[i]); the last is y
        DraftSwitch sw; bool in_sw = false, dfl_now = false;   // which drafter, per cycle; settle: the drafts are DFlash2's
        DflCtl dc;                                // DFlash2: drafts to verify
        bool keep_pairs = false;                  // settle: append the cycle's pairs to hb
        std::vector<int32_t> px;                  // G9_PNXT_A=2: the next verify's tokens, its far half under way
        bool px_sure = false;                     // S.px's last draft leads by the draft gap
        double px_r[2] = {0.5, 0.5};              // share of right guesses in this reply (last draft unsure, sure)
        int32_t px_g = -1; int px_k = 0;          // this cycle's guess (-1: none past the gap) and its px_r
        bool lk_run = false;                      // the last cycle took a long lookup's drafts, all of them
        SpecCtl ctl;                              // MTP: depth and lookup drafts (spec_ctl.h)
        LookupIndex ix;                           // cur's tokens, for the long lookups
        LookupTrail trail;                        // Qwen4: the copy this reply is making
        mutable SuffixIndex sfx, alt_sfx;         // O(1) incremental suffix indices over cur and job->alt (suffix_ctl.h)
        CopyCtl::Reply copy;                      // dense models: this reply's copied stretches
        std::unique_ptr<Sampler> smp;
        int max_new = 0;
        size_t maxstop = 0;
        clk::time_point t1;
    };

    void publish(Job & j, const std::string & t, bool fin) {
        { std::lock_guard<std::mutex> lk(j.mu); if (fin) j.fin = true; else { j.text = t; j.fresh = true; } }
        j.cv.notify_one();
    }

    // emit token t for slot S; false: the request is done. row: the logits t was picked from (device), for logprobs
    bool emit(Slot & S, int32_t t, const float * row = nullptr) {
        Job & j = *S.job;
        GenOut & out = j.out;
        if (S.done) return false;
        if (j.cancel || j.gone()) { j.cancel = true; out.finish = "cancelled"; S.done = true; return false; }
        if (tx->is_eog(t) || j.r.fim.stops(t)) { out.finish = "stop"; S.done = true; return false; }
        if (row && j.r.logprobs >= 0) {   // only when the request asks: the row to the host, then its log-softmax
            std::vector<float> lg(m_->n_vocab());
            m_->row_to_host(row, lg.data());
            out.lps.push_back(token_logprob(lg.data(), (int) lg.size(), t, j.r.logprobs));
        }
        const size_t before_piece = out.text.size();
        out.text += tx->piece(t, std::binary_search(j.r.keep.begin(), j.r.keep.end(), t));
        ++out.n_gen;
        const int lsi = (int) (&S - S_.data());
        if (lsi >= 0 && lsi < (int) S_.size()) live_[lsi].n_decoded.store(out.n_gen, std::memory_order_relaxed);
        if (trim_new_stop(out.text, before_piece, j.r.stop, out.stop_word)) {
            out.finish = "stop"; S.done = true; return false;
        }
        if (out.n_gen >= S.max_new) { out.finish = "length"; S.done = true; }
        if (j.think_budget > 0) {
            j.ids.push_back(t);
            if (t == j.r.think_end) j.in_think = false;
            else if (t == j.r.think_start) j.in_think = true;
            else if (j.in_think) ++j.n_think;
            if (!S.done && j.in_think && j.n_think >= j.think_budget && utf8_ok(out.text) == out.text.size()) { j.wrap = true; S.done = true; }
        }
        // hold back a possible stop-string start and an unfinished UTF-8 character
        const size_t safe = j.r.whole ? 0 : utf8_ok(out.text.substr(0, out.text.size() - std::min(out.text.size(), S.maxstop ? S.maxstop - 1 : 0)));
        publish(j, out.text.substr(0, safe), false);
        return !S.done;
    }

    // the thinking reached its budget: the reply so far and a closing sentence with </think> join the prompt, and the job goes
    // back to the front of the queue; its slot holds all but the last token, so it answers at once. false: no room left
    bool wrap_think(int s) {
        Slot & S = S_[s];
        std::shared_ptr<Job> jp = S.job;
        Job & j = *jp;
        GenOut & o = j.out;
        j.wrap = false; j.think_budget = 0;
        std::vector<int32_t> w = tx->tokenize("\n\n" + j.r.think_msg + "\n", false, false);
        for (int32_t t : tx->tokenize("</think>\n\n", false, true)) w.push_back(t);
        if (S.max_new - o.n_gen - (int) w.size() < 1 || (int) (j.T.size() + j.ids.size() + w.size()) + 9 > n_ctx_) return false;
        fprintf(stderr, "g9-server: slot %d: thinking closed at %d tokens, %d left for the answer\n", s, j.n_think, S.max_new - o.n_gen - (int) w.size());
        j.n_prompt0 = o.n_prompt; j.n_reused0 = o.n_reused; j.t_prompt0 = o.t_prompt;
        j.t_gen0 = std::chrono::duration<double>(clk::now() - S.t1).count();
        for (int32_t t : w) o.text += tx->piece(t, std::binary_search(j.r.keep.begin(), j.r.keep.end(), t));
        o.n_gen += (int) w.size();
        j.gen0 = o.n_gen;
        for (int32_t t : w) S.smp->accept(t);
        j.resume_sampler = std::move(S.smp);
        S.job.reset();
        S.used = ++tick_;
        std::lock_guard<std::mutex> lk(qm_);
        j.T.insert(j.T.end(), j.ids.begin(), j.ids.end());
        j.T.insert(j.T.end(), w.begin(), w.end());
        q_.push_front(jp);
        return true;
    }

    void finish(int s) {
        Slot & S = S_[s];
        if (S.job->wrap) { if (wrap_think(s)) return; S.job->out.finish = "length"; }
        Job & j = *S.job;
        j.out.t_gen = j.t_gen0 + std::chrono::duration<double>(clk::now() - S.t1).count();
        const GenOut & o = j.out;
        const double wait = std::max(0.0, std::chrono::duration<double>(S.t1 - j.t_in).count() - o.t_prompt - j.t_gen0);
        if (px_ov && px_a_.cycles) fprintf(stderr, "g9-server: px-a: slot %d cycles %ld nod %ld err %ld gated %ld launch %ld hit %ld miss %ld f %.3f r %.3f gap %.1f cold %ld cold_hit %ld need %.2f (totals since start)\n",
                             s, px_a_.cycles, px_a_.nod, px_a_.err, px_a_.gated, px_a_.launch, px_a_.hit, px_a_.miss,
                             px_a_.cycles ? (double) px_a_.launch / (double) px_a_.cycles : 0.0,
                             px_a_.launch ? (double) px_a_.hit / (double) px_a_.launch : 0.0, px_a_gap,
                             px_a_.cold, px_a_.cold_hit, px_a_need);
        fprintf(stderr, "g9-server: slot %d: waited %.2f s, read %.2f s, wrote %.2f s: prompt %d (%d reused), %d generated (%s), %.1f tok/s, %s%s",
                s, wait, o.t_prompt, o.t_gen, o.n_prompt, o.n_reused, o.n_gen, o.finish.c_str(), o.t_gen > 0 ? o.n_gen / o.t_gen : 0.0,
                S.mode == 0 ? "plain" : S.mode == 1 ? "greedy" : "sampled", S.mode && !o.cycles ? " (MTP off: shared)" : "");
        if (o.cycles) fprintf(stderr, ", %d MTP cycles (%.2f drafts accepted a cycle)", o.cycles, (double) o.accepted / o.cycles);
        if (prof_ && pf_steps_) fprintf(stderr, "; engine since last: %d plain steps (mean width %.2f), decode %.1f ms, pick %.1f ms, emit %.1f ms a step",
                                        pf_steps_, (double) pf_cols_ / pf_steps_, pf_dec_ / pf_steps_, pf_pick_ / pf_steps_, pf_emit_ / pf_steps_);
        fprintf(stderr, "\n");
        pf_steps_ = pf_cols_ = 0; pf_dec_ = pf_pick_ = pf_emit_ = 0;
        publish(j, "", true);
        if (s >= 0 && s < (int) S_.size()) {
            live_[s].n_prompt_cache.store(S.scope ? 0 : (int) S.cur.size(), std::memory_order_relaxed);
            live_[s].processing.store(false, std::memory_order_release);
        }
        S.job.reset();
        S.smp.reset();
        S.used = ++tick_;
    }

    // t if the grammar allows it, else the sampler's pick among the allowed tokens
    int32_t constrain(Slot & S, int32_t t, const float * row) {
        if (S.smp->allowed(t) || S.smp->release_if_cut(t)) return t;
        std::vector<float> lg(m_->n_vocab());
        m_->row_to_host(row, lg.data());
        return S.smp->sample_allowed(lg.data(), t);
    }
    // G9_PEN_MTP (default 1): requests with penalties take MTP drafts, checked by the sampler's own draws (mode 2), and
    // read the top logits of a row when they are enough (Sampler::sample_top). 0: plain decode on full rows, as before
    static bool pen_mtp() { static const bool on = !getenv("G9_PEN_MTP") || strcmp(getenv("G9_PEN_MTP"), "0") != 0; return on; }
    // what the sampler reads of rows L[0 .. rows) before it draws: each row's top K (0: the whole row), and the logits its
    // penalties can raise (xi: the window's tokens and the drafts d before the last row)
    struct Top { int K = 0; std::vector<int32_t> ki, xi; std::vector<float> kv; const float * xv = nullptr; };
    Top top_rows(Slot & S, const float * L, int rows, const int32_t * d) {
        Top t;
        const int V = m_->n_vocab(), K = pen_mtp() ? S.smp->topk_try(rows) : S.smp->topk_needed();
        if (!K || !S.smp->pen_ids(d, rows - 1, Qwen35::GATHER, t.xi)) return t;
        t.ki.resize((size_t) rows * K); t.kv.resize((size_t) rows * K);   // before the gather, which reads its ids later
        if (!t.xi.empty() && !(t.xv = m_->gather_rows(L, V, rows, t.xi.data(), (int) t.xi.size()))) return t;
        m_->topk_rows(L, V, rows, K, t.ki.data(), t.kv.data());
        t.K = K;
        return t;
    }
    int32_t draw(Slot & S, const Top & t, int r, const float * row) {   // the sampler's token for row r
        const size_t K = t.K, n = t.xi.size();
        int32_t tok;
        if (K && S.smp->sample_top(&t.ki[r * K], &t.kv[r * K], t.K, t.xi.data(), t.xv + r * n, (int) n, tok)) return tok;
        std::vector<float> lg(m_->n_vocab());
        m_->row_to_host(row, lg.data());
        return S.smp->sample(lg.data());
    }
    // the next token from logits row `row` (device) for a slot decoding plainly
    int32_t pick(Slot & S, const float * row) {
        Qwen35 & m = *m_;
        if (S.mode == 1) { int32_t y; float v; m.topk_rows(row, 0, 1, 1, &y, &v); y = constrain(S, y, row); S.smp->accept(y); return y; }   // greedy, as the MTP verify
        int32_t t = draw(S, top_rows(S, row, 1, nullptr), 0, row);
        t = constrain(S, t, row);
        S.smp->accept(t);
        return t;
    }

    // a request on slot s: prefix reuse / checkpoint, prefill, the first token
    void start(int s) { first(s, read(s, *m_)); }
    // the prefix reuse and the prefill on m (*m_, or the reader while the slot is lent to it); returns the logits row of the
    // last token, its stream idle
    const float * read(int s, Qwen35 & m) {
        const bool own_m = &m == m_.get();
        Slot & S = S_[s];
        Job & j = *S.job;
        GenOut & out = j.out;
        const std::vector<int32_t> & T = j.T;
        const int N = (int) T.size();
        out.n_prompt = N;
        gone_check(s);   // before anything of the slot changes
        S.kept = 0;
        S.max_new = j.gen0 + std::min(j.r.max_tokens - j.gen0, room_left(n_ctx_, N));
        if (j.gen0) out.n_prompt = j.n_prompt0;
        else if (j.r.think_room && j.r.think_end >= 0 && j.r.logprobs < 0) {
            // Reserve half of short replies for closing and answering. Leave tiny caps alone.
            j.think_budget = S.max_new >= 128 ? S.max_new - std::min(std::max(512, S.max_new / 4), S.max_new / 2) : 0;
            if (j.r.think_max > 0) j.think_budget = j.think_budget ? std::min(j.think_budget, j.r.think_max) : j.r.think_max;
            j.in_think = j.r.think_open; j.n_think = 0; j.ids.clear();
        }
        S.maxstop = 0;
        for (auto & x : j.r.stop) S.maxstop = std::max(S.maxstop, x.size());
        S.done = false;
        if (own_m) m.use_slot(s);
        const hipStream_t st = m.stream();
        const int E = mc_.qwen.n_embd, NM = Qwen35::NMAX;
        auto t0 = clk::now();
        if (own_m) stash();
        // ---- prefix reuse
        size_t L = 0;
        if (S.scope == j.r.scope) while (L < S.cur.size() && L < T.size() && S.cur[L] == T[L]) ++L;   // else another session's state
        if (getenv("G9_REUSE_LOG") && L < S.cur.size() && L > 0) {   // debug: where a new prompt leaves the slot's tokens
            auto dump = [&](const char * nm, const std::vector<int32_t> & v) {
                fprintf(stderr, "g9-server: slot %d: reuse %s:", s, nm);
                for (size_t i = L >= 6 ? L - 6 : 0; i < std::min(v.size(), L + 10); ++i) {
                    std::string pc = v[i] >= 0 ? tx->piece(v[i], true) : std::string("<img>");
                    for (auto & ch : pc) if (ch == '\n') ch = '~';
                    fprintf(stderr, "%s%d:'%s'", i == L ? " || " : " | ", v[i], pc.c_str());
                }
                fprintf(stderr, "\n");
            };
            fprintf(stderr, "g9-server: slot %d: reuse: prompt %d, slot holds %zu (last prompt %zu), same for %zu\n", s, N, S.cur.size(), S.prompt_n, L);
            dump("slot", S.cur); dump("new ", T);
        }
        if (sched_ && S.bl_ok && !S.pt.empty() && m.n_past() == (int) S.cur.size() && ((L == S.cur.size() && L < (size_t) N) || (arch_ && !S.scope))) {
            feed_pairs(s, 1, &m);   // the MTP head catches up with the reply; the h of the last token fed waits in hpend
            G9_CK(hipMemcpyAsync(m.hpend(), S.ph, (size_t) m.h_width() * 4, hipMemcpyDeviceToDevice, st));
            S.mtp_n = S.cur.size();
        }
        S.bl_ok = false; S.in_model = false; S.pt.clear();
        // chat resume: the request leaves the slot's conversation, whose rows past L are about to be rewritten
        std::unique_lock<std::mutex> al(arch_mu_, std::defer_lock);   // the reader and the decoding side share the archive
        if (arch_ && (!S.scope || !j.r.scope)) al.lock();
        // G9_ARCH_TAIL=0 (default 1 = skip): a prompt that keeps all of the slot's last prompt and leaves it only in the
        // reply the slot wrote (an agent's next turn whose history re-tokenizes the reply differently) does not archive the
        // conversation: what it would keep past this prompt is that one reply, which the client has just replaced, and the
        // copy of every KV row to host RAM (0.2-1.9 s at 50-120K tokens) sat before the first token. A later conversation
        // on this slot still archives this one, as before.
        static const bool arch_tail = !getenv("G9_ARCH_TAIL") || atoi(getenv("G9_ARCH_TAIL")) != 0;
        const bool tail_only = arch_tail && S.scope == j.r.scope && S.prompt_n > 0 && L + 1 >= S.prompt_n && L < S.cur.size();
        if (arch_ && !S.scope && L < S.cur.size() && !tail_only) archive(s, S, L, m);
        g9cache::assign(S, j.r.scope);   // another session's: all of it goes. A request that left before this changed nothing
        // restore a checkpoint when the state went past the shared prefix, covers all of T, is stale after an error, or
        // (MTP) the slot decoded plainly past mtp_n: its MTP KV has no rows for those tokens, so prefill them again
        const bool mtp_stale = mtp_d_ > 0 && L > S.mtp_n;
        // nothing shared: always from a cleared state. A read that failed inside its first chunk left the layers it reached
        // updated while n_past was still 0, the same as an empty slot
        const bool rewind = S.dirty || L == 0 || L < S.cur.size() || L >= (size_t) N || m.n_past() != (int) S.cur.size() || mtp_stale;
        std::vector<int32_t> pre;
        if (rewind) pre.assign(T.begin(), T.begin() + std::min<size_t>(mtp_stale ? std::min(L, S.mtp_n) : L, N - 1));
        // chat resume: a kept conversation that covers more of T than this slot can give
        bool resumed = false;
        if ((arch_ || base_) && !S.scope && j.r.imgs.empty()) {
            ConvArchive::Ref ref;
            size_t ak = arch_ ? arch_->find(T, (size_t) N - 1, ref) : 0;
            std::vector<StateRegion> rows;
            const size_t have = rewind ? S.ck->longest(pre) : L, nb = base_ ? base_->find(T, (size_t) N - 1) : 0;   // nb: a base prompt
            const auto ta = clk::now();
            BaseCache::From bf = BaseCache::From::none;
            if (nb > have && nb > ak && !(rows = m.seq_regions((int) nb)).empty()) bf = base_->load(T, nb, rows, m.state_regions(), st);
            if (bf != BaseCache::From::none) ak = nb;
            if (bf != BaseCache::From::none || (ak > have && !(rows = m.seq_regions((int) ak)).empty())) {
                if (bf == BaseCache::From::none) arch_->load(ref, rows, m.state_regions(), st);
                m.set_n_past((int) ak);
                m.restore_checkpoint_prefix(T.data(), (int) ak);
                m.seq_restored((int) ak);   // text rows: position offset 0, also in the pool positions of a slot that read an image
                S.ck->clear();   // the slot's checkpoints were taken over the rows just replaced
                S.grid.clear();
                m.prepare_checkpoint();
                S.ck->save(std::vector<int32_t>(T.begin(), T.begin() + ak), st);
                S.cur.assign(T.begin(), T.begin() + ak);
                S.mtp_n = mtp_d_ > 0 ? ak : 0;
                L = ak;
                resumed = true;
                fprintf(stderr, "g9-server: slot %d: chat resume: %zu tokens restored from %s in %.1f ms\n",
                        s, ak, bf == BaseCache::From::none ? "host RAM" : base_from(bf), std::chrono::duration<double, std::milli>(clk::now() - ta).count());
            }
        }
        if (al.owns_lock()) al.unlock();
        if (!resumed && rewind) {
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
        out.n_reused = j.gen0 ? j.n_reused0 : (int) L;
        if (S.scope || ckpt_drop_past()) S.ck->drop_after(L);   // after archive() took what chat resume keeps of them
        S.dirty = true;   // until the prompt is read
        auto & ls = live_[s];
        ls.id_task.store(g_live_seq_.fetch_add(1, std::memory_order_relaxed) + 1, std::memory_order_relaxed);
        ls.n_prompt_tokens.store(N, std::memory_order_relaxed);
        ls.n_prompt_cache.store((int) L, std::memory_order_relaxed);
        ls.n_prompt_processed.store(0, std::memory_order_relaxed);
        ls.n_decoded.store(0, std::memory_order_relaxed);
        ls.max_tokens.store(S.max_new, std::memory_order_relaxed);
        ls.processing.store(true, std::memory_order_release);
        // ---- prefill T[L..N): forward_n chunks (+ MTP pairs); checkpoint after N - 1 tokens
        int nl = 0;
        auto mark_pf = [&](int pos) {
            ls.n_prompt_processed.store(std::max(0, pos - (int) L), std::memory_order_relaxed);
        };
        // G9_TOOL_CHECKPOINT=2: the chunks end at fixed places, so the state kept at one of them is a full read's, bit for bit
        const bool grid = j.r.tool_grid && j.r.tool_prefix > 0 && j.r.imgs.empty() && !j.r.sys_end && !edit_checkpoint && m.can_capture() &&
                          m.pchunk() > 0 && !getenv("G9_PREFILL_N");
        const int PC = std::max(1, m.pchunk());
        S.grid.erase(L == 0 ? S.grid.begin() : S.grid.upper_bound((int) L), S.grid.end());   // those past L go with the rows this read replaces
        const bool clean = grid && (L == 0 || S.grid.count((int) L));   // everything read so far was cut that way
        auto feed_text = [&](int a, int e) {
            if (m.pchunk() > 0 && (e - a > NM || (grid && a > 0 && a % PC == 0 && e - a > 1)) && !getenv("G9_PREFILL_N")) {   // GEMM prefill
                if (grid) m.grid_next();
                m.prefill(&T[a], e - a, mtp_d_ > 0);
                if (!own_m) m.set_cus(rd_cus_);   // back on st
                mark_pf(e);
                return;
            }
            while (a < e) {
                // Unlike GEMM prefill, this loop does not call the chunk-boundary yield hook.
                // Both cards have finished the preceding forward, commit and MTP calls.
                if (m.rsplit() || (m.tsplit() && Qwen35::ts_cancel())) gone_edge(s, m);
                const int n = std::min(NM, e - a);
                m.forward_n(&T[a], n);
                m.commit(n);
                if (mtp_d_ > 0) {
                    const int HW = m.h_width();   // qwen4exp: the hc-wide residual
                    G9_CK(hipMemcpyAsync(m.hcat(), m.hpend(), HW * 4, hipMemcpyDeviceToDevice, st));
                    if (n > 1) G9_CK(hipMemcpyAsync(m.hcat() + HW, m.h_n(0), (size_t) (n - 1) * HW * 4, hipMemcpyDeviceToDevice, st));
                    G9_CK(hipMemcpyAsync(m.hpend(), m.h_n(n - 1), HW * 4, hipMemcpyDeviceToDevice, st));
                    m.mtp_fill(m.hcat(), &T[a], n, a);
                }
                nl = n; a += n;
                mark_pf(a);
            }
        };
        auto feed = [&](int a, int e) {   // T[a, e): text runs and whole images
            for (auto & im : j.r.imgs) {
                const int b = im.at, z = im.at + im.nx * im.ny;
                if (z <= a || b >= e) continue;
                if (b < a || z > e) throw std::runtime_error("internal: a prefill range cuts an image");
                if (a < b) feed_text(a, b);
                m.prefill_embd(im.embd->data(), im.nx, im.ny, mtp_d_ > 0);
                if (!own_m) m.set_cus(rd_cus_);
                nl = 1;
                a = z;
                mark_pf(a);
            }
            if (a < e) feed_text(a, e);
        };
        // the tool prompt's own checkpoint (tool_prefix): taken while the range is read in its usual chunks, so the reply keeps every
        // bit. A range short enough for decode steps is simply cut there, which changes nothing either.
        const int tool_at = !j.r.tool_grid ? j.r.tool_prefix : clean ? j.r.tool_prefix / PC * PC : 0;
        const int tool_cut = j.r.imgs.empty() && !j.r.sys_end && !edit_checkpoint && tool_at > (int) L && tool_at < N - 1 ? tool_at : 0;
        const bool tool_short = tool_cut && !grid && N - 1 - (int) L < m.prefill_min();
        const int sys_cut = !j.r.imgs.empty() ? 0 : j.r.sys_end ? j.r.sys_end : tool_short ? tool_cut : 0;
        if (tool_cut && !tool_short && m.can_capture()) {
            S.ck->drop_after(L);
            bool host = false;
            void * room = S.ck->reserve({T.begin(), T.begin() + tool_cut}, st, host);
            struct Cap {   // a read that stops half-way leaves no checkpoint of a state that was never written
                Qwen35 & m; CheckpointStore & ck; size_t from; bool on, ok = false;
                ~Cap() { if (on && !(m.capture_end() && ok)) ck.drop_after(from); }
            } cap{m, *S.ck, L, room != nullptr};
            if (room) m.capture_state(tool_cut, room, host);
            feed((int) L, N - 1);
            cap.ok = true;
            if (grid && room) S.grid.insert(tool_cut);
        }
        S.grid.erase(N - 1);   // the usual end checkpoint, saved below: not cut at a fixed place
        if (tool_cut && !tool_short && m.can_capture()) {
            m.prepare_checkpoint();
            S.ck->save(std::vector<int32_t>(T.begin(), T.end() - 1), st);
        } else if (edit_checkpoint || sys_cut > (int) L)
            S.ck->prefill(T, (int) L, st, feed, [&] { m.prepare_checkpoint(); }, {}, sys_cut, edit_checkpoint);
        else if ((int) L < N - 1) {
            feed((int) L, N - 1);
            m.prepare_checkpoint();
            S.ck->save(std::vector<int32_t>(T.begin(), T.end() - 1), st);
        }
        feed(N - 1, N);
        S.cur = T;
        // A new request may replace an interior span while retaining all three sampled tokens.
        if (S.sfx.indexed) S.sfx.reset();
        if (S.alt_sfx.indexed) S.alt_sfx.reset();
        S.prompt_n = T.size();
        S.mtp_n = mtp_d_ > 0 ? T.size() : 0;
        S.dirty = false;
        const float * row = m.logits_n(nl - 1);
        G9_CK(hipStreamSynchronize(st));   // the stream is non-blocking: the prefill is done here, not just queued (prompt ms / decode tok/s)
        mark_pf(N);
        S.t1 = clk::now();
        out.t_prompt = j.t_prompt0 + std::chrono::duration<double>(S.t1 - t0).count();
        return row;
    }
    // ---- the first token, from its logits row
    void first(int s, const float * row) {
        Slot & S = S_[s];
        Job & j = *S.job;
        const std::vector<int32_t> & T = j.T;
        Qwen35 & m = *m_;
        m.use_slot(s);
        if (base_ && !S.scope && j.r.imgs.empty() && j.r.sys_end > 0) {   // its rows are the slot's: before the reply, the only time this prompt is new
            try { keep_base_prompt(*base_, "base cache", *S.ck, T, j.r.sys_end, [&](int n) { return m.seq_regions(n); }, m.stream()); }
            catch (const std::exception & e) { fprintf(stderr, "g9-server: base prompt not kept: %s\n", e.what()); }
        }
        // mode 1 takes the largest logit without the sampler, so a greedy request with penalties goes through mode 2
        const bool pen = j.r.sp.penalties();
        S.mode = mtp_d_ <= 0 || (pen && !pen_mtp()) ? 0 : j.r.sp.temp <= 0.f && !pen ? 1 : !getenv("G9_NO_SMTP") ? 2 : 0;
        if (j.resume_sampler) S.smp = std::move(j.resume_sampler);
        else {
            S.smp = std::make_unique<Sampler>(j.r.sp, m.n_vocab());
            if (j.r.grammar) S.smp->set_tool_grammar(*tx, *j.r.grammar);
        }
        S.bl_ok = mtp_d_ > 0;
        S.ctl = SpecCtl();
        S.px.clear();
        S.px_r[0] = S.px_r[1] = 0.5; S.px_g = -1;
        S.copy = CopyCtl::Reply();
        S.trail = LookupTrail();
        if (S.bl_ok && lookup_trail_on()) S.ix.sync(S.cur);
        S.lk_run = false;
        if (getenv("G9_DFLASH_LOG") && S.sw.n[0] + S.sw.n[1])   // the slot's last reply
            fprintf(stderr, "g9-server: drafts: mtp %ld cycles %.0f tok/s, dflash2 %ld cycles %.0f tok/s, %ld switches\n", S.sw.n[0], 1e3 * S.sw.rate(0), S.sw.n[1], 1e3 * S.sw.rate(1), S.sw.n_sw);
        S.sw = DraftSwitch();
        if (getenv("G9_LOOKUP_LOG")) for (int b = 0; b < LookupCtl::NB; ++b)
            fprintf(stderr, "g9-server: lookup, match length %d: head %ld cycles %.0f tok/s, lookup %ld cycles %.0f tok/s\n", b,
                    lkc_.arm[b][0].n, 1e3 * lkc_.arm[b][0].rate(), lkc_.arm[b][1].n, 1e3 * lkc_.arm[b][1].rate());
        S.ctl.init(mtp_d_, m.cfg().qwen4 && spec_on, draft_vocab);
        S.ctl.toks(T.begin(), T.end());
        if (FILE * f = spec_trace()) {
            fprintf(f, "T"); for (int32_t t : T) fprintf(f, " %d", t);
            fprintf(f, "\nA"); for (int32_t t : j.alt.tok) fprintf(f, " %d", t);
            fputc('\n', f);
        }
        S.ph = m.hpend();
        const int32_t y = pick(S, row);
        S.pt.assign(1, y);
        S.y = y;
        emit(S, y, row);
    }

    // chat resume: slot s's conversation past `keep` tokens is about to be rewritten. Its checkpoints past keep +
    // chat_resume_min - 1 that the slot's KV rows still back (a prefix of cur; with MTP, of the rows its MTP KV holds) go
    // to host RAM with rows [0, the longest). Not after an error (the state may not hold cur) or with image rows.
    void archive(int s, Slot & S, size_t keep, Qwen35 & m) {
        if (m.n_past() != (int) S.cur.size()) return;
        const size_t lim = mtp_d_ > 0 ? std::min(S.cur.size(), S.mtp_n) : S.cur.size();
        std::vector<ConvArchive::Point> pts;
        size_t n = 0;
        S.ck->each_prefix_of(S.cur, keep + (size_t) std::max(1, chat_resume_min) - 1, lim,
                             [&](size_t k, const void * p, bool host) { pts.push_back({k, p, host}); n = std::max(n, k); });
        // the live state too when it is past the last checkpoint (MTP: only while its MTP state is current): a next prompt
        // that repeats the reply (tool-call turns keep it) resumes where the slot stopped, as the slot itself would
        if (lim == S.cur.size() && n < lim && lim >= keep + (size_t) std::max(1, chat_resume_min)) {
            m.prepare_checkpoint();
            pts.push_back({lim, nullptr, false});
            n = lim;
        }
        if (pts.empty() || std::any_of(S.cur.begin(), S.cur.begin() + n, [](int32_t t) { return t < 0; })) return;
        const auto rows = m.seq_regions((int) n);
        if (rows.empty()) return;
        const auto ta = clk::now();
        const bool ok = arch_->put(S.cur, rows, pts, m.stream(), m.state_regions());
        fprintf(stderr, "g9-server: slot %d: chat resume: %s %zu tokens (%zu checkpoint%s) in %.1f ms; %zu kept, %.0f MB\n",
                s, ok ? "kept" : "could not keep", n, pts.size(), pts.size() == 1 ? "" : "s",
                std::chrono::duration<double, std::milli>(clk::now() - ta).count(), arch_->entries(), arch_->bytes_used() / 1048576.0);
    }

    // the long lookup of slot S's tokens then y (nh of them), in those tokens or in the request's numbered lines without
    // their numbers (Job::alt, lookup_strip): Qwen4's follows its copies (LookupTrail), a dense model's takes the longest match
    int lk_find(Slot & S, int nh, int32_t * out, int nmax, int & c, SuffixIndex::Match * meta = nullptr) const {
        auto h = [&](int i) { return i < nh - 1 ? S.cur[i] : S.y; };
        static const bool use_sfx = getenv("G9_SUFFIX") && !strcmp(getenv("G9_SUFFIX"), "1");
        if (!use_sfx) {
            if (!lookup_trail_on()) {   // 2.2.2's: a scan, and nothing kept of a copy that broke
                const int len = LookupCtl::find(h, nh, out, nmax, c);
                const std::vector<int32_t> & a = S.job->alt.tok;
                if (a.empty() || len >= LookupCtl::CAP) return len;
                int32_t o2[Qwen35::NMAX];
                int c2 = 0;
                const int l2 = LookupCtl::find_in(a, h, nh, o2, std::min(nmax, (int) Qwen35::NMAX), c2);
                if (l2 <= len) return len;
                std::copy(o2, o2 + c2, out);
                c = c2;
                return l2;
            }
            S.ix.extend(S.cur);
            if (m_->cfg().qwen4) return S.trail.offer(S.ix, S.job->alt, h, nh, out, nmax, c);
            int at = -1;
            const int len = LookupCtl::find_ix(S.ix, true, h, nh, out, nmax, c, at);
            if (S.job->alt.tok.empty() || len >= LookupCtl::CAP) return len;
            int32_t o2[Qwen35::NMAX];
            int c2 = 0;
            const int l2 = LookupCtl::find_ix(S.job->alt, false, h, nh, o2, std::min(nmax, (int) Qwen35::NMAX), c2, at);
            if (l2 <= len) return len;
            std::copy(o2, o2 + c2, out);
            c = c2;
            return l2;
        }
        static const int smin = getenv("G9_SUFFIX_MIN") ? std::max(3, atoi(getenv("G9_SUFFIX_MIN"))) : 4;
        const bool img_stop = lookup_img_stop();
        S.sfx.sync(S.cur.data(), S.cur.size());
        SuffixIndex::Match m = S.sfx.find(S.cur.data(), S.cur.size(), h, nh, out, nmax, smin, img_stop, true);
        const std::vector<int32_t> & a = S.job->alt.tok;
        if (!a.empty() && m.len < SuffixIndex::CAP) {
            S.alt_sfx.sync(a.data(), a.size());
            int32_t o2[Qwen35::NMAX];
            SuffixIndex::Match m2 = S.alt_sfx.find(a.data(), a.size(), h, nh, o2, std::min(nmax, (int) Qwen35::NMAX), smin, img_stop, false);
            if (m2.len > m.len || (m2.len == m.len && m2.top_votes > m.top_votes)) {
                std::copy(o2, o2 + m2.c, out);
                m = m2;
            }
        }
        if (m.len > 0 && m.len < LookupCtl::MIN) {
            if (m.hits < 2 || m.top_votes * 4 < m.hits * 3) m = {};
            else m.c = std::min(m.c, m.len);
        }
        c = m.c;
        if (meta) *meta = m;
        return m.len;
    }
    // G9_PEN_DRAFT (default 1): with penalties, a draft is the better of the head's two best tokens once penalised by the reply
    // and the cycle's drafts before it. It only picks drafts: the reply is the same. 0: the head's best token
    static bool pen_drafts(const Slot & S) {
        if (!pen_mtp() || S.mode != 2 || !S.job->r.sp.penalties() || !S.job->r.sp.pen_last_n) return false;
        static const bool on = !getenv("G9_PEN_DRAFT") || strcmp(getenv("G9_PEN_DRAFT"), "0") != 0;
        return on;
    }
    // the candidates: the head's two best, and the tokens a penalty can raise
    bool pen_draft(const Slot & S, const float * lg, std::vector<int32_t> & d, int k, float gap) {
        const auto & p = S.job->r.sp;
        const int nv = m_->mtp_nlog();
        std::vector<int32_t> id;
        bool bound = S.smp->pen_ids(d.data(), k, Qwen35::GATHER, id);   // every token that can go up is here
        id.erase(std::remove_if(id.begin(), id.end(), [&](int32_t t) { return m_->mtp_index(t) < 0; }), id.end());
        std::vector<int32_t> at;   // their places in the row
        for (int32_t t : id) at.push_back(m_->mtp_index(t));
        const float * xv = id.empty() ? nullptr : m_->gather_rows(lg, 0, 1, at.data(), (int) at.size());
        int32_t t2[2]; float v2[2];
        m_->topk_rows(lg, 0, 1, nv == 1 ? 1 : 2, t2, v2, nv);
        d[k] = t2[0];
        if (nv == 1 || !std::isfinite(v2[0]) || !std::isfinite(v2[1])) return gap <= 0;
        if (!id.empty() && !xv) bound = false;
        std::vector<float> v;
        if (xv) v.assign(xv, xv + id.size()); else id.clear();
        for (int i = 0; i < 2; ++i) if (std::find(id.begin(), id.end(), t2[i]) == id.end()) { id.push_back(t2[i]); v.push_back(v2[i]); }
        float best = -INFINITY, runner = v2[1];   // no token left out is above the head's second
        for (size_t i = 0; i < id.size(); ++i) {
            const int n = S.smp->pen_count(id[i]) + (int) std::count(d.begin(), d.begin() + k, id[i]);
            float x = v[i];
            if (n) x = (x <= 0 ? x * p.rep_pen : x / p.rep_pen) - (float(n) * p.freq_pen + p.pres_pen);
            if (x > best || (x == best && id[i] < d[k])) { runner = std::max(runner, best); best = x; d[k] = id[i]; }
            else runner = std::max(runner, x);
        }
        return gap <= 0 || (bound && best - runner >= gap);
    }
    // G9_PNXT_A=2: the head has read up to d[D - 2]; drafts past d[D - 1] into S.px, the tokens of the next verify (none: no launch)
    // sure: d[D - 1] leads by the draft gap
    void px_chain(Slot & S, const std::vector<int32_t> & d, int D, bool sure) {
        Qwen35 & m = *m_;
        S.px.clear();
        S.px_g = -1;
        ++px_a_.cycles;
        float mg = 0;
        auto step = [&](int32_t t, int k) {
            const float * lx = m.mtp(m.mtp_h(), &t, 1, m.n_past() + D + k, true);
            int32_t t2[2]; float v2[2];
            m.topk_rows(lx, 0, 1, 2, t2, v2, m.mtp_nlog());
            mg = v2[0] - v2[1];
            return t2[0];
        };
        const int32_t g = step(d[D - 1], 0);
        if (mg < px_a_gap) { ++px_a_.gated; return; }
        S.px_g = g; S.px_k = sure;
        if (S.px_r[S.px_k] < px_a_need) { ++px_a_.cold; return; }
        static const bool lk_on = !getenv("G9_LOOKUP") || atoi(getenv("G9_LOOKUP")) != 0;
        if (lk_on) {   // a long lookup would have drafts of its own there: leave that cycle to it
            const size_t n0 = S.cur.size();
            const int32_t y0 = S.y;
            S.cur.push_back(y0); S.cur.insert(S.cur.end(), d.begin(), d.begin() + D); S.y = g;
            int32_t o[Qwen35::NMAX]; int c = 0;
            const int len = lk_find(S, (int) S.cur.size() + 1, o, Qwen35::NMAX - 1, c);
            S.cur.resize(n0); S.y = y0;
            if (len > 0 && c > 0) { ++px_a_.nod; return; }
        }
        S.px.push_back(g);
        const int lim = std::max(1, std::min(mtp_d_, S.ctl.mtp_depth()));
        for (int k = 1; k <= lim; ++k) {
            S.px.push_back(step(S.px.back(), k));
            if (mg < px_c_gap) break;
        }
        S.px_sure = mg >= mtp_gap;
        ++px_a_.launch;
    }
    bool px_can(const Slot & S, int D) {
        Qwen35 & m = *m_;
        return px_ov && S.ctl.ngk == 0 && !S.keep_pairs && m.n_past() + D + mtp_d_ + 4 < n_ctx_ && m.px_start();
    }
    // verify y, d[0 .. D), start the far half of the one after it (S.px) and settle
    void px_verify(int s, const std::vector<int32_t> & in, const std::vector<int32_t> & d, int D, int32_t md0, int ng) {
        Slot & S = S_[s];
        Qwen35 & m = *m_;
        m.forward_n(in.data(), D + 1);
        if (!S.px.empty()) m.spec_far(S.px.data(), (int) S.px.size());
        const long acc0 = S.job->out.accepted;
        settle(s, d, D, md0, ng, -1);
        if (S.px_g >= 0 && !S.done) {
            const bool ok = S.job->out.accepted - acc0 == D && S.y == S.px_g;
            S.px_r[S.px_k] += px_a_ema * ((ok ? 1.0 : 0.0) - S.px_r[S.px_k]);
            if (S.px.empty() && ok) ++px_a_.cold_hit;
        }
        S.px_g = -1;
        if (S.px.empty()) return;
        if (!S.done && m.far_ready(S.px.data(), (int) S.px.size())) ++px_a_.hit;
        else { ++px_a_.miss; S.px.clear(); }
    }
    // one MTP cycle for slot s (greedy: mode 1, sampled: mode 2), the only active slot
    void mtp_cycle(int s) {
        Slot & S = S_[s];
        if (!S.in_sw && m_->has_dflash() && (int) S.cur.size() + 10 < n_ctx_ && m_->dfl_ready(s)) {   // DraftSwitch picks the drafter
            struct R { bool & b; ~R() { b = false; } } r{S.in_sw};
            S.in_sw = true;
            const auto t0 = clk::now();
            const long a0 = S.job->out.accepted;
            if (S.sw.dflash()) dfl_cycle(s); else mtp_cycle(s);
            S.sw.seen((int) (S.job->out.accepted - a0) + 1, std::chrono::duration<double, std::milli>(clk::now() - t0).count());
            return;
        }
        Job & j = *S.job;
        GenOut & out = j.out;
        Qwen35 & m = *m_;
        m.use_slot(s);
        static const int LKMAX = getenv("G9_LOOKUP_MAX") ? std::min(Qwen35::NMAX - 1, atoi(getenv("G9_LOOKUP_MAX"))) : 4;
        const int Dmax = mtp_d_, NM = Qwen35::NMAX, V = m.n_vocab();
        if (m.n_past() + Dmax + 1 >= n_ctx_) { out.finish = "length"; S.done = true; return; }
        std::vector<int32_t> d(NM), in(NM), ys(NM), nd(NM);
        std::vector<float> vs(NM);
        // a lookup run (G9_LOOKUP_RUN, default on; Qwen4): after a cycle that took a long lookup's NMAX - 1 drafts and kept
        // all of them — or immediately on a high-confidence >=10-token suffix match when G9_SUFFIX_SKIP_MTP=1 — check
        // the copied drafts directly without running the MTP head; pairs wait in hb and feed_pairs catches the head up.
        static const bool lk_on = !getenv("G9_LOOKUP") || atoi(getenv("G9_LOOKUP")) != 0;
        static const bool lk_run_on = !getenv("G9_LOOKUP_RUN") || atoi(getenv("G9_LOOKUP_RUN")) != 0;
        static const bool skip_mtp_on = getenv("G9_SUFFIX") && !strcmp(getenv("G9_SUFFIX"), "1") && getenv("G9_SUFFIX_SKIP_MTP") && !strcmp(getenv("G9_SUFFIX_SKIP_MTP"), "1");
        const int nh = (int) S.cur.size() + 1;
        int lc = 0, pre_len = -1;
        SuffixIndex::Match sm{};
        const bool can_skip = lk_on && m.cfg().qwen4 && S.ctl.ngk == 0 &&
                              S.pt.size() + NM + 1 <= (size_t) HBC && m.rows_to_flush() > NM + 1;
        if (can_skip && ((lk_run_on && S.lk_run) || skip_mtp_on)) {
            const auto r0 = clk::now();
            pre_len = lk_find(S, nh, nd.data(), NM - 1, lc, &sm);
            const bool run_hit = lk_run_on && S.lk_run && pre_len >= LookupCtl::MIN && lc == NM - 1;
            const bool fast_hit = skip_mtp_on && pre_len >= 10 && lc == NM - 1 && sm.confident() &&
                                  lkc_.arm[LookupCtl::bucket(pre_len)][1].n >= 2 &&
                                  lkc_.arm[LookupCtl::bucket(pre_len)][1].rate() > lkc_.arm[LookupCtl::bucket(pre_len)][0].rate();
            if ((run_hit || fast_hit) && m.n_past() + lc + 1 < n_ctx_) {
                own(S);   // the pairs waiting so far to hb; this cycle's go after them
                std::copy(nd.begin(), nd.begin() + lc, d.begin());
                in[0] = S.y;
                for (int k = 0; k < lc; ++k) in[k + 1] = d[k];
                m.forward_n(in.data(), lc + 1);
                S.keep_pairs = true;
                struct R { bool & b; ~R() { b = false; } } r{S.keep_pairs};
                const long acc0 = out.accepted;
                settle(s, d, lc, -1, lc, -1);
                const int got = (int) (out.accepted - acc0);
                S.lk_run = got == lc;
                trace(S, lc, 9, lc, 0, std::chrono::duration<double, std::milli>(clk::now() - r0).count(), got, nullptr);
                lkc_.seen(LookupCtl::bucket(pre_len), true, got + 1, std::chrono::duration<double, std::milli>(clk::now() - r0).count());
                return;
            }
        }
        S.lk_run = false;
        if (px_ov && !S.px.empty()) {   // the last cycle's guess was right: the far card is at this verify already
            const std::vector<int32_t> v = std::move(S.px);
            S.px.clear();
            const int D = (int) v.size() - 1, np = (int) S.pt.size();
            const bool sure = S.px_sure;
            if (D >= 1 && v[0] == S.y && np <= NM && m.far_ready(v.data(), D + 1)) {
                std::copy(v.begin() + 1, v.end(), d.begin());
                if (px_can(S, D)) {   // the head reads the kept tokens' own h rows, then these drafts, and drafts on
                    m.mtp_vocab = S.ctl.draft_vocab();
                    m.mtp(S.ph, S.pt.data(), np, m.n_past() - np + 1, false);
                    for (int k = 0; k + 1 < D; ++k) m.mtp(m.mtp_h(), &d[k], 1, m.n_past() + 1 + k, false);
                    px_chain(S, d, D, sure);
                } else m.mtp(S.ph, S.pt.data(), np, m.n_past() - np + 1, false);
                const long acc0 = out.accepted;
                px_verify(s, v, d, D, d[0], 0);
                return;
            }
        }
        if ((int) S.pt.size() > NM) feed_pairs(s, NM);
        const int np = (int) S.pt.size();
        SpecCtl & ctl = S.ctl;
        // gap g (as g9-gen): adaptive depth, draft k + 1 only while draft k's top-1 logit leads its top-2 by >= g
        const float gap = mtp_gap;
        int32_t tk2[2]; float tv2[2], ld[Qwen35::NMAX] = {};   // ld: each head draft's lead
        const bool rerank = pen_drafts(S);
        m.mtp_short = !rerank;   // the re-ranking reads logits of tokens the shortlist may not hold
        auto draft = [&](const float * lg, int k) {
            if (rerank) return pen_draft(S, lg, d, k, gap);
            if (gap <= 0) { m.topk_rows(lg, 0, 1, 1, &d[k], &vs[0], m.mtp_nlog()); return true; }
            m.topk_rows(lg, 0, 1, 2, tk2, tv2, m.mtp_nlog()); d[k] = tk2[0];
            ld[k] = tv2[0] - tv2[1];
            return ld[k] >= gap;
        };
        // lookup drafts over cur then y (spec_ctl.h; G9_NGRAM): fixed tokens like the MTP head's, so the accept rules
        // below are unchanged (greedy: plain decode's text; sampled: draft k kept with p(draft), else a draw without it)
        int ng = ctl.lookup([&](int i) { return i < nh - 1 ? S.cur[i] : S.y; }, nh, nd.data(), LKMAX);
        const bool dense = !m.cfg().qwen4 && !m.cfg().moe;   // CopyCtl chooses
        int lb = -1;   // a long match (LookupCtl): its tokens, its length's bucket
        const auto lt0 = clk::now();
        if (lk_on && ng == 0 && ctl.ngk == 0 && (m.cfg().qwen4 || !m.cfg().moe)) {
            const int len = pre_len >= 0 ? pre_len : lk_find(S, nh, nd.data(), NM - 1, lc);
            if (len > 0 && lc > 0 && m.n_past() + lc + 1 < n_ctx_) lb = LookupCtl::bucket(len);
            if (dense) {
                S.copy.score([&](int i) { return i < nh - 1 ? S.cur[i] : S.y; }, nh);
                if (lb >= 0) S.copy.match(nd.data(), lc, nh);
            }
        }
        if (ng > 0 && m.n_past() + ng + 1 >= n_ctx_) ng = 0;
        const bool d0 = ng == 0 || ctl.mtp_first();
        m.ple_prefetch_tok(S.y);   // async NVMe O_DIRECT hint for S.y while GPU runs MTP draft
        m.mtp_vocab = ctl.draft_vocab();
        const float * lgd = nullptr;
        if (d0) lgd = m.mtp(S.ph, S.pt.data(), np, m.n_past() - np + 1, true);
        else m.mtp_fill(S.ph, S.pt.data(), np, m.n_past() - np + 1);   // lookup drafts only
        bool more = d0 ? draft(lgd, 0) : false;
        const int32_t md0 = d0 ? d[0] : -1;
        ng = ctl.take(ng, nd.data(), md0);
        if (lb >= 0 && nd[0] != md0) lb = -1;   // the head disagrees: no offer
        if (lb >= 0 && dense) ng = cpc_.pick(S.copy, lc, Dmax);
        else if (lb >= 0 && lkc_.pick(lb)) { ng = lc; S.lk_run = lc == NM - 1; }
        if (ng > 0) std::copy(nd.begin(), nd.begin() + ng, d.begin());
        int dd = ng > 0 ? ng : 1;
        for (int k = 1; ng == 0 && k < std::min(Dmax, ctl.mtp_depth()) && more; ++k, ++dd) {
            lgd = m.mtp(m.mtp_h(), &d[k - 1], 1, m.n_past() + k, true);
            more = draft(lgd, k);
        }
        const int D = dd;   // drafts this cycle
        const auto lt1 = clk::now();
        in[0] = S.y;
        for (int k = 0; k < D; ++k) in[k + 1] = d[k];
        const long acc0 = out.accepted;
        const bool ov = ng == 0 && d0 && px_can(S, D);
        if (ov) {   // the far half first, so the head can draft on meanwhile
            m.forward_far(in.data(), D + 1);
            px_chain(S, d, D, more);
            in.resize(D + 1);
            px_verify(s, in, d, D, md0, ng);
        } else m.forward_n(in.data(), D + 1);
        if (!ov) settle(s, d, D, md0, ng, -1);
        const double lms = std::chrono::duration<double, std::milli>(clk::now() - lt0).count();
        trace(S, ng, lb, D, std::chrono::duration<double, std::milli>(lt1 - lt0).count(), lms, (int) (out.accepted - acc0), ld);
        if (lb >= 0) lkc_.seen(lb, ng > 0, (int) (out.accepted - acc0) + 1, lms);   // dense: for the log only
        S.lk_run = S.lk_run && ng == NM - 1 && out.accepted - acc0 == D;
        if (dense && lk_on) cpc_.seen(ng > 0, D + 1, lms);
    }
    void trace(const Slot & S, int ng, int lb, int D, double dms, double ms, int got, const float * ld) {
        FILE * f = spec_trace();
        if (!f) return;
        fprintf(f, "C %d %d %d %d %.3f %.3f %d", (int) S.cur.size() - got - 1, ng, lb, D, dms, ms, got);
        for (int k = 0; ld && k < (ng > 0 ? 1 : D); ++k) fprintf(f, " %.2f", ld[k]);
        fprintf(f, " |");
        for (int k = got; k > 0; --k) fprintf(f, " %d", S.cur[S.cur.size() - k]);
        fprintf(f, " %d\n", S.y);
        fflush(f);
    }
    LookupCtl lkc_;   // lookup or head drafts, by measured rate, over all replies
    CopyCtl cpc_;     // the same choice on a dense model
    // one cycle on a DFlash2 block: the w of its 7 drafts that promise the most tokens a ms (dfl_ctl.h), or the lookup's
    // drafts when they start like the block and go further. The MTP pairs are kept for the head (as plain steps do).
    void dfl_cycle(int s) {
        Slot & S = S_[s];
        Qwen35 & m = *m_;
        constexpr int P = DflCtl::P;
        make_room({s}, P + 1);   // MTP pairs to the slot's own rows
        own(S);
        m.use_slot(s);
        const auto t0 = clk::now();
        m.ple_prefetch_tok(S.y);   // async NVMe O_DIRECT hint for S.y while GPU runs DFlash2 draft
        std::vector<int32_t> d(P + 1), nd(P + 1), in(P + 2);
        float conf[P];
        m.dfl_draft(&s, &S.y, 1, d.data(), conf, S.ctl.draft_vocab());
        const auto t1 = clk::now();
        int w = S.dc.pick(conf), ng = 0;
        const int nh = (int) S.cur.size() + 1;
        static const bool lk = !getenv("G9_DFLASH_LOOKUP") || atoi(getenv("G9_DFLASH_LOOKUP")) != 0;
        if (lk) {
            ng = S.ctl.lookup([&](int i) { return i < nh - 1 ? S.cur[i] : S.y; }, nh, nd.data(), P);
            ng = S.ctl.take(ng, nd.data(), d[0]);
            if (ng > w) { std::copy(nd.begin(), nd.begin() + ng, d.begin()); w = ng; } else ng = 0;
        }
        const int32_t d0 = d[0];
        in[0] = S.y;
        for (int k = 0; k < w; ++k) in[k + 1] = d[k];
        m.forward_n(in.data(), w + 1);
        S.keep_pairs = true;
        struct R { bool & b; ~R() { b = false; } } r{S.keep_pairs};
        const long acc0 = S.job->out.accepted;
        R by{S.dfl_now};
        S.dfl_now = true;
        settle(s, d, w, d0, ng, -1);
        const int a = (int) (S.job->out.accepted - acc0);
        auto ms = [](clk::time_point a, clk::time_point b) { return (float) std::chrono::duration<double, std::milli>(b - a).count(); };
        S.dc.time(w + 1, ms(t0, t1), ms(t1, clk::now()));
        if (!ng) S.dc.seen(conf, w, a);
    }
    // after the verify of y, d[0 .. D): how many drafts hold, the next token, the commit. col: verify_batch's first column
    // of the slot (-1: a forward_n)
    void settle(int s, const std::vector<int32_t> & d, int D, int32_t md0, int ng, int col, int *deferred = nullptr) {
        Slot & S = S_[s];
        GenOut & out = S.job->out;
        SpecCtl & ctl = S.ctl;
        Qwen35 & m = *m_;
        const int V = m.n_vocab(), c0 = std::max(0, col);
        std::vector<int32_t> ys(D + 1);
        std::vector<float> vs(D + 1);
        const float * const L0 = m.logits_n(c0);
        int a = 0;
        int32_t nxt = -1;
        if (S.mode == 1) {
            m.topk_rows(L0, V, D + 1, 1, ys.data(), vs.data());
            const float * L = L0;
            for (; a < D; ++a) {
                ys[a] = constrain(S, ys[a], L + (size_t) a * V);
                if (d[a] != ys[a]) break;
                S.smp->accept(d[a]);
            }
            nxt = a < D ? ys[a] : constrain(S, ys[D], L + (size_t) D * V);
            S.smp->accept(nxt);
        } else {   // sampled MTP: draft k kept only when it is the sampler's own draw at that index (as plain decode)
            const float * L = L0;
            const Top top = top_rows(S, L, D + 1, d.data());
            auto target = [&](int r) {
                const float * row = L + (size_t) r * V;
                return constrain(S, draw(S, top, r, row), row);
            };
            // emitted before the next column is drawn: wrap_think keeps this sampler, which must hold the reply's tokens only
            for (; a <= D; ++a) {
                nxt = target(a);
                S.smp->accept(nxt);
                if (!emit(S, nxt, L + (size_t) a * V) || a == D || nxt != d[a]) break;
            }
        }
        // emitted before the commit: when the reply ends inside this cycle, only the tokens before its last one are kept, as
        // plain decode leaves the slot. The next turn then continues from the same point whichever way the reply was made.
        const int acc = a;
        if (S.mode == 1) {
            for (int k = 0; k < acc; ++k) if (!emit(S, d[k], L0 + (size_t) k * V)) { a = k; nxt = d[k]; break; }
            if (!S.done) emit(S, nxt, L0 + (size_t) a * V);
        }
        if (deferred) *deferred = a + 1;
        else if (col < 0) m.commit(a + 1, S.done ? -1 : nxt);
        else m.commit_col(s, col, a + 1);
        ctl.seen(md0, md0 >= 0 && (a > 0 ? d[0] : nxt) == md0, ng, acc);
        for (int k = 0; k < a; ++k) ctl.tok(d[k]);
        ctl.tok(nxt);
        S.cur.push_back(S.y);
        for (int k = 0; k < a; ++k) S.cur.push_back(d[k]);
        if (!S.keep_pairs) S.mtp_n = sched_ ? S.cur.size() - a : S.cur.size();
        ++out.cycles; out.accepted += acc;
        GenOut::Drafts & by = out.by[ng > 0 ? 1 : S.dfl_now ? 2 : 0];
        ++by.cycles; by.tokens += D; by.kept += acc;
        S.y = nxt;
        if (S.keep_pairs) {   // appended to the slot's own rows
            const size_t HW = m.h_width();
            G9_CK(hipMemcpyAsync(S.hb.as<float>() + S.pt.size() * HW, m.h_n(c0), (size_t) (a + 1) * HW * 4, hipMemcpyDeviceToDevice, m.stream()));
            S.pt.insert(S.pt.end(), d.begin(), d.begin() + a); S.pt.push_back(nxt);
            return;
        }
        S.ph = m.h_n(c0); S.in_model = true;
        S.pt.assign(d.begin(), d.begin() + a); S.pt.push_back(nxt);
    }

    // 1 or 2 drafts for each of 2 slots, both verified in one pass (Qwen35::verify_batch, 4 or 6 columns). A slot's second
    // draft is made while its first one's top-1 logit leads the top-2 by G9_PAIR_GAP (< 0: never); the pass has 3 columns a
    // slot when either has two (the other's third column is a filler that is never accepted)
    bool can_pair(const std::vector<int> & act, const std::vector<int> & mt) {
        if (act.size() != 2 || mt.size() != 2 || !m_->can_verify_batch(2, 2)) return false;
        for (int s : act) if ((int) S_[s].cur.size() + 4 >= n_ctx_) return false;
        return true;
    }
    void mtp_pair(const std::vector<int> & sl) {
        Qwen35 & m = *m_;
        stash();
        std::vector<int32_t> d[2], in;
        static const float gap2 = getenv("G9_PAIR_GAP") ? (float) atof(getenv("G9_PAIR_GAP")) : 1.0f;
        const bool deep = gap2 >= 0 && mtp_d_ >= 2 && m.can_verify_batch(2, 3);
        for (int g = 0; g < 2; ++g) {
            Slot & S = S_[sl[g]];
            m.use_slot(sl[g]);
            if ((int) S.pt.size() > Qwen35::NMAX) feed_pairs(sl[g], Qwen35::NMAX);
            const int np = (int) S.pt.size();
            d[g].resize(1);
            float v[2];
            int32_t t[2];
            m.mtp_vocab = S.ctl.draft_vocab();
            m.mtp_short = true;
            m.topk_rows(m.mtp(S.ph, S.pt.data(), np, m.n_past() - np + 1, true), 0, 1, 2, t, v, m.mtp_nlog());
            d[g][0] = t[0];
            if (deep && v[0] - v[1] >= gap2) {
                m.topk_rows(m.mtp(m.mtp_h(), t, 1, m.n_past() + 1, true), 0, 1, 1, &t[1], v, m.mtp_nlog());
                d[g].push_back(t[1]);
            }
        }
        const int C = 1 + (int) std::max(d[0].size(), d[1].size());
        for (int g = 0; g < 2; ++g) {
            in.push_back(S_[sl[g]].y);
            for (int k = 0; k + 1 < C; ++k) in.push_back(k < (int) d[g].size() ? d[g][k] : d[g].back());
        }
        m.verify_batch(sl.data(), 2, in.data(), C);
        for (int g = 0; g < 2; ++g) settle(sl[g], d[g], (int) d[g].size(), d[g][0], 0, C * g);
    }

    struct Proposal {
        std::array<int32_t, Qwen35::NMAX> drafts{};
        int depth = 0, ng = 0;
        int32_t md0 = -1;
    };

    using Proposals = std::array<Proposal, VerifyBatch::max_slots>;
    // cap > 0 (pipe_mtp): at most that many drafts for each writer. 0: the writers share VerifyBatch's rows
    void propose_group(const std::vector<int> &active, Proposals &result, int cap = 0) {
        Qwen35 &m = *m_;
        constexpr int N = VerifyBatch::max_slots;
        const int n = (int)active.size(), width = m.h_width(), k = mtp_gap > 0 ? 2 : 1;
        int vocab[N], look[N]{}, index[N], ids[2*N];
        int32_t history[N][VerifyBatch::max_drafts], longer[N][VerifyBatch::max_drafts];
        int lb[N], lc[N]{};
        bool copied[N]{};
        float scores[2*N];
        bool more[N]{};
        std::array<int,N> limit{};
        limit.fill(cap ? cap : VerifyBatch::max_drafts);
        static const bool lk_on = !getenv("G9_LOOKUP") || atoi(getenv("G9_LOOKUP")) != 0;
        for (int i = 0; i < n; ++i) {
            Slot &s = S_[active[i]];
            const int size = (int)s.cur.size();
            look[i] = s.ctl.lookup([&](int j){ return j < size ? s.cur[j] : s.y; },
                                   size+1, history[i], VerifyBatch::max_drafts);
            // 2.1.2's long lookup (lk_find: the reply's own text, then the request's numbered lines without their
            // numbers), as mtp_cycle offers it: only when no short lookup matched, taken below when the head's first draft
            // agrees and LookupCtl picks it. A lane takes at most the rows it is given.
            lb[i] = -1;
            if (lk_on && look[i] == 0 && s.ctl.ngk == 0) {
                const int len = lk_find(s, size + 1, longer[i], VerifyBatch::max_drafts, lc[i]);
                if (len > 0 && lc[i] > 0) lb[i] = LookupCtl::bucket(len);
            }
            s.lk_run = false;   // a lookup run starts only from mtp_cycle's own cycles
            more[i] = true;
            vocab[i] = s.ctl.draft_vocab();
        }
        for (int d = 0; d < mtp_d_; ++d) {
            int count = 0;
            for (int i = 0; i < n; ++i) {
                if (!more[i]) continue;
                Slot &s = S_[active[i]];
                m.use_slot(active[i]);
                const int np = (int)s.pt.size();
                if (d == 0) m.mtp(s.ph, s.pt.data(), np, m.n_past()-np+1, false);
                else m.mtp(m.hcat() + i*width, &result[i].drafts[d-1], 1, m.n_past()+d, false);
                G9_CK(hipMemcpyAsync(m.hcat()+i*width, m.mtp_h(), width*sizeof(float), hipMemcpyDeviceToDevice, m.stream()));
                index[count++] = i;
            }
            if (!count) break;
            // Use contiguous runs to avoid gathering residuals a second time.
            for (int j = 0, end; j < count; j = end) {
                const int first = index[j];
                end = j+1;
                while (end < count && index[end] == index[end-1]+1 && vocab[index[end]] == vocab[first]) ++end;
                m.mtp_vocab = vocab[first];
                const float *lg = m.project_drafts(m.hcat()+first*width, end-j);
                m.topk_rows(lg, m.mtp_nlog(), end-j, k, ids, scores, m.mtp_nlog());
                for (int z=j; z<end; ++z) {
                    const int i=index[z], off=(z-j)*k;
                    Slot &s=S_[active[i]];
                    Proposal &p=result[i];
                    p.drafts[d]=ids[off];
                    if (!d) {
                        p.md0=ids[off];
                        p.ng=s.ctl.take(look[i], history[i], p.md0);
                        if (p.ng) std::copy_n(history[i],p.ng,p.drafts.begin());
                        else if (lb[i] >= 0 && longer[i][0] == p.md0 && lkc_.pick(lb[i])) {
                            p.ng = lc[i]; copied[i] = true;
                            std::copy_n(longer[i], p.ng, p.drafts.begin());
                        }
                    }
                    p.depth=p.ng ? p.ng : d+1;
                    more[i]=!p.ng && d+1 < limit[i] && d+1 < s.ctl.mtp_depth() && (k==1 || scores[off]-scores[off+1]>=mtp_gap);
                }
            }
            if (!d && cap)
                for (int i=0; i<n; ++i) if (auto &p = result[i]; p.ng) p.ng = p.depth = std::min(p.ng, cap);
            // Each lane has a pending row and at least one proposal. Reserve
            // any spare target columns for lanes likely to accept an extra token.
            if (!d && !cap) {
                limit.fill(1);
                for (int left = VerifyBatch::max_rows - 2*n; left > 0; --left) {
                    int best = -1;
                    float score = -1.f;
                    for (int i=0; i<n; ++i) {
                        const auto &ctl = S_[active[i]].ctl;
                        const int want = result[i].ng ? result[i].ng : more[i] ? ctl.mtp_depth() : 1;
                        // a long match the head agrees with: the likeliest lane to keep its extra rows
                        const float rate = copied[i] ? 1.0f : result[i].ng ? ctl.gng : ctl.a0;
                        if (want > limit[i] && rate / limit[i] > score) {
                            best = i;
                            score = rate / limit[i];
                        }
                    }
                    if (best < 0) break;
                    ++limit[best];
                }
                for (int i=0; i<n; ++i) {
                    auto &p = result[i];
                    if (p.ng) p.ng = p.depth = std::min(p.ng, limit[i]);
                    if (limit[i] == 1) more[i] = false;
                }
            }
        }
    }

    // Every active writer must be eligible. Never select a subset of the batch.
    bool budget_writers(const std::vector<int> &active, size_t drafting) const {
        if (!budget_ || in_chunk_ || rd_slot_ >= 0 || active.size() != drafting ||
            active.size() < 3 || active.size() > VerifyBatch::max_slots) return false;
        for (int s : active) {
            const auto &S = S_[s];
            if (S.job->r.sp.penalties() || S.job->r.grammar || !S.job->r.imgs.empty() || S.keep_pairs || !S.ctl.mtp_first() ||
                S.pt.empty() || S.cur.size()+1+VerifyBatch::max_drafts >= (size_t)n_ctx_) return false;
        }
        return true;
    }

    void budget_round(const std::vector<int> &active) {
        auto &m = *m_;
        stash();
        for (int s : active)
            if (S_[s].pt.size() > Qwen35::NMAX) feed_pairs(s, Qwen35::NMAX);
        VerifyBatch batch;
        Proposals proposals;
        propose_group(active, proposals);
        for (int s : active) {
            const auto &p = proposals[batch.count];
            batch.add(s, S_[s].y, p.drafts.data(), p.depth);
        }
        m.forward_verify(batch);
        std::array<int,VerifyBatch::max_slots> keep{};
        for (int i=0; i<batch.count; ++i) {
            const auto &l = batch.lanes[i];
            const auto &p = proposals[i];
            // Reuse the release token sampler, logprob reporting, stop handling and pending-pair bookkeeping.
            std::vector<int32_t> d(p.drafts.begin(), p.drafts.begin()+p.depth);
            settle(l.slot, d, p.depth, p.md0, p.ng, l.first, &keep[i]);
        }
        m.commit_verify(keep.data());
    }

    // G9_PIPE_MTP, layer split: every active writer must be able to take part, else the round is the usual one. A tool grammar
    // is settle's business (as in mtp_pair); penalties and images stay on the usual rounds
    bool pipe_writers(const std::vector<int> & act, size_t drafting) const {
        if (!pipe_mtp_ || in_chunk_ || act.size() != drafting || act.size() < 2 || act.size() > 2 * (size_t) PIPE_LANES) return false;
        for (int s : act) {
            const Slot & S = S_[s];
            if (S.job->r.sp.penalties() || !S.job->r.imgs.empty() || S.keep_pairs || !S.ctl.mtp_first() || S.pt.empty() || !pipe_room(S)) return false;
        }
        return true;
    }
    bool pipe_room(const Slot & S) const { return S.cur.size() + PIPE_DRAFTS + 2 < (size_t) n_ctx_; }
    // two groups of writers in flight, each with its own drafts (core/pipe_groups.h; Qwen35::pipe_far / pipe_home): while the
    // far card checks one group's drafts, the home card finishes the other's and drafts again for it. A group's settle is the
    // paired pass's (settle, commit_col), so the replies are plain decoding's. Up to G9_PIPE_STEPS / 2 checks a group a call (a
    // check keeps about two tokens), fewer when a waiting request can have a slot, a reply has ended (the groups are made anew without
    // it) or one nears the end of its context. Both groups are finished before it returns.
    void pipe_mtp(const std::vector<int> & act) {
        Qwen35 & m = *m_;
        static const int nmax = std::max(1, (getenv("G9_PIPE_STEPS") ? atoi(getenv("G9_PIPE_STEPS")) : 16) / 2);
        stash();
        for (int s : act) if (S_[s].pt.size() > Qwen35::NMAX) feed_pairs(s, Qwen35::NMAX);
        std::vector<int> grp[2];
        pipe_split(act, grp);
        Proposals prop[2];
        PipeRows rows[2];
        PipeTurns turns(nmax);
        pipe_groups(
            [&](int g) {   // the group's drafts
                bool over = false;
                for (int s : grp[g]) over = over || S_[s].done || !pipe_room(S_[s]);
                if (!turns.next(g, over, wanted())) return false;
                propose_group(grp[g], prop[g], pipe_drafts((int) grp[g].size()));
                rows[g].lay((int) grp[g].size(), [&](int i) { return prop[g][i].depth; }, [&](int i, int k) { return prop[g][i].drafts[k]; },
                            [&](int i) { return S_[grp[g][i]].y; });
                return true;
            },
            [&](int g) { m.pipe_far(g, grp[g].data(), rows[g].lanes, rows[g].toks.data(), rows[g].width); },
            [&](int g) { m.pipe_home(g); },
            [&](int g) {
                for (int i = 0; i < rows[g].lanes; ++i) {
                    const Proposal & p = prop[g][i];
                    const std::vector<int32_t> d(p.drafts.begin(), p.drafts.begin() + p.depth);
                    settle(grp[g][i], d, p.depth, p.md0, p.ng, rows[g].first(i));
                }
                stash();   // the other group's rows come into the same buffer next
            });
    }

    // pairs still in the model's h rows to their slot's own buffer: before any model call for another slot
    void stash(int except = -1) {
        for (int s = 0; s < (int) S_.size(); ++s) if (s != except && S_[s].in_model) own(S_[s]);
    }
    void own(Slot & S, Qwen35 * on = nullptr) {   // on: the model the slot is on (null: m_)
        Qwen35 & m = on ? *on : *m_;
        if (S.hb.p && S.ph != S.hb.as<float>())
            G9_CK(hipMemcpyAsync(S.hb.p, S.ph, S.pt.size() * m.h_width() * 4, hipMemcpyDeviceToDevice, m.stream()));
        S.ph = S.hb.as<float>(); S.in_model = false;
    }
    // the MTP head reads slot s's pairs up to the last `keep` (its KV rows; drafts only depend on them, never the text)
    // on: the model the slot is on (null: m_)
    void feed_pairs(int s, size_t keep, Qwen35 * on = nullptr) {
        Slot & S = S_[s];
        Qwen35 & m = on ? *on : *m_;
        const bool own_m = &m == m_.get();
        if (own_m) stash();   // the head's pass reuses the model's h rows on some models
        if (S.pt.size() <= keep) return;
        if (own_m) m.use_slot(s);
        own(S, &m);
        const size_t HW = m.h_width(), k = S.pt.size() - keep;
        // past NMAX pairs a call the head runs on the prefill's GEMMs: not while a prefill chunk is under way
        const size_t wide = own_m && in_chunk_ ? 0 : std::min<size_t>(HBC, m.pchunk());
        for (size_t i = 0; i < k;) {
            const size_t left = k - i, n = wide >= 32 && left >= 32 ? std::min(wide, left) : std::min<size_t>(Qwen35::NMAX, left);
            m.mtp_fill(S.hb.as<float>() + i * HW, &S.pt[i], (int) n, m.n_past() - (int) S.pt.size() + 1 + (int) i);
            i += n;
        }
        for (size_t i = 0; i < keep; ++i)   // row by row: the ranges may overlap
            G9_CK(hipMemcpyAsync(S.hb.as<float>() + i * HW, S.hb.as<float>() + (k + i) * HW, HW * 4, hipMemcpyDeviceToDevice, m.stream()));
        S.pt.erase(S.pt.begin(), S.pt.begin() + k);
        S.mtp_n = S.cur.size() + 1 - S.pt.size();
    }

    // the next token of each slot of sl from its logits row (rows, B x n_vocab) and the top K of the rows (ki / kv [B][K]),
    // then emitted
    // h: the columns' MTP h rows, kept as pairs for the MTP head (null: MTP ends for these requests)
    void take(const std::vector<int> & sl, const float * rows, const std::vector<int32_t> & ki, const std::vector<float> & kv, int K, const float * h) {
        const int B = (int) sl.size(), V = m_->n_vocab();
        std::vector<int32_t> nt(B);
        for (int b = 0; b < B; ++b) {
            Slot & S = S_[sl[b]];
            const int k = S.mode == 1 ? 1 : S.smp->topk_needed();
            if (S.mode == 1) { nt[b] = constrain(S, ki[(size_t) b * K], rows + (size_t) b * V); S.smp->accept(nt[b]); }
            else if (k > 0) { nt[b] = constrain(S, S.smp->sample_topk(&ki[(size_t) b * K], &kv[(size_t) b * K], k), rows + (size_t) b * V); S.smp->accept(nt[b]); }
            else nt[b] = pick(S, rows + (size_t) b * V);
        }
        for (int b = 0; b < B; ++b) {
            Slot & S = S_[sl[b]];
            S.cur.push_back(S.y);
            S.y = nt[b];
            if (S.bl_ok && h) {
                own(S);
                const size_t HW = m_->h_width();
                G9_CK(hipMemcpyAsync(S.hb.as<float>() + S.pt.size() * HW, h + b * HW, HW * 4, hipMemcpyDeviceToDevice, m_->stream()));
                S.pt.push_back(nt[b]);
                S.ctl.tok(nt[b]);
            } else { S.bl_ok = false; S.pt.clear(); S.in_model = false; }
            if (emit(S, nt[b], rows + (size_t) b * V) && (int) S.cur.size() + 1 >= n_ctx_) { S.job->out.finish = "length"; S.done = true; }
        }
    }

    // before n plain steps: room for their pairs, and the MTP rows written before host KV copies them
    void make_room(const std::vector<int> & sl, int n) {
        stash();
        if (sched_) for (int s : sl) {
            Slot & S = S_[s];
            if (!S.bl_ok) continue;
            m_->use_slot(s);
            if (S.pt.size() + n > (size_t) HBC || m_->rows_to_flush() <= n) feed_pairs(s, 1);
        }
    }
    // layer split, 2 .. 2 bmax_ active slots: two groups in flight (Qwen35::decode_batch_begin / _end): while the home
    // card finishes one group's step the far card starts the other's next one. Up to G9_PIPE_STEPS (16) steps a call, fewer
    // when a waiting request can have a slot; both groups are drained before it returns. Per column the arithmetic is
    // plain_step's. G9_SPLIT_PIPE=0: off (plain_step). Three and four cards: as many groups as cards (fewer active slots:
    // a group a slot), up to that many times bmax_ slots.
    bool pipe_step(const std::vector<int> & act) {
        Qwen35 & m = *m_;
        static const bool on = !getenv("G9_SPLIT_PIPE") || atoi(getenv("G9_SPLIT_PIPE")) != 0;
        static const int nmax = getenv("G9_PIPE_STEPS") ? std::max(1, atoi(getenv("G9_PIPE_STEPS"))) : 16;
        const int NG = (int) std::min<size_t>({(size_t) m.split_cards(), act.size(), (size_t) Qwen35::GMAX});   // groups in flight: two cards, two
        if (!on || !m.split() || act.size() < 2 || act.size() > NG * (size_t) bmax_) return false;
        make_room(act, nmax);
        std::vector<int> grp[Qwen35::GMAX];
        for (size_t g = 0, at = 0; g < (size_t) NG; ++g) {   // equal groups, the first ones a slot more
            const size_t h = (act.size() - at + NG - g - 1) / (NG - g);
            grp[g].assign(act.begin() + at, act.begin() + at + h);
            at += h;
        }
        int K[Qwen35::GMAX] = {1, 1, 1, 1};
        bool live[Qwen35::GMAX] = {false, false, false, false};
        auto any = [&] { for (int g = 0; g < NG; ++g) if (live[g]) return true; return false; };
        auto begin = [&](int g) {
            std::vector<int32_t> tk;
            K[g] = 1;
            for (int s : grp[g]) { const Slot & S = S_[s]; tk.push_back(S.y); if (S.mode != 1) K[g] = std::max(K[g], S.smp->topk_needed()); }
            m.decode_batch_begin(g, grp[g].data(), tk.data(), (int) grp[g].size(), K[g]);
            live[g] = true;
        };
        for (int g = 0; g < NG; ++g) begin(g);
        for (int step = 1; any(); ++step)
            for (int g = 0; g < NG; ++g) {
                if (!live[g]) continue;
                const int B = (int) grp[g].size();
                std::vector<int32_t> ki((size_t) B * K[g]);
                std::vector<float> kv((size_t) B * K[g]);
                const float * rows = m.decode_batch_end(g, ki.data(), kv.data());
                live[g] = false;
                take(grp[g], rows, ki, kv, K[g], sched_ ? m.h_pipe(g, 0) : nullptr);
                std::vector<int> keep;
                for (int s : grp[g]) if (!S_[s].done) keep.push_back(s);
                grp[g] = keep;
                bool more = !grp[g].empty() && step < nmax;
                if (more && !wanted()) begin(g);
            }
        return true;
    }

    // one plain decode step for the given slots (decode_batch in chunks of at most bmax_)
    void plain_step(const std::vector<int> & act) {
        if (!prof_ && pipe_step(act)) return;
        Qwen35 & m = *m_;
        const int V = m.n_vocab();
        for (size_t c0 = 0; c0 < act.size(); c0 += bmax_) {
            const int B = (int) std::min(act.size() - c0, (size_t) bmax_);
            std::vector<int> sl(act.begin() + c0, act.begin() + c0 + B);
            std::vector<int32_t> tk(B);
            for (int b = 0; b < B; ++b) tk[b] = S_[sl[b]].y;
            make_room(sl, 1);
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
            take(sl, rows, ki, kv, K, sched_ ? m.h_dec(0) : nullptr);
            const auto c2t = clk::now();
            if (prof_) {
                const auto c3t = clk::now();
                auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
                ++pf_steps_; pf_cols_ += B; pf_dec_ += ms(c0t, c1t); pf_pick_ += ms(c1t, c2t); pf_emit_ += ms(c2t, c3t);
            }
        }
    }

    std::vector<int> decoding() const {
        std::vector<int> a;
        for (int s = 0; s < (int) S_.size(); ++s) if (S_[s].job && S_[s].ready && !S_[s].done) a.push_back(s);
        return a;
    }
    void fail(int s, const char * what) {
        Slot & S = S_[s];
        S.done = true; S.bl_ok = false; S.in_model = false; S.pt.clear();
        if (S.job->gone() && !S.ready) {   // stopped while it was read: cur is still what the slot shared with the prompt (read())
            S.job->cancel = true; S.job->out.finish = "cancelled"; S.mtp_n = std::min(S.mtp_n, S.cur.size()); S.t1 = clk::now();
            if (S.kept > S.cur.size() && S.kept < S.job->T.size()) {   // G9_READ_KEEP: the slot holds what was read (dirty: the next read restores it)
                S.cur.assign(S.job->T.begin(), S.job->T.begin() + S.kept);
                S.mtp_n = mtp_d_ > 0 ? S.kept : 0;
            }
            return;
        }
        S.job->err = what; S.cur.clear(); S.mtp_n = 0;
    }

    // what the decoding slots act do next, mt of them able to use MTP: one batched plain step, MTP cycles in turn, or (2
    // slots) one MTP cycle together, by the measured tokens a ms of each
    bool reader_batch_logged_ = false;
    enum Round { PLAIN, TURNS, PAIR, RAGGED, PIPED };
    Round next_round(const std::vector<int> & act, const std::vector<int> & mt) {
        if (mt.empty()) return PLAIN;
        if (act.size() == 1) return TURNS;
        if (!sched_) return PLAIN;
        // G9_ROUND=plain|turns|pair (tests only): always that kind of round (pair: when the two slots can pair, else turns)
        static const std::string fr = getenv("G9_ROUND") ? getenv("G9_ROUND") : "";
        static const int force = fr == "plain" ? PLAIN : fr == "turns" ? TURNS : fr == "pair" ? PAIR : -1;
        if (force == PLAIN || force == TURNS) return (Round) force;
        if (force == PAIR) return can_pair(act, mt) ? PAIR : TURNS;
        const size_t B = act.size();
        const int h = rd_slot_ >= 0;
        // A cold slot normally forces four serial MTP probes for every writer.
        // While the Qwen4 reader shares the card, batch crowded rounds instead.
        // Leave the idle-reader statistics and forced test modes alone.
        if (h && mc_.qwen.qwen4 && mt.size() >= 4) {
            if (!reader_batch_logged_) {
                fprintf(stderr, "g9-server: Qwen4 batching %zu writers beside the prompt reader\n", B);
                reader_batch_logged_ = true;
            }
            return PLAIN;
        }
        const std::vector<double> & pl_ms = pl_ms_[h];
        const std::vector<int> & pl_n = pl_n_[h];
        const bool pair = can_pair(act, mt);
        double ms = 0, tok = 0;
        for (int s : mt) { const Slot & S = S_[s]; if (S.mt_n[h] < 4) return TURNS; ms += S.mt_ms[h]; tok += S.mt_tok[h]; }
        if (pl_n[B] < 4) return PLAIN;
        // how many drafts hold varies a lot from pass to pass: 4 of them misjudge PAIR by 10 % and more, and then it was not tried
        // again for seconds. 24 first; while another kind leads by less than a quarter, 8 of 128 rounds stay PAIR (G9_PAIR_TRY=0: 4, none)
        static const bool try_ = !getenv("G9_PAIR_TRY") || atoi(getenv("G9_PAIR_TRY")) != 0;
        if (pair && pr_n_[h] < (try_ ? 24 : 4)) return PAIR;
        if (const size_t r = B - mt.size()) { ms += pl_n[r] ? pl_ms[r] : pl_ms[B]; tok += (double) r; }
        const double v[3] = {B / pl_ms[B], tok / ms, pair ? pr_tok_[h] / pr_ms_[h] : 0.0};
        const Round best = v[PAIR] > v[PLAIN] && v[PAIR] > v[TURNS] ? PAIR : v[TURNS] > v[PLAIN] ? TURNS : PLAIN;
        const unsigned k = ++rounds_ % 768;   // now and then the others, so their times stay current
        if (try_ && pair && best != PAIR && k % 128 >= 120 && v[PAIR] * 1.25 > v[best]) return PAIR;
        if (k % 256 < 4) { const Round o = (Round) (k / 256); if (o != PAIR || pair) return o; }
        return best;
    }
    // one round: a token or an MTP cycle for each slot of act
    void decode_round(const std::vector<int> & act) {
        const int h = rd_slot_ >= 0;
        std::vector<int> mt, pl;
        for (int s : act) (S_[s].mode != 0 && S_[s].bl_ok ? mt : pl).push_back(s);
        auto run = [&](const std::vector<int> & sl, auto f) {
            try { f(); }
            catch (const std::exception & e) { m_->drop_n(); for (int s : sl) fail(s, e.what()); }
        };
        auto mean = [](double & v, double x, int n) { v += (x - v) / std::min(n, 16); };
        auto plain = [&](const std::vector<int> & sl) {
            const size_t B = sl.size();
            auto held = [&] { size_t n = 0; for (int s : sl) n += S_[s].cur.size(); return n; };
            const size_t n0 = held();
            const auto t0 = clk::now();
            run(sl, [&] { plain_step(sl); });
            const double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
            const size_t n1 = held();
            if (n1 > n0) mean(pl_ms_[h][B], ms * B / (n1 - n0), ++pl_n_[h][B]);   // a layer split's call runs several steps
        };
        const Round what = budget_writers(act, mt.size()) ? RAGGED : pipe_writers(act, mt.size()) ? PIPED : next_round(act, mt);
        sw_.begin();
        if (what == RAGGED) {
            run(act, [&] {
                try { budget_round(act); }
                catch (...) { m_->discard_verify(); throw; }
            });
        } else if (what == PIPED) {
            run(act, [&] {
                try { pipe_mtp(act); }
                catch (...) { m_->pipe_drop(); throw; }
            });
        } else if (what == PLAIN) plain(act);
        else if (what == PAIR) {
            auto held = [&] { size_t n = 0; for (int s : act) n += S_[s].cur.size(); return n; };
            const bool timed = (int) std::max(S_[act[0]].pt.size(), S_[act[1]].pt.size()) <= Qwen35::NMAX;
            const size_t n0 = held();
            const auto t0 = clk::now();
            run(act, [&] { mtp_pair(act); });
            const size_t n1 = held();
            if (timed && n1 > n0) {
                ++pr_n_[h];
                mean(pr_ms_[h], std::chrono::duration<double, std::milli>(clk::now() - t0).count(), pr_n_[h]);
                static const int win = getenv("G9_PAIR_TRY") && atoi(getenv("G9_PAIR_TRY")) == 0 ? 16 : 48;
                pr_tok_[h] += ((double) (n1 - n0) - pr_tok_[h]) / std::min(pr_n_[h], win);
            }
        }
        else {
            for (int s : mt) {
                Slot & S = S_[s];
                const bool timed = (int) S.pt.size() <= Qwen35::NMAX;   // not one that first feeds the head
                const size_t n0 = S.cur.size();
                stash(s);
                const auto t0 = clk::now();
                run({s}, [&] { mtp_cycle(s); });
                if (timed && S.cur.size() > n0) {
                    ++S.mt_n[h];
                    mean(S.mt_ms[h], std::chrono::duration<double, std::milli>(clk::now() - t0).count(), S.mt_n[h]);
                    mean(S.mt_tok[h], (double) (S.cur.size() - n0), S.mt_n[h]);
                }
            }
            if (!pl.empty()) plain(pl);
        }
        sw_.end([&] { return "decode round of " + std::to_string(act.size()) + " slots, " + (what == PLAIN ? "plain" : what == PAIR ? "MTP together" : what == RAGGED ? "ragged" : what == PIPED ? "MTP in two groups" : "MTP in turns") +
                             ", reader " + (h ? "busy" : "idle"); });
        for (int s : act) if (S_[s].job && S_[s].done) finish(s);
    }

    // a waiting request could take a slot now, or as soon as this round ends. With every slot still writing it has to wait whatever
    // the round does, so that is no reason to cut the round short
    bool wanted() {
        std::lock_guard<std::mutex> lk(qm_);
        if (q_.empty()) return false;
        for (const Slot & S : S_) if (!S.job || S.done) return true;
        return false;
    }
    // waiting requests into idle slots
    void admit() {
        std::lock_guard<std::mutex> lk(qm_);
        while (!q_.empty()) {
            if (q_.front()->gone()) {   // its client left while it waited: it takes no slot from a chat
                q_.front()->out.finish = "cancelled";
                fprintf(stderr, "g9-server: a waiting request was dropped: its client has left\n");
                publish(*q_.front(), "", true);
                q_.pop_front();
                continue;
            }
            const auto & T = q_.front()->T;
            const auto & scope = q_.front()->r.scope;
            size_t bl = 0;
            const int best = g9cache::pick(S_, scope, T, [](const Slot & x) { return bool(x.job); }, bl);
            if (best < 0) break;
            Slot & S = S_[best];   // its state changes hands in read()
            S.aside = q_.front()->r.plain_completion;
            S.need = T.size() - bl;
            if (S.need >= 4096) {   // a long read: where the prompt stops being one of the chats the slots hold
                size_t at = 0; int w = -1;
                for (int s = 0; s < (int) S_.size(); ++s) {
                    if (s == rd_slot_ && rd_skip_) continue;   // the reader thread may be assigning its cur
                    if (S_[s].scope != scope) continue;
                    const auto & c = S_[s].cur; size_t L = 0;
                    while (L < c.size() && L < T.size() && c[L] == T[L]) ++L;
                    if (c.size() >= 4096 && L < c.size() && (w < 0 || L > at)) { w = s; at = L; }
                }
                if (w >= 0) fprintf(stderr, "g9-server: slot %d reads %zu of %zu tokens: the prompt differs from slot %d's chat (%zu tokens) from token %zu on\n",
                                    best, S.need, T.size(), w, S_[w].cur.size(), at);
            }
            S.ready = S.reading = S.done = false; S.skips = 0;
            S.job = q_.front(); q_.pop_front();
        }
    }
    // the waiting prompt with the least left to read, under `limit` tokens (one passed over 8 times goes first); -1: none
    // G9_SPLIT_FIFO (layer split, Qwen4; see split_fifo_): the oldest waiting prompt first. Short-first let the agents
    // whose first reply was done run all their short turns ahead of the others' first prompts: the last agent then ran
    // alone, each card half idle (one 8K first prompt waited 32 s beside 3 agents)
    // FIFO steps aside while chats wait for a slot (q_ not empty): with more chats than slots, shortest first keeps a chat
    // on the slot that holds its rows (measured, issue 37: FIFO there reused 0-65K tokens instead of 256K, 297.7 s vs 184.7 s)
    bool fifo_now() {
        if (!split_fifo_) return false;
        std::lock_guard<std::mutex> lk(qm_);
        return q_.empty();
    }
    int next_prompt(size_t limit) {
        int best = -1; bool old = false;
        const bool fifo = fifo_now();
        for (int s = 0; s < (int) S_.size(); ++s) {
            const Slot & S = S_[s];
            if (!S.job || S.ready || S.reading || S.need >= limit) continue;
            if (fifo) { if (best < 0 || S.job->t_in < S_[best].job->t_in) best = s; continue; }
            const bool o = S.skips >= 8;
            if (best < 0 || (o && !old) || (o == old && S.need < S_[best].need)) { best = s; old = o; }
        }
        for (int s = 0; best >= 0 && s < (int) S_.size(); ++s) if (s != best && S_[s].job && !S_[s].ready && !S_[s].reading) ++S_[s].skips;
        return best;
    }
    void read_prompt(int s) {
        Slot & S = S_[s];
        S.reading = true; S.over = 0;
        g_pf.begin(pf_off_ + s, (int) S.need, (int) (S.job->T.size() - S.need));
        const double d0 = paid_ms_;
        try { start(s); }
        catch (const std::exception & e) { m_->drop_n(); fail(s, e.what()); }
        g_pf.end(pf_off_ + s);
        if (S.job && S.job->err.empty()) {
            const int n = S.job->out.n_prompt - S.job->out.n_reused;
            const double ms = S.job->out.t_prompt * 1e3 - (paid_ms_ - d0);
            if (n >= 256 && ms > 0) rd_ms_tok_ += (ms / n - rd_ms_tok_) * 0.25;
        }
        S.reading = false; S.ready = true;
        if (S.done) finish(s);
    }
    // the decoding slots get their share of the time since mark_ (the prefill's), called while a prefill runs or just after
    // G9_SHARE_GRACE_MS (default 0: off; a layer split only): the decoding slots' share starts only once they have waited that long since their
    // last round outside a prefill (or since a read began with none of them waiting). Reads shorter than that run without a
    // break and the slots then step together, as with G9_SLOT_SCHED=0; a longer read shares as before after the grace.
    void pay() {
        std::vector<int> act = decoding();
        if (act.empty()) { mark_ = waited_ = clk::now(); owed_ = 0; return; }
        auto ms = [](clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); };
        // the grace is for a layer split only (one card reads beside decode on the reader)
        if (m_->split() && grace_ms_ > 0 && ms(waited_) < grace_ms_) { mark_ = clk::now(); return; }   // no sync: nothing to time yet
        if (m_->split() && grace_auto_ && hold_for_reads(ms(waited_))) { mark_ = clk::now(); return; }
        G9_CK(hipStreamSynchronize(m_->stream()));
        owed_ += ms(mark_) * share_ / (1 - share_);
        while (owed_ > 0 && !act.empty()) {
            const auto t0 = clk::now();
            decode_round(act);
            const double d = ms(t0);
            owed_ -= d; paid_ms_ += d;
            act = decoding();
        }
        mark_ = clk::now();
    }
    // G9_SHARE_GRACE_MS=auto: the decoding slots wait for the reads (the one under way and every waiting prompt) only when
    // all of them will be done within G9_SHARE_GRACE_MAX ms (1500) of the slots' last round: agents' short turns are read
    // together and the slots then step together; a long read (or a queue of them) shares at once, as without a grace.
    // The read time is estimated from the measured GPU ms a prompt token of the last reads (decode rounds left out).
    bool hold_for_reads(double waited_ms) {
        size_t left = 0;
        for (const Slot & S : S_) {
            if (!S.job || S.ready) continue;
            left += S.reading ? S.job->T.size() - std::min(S.job->T.size(), (size_t) m_->n_past()) : S.need;
        }
        return waited_ms + left * rd_ms_tok_ <= grace_max_;
    }
    // from inside a prefill (Qwen35::yield_fn). Layer split (G9_SPLIT_HOP=1, default off): the other slots are paid at each
    // chunk's hand-off between the cards (in_chunk), not between chunks. pay()'s sync there finds both cards busy (the far
    // one on this chunk's first layers, the home one on the last chunk's last layers); between chunks only the home card
    // has work queued, so the far one would wait out the home card's part of every chunk. Between chunks: waiting
    // requests in, and a shorter prompt first, as before.
    void breathe(bool in_chunk) {
        Qwen35 & m = *m_;
        const int s = m.slot();
        // tensor split: share the chunk gaps with the other chats' decode only; waiting prompts are admitted (and read)
        // after this read ends, not nested inside it
        if (!in_chunk && m.tsplit() && !m.rsplit()) { pay(); m.use_slot(s); return; }
        if (in_chunk) { in_chunk_ = true; pay(); in_chunk_ = false; }
        else {
            if (!split_hop_) pay();
            admit();
            m.use_slot(s);
            const size_t left = S_[s].job->T.size() - std::min(S_[s].job->T.size(), (size_t) m.n_past());
            // G9_READ_BOUND (default 1; 0: no bound): a long prompt is not held up for ever by shorter ones (read_order.h)
            static const bool bound = !getenv("G9_READ_BOUND") || atoi(getenv("G9_READ_BOUND")) != 0;
            const size_t under = bound ? read_first_under(left, S_[s].need, S_[s].over, (size_t) std::max(1, m.pchunk())) : left;
            const int p = next_prompt(fifo_now() ? std::min(under, left / 8) : under);   // FIFO: only a much shorter one jumps in
            if (p >= 0) {
                const size_t n = S_[p].need;
                read_prompt(p);
                S_[s].over += n + S_[p].over;
                pay();
            }
        }
        m.use_slot(s);
    }

    // ---- the reader (G9_OVERLAP=0: off): a second Qwen35 on the same weights with its own stream and buffers. It reads one
    // prompt at a time while this thread decodes the other slots: prefill is bound by compute, decode by memory bandwidth,
    // so together they do more than in turns. While others decode its kernels stay on G9_READ_CUS CUs (they would starve
    // decode's small ones), else they get the whole card. The chunks, so the arithmetic, are the same either way.
    void open_reader(QwenOptions o) {
        rd_cus_ = getenv("G9_READ_CUS") ? std::max(8, atoi(getenv("G9_READ_CUS"))) : 40;
        if (sched_ && S_.size() >= 2 && (m_->split() || m_->tsplit())) {
            fprintf(stderr, "g9-server: prompts are read in turns with decode (no reader beside it on a split across cards%s)\n",
                    split_hop_ ? "; the other slots step in at each chunk's hand-off between the cards" : "");
            return;
        }
        if (!sched_ || S_.size() < 2 || m_->split() || m_->tsplit() || m_->pchunk() <= 0) return;
        // Qwen3.8-27B: measured no gain in total (the reply slows as much as the reading speeds up): opt-in
        if (getenv("G9_OVERLAP") ? atoi(getenv("G9_OVERLAP")) == 0 : !mc_.qwen.qwen4) return;
        const size_t fr = device_free_bytes();
        // the reader shares the weights: it allocates only its own prefill buffers (measured 1.25 GB). G9_READER_NEED_MB
        // sets what the gate asks for (default 1280 MB); G9_READER_GATE=strict also counts it against the free VRAM.
        static const size_t need = (size_t) (getenv("G9_READER_NEED_MB")
                ? std::max(0, atoi(getenv("G9_READER_NEED_MB"))) : 1280) << 20;
        static const bool strict = getenv("G9_READER_GATE") && !strcmp(getenv("G9_READER_GATE"), "strict");
        // what decode still allocates after the warm-up is small (commit tables, a yield's buffers)
        static const size_t spare = (size_t) (getenv("G9_READER_SPARE_MB") ? std::max(0, atoi(getenv("G9_READER_SPARE_MB"))) : 384) << 20;
        rd_fr_ = fr;
        if (strict ? (fr < need + spare + vision_vram) : (fr < spare + vision_vram)) {
            fprintf(stderr, "g9-server: prompts are read in turns with decode (a reader beside it needs %.1f GB of VRAM, %.1f GB free)\n", (need + spare + vision_vram) / 1e9, fr / 1e9);
            return;
        }
        o.share = m_.get(); o.reader = true; o.n_slots = 1; o.prefill_chunk = m_->pchunk();
        struct Optional { Optional() { vram_optional = true; } ~Optional() { vram_optional = false; } };   // no room: no reader, not the end of the server
        try { Optional room; rd_ = std::make_unique<Qwen35>(f_, mc_.qwen, o); }
        catch (const std::exception & e) { fprintf(stderr, "g9-server: prompts are read in turns with decode (no reader beside it: %s)\n", e.what()); rd_.reset(); return; }
        { size_t fr2 = device_free_bytes();
          fprintf(stderr, "g9-server: the reader took %.2f GB of VRAM (%.2f GB left free, gate asked %.2f)\n",
                  (double) (rd_fr_ > fr2 ? rd_fr_ - fr2 : 0) / 1e9, fr2 / 1e9, need / 1e9);
          if (fr2 < spare + vision_vram) {   // it fits, but the rest would not
              fprintf(stderr, "g9-server: prompts are read in turns with decode (beside a reader %.2f GB of VRAM would stay free, %.2f GB are needed)\n", fr2 / 1e9, (spare + vision_vram) / 1e9);
              rd_.reset(); return;
          } }
        if (rd_->pchunk() != m_->pchunk()) {   // other chunks would be other arithmetic
            fprintf(stderr, "g9-server: prompts are read in turns with decode (the reader's chunk would be %d tokens, not %d)\n", rd_->pchunk(), m_->pchunk());
            rd_.reset(); return;
        }
        rd_->set_cus(rd_cus_);
        rd_->card_shared = true;   // never a kernel that needs more blocks resident than its CUs hold
        rd_->yield_fn = [this](bool in_chunk) { if (!in_chunk) gone_edge(rd_slot_, *rd_); };
        rd_->chunk_done = [this] { mark_read(rd_slot_, rd_->n_past()); g_pf.mark(pf_off_ + rd_slot_, rd_->n_past()); };
        rd_->yield_want = [this] {   // between two layers
            gone_mid(rd_slot_);
            rd_pace_.wait();
            rd_->set_cus(rd_share_ ? rd_cus_ : 0);
            rd_pace_.mark(rd_->stream());
            rd_left_ = rd_total_ - std::min(rd_total_, (size_t) rd_->n_past());
            return false;
        };
        int dev = 0;
        G9_CK(hipGetDevice(&dev));
        rth_ = std::thread([this, dev] {
            G9_CK(hipSetDevice(dev));
            for (;;) {
                int s;
                {
                    std::unique_lock<std::mutex> lk(rmu_);
                    rcv_.wait(lk, [&] { return rstop_ || rd_go_; });
                    if (rstop_) return;
                    rd_go_ = false; s = rd_slot_;
                }
                rd_err_.clear(); rd_row_ = nullptr;
                try { rd_row_ = read(s, *rd_); }
                catch (const std::exception & e) { rd_->drop_n(); rd_err_ = e.what()[0] ? e.what() : "prefill failed"; }
                rd_->set_cus(rd_cus_);
                G9_CK(hipStreamSynchronize(rd_->stream()));
                g_pf.end(pf_off_ + s);   // the reader finished this prompt (ok or failed)
                if (rd_fr_) { fprintf(stderr, "g9-server: the reader holds %.2f GB of VRAM after its first prompt, %.2f GB free\n", (rd_fr_ - std::min(rd_fr_, device_free_bytes())) / 1e9, device_free_bytes() / 1e9); rd_fr_ = 0; }
                { std::lock_guard<std::mutex> lk(qm_); rd_done_ = true; }
                qcv_.notify_one();
            }
        });
        fprintf(stderr, "g9-server: prompts are read beside decode, on %d CUs while other slots write (G9_OVERLAP=0: in turns)\n", rd_cus_);
    }
    void lend(int s) {
        sw_.begin();
        Slot & S = S_[s];
        stash();
        m_->use_slot(s ? 0 : 1);
        G9_CK(hipStreamSynchronize(m_->stream()));
        m_->lend(s, *rd_);
        S.reading = true;
        rd_total_ = S.job->T.size(); rd_left_ = S.need;
        rd_slot_ = s;
        g_pf.begin(pf_off_ + s, (int) S.need, (int) (S.job->T.size() - S.need));   // the gauges while the reader works
        { std::lock_guard<std::mutex> lk(rmu_); rd_go_ = true; }
        rcv_.notify_one();
        sw_.end([] { return "handing a prompt to the reader"; });
    }
    void collect() {
        sw_.begin();
        const int s = rd_slot_;
        Slot & S = S_[s];
        { std::lock_guard<std::mutex> lk(qm_); rd_done_ = false; }
        G9_CK(hipStreamSynchronize(m_->stream()));
        m_->use_slot(s ? 0 : 1);
        m_->take_back(s, *rd_);
        rd_slot_ = -1;
        try {
            if (!rd_err_.empty()) throw std::runtime_error(rd_err_);
            first(s, rd_row_);
        } catch (const std::exception & e) { fail(s, e.what()); }
        S.reading = false; S.ready = true;
        sw_.end([] { return "taking a prompt back from the reader"; });
        if (S.done) finish(s);
    }

    void loop() {
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(qm_);
                auto busy = [&] { for (auto & S : S_) if (S.job) return true; return false; };
                qcv_.wait(lk, [&] { return stop_ || !q_.empty() || busy(); });
                if (stop_) return;
            }
            admit();
            if (rd_slot_ >= 0) {
                bool d;
                { std::lock_guard<std::mutex> lk(qm_); d = rd_done_; }
                if (d) collect();
            }
            if (rd_) {
                if (rd_slot_ < 0) {
                    const int p = next_prompt(SIZE_MAX);
                    if (p >= 0 && S_[p].need >= RD_MIN) { rd_share_ = !decoding().empty(); lend(p); }
                    else if (p >= 0) { mark_ = clk::now(); read_prompt(p); continue; }
                } else if (const int p = next_prompt(rd_left_ / RD_JUMP); p >= 0) {   // a much shorter one meanwhile, in turns with decode
                    rd_share_ = m_->card_shared = true;
                    mark_ = clk::now(); read_prompt(p); pay();
                    continue;
                }
                const std::vector<int> act = decoding();
                rd_share_ = !act.empty();
                m_->card_shared = rd_slot_ >= 0;
                if (!act.empty()) { decode_round(act); waited_ = clk::now(); }
                else if (rd_slot_ >= 0) {
                    std::unique_lock<std::mutex> lk(qm_);
                    const size_t n = q_.size();
                    qcv_.wait(lk, [&] { return stop_ || rd_done_ || q_.size() > n; });
                    if (stop_) return;
                }
                continue;
            }
            if (!sched_) {   // every waiting prompt, then one step
                for (int p; (p = next_prompt(SIZE_MAX)) >= 0;) read_prompt(p);
            } else {
                const int p = next_prompt(SIZE_MAX);
                if (p >= 0) {
                    mark_ = clk::now(); read_prompt(p);
                    const bool ts = m_->tsplit() && !m_->rsplit();   // the other layouts read waiting prompts inside breathe()
                    if (ts) admit();   // requests that arrived during the read take a free slot
                    // another prompt waits for its read: keep the decode debt and read it before paying it out, so a short
                    // read's debt cannot finish the other slot's whole reply with the waiting chat still untouched
                    if (ts && next_prompt(SIZE_MAX) >= 0) {
                        const double d = std::chrono::duration<double, std::milli>(clk::now() - mark_).count();
                        owed_ += d * share_ / (1 - share_);
                        continue;
                    }
                    // G9_READ_TRAIN (layer split): the waiting short prompts are read straight after, the decoding slots then
                    // get the share of them all in one go (one sync and one round instead of one a prompt)
                    for (int q, k = 0; split_train_ && k < 3 && (q = next_prompt(TRAIN_MAX)) >= 0; ++k) read_prompt(q);
                    pay(); continue;
                }
                owed_ = 0;
            }
            const std::vector<int> act = decoding();
            if (!act.empty()) { decode_round(act); waited_ = clk::now(); }
        }
    }

    GGUFFile f_;
    ModelConfig mc_;
    std::unique_ptr<Qwen35> m_;
    std::vector<Slot> S_;
    std::unique_ptr<ConvArchive> arch_;   // chat resume (G9_CHAT_RESUME_MB), else none
    std::unique_ptr<BaseCache> base_;     // --base-cache, else none
    int mtp_d_, n_ctx_, bmax_;
    uint64_t tick_ = 0;
    // ---- scheduler
    static constexpr int HBC = 512;        // pairs a slot keeps for the MTP head before it must read them
    const bool sched_ = !getenv("G9_SLOT_SCHED") || atoi(getenv("G9_SLOT_SCHED")) != 0;
    // the decoding slots' share of the GPU time while a prompt is read
    const double share_ = std::min(0.95, std::max(0.0, getenv("G9_DECODE_SHARE") ? atof(getenv("G9_DECODE_SHARE")) : 0.5));
    bool in_chunk_ = false;                // inside a prefill chunk (no prefill-sized work)
    bool split_hop_ = false;               // layer split: the other slots' turn at each chunk's hand-off (breathe)
    double owed_ = 0;                      // decode time owed for prefill time spent, ms
    clk::time_point mark_;
    clk::time_point waited_;               // the decoding slots' last round outside a prefill (G9_SHARE_GRACE_MS)
    const double grace_ms_ = getenv("G9_SHARE_GRACE_MS") ? std::max(0.0, atof(getenv("G9_SHARE_GRACE_MS"))) : 0.0;
    const bool grace_auto_ = getenv("G9_SHARE_GRACE_MS") && std::string(getenv("G9_SHARE_GRACE_MS")) == "auto";
    const double grace_max_ = getenv("G9_SHARE_GRACE_MAX") ? std::max(0.0, atof(getenv("G9_SHARE_GRACE_MAX"))) : 1500.0;
    double rd_ms_tok_ = 0.5;               // measured GPU ms a prompt token (G9_SHARE_GRACE_MS=auto); 0.5: a first guess
    double paid_ms_ = 0;                   // decode time paid inside reads, ms (to leave it out of the read speed)
    bool split_fifo_ = false;              // G9_SPLIT_FIFO: oldest prompt first (next_prompt)
    bool split_train_ = false;             // G9_READ_TRAIN: short prompts read back to back (loop)
    static constexpr size_t TRAIN_MAX = 2048;   // a prompt (its unread part) this short joins the train
    std::vector<double> pl_ms_[2];         // plain steps of B slots (alone, beside the reader): running mean time, steps timed
    std::vector<int> pl_n_[2];
    double pr_ms_[2] = {0, 0}, pr_tok_[2] = {0, 0}; int pr_n_[2] = {0, 0};   // MTP cycles of 2 slots together
    unsigned rounds_ = 0;
    SlowWatch sw_;
    // ---- the reader
    static constexpr size_t RD_JUMP = 16;  // a prompt this many times shorter than what the reader has left does not wait for it
    static constexpr size_t RD_MIN = 64;   // tokens left to read from which a prompt goes to it
    std::unique_ptr<Qwen35> rd_;           // null: prompts are read in turns with decode
    std::thread rth_;
    std::mutex rmu_, arch_mu_;             // rmu_: rd_go_, rstop_
    std::condition_variable rcv_;
    bool rd_go_ = false, rstop_ = false, rd_done_ = false;   // rd_done_: under qm_
    int rd_slot_ = -1, rd_cus_ = 40;       // the slot lent to it (-1: idle)
    // G9_RD_SKIP (default 1): admit()'s log of where a long prompt leaves a slot's chat skips the slot lent to the reader,
    // whose cur the reader thread assigns meanwhile (a read of a vector being reallocated). 0: as 2.1.2
    const bool rd_skip_ = !getenv("G9_RD_SKIP") || atoi(getenv("G9_RD_SKIP")) != 0;
    // the client of slot s's request has left: stop reading (read_prompt / the reader catch it, fail() keeps what is valid)
    void gone_check(int s) const {
        if (s >= 0 && S_[s].job && S_[s].job->gone()) throw std::runtime_error("client gone");
    }
    // G9_READ_KEEP (default 1): a prompt read whose client left stops at the start of its next chunk, not between two layers,
    // and keeps what it read: a checkpoint of those tokens, and the slot holds them (fail()), so a retry of the same prompt
    // reads only the rest. 2.1.2 threw that work away: a prompt that takes longer to read than the client waits was read
    // from its start on every retry, and never finished (issue 35's loop). It costs at most one chunk's read after the
    // client left. 0: stop between two layers, keep nothing (2.1.2).
    const bool keep_read_ = !getenv("G9_READ_KEEP") || atoi(getenv("G9_READ_KEEP")) != 0;
    void gone_mid(int s) const { if (!keep_read_) gone_check(s); }   // between two layers of a chunk
    void gone_edge(int s, Qwen35 & m) {                               // at a chunk's start: every earlier chunk done, nothing of this one
        if (s < 0 || !S_[s].job || !S_[s].job->gone()) return;
        Slot & S = S_[s];
        const std::vector<int32_t> & T = S.job->T;
        const size_t n = (size_t) std::max(0, m.n_past());
        if (keep_read_ && S.job->r.imgs.empty() && n > S.cur.size() && n + 1 < T.size()) {
            m.prepare_checkpoint();
            S.ck->save(std::vector<int32_t>(T.begin(), T.begin() + n), m.stream());
            G9_CK(hipStreamSynchronize(m.stream()));
            S.kept = n;
            fprintf(stderr, "g9-server: slot %d: the client left while its prompt was read: the %zu tokens read so far are kept\n", s, n);
        }
        throw std::runtime_error("client gone");
    }
    void mark_read(int s, int pos) {   // GET /slots: after each chunk of the prompt
        if (s >= 0) live_[s].n_prompt_processed.store(std::max(0, pos - live_[s].n_prompt_cache.load(std::memory_order_relaxed)), std::memory_order_relaxed);
    }
    const float * rd_row_ = nullptr;
    std::string rd_err_;
    size_t rd_total_ = 0;
    std::atomic<size_t> rd_left_{0};
    size_t rd_fr_ = 0;                     // VRAM free before the reader was made (0 once its use has been logged)
    std::atomic<bool> rd_share_{false};    // other slots decode: it keeps to rd_cus_
    // The reader queues at most two layers ahead of the card. Expert rows grouped on the card (G9_MOE_DEV) need no readback a
    // layer, so without this a whole chunk was queued at once: a slot that began to write just after it waited behind up to
    // a chunk's work on every CU (pauses of 0.3 to 1.3 s with 4 slots), and set_cus came too late for it.
    struct ReadPace {
        hipEvent_t ev[2] = {};
        bool set[2] = {};
        unsigned k = 0;
        void wait() { if (set[k & 1]) G9_CK(hipEventSynchronize(ev[k & 1])); }   // the mark of two layers ago
        void mark(hipStream_t st) {
            const unsigned i = k & 1;
            if (!ev[i]) G9_CK(hipEventCreateWithFlags(&ev[i], hipEventDisableTiming));
            G9_CK(hipEventRecord(ev[i], st));
            set[i] = true; ++k;
        }
        ~ReadPace() { for (hipEvent_t e : ev) if (e) (void) hipEventDestroy(e); }
    } rd_pace_;                            // the reader's thread only
    const bool prof_ = getenv("G9_SRV_PROF") != nullptr;   // step profile in the request log (syncs after decode)
    int pf_steps_ = 0, pf_cols_ = 0;
    double pf_dec_ = 0, pf_pick_ = 0, pf_emit_ = 0;
    int pf_off_ = 0;                       // this engine's first slot in /metrics (--cards: an Engine a card)
    std::mutex qm_;
    std::condition_variable qcv_;
    std::deque<std::shared_ptr<Job>> q_;
    bool stop_ = false;
    std::thread th_;
    std::unique_ptr<LiveSlot[]> live_;
    int dev_ = 0;
public:
    void native_slots(g9native::Slots & slots) const override {
        for (int s = 0; s < n_slots() && !slots.full(); ++s)
            slots.add(live_[s].processing.load(std::memory_order_relaxed));
    }

    json slots_json(int id_offset = 0) const override {
        json arr = json::array();
        const int ns = (int) S_.size();
        for (int s = 0; s < ns; ++s) {
            const auto & ls = live_[s];
            const bool proc = ls.processing.load(std::memory_order_acquire);
            const int pt = ls.n_prompt_tokens.load(std::memory_order_relaxed);
            const int pc = ls.n_prompt_cache.load(std::memory_order_relaxed);
            const int pp = ls.n_prompt_processed.load(std::memory_order_relaxed);
            const int nd = ls.n_decoded.load(std::memory_order_relaxed);
            const int mt = ls.max_tokens.load(std::memory_order_relaxed);
            const int rem = (proc && mt > 0) ? std::max(0, mt - nd) : -1;
            arr.push_back(json{
                {"id", id_offset + s},
                {"id_task", proc ? ls.id_task.load(std::memory_order_relaxed) : 0},
                {"n_ctx", ls.n_ctx.load(std::memory_order_relaxed)},
                {"speculative", ls.speculative.load(std::memory_order_relaxed)},
                {"is_processing", proc},
                {"n_prompt_tokens", proc ? pt : 0},
                {"n_prompt_tokens_cache", pc},
                {"n_prompt_tokens_processed", proc ? pp : 0},
                {"params", {{"n_predict", mt}}},
                {"next_token", json::array({json{{"n_decoded", proc ? nd : 0}, {"n_remain", rem}}})},
            });
        }
        return arr;
    }
};

// Inkling 2 Mini: one sequence, requests in turn (the HTTP thread runs its request under the lock)
// --cards A,B (or G9_CARDS): the whole model on each card, an Engine a card with its share of the slots, and this router in
// front. A request runs on one card from start to end, so its reply is that card's reply. It goes to the card where it
// is expected to finish first: the tokens left to read there (a card that ran this conversation's last turn keeps it), plus a charge
// for every request the card already runs, plus a large one when all its slots are taken.
class Cards : public GenEngine {
public:
    Cards(const std::string & path, int n_ctx, int mtp_d, const std::string & mtp_file, int kv_type, int n_slots, int bmax, const std::vector<int> & devs) {
        tx = std::make_unique<Text>(path);
        const int n = (int) devs.size(), per = (n_slots + n - 1) / n;
        chat_resume_mb /= n;
        base_mb /= n; base_disk_mb /= n; base_per_card = n > 1;
        for (int d : devs) {
            fprintf(stderr, "g9-server: card %d: the whole model, %d slots\n", d, per);
            C_.emplace_back();
            C_.back().dev = d;
            C_.back().e = std::make_unique<Engine>(path, n_ctx, mtp_d, mtp_file, kv_type, per, std::min(bmax, per), d, n);
            C_.back().e->set_slot_base(per * ((int) C_.size() - 1));
        }
        per_ = per;
        G9_CK(hipSetDevice(devs[0]));
    }
    int n_slots() const override { return per_ * (int) C_.size(); }
    int n_embd() const override { return C_[0].e->n_embd(); }
    bool kv_host() const override { return C_[0].e->kv_host(); }
    void native_slots(g9native::Slots & slots) const override {
        for (const auto & card : C_) {
            if (slots.full()) break;
            card.e->native_slots(slots);
        }
    }
    json slots_json(int id_offset = 0) const override {
        json arr = json::array();
        int off = id_offset;
        for (const auto & c : C_) {
            for (auto & item : c.e->slots_json(off)) arr.push_back(std::move(item));
            off += c.e->n_slots();
        }
        return arr;
    }
    GenOut generate(const std::vector<int32_t> & T, const GenReq & r, const std::function<bool(const std::string &, bool)> & on_text) override {
        int c;
        {
            std::lock_guard<std::mutex> lk(mu_);
            c = r.scope ? int(r.scope->card % C_.size()) : route(T);
            ++C_[c].run;
            if (!r.scope) {
                auto & h = C_[c].hist;   // an earlier turn of this conversation is replaced
                for (size_t i = 0; i < h.size();) if (extends(T, h[i])) h.erase(h.begin() + i); else ++i;
                h.push_back(T);
                while ((int) h.size() > std::max(1, per_)) h.pop_front();
            }
        }
        struct Done { Cards & o; int c; ~Done() { std::lock_guard<std::mutex> lk(o.mu_); --o.C_[c].run; } } done{*this, c};
        return C_[c].e->generate(T, r, on_text);
    }

private:
    struct Card { int dev = 0, run = 0; std::unique_ptr<Engine> e; std::deque<std::vector<int32_t>> hist; };
    // T continues (or repeats, up to a tenth of it) the prompt P. The state is recurrent: a shorter shared start reuses nothing
    static bool extends(const std::vector<int32_t> & T, const std::vector<int32_t> & P) {
        size_t L = 0;
        while (L < P.size() && L < T.size() && P[L] == T[L]) ++L;
        return L * 10 >= P.size() * 9;
    }
    int route(const std::vector<int32_t> & T) {
        // tokens: a request beside another costs both about as long as reading this many more
        static const double share = getenv("G9_CARDS_SHARE") ? atof(getenv("G9_CARDS_SHARE")) : 3000;
        int best = 0;
        double bv = 1e30;
        for (int i = 0; i < (int) C_.size(); ++i) {
            size_t have = 0;
            for (auto & P : C_[i].hist) if (extends(T, P)) have = std::max(have, std::min(P.size(), T.size()));
            double v = (double) (T.size() - have) + share * C_[i].run + (C_[i].run >= per_ ? 1e7 * (C_[i].run - per_ + 1) : 0) + (double) C_[i].hist.size() / 64;
            if (v < bv) { bv = v; best = i; }
        }
        return best;
    }
    int per_ = 1;
    std::mutex mu_;        // run, hist
    std::vector<Card> C_;
};

class InkEngine : public GenEngine {
public:
    InkEngine(const std::string & path, int n_ctx, bool kv_q8, int dev = 0, const std::string & dflash = "") : n_ctx_(n_ctx), dev_(dev) {
        tx = std::make_unique<Text>(path);
        G9_CK(hipSetDevice(dev));   // the llama backend init leaves another card current; requests run on HTTP threads (card 0 unless set)
        f_.open(path);
        mc_ = load_config(f_);
        InkOptions o; o.n_ctx = n_ctx; o.kv_q8 = kv_q8;
        if (getenv("G9_INK_UB")) o.n_ubatch = atoi(getenv("G9_INK_UB"));
        // G9_INK_SPEC: drafts copied from the context, a step at most (0: off); FlintSpec picks how many a step
        is_.dmax = std::max(0, std::min({7, FlintSpec::envi("G9_INK_SPEC", INK_SPEC_DEFAULT), o.n_ubatch - 1}));
        is_.mn = std::max(2, FlintSpec::envi("G9_INK_SPEC_MIN", 4));
        is_.fixed = FlintSpec::envi("G9_INK_SPEC_FIXED", 0) != 0;
        static const double ms0[8] = {10.6, 13.8, 16.3, 18.5, 21.5, 24.3, 27.2, 29.2};   // MI50 UD-Q4, first measures
        std::copy(ms0, ms0 + 8, is_.ms);
        if (is_.dmax > 0) o.n_verify = is_.dmax + 1;
        m_ = std::make_unique<Inkling>(f_, mc_.ink, o);
        if (is_.dmax > 0 && !m_->chain_ok()) is_.dmax = 0;   // verify_seq needs the device embedding
        if (!dflash.empty() && is_.dmax == 0) fprintf(stderr, "g9-server: Inkling: no checks of drafts (G9_INK_SPEC=0): --dflash is not loaded\n");
        else if (!dflash.empty()) m_->drafter(dflash);
        if (is_.dmax > 0) fprintf(stderr, "g9-server: Inkling: drafts copied from the context, up to %d a step (G9_INK_SPEC=0: off)\n", is_.dmax);
        ck_ = std::make_unique<CheckpointStore>(m_->state_regions(), 4, ckpt_host_bytes());
        warmup();
    }
    // G9_WARMUP (default 1; --no-warmup): at load, a dummy prompt of one ubatch + 160 tokens through forward, its last
    // token's logits and one decode step, then reset (no state kept: the first request starts as before). The first
    // request paid the one-time costs (measured, Inkling-2-Mini UD-Q4_K_XL, 5848-token prompt: 7.09 s cold vs 6.16 s).
    void warmup() {
        if (getenv("G9_WARMUP") && atoi(getenv("G9_WARMUP")) == 0) return;
        const auto t0 = clk::now();
        Inkling & m = *m_;
        const int n = std::min(m.n_ubatch() + 160, n_ctx_ - 64);
        if (n < 2) return;
        std::vector<int32_t> w(n);
        for (int i = 0; i < n; ++i) w[i] = 1000 + (int32_t) ((int64_t) i * 7 % 997);
        m.reset();
        for (int a = 0; a < n - 1;) { const int k = std::min(m.n_ubatch(), n - 1 - a); m.forward(&w[a], k, false); a += k; }
        m.forward(&w[n - 1], 1, false);
        std::vector<float> lg(m.n_vocab());
        m.logits_to_host(lg.data());
        m.decode(w[0]);
        m.logits_to_host(lg.data());
        if (is_.dmax > 0) { m.verify_seq(&w[1], is_.dmax + 1); m.verify_keep(1); }   // a verify's kernels
        if (m.has_drafter()) { int32_t d[7]; float q[7]; m.draft(w[2], is_.dmax, d, q); }
        G9_CK(hipStreamSynchronize(m.stream()));
        m.reset();
        fprintf(stderr, "g9-server: warm-up %.2f s (--no-warmup skips)\n", std::chrono::duration<double>(clk::now() - t0).count());
    }
    int n_slots() const override { return 1; }
    int n_embd() const override { return mc_.ink.n_embd; }
    GenOut generate(const std::vector<int32_t> & T, const GenReq & r, const std::function<bool(const std::string &, bool)> & on_text) override {
        if (T.empty()) throw std::runtime_error("empty prompt");
        if (room_left(n_ctx_, T.size()) < 1) throw std::runtime_error("prompt longer than the context (" + std::to_string(n_ctx_) + ")");
        for (auto & im : r.imgs) {   // image rows: sequential spans only (Vision::sequential), inside the prompt, not its last token
            if (!im.seq || im.ny != 1 || !im.embd) throw std::runtime_error("internal: Inkling takes sequential image rows only");
            if (im.at < 0 || im.at + im.nx >= (int) T.size()) throw std::runtime_error("internal: an image span outside the prompt");
            if ((int) im.embd->size() != im.nx * mc_.ink.n_embd) throw std::runtime_error("internal: image rows are not the decoder width");
            if (im.id.empty()) throw std::runtime_error("internal: an image span without its identity");
        }
        std::lock_guard<std::mutex> lk(mu_);
        g9native::RunningSlot native_slot(native_active_);
        if (dev_) G9_CK(hipSetDevice(dev_));   // an HTTP thread: its current card is 0 (lazy buffers are made on it)
        Inkling & m = *m_;
        GenOut out;
        const int N = (int) T.size();
        out.n_prompt = N;
        auto t0 = clk::now();
        // a prefix length that cuts an image span: back to the span's start (a span is reused whole or recomputed)
        auto uncut = [&](size_t n) {
            for (auto & im : r.imgs) if ((size_t) im.at < n && n < (size_t) (im.at + im.nx)) return (size_t) im.at;
            return n;
        };
        // this request's image spans, by full identity (position, rows, image SHA-256)
        std::vector<ImgKey> req;
        for (auto & im : r.imgs) req.push_back({im.at, im.nx, im.id});
        // prefix reuse; else the longest checkpoint within the prefix T shares with the state (a checkpoint holds no
        // full-attention rows: those past the shared prefix may belong to another prompt now). Images: the shared
        // prefix ends at the first image span (of the state's or the request's) whose identity differs, whatever its
        // placeholder ids; a checkpoint is taken only if the image spans it holds are the request's.
        size_t L = 0;
        while (L < cur_.size() && L < T.size() && cur_[L] == T[L]) ++L;
        L = std::min(L, img_agree(cur_imgs_, req, L));
        if (g9cache::moved(scope_, r.scope, *ck_)) L = 0;
        if (!r.imgs.empty()) L = uncut(L);
        if (L < cur_.size() || L >= (size_t) N || m.n_past() != (int) cur_.size()) {
            const std::vector<int32_t> pre(T.begin(), T.begin() + std::min<size_t>(L, N - 1));
            size_t rr = ck_->restore_longest(pre, m.stream(), [&](const std::vector<int32_t> & p, const std::string & id) { return id == img_ident(req, p.size()); });
            if (rr > 0 && uncut(rr) != rr) rr = 0;   // never inside an image: cold (the safe fallback)
            if (rr == 0) m.reset();
            m.set_n_past((int) rr);
            cur_.assign(T.begin(), T.begin() + rr);
            L = rr;
        }
        if (ckpt_drop_past()) ck_->drop_after(L);
        cur_imgs_.clear();   // the state's spans: below L now, the request's as the prefill goes (whole spans)
        for (auto & k : req) if ((size_t) k.at < L) cur_imgs_.push_back(k);
        out.n_reused = (int) L;
        out.enc_hits = r.enc_hits;
        for (auto & im : r.imgs) {
            out.img_rows += im.nx;
            out.img_rows_reused += std::max(0, std::min((int) L, im.at + im.nx) - im.at);
        }
        std::vector<const float *> rows;   // forward_rows: a chunk's image rows (null: a text token)
        try {
            auto feed = [&](int a, int e) {
                while (a < e) {
                    const int n = std::min(m.n_ubatch(), e - a);
                    bool img = false;
                    if (!r.imgs.empty()) {
                        rows.assign(n, nullptr);
                        for (auto & im : r.imgs)
                            for (int t = std::max(a, im.at); t < std::min(a + n, im.at + im.nx); ++t) {
                                rows[t - a] = im.embd->data() + (size_t) (t - im.at) * mc_.ink.n_embd;
                                img = true;
                            }
                    }
                    if (img) m.forward_rows(&T[a], rows.data(), n);
                    else m.forward(&T[a], n, false);
                    cur_.insert(cur_.end(), T.begin() + a, T.begin() + a + n);
                    a += n;
                    if (a < N && ink_gone() && r.gone && r.gone->load(std::memory_order_relaxed)) throw ReadGone();
                }
            };
            // images: a checkpoint where the last image span ends, so a later question about the same images (an
            // edited tail) restores there instead of encoding nothing but prefilling every row again. Cold and warm
            // requests split the prefill at the same place.
            int z = 0;
            for (auto & im : r.imgs) z = std::max(z, im.at + im.nx);
            auto feed_images = [&](int a, int e) {
                if (a < z && z <= e && z < N - 1) {
                    feed(a, z);
                    ck_save(std::vector<int32_t>(T.begin(), T.begin() + z), req);
                    a = z;
                }
                feed(a, e);
            };
            if (edit_checkpoint) {
                ck_->prefill(T, (int) L, m.stream(), feed_images, [] {}, [&](size_t n) { return img_ident(req, n); });
            } else if ((int) L < N - 1) {
                feed_images((int) L, N - 1);
                ck_save(std::vector<int32_t>(T.begin(), T.end() - 1), req);
            }
            feed(std::max((int) L, N - 1), N);
            cur_imgs_ = req;
            Sampler smp(r.sp, m.n_vocab());
            if (r.grammar) smp.set_tool_grammar(*tx, *r.grammar);   // response_format (a lazy grammar from <|content_text|>)
            std::vector<float> lg(m.n_vocab());
            // sampling with top_k <= 64 (no grammar, logprobs or forced tool block): the device top-K, K values to the
            // host (the same token as the sampler over all logits). G9_INK_TOPK=0: the full row (A/B)
            static const bool topk_env = !getenv("G9_INK_TOPK") || atoi(getenv("G9_INK_TOPK")) != 0;
            const int tkK = topk_env && !r.grammar && r.logprobs < 0 && r.ink_call < 0 ? smp.topk_needed() : 0;
            int32_t tki[64]; float tkv[64];
            auto fetch = [&] { if (tkK > 0) m.topk_to_host(tkK, tki, tkv); else m.logits_to_host(lg.data()); };
            fetch();
            auto t1 = clk::now();
            out.t_prompt = std::chrono::duration<double>(t1 - t0).count();
            const int max_new = std::min(r.max_tokens, room_left(n_ctx_, N));
            size_t maxstop = 0;
            for (auto & x : r.stop) maxstop = std::max(maxstop, x.size());
            out.finish = "length";
            bool thought = false;
            // greedy chain (plain greedy: no penalties, grammar, logprobs or forced tool block): the token is the device
            // argmax, and decode i + 2 is queued before the host reads token i (its text, stops and streaming overlap
            // the GPU). A decode can run one token past the end: the state then holds that token too (cur_ says so).
            static const bool chain_env = !getenv("G9_INK_CHAIN") || atoi(getenv("G9_INK_CHAIN")) != 0;
            // drafts copied from the context (is_.dmax > 0, the device top-K is enough): the pending token and the drafts
            // in one verify_seq; each row's pick is taken as one token a step would, while it is the next draft.
            const bool spec = is_.dmax > 0 && tkK > 0;
            if (spec) {
                auto emit = [&](int32_t y) {   // false: the reply ends
                    smp.accept(y);
                    is_.tok(y);
                    if (tx->is_eog(y) || r.fim.stops(y)) { out.finish = "stop"; return false; }
                    const size_t before_piece = out.text.size();
                    out.text += tx->piece(y, !r.plain_completion);
                    ++out.n_gen;
                    static const std::string TXB = "<|content_text|>";
                    const size_t tb = out.text.rfind("<|content_");
                    const bool in_text = tb != std::string::npos && out.text.compare(tb, TXB.size(), TXB) == 0;
                    if (trim_new_stop(out.text, before_piece, r.stop, out.stop_word, r.plain_completion ? 0 : in_text ? tb + TXB.size() : std::string::npos)) {
                        out.finish = "stop"; return false;
                    }
                    if (out.n_gen >= max_new) return false;
                    const size_t safe = r.whole ? 0 : utf8_ok(out.text.substr(0, out.text.size() - std::min(out.text.size(), maxstop ? maxstop - 1 : 0)));
                    if (!on_text(out.text.substr(0, safe), false)) { out.finish = "cancelled"; return false; }
                    return true;
                };
                std::vector<int32_t> ri(8 * 64); std::vector<float> rv(8 * 64);
                long drafts = 0, kept = 0, dfl_drafts = 0, dfl_kept = 0;
                ip_.begin();
                int32_t y = max_new > 0 ? smp.sample_topk(tki, tkv, tkK) : 0;
                is_.begin();
                for (bool more = max_new > 0; more;) {
                    if (!emit(y)) break;
                    int32_t dr[8], rows[8];
                    cur_.push_back(y);   // the text so far for the lookup (the pending token's cache row comes below)
                    int nd = is_.choose(dr, std::min({is_.find(cur_.data(), (int) cur_.size(), dr), max_new - out.n_gen, is_.dmax}));
                    cur_.pop_back();
                    // nothing to copy: the DFlash2 drafter (--dflash)
                    const int room = std::min(max_new - out.n_gen, is_.dmax);
                    bool dfl = false;
                    const auto td = clk::now();
                    if (nd <= 0 && room > 0 && m.has_drafter() && m.n_past() + 9 < n_ctx_ && ip_.on()) {
                        float q[8];
                        const int n = m.draft(y, room, dr, q);
                        if (n > 0) { dfl = true; nd = ip_.choose(q, n, is_.ms); ip_.drafted(std::chrono::duration<double, std::milli>(clk::now() - td).count()); }
                    }
                    const auto ta = clk::now();
                    if (nd <= 0) {
                        m.decode(y);
                        cur_.push_back(y);
                        fetch();
                        y = smp.sample_topk(tki, tkv, tkK);
                        is_.time(0, std::chrono::duration<double, std::milli>(clk::now() - ta).count());
                        if (dfl) ip_.step(1, std::chrono::duration<double, std::milli>(clk::now() - td).count(), is_.ms[0]);
                        continue;
                    }
                    rows[0] = y;
                    std::copy(dr, dr + nd, rows + 1);
                    m.verify_seq(rows, nd + 1);
                    m.topk_rows(nd + 1, tkK, ri.data(), rv.data());
                    int j = 0;
                    for (;;) {
                        const int32_t u = smp.sample_topk(&ri[(size_t) j * tkK], &rv[(size_t) j * tkK], tkK);
                        if (j < nd && u == dr[j]) {   // the draft is the sampler's own pick
                            ++j;
                            if (!emit(u)) { more = false; break; }
                            continue;
                        }
                        y = u;
                        break;
                    }
                    m.verify_keep(j + 1);   // the cache keeps the pending token and the drafts taken
                    cur_.insert(cur_.end(), rows, rows + j + 1);
                    if (dfl) { dfl_drafts += nd; dfl_kept += j; ip_.step(j + 1, std::chrono::duration<double, std::milli>(clk::now() - td).count(), is_.ms[0]); }
                    else { drafts += nd; kept += j; is_.seen(nd, j); }
                    if (more) is_.time(nd, std::chrono::duration<double, std::milli>(clk::now() - ta).count());
                }
                if (dfl_drafts > 0) fprintf(stderr, "g9-server: Inkling DFlash2 drafts checked %ld, kept %ld (%.0f %%)\n", dfl_drafts, dfl_kept, 100.0 * dfl_kept / dfl_drafts);
                if (drafts > 0) fprintf(stderr, "g9-server: Inkling drafts %ld, kept %ld (%.0f %%)\n", drafts, kept, 100.0 * kept / drafts);
            }
            const bool chain = !spec && chain_env && m.chain_ok() && smp.topk_needed() == 1 && !r.grammar && r.logprobs < 0 && r.ink_call < 0;
            int read = 0, launched = 0;
            std::vector<int32_t> got;   // the tokens read so far (chain)
            if (chain) { m.argmax_async(0); if (launched < max_new) { m.decode_next(); m.argmax_async(1); ++launched; } }
            while (!spec && out.n_gen < max_new) {
                int32_t y;
                if (chain) {
                    y = m.argmax_wait(read & 1);
                    if (launched < max_new) { m.decode_next(); m.argmax_async(read & 1); ++launched; }
                    ++read; got.push_back(y);
                } else
                    y = tkK > 0 ? smp.sample_topk(tki, tkv, tkK) : smp.sample(lg.data());
                if (r.ink_call >= 0 && (y == r.ink_text || (y == r.ink_think && thought))) y = r.ink_call;
                if (y == r.ink_think) thought = true;
                if (!smp.allowed(y)) y = smp.sample_allowed(lg.data(), y);   // the grammar refuses it: the sampler's pick among the allowed tokens
                smp.accept(y);
                if (tx->is_eog(y) || r.fim.stops(y)) { out.finish = "stop"; break; }
                if (r.logprobs >= 0) out.lps.push_back(token_logprob(lg.data(), (int) lg.size(), y, r.logprobs));
                const size_t before_piece = out.text.size();
                out.text += tx->piece(y, !r.plain_completion);   // Inkling's reply blocks are control tokens (Text::inkling_parse)
                ++out.n_gen;
                bool stopped = false;
                // a request's stop string ends the reply in a text block only (not in thinking or a tool call);
                // the template's own stops (control tokens, "<|...") anywhere
                static const std::string TXB = "<|content_text|>";
                const size_t tb = out.text.rfind("<|content_");
                const bool in_text = tb != std::string::npos && out.text.compare(tb, TXB.size(), TXB) == 0;
                stopped = trim_new_stop(out.text, before_piece, r.stop, out.stop_word, r.plain_completion ? 0 : in_text ? tb + TXB.size() : std::string::npos);
                if (stopped) { out.finish = "stop"; break; }
                if (out.n_gen >= max_new) break;
                const size_t safe = r.whole ? 0 : utf8_ok(out.text.substr(0, out.text.size() - std::min(out.text.size(), maxstop ? maxstop - 1 : 0)));
                if (!on_text(out.text.substr(0, safe), false)) { out.finish = "cancelled"; break; }
                if (chain) continue;   // decoded already (cur_ below)
                m.decode(y);
                cur_.push_back(y);
                fetch();
            }
            if (chain) {   // the tokens the queued decodes fed: 0 .. launched - 1 (one may not be read yet)
                G9_CK(hipStreamSynchronize(m.stream()));
                for (int i = 0; i < launched; ++i) cur_.push_back(i < read ? got[i] : m.argmax_wait(i & 1));
            }
            out.t_gen = std::chrono::duration<double>(clk::now() - t1).count();
        } catch (const ReadGone &) {   // G9_INK_GONE: the client left while its prompt was read
            if (r.imgs.empty() && m.n_past() == (int) cur_.size() && cur_.size() > L) {
                ck_save(cur_, req);   // a retry, or another request in between, goes on from here
                G9_CK(hipStreamSynchronize(m.stream()));
                fprintf(stderr, "g9-server: the client left while its prompt was read: the %zu tokens read so far are kept\n", cur_.size());
            } else { m.reset(); cur_.clear(); cur_imgs_.clear(); }
            out.finish = "cancelled";
            out.t_prompt = std::chrono::duration<double>(clk::now() - t0).count();
        } catch (...) {
            m.reset(); cur_.clear(); cur_imgs_.clear();   // the state is unknown after an error: the next request restores or starts over
            throw;
        }
        fprintf(stderr, "g9-server: prompt %d (%d reused) %.2f s, %d generated (%s), %.1f tok/s\n", out.n_prompt, out.n_reused, out.t_prompt,
                out.n_gen, out.finish.c_str(), out.t_gen > 0 ? out.n_gen / out.t_gen : 0.0);
        if (!r.imgs.empty())
            fprintf(stderr, "g9-server: images %zu, rows %d: encoder cache hits %d, decoder prefix reused %d of %d image rows (%d of %d tokens)\n",
                    r.imgs.size(), out.img_rows, out.enc_hits, out.img_rows_reused, out.img_rows, out.n_reused, out.n_prompt);
        on_text(out.text, true);
        return out;
    }
private:
    GGUFFile f_;
    ModelConfig mc_;
    std::unique_ptr<Inkling> m_;
    FlintSpec is_;
    InkPace ip_;                 // the DFlash2 drafter's
    static constexpr int INK_SPEC_DEFAULT = 7;
    std::unique_ptr<CheckpointStore> ck_;
    std::vector<int32_t> cur_;   // the tokens the state holds
    g9cache::Scope scope_;       // the session the state belongs to (X-Ruby-Session), or none
    // the image spans the state holds, by full identity (src/core/img_ident.h)
    std::vector<ImgKey> cur_imgs_;
    void ck_save(const std::vector<int32_t> & p, const std::vector<ImgKey> & req) { ck_->save(p, m_->stream(), img_ident(req, p.size())); }
    int n_ctx_;
    int dev_ = 0;   // the card (G9_INK_CARDS, ink_card)
    std::mutex mu_;
};

// Flint (arch "flint"): one sequence, InkEngine's way without images or the greedy chain. Prefix reuse, else the longest
// checkpoint (the sliding-window rings, Flint::state_regions) within the prefix the request shares with the state; the
// full-attention rows below it are the state's own. Tokens and stop strings as Engine::emit (the template's preserved
// control tokens printed into the reply).
class FlintEngine : public GenEngine {
public:
    FlintEngine(const std::string & path, int n_ctx, int dev = 0) : n_ctx_(n_ctx), dev_(dev) {
        tx = std::make_unique<Text>(path);
        G9_CK(hipSetDevice(dev));
        f_.open(path);
        mc_ = load_config(f_);
        FlintOptions o; o.n_ctx = n_ctx; o.swa_keep = flint_swa_keep();
        if (getenv("G9_FLINT_UB")) o.n_ubatch = atoi(getenv("G9_FLINT_UB"));
        fs_.init(FLINT_SPEC_DEFAULT);   // G9_FLINT_SPEC: drafts copied from the context a cycle at most (0: off), flint_spec.h
        fs_.dmax = std::max(0, std::min(fs_.dmax, o.n_ubatch - 1));
        if (fs_.dmax > 0) o.spec_rows = fs_.dmax + 1;
        m_ = std::make_unique<Flint>(f_, mc_.flint, o);
        if (fs_.dmax > 0) fprintf(stderr, "g9-server: Flint: drafts copied from the context, up to %d a step (G9_FLINT_SPEC=0: off)\n", fs_.dmax);
        ck_ = std::make_unique<CheckpointStore>(m_->state_regions(), flint_ckpt_vram(), ckpt_host_bytes());
        warmup();
    }
    // VRAM checkpoints (G9_FLINT_CKPT_VRAM, default 0: host RAM only; a ring set is ~400 MB with the default keep)
    static int flint_ckpt_vram() { return getenv("G9_FLINT_CKPT_VRAM") ? std::max(0, atoi(getenv("G9_FLINT_CKPT_VRAM"))) : 0; }
    // G9_FLINT_SWA_KEEP (default 4096): extra sliding-window ring rows (~0.29 GB), so a new request that shares all but
    // the last n_ubatch + keep tokens of the state (a reply's reasoning left out of the history, an edited last
    // message) goes back without a checkpoint
    static int flint_swa_keep() { return getenv("G9_FLINT_SWA_KEEP") ? std::max(0, atoi(getenv("G9_FLINT_SWA_KEEP"))) : 4096; }
    // G9_WARMUP (default 1): one ubatch + 160 tokens and a decode step at load (the kernels' code objects load lazily:
    // the first prefill paid ~0.9 s), then reset
    void warmup() {
        if (getenv("G9_WARMUP") && atoi(getenv("G9_WARMUP")) == 0) return;
        const auto t0 = clk::now();
        Flint & m = *m_;
        const int n = std::min(m.n_ubatch() + 160, n_ctx_ - 64);
        if (n < 2) return;
        std::vector<int32_t> w(n);
        for (int i = 0; i < n; ++i) w[i] = 1000 + (int32_t) ((int64_t) i * 7 % 997);
        m.reset();
        for (int a = 0; a < n - 1;) { const int k = std::min(m.n_ubatch(), n - 1 - a); m.forward(&w[a], k, false); a += k; }
        m.forward(&w[n - 1], 1, false);
        std::vector<float> lg(m.n_vocab());
        m.logits_to_host(lg.data());
        m.decode(w[0]);
        m.logits_to_host(lg.data());
        if (fs_.dmax > 0 && n >= fs_.dmax + 2) { m.forward(&w[1], fs_.dmax + 1, true); m.logits_to_host(lg.data(), fs_.dmax); }   // a verify's kernels
        G9_CK(hipStreamSynchronize(m.stream()));
        m.reset();
        fprintf(stderr, "g9-server: warm-up %.2f s (--no-warmup skips)\n", std::chrono::duration<double>(clk::now() - t0).count());
    }
    int n_slots() const override { return 1; }
    int n_embd() const override { return mc_.flint.n_embd; }
    GenOut generate(const std::vector<int32_t> & T, const GenReq & r, const std::function<bool(const std::string &, bool)> & on_text) override {
        if (T.empty()) throw std::runtime_error("empty prompt");
        if (room_left(n_ctx_, T.size()) < 1) throw std::runtime_error("prompt longer than the context (" + std::to_string(n_ctx_) + ")");
        if (!r.imgs.empty()) throw std::runtime_error("Flint takes text only");
        std::lock_guard<std::mutex> lk(mu_);
        g9native::RunningSlot native_slot(native_active_);
        if (dev_) G9_CK(hipSetDevice(dev_));
        Flint & m = *m_;
        GenOut out;
        const int N = (int) T.size();
        out.n_prompt = N;
        auto t0 = clk::now();
        size_t L = 0;
        while (L < cur_.size() && L < T.size() && cur_[L] == T[L]) ++L;
        L = std::min<size_t>(L, N - 1);   // at least the last prompt token is read (its logits)
        if (g9cache::moved(scope_, r.scope, *ck_)) L = 0;
        if (L > 0 && L < cur_.size() && m.n_past() == (int) cur_.size() && (int) L >= m.rewind_min()) {
            m.set_n_past((int) L);   // the rings still hold the window before L: back without a checkpoint
            cur_.resize(L);
        }
        if (L < cur_.size() || m.n_past() != (int) cur_.size()) {
            const std::vector<int32_t> pre(T.begin(), T.begin() + L);
            size_t rr = ck_->restore_longest(pre, m.stream(), [](const std::vector<int32_t> &, const std::string &) { return true; });
            if (rr == 0) m.reset();
            m.set_restored((int) rr);
            cur_.assign(T.begin(), T.begin() + rr);
            L = rr;
        }
        if (ckpt_drop_past()) ck_->drop_after(L);
        out.n_reused = (int) L;
        try {
            auto feed = [&](int a, int e) {
                while (a < e) {
                    const int n = std::min(m.n_ubatch(), e - a);
                    m.forward(&T[a], n, false);
                    cur_.insert(cur_.end(), T.begin() + a, T.begin() + a + n);
                    a += n;
                    if (a < N && ink_gone() && r.gone && r.gone->load(std::memory_order_relaxed)) throw ReadGone();
                }
            };
            if (edit_checkpoint) {
                ck_->prefill(T, (int) L, m.stream(), feed, [] {}, [](size_t) { return std::string(); });
            } else if ((int) L < N - 1) {
                feed((int) L, N - 1);
                ck_->save(std::vector<int32_t>(T.begin(), T.end() - 1), m.stream(), "");
            }
            feed(std::max((int) L, N - 1), N);
            Sampler smp(r.sp, m.n_vocab());
            if (r.grammar) smp.set_tool_grammar(*tx, *r.grammar);
            std::vector<float> lg(m.n_vocab());
            m.logits_to_host(lg.data());
            auto t1 = clk::now();
            out.t_prompt = std::chrono::duration<double>(t1 - t0).count();
            const int max_new = std::min(r.max_tokens, room_left(n_ctx_, N));
            size_t maxstop = 0;
            for (auto & x : r.stop) maxstop = std::max(maxstop, x.size());
            out.finish = "length";
            // G9_THINK_ROOM (default on): the thinking closes at three quarters of max_tokens (at least 512 tokens left for
            // the answer; a cap under 1024 is left as it is) or at the client's thinking budget, with a closing sentence and
            // </think> read at once, so a reply that keeps thinking (a loop) still ends with an answer
            int think_budget = 0, n_think = 0;
            bool in_think = false, wrap_now = false;
            std::vector<int32_t> wrap_toks;
            if (r.think_room && r.think_end >= 0 && r.logprobs < 0) {
                think_budget = max_new >= 1024 ? max_new - std::min(std::max(512, max_new / 4), max_new / 2) : 0;
                if (r.think_max > 0) think_budget = think_budget ? std::min(think_budget, r.think_max) : r.think_max;
                in_think = r.think_open;
                if (think_budget > 0) {   // as the slots do: the sentence as plain text, then </think>
                    wrap_toks = tx->tokenize("\n\n" + r.think_msg + "\n", false, false);
                    // Flint's template puts the answer right after </think> (Qwen's puts "\n\n"): nothing more, or the
                    // reply would start with a blank text (beside a tool call too)
                    for (int32_t t : tx->tokenize("</think>", false, true)) wrap_toks.push_back(t);
                }
            }
            // the sampler's token for a logits row (the tool grammar's pick when it refuses the plain one)
            auto pick = [&]() {
                int32_t y = smp.sample(lg.data());
                if (!smp.allowed(y)) y = smp.sample_allowed(lg.data(), y);
                return y;
            };
            // the reply takes token y (picked on lg): false when it ends there (out.finish set)
            auto emit = [&](int32_t y) {
                smp.accept(y);
                fs_.tok(y);
                if (tx->is_eog(y) || r.fim.stops(y)) { out.finish = "stop"; return false; }
                if (r.logprobs >= 0) out.lps.push_back(token_logprob(lg.data(), (int) lg.size(), y, r.logprobs));
                const size_t before_piece = out.text.size();
                out.text += tx->piece(y, std::binary_search(r.keep.begin(), r.keep.end(), y));
                ++out.n_gen;
                if (trim_new_stop(out.text, before_piece, r.stop, out.stop_word)) { out.finish = "stop"; return false; }
                if (out.n_gen >= max_new) return false;
                if (think_budget > 0) {
                    if (y == r.think_end) in_think = false;
                    else if (y == r.think_start) in_think = true;
                    else if (in_think) ++n_think;
                    if (in_think && n_think >= think_budget && utf8_ok(out.text) == out.text.size()) wrap_now = true;
                }
                const size_t safe = r.whole ? 0 : utf8_ok(out.text.substr(0, out.text.size() - std::min(out.text.size(), maxstop ? maxstop - 1 : 0)));
                if (!on_text(out.text.substr(0, safe), false)) { out.finish = "cancelled"; return false; }
                return true;
            };
            // speculative (fs_.dmax > 0): the pending token and the drafts copied from the context (flint_spec.h) in one
            // forward; each row's pick is taken as one token a step would, while it is the next draft. Same text.
            int32_t y = max_new > 0 ? pick() : 0;
            // the thinking reached its budget (wrap_now): the tokens not yet in the cache (pre), the closing sentence and
            // </think> in one forward, then the answer's first token. false: no room left, the reply goes on as it was
            auto close_think = [&](const int32_t * pre, int npre) {
                wrap_now = false;
                const int k = (int) wrap_toks.size();
                if (k == 0 || max_new - out.n_gen - k < 1) { think_budget = 0; return false; }
                fprintf(stderr, "g9-server: Flint: thinking closed at %d tokens, %d left for the answer\n", n_think, max_new - out.n_gen - k);
                think_budget = 0; in_think = false;
                // the pending token first, as a decode step: the cache is then the one a draft's verify row leaves (the same
                // arithmetic), so the text is the same with and without drafts
                for (int i = 0; i < npre; ++i) { m.decode(pre[i]); cur_.push_back(pre[i]); }
                const std::vector<int32_t> & v = wrap_toks;
                for (int32_t t : wrap_toks) {
                    smp.accept(t);
                    fs_.tok(t);
                    out.text += tx->piece(t, std::binary_search(r.keep.begin(), r.keep.end(), t));
                    ++out.n_gen;
                }
                for (int a = 0; a < (int) v.size();) { const int n = std::min(m.n_ubatch(), (int) v.size() - a); m.forward(&v[a], n, false); a += n; }
                cur_.insert(cur_.end(), v.begin(), v.end());
                m.logits_to_host(lg.data());
                y = pick();
                return true;
            };
            long spec_drafts = 0, spec_kept = 0;
            fs_.begin();
            for (bool more = max_new > 0; more;) {
                if (!emit(y)) break;
                if (wrap_now && close_think(&y, 1)) continue;
                int32_t dr[8], rows[8];
                int nd = 0;
                if (fs_.dmax > 0) {
                    cur_.push_back(y);   // the text so far for the lookup (the pending token's cache row comes below)
                    nd = fs_.choose(dr, std::min({fs_.find(cur_.data(), (int) cur_.size(), dr), max_new - out.n_gen, m.verify_rows(fs_.dmax + 1) - 1}));
                    cur_.pop_back();
                }
                const auto ta = clk::now();
                if (nd <= 0) {
                    m.decode(y);
                    cur_.push_back(y);
                    m.logits_to_host(lg.data());
                    y = pick();
                    if (fs_.dmax > 0) fs_.time(0, std::chrono::duration<double, std::milli>(clk::now() - ta).count());
                    continue;
                }
                rows[0] = y;
                std::copy(dr, dr + nd, rows + 1);
                const int p0 = m.n_past();
                m.forward(rows, nd + 1, true);
                int j = 0;
                for (;;) {
                    m.logits_to_host(lg.data(), j);
                    const int32_t u = pick();
                    if (j < nd && u == dr[j]) {   // the draft is the sampler's own pick
                        ++j;
                        if (!emit(u)) { more = false; break; }
                        if (wrap_now) break;
                        continue;
                    }
                    y = u;
                    break;
                }
                cur_.insert(cur_.end(), rows, rows + j + 1);   // the cache keeps the pending token and the drafts taken
                m.set_n_past(p0 + j + 1);
                spec_drafts += nd; spec_kept += j;
                fs_.seen(nd, j);
                if (more && wrap_now) {   // on a draft: its row is in the cache; with no room left, the next token from its row
                    if (!close_think(nullptr, 0)) { m.logits_to_host(lg.data(), j); y = pick(); }
                    continue;
                }
                if (more) fs_.time(nd, std::chrono::duration<double, std::milli>(clk::now() - ta).count());
            }
            if (spec_drafts > 0) fprintf(stderr, "g9-server: Flint drafts %ld, kept %ld (%.0f %%)\n", spec_drafts, spec_kept, 100.0 * spec_kept / spec_drafts);
            out.t_gen = std::chrono::duration<double>(clk::now() - t1).count();
        } catch (const ReadGone &) {
            if (m.n_past() == (int) cur_.size() && cur_.size() > L) {
                ck_->save(cur_, m.stream(), "");
                G9_CK(hipStreamSynchronize(m.stream()));
                fprintf(stderr, "g9-server: the client left while its prompt was read: the %zu tokens read so far are kept\n", cur_.size());
            } else { m.reset(); cur_.clear(); }
            out.finish = "cancelled";
            out.t_prompt = std::chrono::duration<double>(clk::now() - t0).count();
        } catch (...) {
            m.reset(); cur_.clear();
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
    std::unique_ptr<Flint> m_;
    FlintSpec fs_;
    // G9_FLINT_SPEC default 7, the draft count chosen a step by expected tokens a ms (MI50 UD-Q4, greedy 400 tokens, same
    // text: proofreading 122 -> 220 tok/s, rewrite 122 -> 134, story 132 -> 132; proofreading at depth 8K 110 -> 167, 32K 93 -> 123)
    static constexpr int FLINT_SPEC_DEFAULT = 7;
    std::unique_ptr<CheckpointStore> ck_;
    std::vector<int32_t> cur_;   // the tokens the state holds
    g9cache::Scope scope_;       // the session the state belongs to (X-Ruby-Session), or none
    int n_ctx_;
    int dev_ = 0;
    std::mutex mu_;
};

#include "g9-server-solo.inc"   // SoloEngine: Cascade-3, NemoChonk, Gemma 4

// Inkling 2 Mini with --slots N > 1: Engine's scheduler for Inkling. One engine thread owns the GPU: a new request takes
// the idle slot sharing the longest prefix with its prompt (else the least recently used), restores that slot's longest
// checkpoint if needed and prefills the rest (the other slots wait for it); then every step the active slots decode
// together (Inkling::decode_batch, one graph a batch size). Per token the reply rules of InkEngine (control-token text,
// stop strings in text blocks only, the forced tool block, the grammar's pick among allowed tokens). Greedy runs from
// the device top-1 of each row (no greedy chain: that is the single-slot InkEngine's).
class InkSlots : public GenEngine {
public:
    InkSlots(const std::string & path, int n_ctx, bool kv_q8, int n_slots, int dev = 0) : n_ctx_(n_ctx), dev_(dev) {
        tx = std::make_unique<Text>(path);
        G9_CK(hipSetDevice(dev));
        f_.open(path);
        mc_ = load_config(f_);
        InkOptions o; o.n_ctx = n_ctx; o.kv_q8 = kv_q8; o.n_slots = std::max(2, std::min(8, n_slots));
        if (getenv("G9_INK_UB")) o.n_ubatch = atoi(getenv("G9_INK_UB"));
        m_ = std::make_unique<Inkling>(f_, mc_.ink, o);
        S_.resize(m_->n_slots());
        native_live_ = std::make_unique<std::atomic<bool>[]>(S_.size());
        for (std::size_t s = 0; s < S_.size(); ++s)
            native_live_[s].store(false, std::memory_order_relaxed);
        const int nv = std::max(1, 4 / (int) S_.size());
        for (int s = 0; s < (int) S_.size(); ++s) {   // a store a slot (each slot's state keeps its addresses)
            m_->use_slot(s);
            S_[s].ck = std::make_unique<CheckpointStore>(m_->state_regions(), nv, ckpt_host_bytes() / S_.size());
        }
        m_->use_slot(0);
        warmup();
        th_ = std::thread([this] { G9_CK(hipSetDevice(dev_)); loop(); });
    }
    ~InkSlots() {
        { std::lock_guard<std::mutex> lk(qm_); stop_ = true; }
        qcv_.notify_all();
        if (th_.joinable()) th_.join();
    }
    // G9_WARMUP (default 1): a dummy prompt through slot 0, then one batched step of each size 2 .. N (their graphs
    // captured at load), then every slot reset
    void warmup() {
        if (getenv("G9_WARMUP") && atoi(getenv("G9_WARMUP")) == 0) return;
        const auto t0 = clk::now();
        Inkling & m = *m_;
        const int n = std::min(m.n_ubatch() + 160, n_ctx_ - 64);
        if (n < 2) return;
        std::vector<int32_t> w(n);
        for (int i = 0; i < n; ++i) w[i] = 1000 + (int32_t) ((int64_t) i * 7 % 997);
        m.use_slot(0); m.reset();
        for (int a = 0; a < n;) { const int k = std::min(m.n_ubatch(), n - a); m.forward(&w[a], k, false); a += k; }
        std::vector<int> sl, tk;
        for (int s = 0; s < (int) S_.size(); ++s) { sl.push_back(s); tk.push_back(w[s]); }
        for (int B = 2; B <= (int) S_.size(); ++B) m.decode_batch(sl.data(), tk.data(), B);
        std::vector<int32_t> ki(S_.size()); std::vector<float> kv(S_.size());
        m.topk_rows((int) S_.size(), 1, ki.data(), kv.data());
        for (int s = 0; s < (int) S_.size(); ++s) { m.use_slot(s); m.reset(); }
        m.use_slot(0);
        G9_CK(hipStreamSynchronize(m.stream()));
        fprintf(stderr, "g9-server: warm-up %.2f s (--no-warmup skips)\n", std::chrono::duration<double>(clk::now() - t0).count());
    }
    int n_slots() const override { return (int) S_.size(); }
    void native_slots(g9native::Slots & slots) const override {
        for (int s = 0; s < n_slots() && !slots.full(); ++s)
            slots.add(native_live_[s].load(std::memory_order_relaxed));
    }
    int n_embd() const override { return mc_.ink.n_embd; }
    GenOut generate(const std::vector<int32_t> & T, const GenReq & r, const std::function<bool(const std::string &, bool)> & on_text) override {
        if (T.empty()) throw std::runtime_error("empty prompt");
        if (room_left(n_ctx_, T.size()) < 1) throw std::runtime_error("prompt longer than the context (" + std::to_string(n_ctx_) + ")");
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
        fprintf(stderr, "g9-server: prompt %d (%d reused) %.2f s, %d generated (%s), %.1f tok/s\n", j->out.n_prompt, j->out.n_reused,
                j->out.t_prompt, j->out.n_gen, j->out.finish.c_str(), j->out.t_gen > 0 ? j->out.n_gen / j->out.t_gen : 0.0);
        on_text(j->out.text, true);
        return j->out;
    }

private:
    struct Slot {
        std::vector<int32_t> cur;          // the tokens the slot's state holds
        g9cache::Scope scope;              // the session the state belongs to, or none
        std::vector<ImgKey> cur_imgs;      // the image spans it holds (InkEngine's cur_imgs_)
        std::unique_ptr<CheckpointStore> ck;
        std::shared_ptr<Job> job;
        uint64_t used = 0;
        bool done = false, thought = false;
        int32_t y = -1;                    // the last token emitted, not yet fed
        std::unique_ptr<Sampler> smp;
        int max_new = 0, tkK = 0;          // tkK: the device top-K the sampler draws from (0: the full row)
        size_t maxstop = 0;
        clk::time_point t1;
    };

    void publish(Job & j, const std::string & t, bool fin) {
        { std::lock_guard<std::mutex> lk(j.mu); if (fin) j.fin = true; else { j.text = t; j.fresh = true; } }
        j.cv.notify_one();
    }

    // the token for slot S from row b of the last forward / decode_batch (ki / kv: that row's top tkK, when tkK > 0)
    int32_t pick(Slot & S, int b, const int32_t * ki, const float * kv, std::vector<float> & lg) {
        const GenReq & r = S.job->r;
        int32_t y;
        if (S.tkK > 0) y = S.smp->sample_topk(ki, kv, S.tkK);
        else { m_->logits_to_host(lg.data(), b); y = S.smp->sample(lg.data()); }
        if (r.ink_call >= 0 && (y == r.ink_text || (y == r.ink_think && S.thought))) y = r.ink_call;
        if (y == r.ink_think) S.thought = true;
        if (!S.smp->allowed(y)) {   // the grammar refuses it: the sampler's pick among the allowed tokens
            if (S.tkK > 0) m_->logits_to_host(lg.data(), b);
            y = S.smp->sample_allowed(lg.data(), y);
        }
        S.smp->accept(y);
        return y;
    }

    // emit token y for slot S (lg: its row when logprobs are asked); false: the request is done
    bool emit(Slot & S, int32_t y, const std::vector<float> & lg) {
        Job & j = *S.job;
        GenOut & out = j.out;
        const GenReq & r = j.r;
        if (S.done) return false;
        if (j.cancel || j.gone()) { j.cancel = true; out.finish = "cancelled"; S.done = true; return false; }
        if (tx->is_eog(y) || r.fim.stops(y)) { out.finish = "stop"; S.done = true; return false; }
        if (r.logprobs >= 0) out.lps.push_back(token_logprob(lg.data(), (int) lg.size(), y, r.logprobs));
        const size_t before_piece = out.text.size();
        out.text += tx->piece(y, !r.plain_completion);   // Inkling's reply blocks are control tokens (Text::inkling_parse)
        ++out.n_gen;
        // a request's stop string ends the reply in a text block only; the template's own stops ("<|...") anywhere
        static const std::string TXB = "<|content_text|>";
        const size_t tb = out.text.rfind("<|content_");
        const bool in_text = tb != std::string::npos && out.text.compare(tb, TXB.size(), TXB) == 0;
        if (trim_new_stop(out.text, before_piece, r.stop, out.stop_word, r.plain_completion ? 0 : in_text ? tb + TXB.size() : std::string::npos)) { out.finish = "stop"; S.done = true; return false; }
        if (out.n_gen >= S.max_new) { out.finish = "length"; S.done = true; return false; }
        const size_t safe = r.whole ? 0 : utf8_ok(out.text.substr(0, out.text.size() - std::min(out.text.size(), S.maxstop ? S.maxstop - 1 : 0)));
        publish(j, out.text.substr(0, safe), false);
        return true;
    }

    void finish(int s) {
        Slot & S = S_[s];
        Job & j = *S.job;
        j.out.t_gen = std::chrono::duration<double>(clk::now() - S.t1).count();
        publish(j, "", true);
        S.job.reset();
        native_live_[s].store(false, std::memory_order_relaxed);
        S.smp.reset();
        S.used = ++tick_;
    }

    void start(int s) {
        Slot & S = S_[s];
        Job & j = *S.job;
        GenOut & out = j.out;
        const std::vector<int32_t> & T = j.T;
        const GenReq & r = j.r;
        const int N = (int) T.size();
        out.n_prompt = N;
        out.finish = "length";
        S.max_new = std::min(r.max_tokens, room_left(n_ctx_, N));
        S.maxstop = 0;
        for (auto & x : r.stop) S.maxstop = std::max(S.maxstop, x.size());
        S.done = false; S.thought = false;
        for (auto & im : r.imgs) {   // image rows (InkEngine's rules): sequential spans inside the prompt, not its last token
            if (!im.seq || im.ny != 1 || !im.embd) throw std::runtime_error("internal: Inkling takes sequential image rows only");
            if (im.at < 0 || im.at + im.nx >= N) throw std::runtime_error("internal: an image span outside the prompt");
            if ((int) im.embd->size() != im.nx * mc_.ink.n_embd) throw std::runtime_error("internal: image rows are not the decoder width");
            if (im.id.empty()) throw std::runtime_error("internal: an image span without its identity");
        }
        Inkling & m = *m_;
        m.use_slot(s);
        const auto t0 = clk::now();
        // prefix reuse and checkpoints as InkEngine: a span is reused whole (position, rows, image SHA-256) or recomputed
        auto uncut = [&](size_t n) {
            for (auto & im : r.imgs) if ((size_t) im.at < n && n < (size_t) (im.at + im.nx)) return (size_t) im.at;
            return n;
        };
        std::vector<ImgKey> req;
        for (auto & im : r.imgs) req.push_back({im.at, im.nx, im.id});
        size_t L = 0;
        while (L < S.cur.size() && L < T.size() && S.cur[L] == T[L]) ++L;
        L = std::min(L, img_agree(S.cur_imgs, req, L));
        if (g9cache::moved(S.scope, r.scope, *S.ck)) L = 0;
        if (!r.imgs.empty()) L = uncut(L);
        if (L < S.cur.size() || L >= (size_t) N || m.n_past() != (int) S.cur.size()) {
            const std::vector<int32_t> pre(T.begin(), T.begin() + std::min<size_t>(L, N - 1));
            size_t rr = S.ck->restore_longest(pre, m.stream(), [&](const std::vector<int32_t> & p, const std::string & id) { return id == img_ident(req, p.size()); });
            if (rr > 0 && uncut(rr) != rr) rr = 0;
            if (rr == 0) m.reset();
            m.set_n_past((int) rr);
            S.cur.assign(T.begin(), T.begin() + rr);
            L = rr;
        }
        if (ckpt_drop_past()) S.ck->drop_after(L);
        S.cur_imgs.clear();
        for (auto & k : req) if ((size_t) k.at < L) S.cur_imgs.push_back(k);
        out.n_reused = (int) L;
        out.enc_hits = r.enc_hits;
        for (auto & im : r.imgs) {
            out.img_rows += im.nx;
            out.img_rows_reused += std::max(0, std::min((int) L, im.at + im.nx) - im.at);
        }
        std::vector<const float *> rows;   // forward_rows: a chunk's image rows (null: a text token)
        auto feed = [&](int a, int e) {
            while (a < e) {
                const int n = std::min(m.n_ubatch(), e - a);
                bool img = false;
                if (!r.imgs.empty()) {
                    rows.assign(n, nullptr);
                    for (auto & im : r.imgs)
                        for (int t = std::max(a, im.at); t < std::min(a + n, im.at + im.nx); ++t) {
                            rows[t - a] = im.embd->data() + (size_t) (t - im.at) * mc_.ink.n_embd;
                            img = true;
                        }
                }
                if (img) m.forward_rows(&T[a], rows.data(), n);
                else m.forward(&T[a], n, false);
                S.cur.insert(S.cur.end(), T.begin() + a, T.begin() + a + n);
                a += n;
                if (a < N && ink_gone() && j.gone()) throw ReadGone();   // the other slots wait while this one reads
            }
        };
        auto ck_save = [&](const std::vector<int32_t> & p) { S.ck->save(p, m.stream(), img_ident(req, p.size())); };
        int z = 0;   // a checkpoint where the last image span ends (InkEngine's)
        for (auto & im : r.imgs) z = std::max(z, im.at + im.nx);
        if (edit_checkpoint) {
            // For images keep the existing fixed cut at the last image end. An extra text cut
            // could evict that snapshot on a slot with room for only two checkpoints.
            S.ck->prefill(T, (int) L, m.stream(), feed, [] {},
                          [&](size_t n) { return img_ident(req, n); }, z, z == 0);
        } else if ((int) L < N - 1) {
            int a = (int) L;
            if (a < z && z < N - 1) { feed(a, z); ck_save(std::vector<int32_t>(T.begin(), T.begin() + z)); a = z; }
            feed(a, N - 1);
            ck_save(std::vector<int32_t>(T.begin(), T.end() - 1));
        }
        S.cur_imgs = req;
        feed(std::max((int) L, N - 1), N);
        S.smp = std::make_unique<Sampler>(r.sp, m.n_vocab());
        if (r.grammar) S.smp->set_tool_grammar(*tx, *r.grammar);
        static const bool topk_env = !getenv("G9_INK_TOPK") || atoi(getenv("G9_INK_TOPK")) != 0;
        S.tkK = topk_env && !r.grammar && r.logprobs < 0 && r.ink_call < 0 ? S.smp->topk_needed() : 0;
        std::vector<float> lg(m.n_vocab());
        int32_t ki[64]; float kv[64];
        if (S.tkK > 0) m.topk_to_host(S.tkK, ki, kv);
        S.t1 = clk::now();
        out.t_prompt = std::chrono::duration<double>(S.t1 - t0).count();
        // row 0 of the last forward: logits_to_host(out, 0) reads it (the forward's one row)
        if (S.tkK > 0) S.y = S.smp->sample_topk(ki, kv, S.tkK), S.y = fix_first(S, S.y, lg);
        else S.y = pick(S, 0, nullptr, nullptr, lg);
        emit(S, S.y, lg);
    }
    // the first token's rules after a top-K draw (as pick)
    int32_t fix_first(Slot & S, int32_t y, std::vector<float> & lg) {
        const GenReq & r = S.job->r;
        if (r.ink_call >= 0 && (y == r.ink_text || (y == r.ink_think && S.thought))) y = r.ink_call;
        if (y == r.ink_think) S.thought = true;
        if (!S.smp->allowed(y)) {
            m_->logits_to_host(lg.data(), 0);
            y = S.smp->sample_allowed(lg.data(), y);
        }
        S.smp->accept(y);
        return y;
    }

    // one decode step of the active slots: decode_batch (chunks of up to 8), one top-K over the rows, then each picks
    void step(const std::vector<int> & act) {
        Inkling & m = *m_;
        std::vector<float> lg(m.n_vocab());
        for (size_t c0 = 0; c0 < act.size(); c0 += 8) {
            const int B = (int) std::min(act.size() - c0, (size_t) 8);
            std::vector<int> sl(act.begin() + c0, act.begin() + c0 + B), tk(B);
            for (int b = 0; b < B; ++b) tk[b] = S_[sl[b]].y;
            m.decode_batch(sl.data(), tk.data(), B);
            int K = 1;
            for (int b = 0; b < B; ++b) K = std::max(K, S_[sl[b]].tkK);
            std::vector<int32_t> ki((size_t) B * K); std::vector<float> kv((size_t) B * K);
            m.topk_rows(B, K, ki.data(), kv.data());
            for (int b = 0; b < B; ++b) {
                Slot & S = S_[sl[b]];
                S.cur.push_back(S.y);
                // the device top-K is sorted: the sampler's top tkK are the row's first tkK
                const int32_t y = pick(S, b, &ki[(size_t) b * K], &kv[(size_t) b * K], lg);
                S.y = y;
                if (emit(S, y, lg) && (int) S.cur.size() + 1 >= n_ctx_) { S.job->out.finish = "length"; S.done = true; }
            }
        }
    }

    void loop() {
        for (;;) {
            std::vector<int> started;
            std::vector<size_t> reuse;   // a started slot's prefix shared with its prompt (for the gauges)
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
                        if (S_[s].scope == q_.front()->r.scope) while (L < c.size() && L < T.size() && c[L] == T[L]) ++L;
                        if (best < 0 || L > bl || (L == bl && S_[s].used < S_[best].used)) { best = s; bl = L; }
                    }
                    if (best < 0) break;
                    S_[best].job = q_.front(); q_.pop_front();
                    native_live_[best].store(true, std::memory_order_relaxed);
                    started.push_back(best); reuse.push_back(bl);
                }
            }
            for (size_t i = 0; i < started.size(); ++i) {
                const int s = started[i];
                g_pf.begin(s, (int) (S_[s].job->T.size() - reuse[i]), (int) reuse[i]);
                try { start(s); }
                catch (const ReadGone &) {   // G9_INK_GONE: the client left while its prompt was read
                    Slot & S = S_[s];
                    Job & j = *S.job;
                    j.cancel = true; j.out.finish = "cancelled"; S.done = true; S.t1 = clk::now();
                    m_->use_slot(s);
                    if (j.r.imgs.empty() && m_->n_past() == (int) S.cur.size() && S.cur.size() > (size_t) j.out.n_reused) {
                        S.ck->save(S.cur, m_->stream());   // a retry, or another request in between, goes on from here
                        G9_CK(hipStreamSynchronize(m_->stream()));
                        fprintf(stderr, "g9-server: slot %d: the client left while its prompt was read: the %zu tokens read so far are kept\n", s, S.cur.size());
                    } else { S.cur.clear(); S.cur_imgs.clear(); m_->reset(); }
                }
                catch (const std::exception & e) {
                    S_[s].job->err = e.what(); S_[s].done = true; S_[s].cur.clear();
                    m_->use_slot(s); m_->reset();
                }
                g_pf.end(s);
            }
            std::vector<int> act;
            for (int s = 0; s < (int) S_.size(); ++s) {
                if (S_[s].job && S_[s].done) finish(s);
                else if (S_[s].job) act.push_back(s);
            }
            if (act.empty()) continue;
            try { step(act); }
            catch (const std::exception & e) {
                for (int s : act) { S_[s].job->err = e.what(); S_[s].done = true; S_[s].cur.clear(); m_->use_slot(s); m_->reset(); }
            }
            for (int s : act) if (S_[s].job && S_[s].done) finish(s);
        }
    }

    GGUFFile f_;
    ModelConfig mc_;
    std::unique_ptr<Inkling> m_;
    std::vector<Slot> S_;
    std::unique_ptr<std::atomic<bool>[]> native_live_;
    int n_ctx_;
    int dev_ = 0;   // the card (G9_INK_CARDS, ink_card)
    uint64_t tick_ = 0;
    std::mutex qm_;
    std::condition_variable qcv_;
    std::deque<std::shared_ptr<Job>> q_;
    bool stop_ = false;
    std::thread th_;
};

#include "g9-accept.h"
#include "g9-image-cache.h"
#include "g9-server-glimmer.inc"   // Muse Glimmer 1.5: GlimmerEngine (DFlash-2 + lookup drafts), GlimmerImages (--mmproj)

// GET /metrics (Prometheus text). llama.cpp's metric names where one exists, so dashboards made for llama-server
// work; ruby_* otherwise. Token and time counters grow when a request finishes.
struct Metrics {
    std::mutex mu;
    uint64_t req_ok = 0, req_err = 0, n_prompt = 0, n_reused = 0, n_gen = 0;
    double t_prompt = 0, t_gen = 0;
    std::atomic<int> inflight{0};
};
static Metrics g_met;
static g9cache::Registry prompt_cache;   // one immutable model/configuration per server process
static uint64_t keyed_requests = 0, keyed_hits = 0, keyed_reused = 0;   // guarded by g_met.mu

static json cache_snapshot() {   // GET /ruby/v1/cache: the session counters. No keys, sessions or per-request numbers
    json j = prompt_cache.snapshot();
    std::lock_guard<std::mutex> lock(g_met.mu);
    j["keyed_requests"] = keyed_requests;
    j["keyed_hits"] = keyed_hits;
    j["keyed_tokens_reused"] = keyed_reused;
    return j;
}

static GenOut gen_counted(GenEngine & eng, const std::vector<int32_t> & T, const GenReq & r,
                          const std::function<bool(const std::string &, bool)> & on_text) {
    struct In { In() { g9guard::beat(); ++g_met.inflight; } ~In() { --g_met.inflight; } } in;
    const g9guard::Running run(r.gone);
    try {
        GenOut o = eng.generate(T, r, [&](const std::string & t, bool fin) { g9guard::beat(); return on_text(t, fin); });
        if (g9guard::ended && o.finish == "cancelled") throw std::runtime_error("ended");
        std::lock_guard<std::mutex> lk(g_met.mu);
        ++g_met.req_ok; g_met.n_prompt += o.n_prompt - o.n_reused; g_met.n_reused += o.n_reused; g_met.n_gen += o.n_gen;
        if (r.scope && r.scope->keyed) {
            ++keyed_requests;
            keyed_hits += o.n_reused > 0;
            keyed_reused += o.n_reused;
        }
        g_met.t_prompt += o.t_prompt; g_met.t_gen += o.t_gen;
        return o;
    } catch (...) {
        { std::lock_guard<std::mutex> lk(g_met.mu); ++g_met.req_err; }
        if (!g9guard::ended) throw;
        if (r.gone) r.gone->store(false);   // the server ended it, the client is still there: it gets the error
        throw std::runtime_error("the server is stopping; the reply is not complete");
    }
}

static std::string rand_id(const char * pre) {
    static std::atomic<uint64_t> n{0};
    char b[64]; snprintf(b, sizeof b, "%s%llx%llx", pre, (unsigned long long) time(nullptr), (unsigned long long) ++n);
    return b;
}

#include "g9-server-plug.inc"   // PlugEngine: an engine behind the plug-in point (--engine)
#include "server_diag.inc"   // GET /v1/diag: bug-report facts, the log tail, throttle visibility
// A request ready for the engine, whatever API it came in by: prompt tokens, sampler, grammar, and the parser that
// splits the reply text into reasoning, content and tool calls.
struct Prep {
    g9api::ToolGuard tools;   // strict schemas and checked batches (off: calls stream as they are written)
    std::string warning;      // what the client should know about its reply: the X-Ruby-Warning header, and `warnings` in a chat completion
    std::shared_ptr<common_chat_params> cp = std::make_shared<common_chat_params>();
    std::vector<int32_t> toks;
    GenReq g;
    bool stream = false;
    bool open_think = false;  // Dory 2.0: a reply that ends inside its thinking is the answer (answer_in_thinking)
    std::function<common_chat_msg(const std::string &, bool)> parse;
    std::function<size_t(const std::string &)> consumed;   // Inkling: see StreamGuard::consumed_end
};
struct Reply {
    common_chat_msg msg;
    GenOut o;
};
// not streamed: the whole reply, parsed with the same rescue as streaming; a half-read call is given as the text it
// was, not as a call
// G9_WHOLE_PROBE (default 1): a request answered in one piece (no stream) stops when its client leaves. Its socket is looked
// at once a second (as a stream's KeepAlive does) and the request ends as cancelled. 2.1.2 never set `gone` for these: a
// client that timed out left its request reading and writing to the end, holding a slot, while its retry queued behind
// it. 0: run to the end (2.1.2).
static bool whole_probe() { static const bool on = !getenv("G9_WHOLE_PROBE") || atoi(getenv("G9_WHOLE_PROBE")) != 0; return on; }
static Reply run_whole(GenEngine & eng, const Prep & p, const httplib::Request * rq = nullptr) {
    Reply r;
    std::unique_ptr<KeepAlive> watch;
    if (rq && p.g.gone && whole_probe())
        watch = std::make_unique<KeepAlive>([](const char *, size_t) { return true; }, std::chrono::milliseconds(0), "", p.g.gone,
                                            [rq] { return !rq->is_connection_closed(); });
    GenReq g = p.g;
    g.whole = true;
    r.o = gen_counted(eng, p.toks, g, [&g](const std::string &, bool) { return !(g.gone && g.gone->load()); });
    watch.reset();
    StreamGuard guard;
    guard.consumed_end = p.consumed;
    if (p.tools.active) {
        p.tools.final(guard, r.o.text, r.o.finish, p.parse, [] { return rand_id("call_"); });
        r.msg = guard.prev;
        if (p.open_think && answer_in_thinking(r.msg, r.o.finish)) { r.msg.content = r.msg.reasoning_content; r.msg.reasoning_content.clear(); }
        return r;
    }
    guard.step(r.o.text, true, p.parse);
    r.msg = guard.prev;
    r.msg.role = "assistant";
    if ((r.o.finish == "stop" && guard.unfinished_call()) || cut_in_call(guard, r.o.finish)) { r.msg.tool_calls.clear(); r.msg.content = text_after_thinking(r.o.text, r.msg); }
    if (p.open_think && answer_in_thinking(r.msg, r.o.finish)) { r.msg.content = r.msg.reasoning_content; r.msg.reasoning_content.clear(); }
    return r;
}
// streamed: each delta to on_diff (false: the client is gone, the request is cancelled); guard holds what was sent
static GenOut run_streamed(GenEngine & eng, const Prep & p, StreamGuard & guard, const std::function<bool(const common_chat_msg_diff &)> & on_diff) {
    guard.consumed_end = p.consumed;
    auto answer = [&](GenOut & out) {   // the client has the thinking already: the same text again, as the answer
        if (!p.open_think || !answer_in_thinking(guard.prev, out.finish)) return;
        common_chat_msg_diff d;
        d.content_delta = guard.prev.reasoning_content;
        guard.prev.content = d.content_delta;
        if (!on_diff(d)) out.finish = "cancelled";
    };
    if (p.tools.active) {   // calls are held, then checked and sent as one batch
        GenOut out = gen_counted(eng, p.toks, p.g, [&](const std::string & text, bool final) {
            return final || g9api::ToolGuard::live(guard, text, p.parse, on_diff);
        });
        if (out.finish == "cancelled" || (p.g.gone && p.g.gone->load())) { out.finish = "cancelled"; return out; }
        for (auto & d : p.tools.final(guard, out.text, out.finish, p.parse, [] { return rand_id("call_"); }))
            if (!on_diff(d)) { out.finish = "cancelled"; break; }
        answer(out);
        return out;
    }
    GenOut out = gen_counted(eng, p.toks, p.g, [&](const std::string & text, bool final) {
        for (auto & d : guard.step(text, final, p.parse)) if (!on_diff(d)) return false;
        return true;
    });
    answer(out);
    return out;
}
// the reply message as OpenAI JSON, every tool call with an id
static std::string utf8_clean(const std::string & s) {   // invalid UTF-8 bytes as U+FFFD (a model can write any bytes)
    return json::parse(json(s).dump(-1, ' ', false, json::error_handler_t::replace)).get<std::string>();
}
static json oai_message(const common_chat_msg & msg0) {
    common_chat_msg msg = msg0;
    msg.content = utf8_clean(msg.content);
    msg.reasoning_content = utf8_clean(msg.reasoning_content);
    for (auto & tc : msg.tool_calls) { tc.name = utf8_clean(tc.name); tc.arguments = utf8_clean(tc.arguments); }
    json mj = json::parse(msg.to_json_oaicompat().dump());
    mj["role"] = "assistant";
    if (mj.contains("tool_calls")) for (auto & tc : mj["tool_calls"]) if (!tc.contains("id") || tc["id"].get<std::string>().empty()) tc["id"] = rand_id("call_");
    return mj;
}
static int64_t file_size(const std::string & p) {
    FILE * f = fopen(p.c_str(), "rb");
    if (!f) return 0;
    fseeko(f, 0, SEEK_END);
    const int64_t n = (int64_t) ftello(f);
    fclose(f);
    return n;
}

// Inkling's card. G9_INK_CARDS (default 1): --cards N (or G9_CARDS=N) puts Inkling on card N; with several cards it runs
// on the first, with a note (one Inkling a server); a layer, tensor or row split is not Inkling's, also noted. 0: 2.1.2's
// way (card 0, the options ignored without a word).
static int ink_card(const std::string & cards_arg) {
    const char * e = getenv("G9_INK_CARDS");
    if (e && atoi(e) == 0) return 0;
    for (const char * v : {"G9_SPLIT", "G9_TSPLIT", "G9_RSPLIT"})
        if (const char * x = getenv(v); x && *x) fprintf(stderr, "g9-server: Inkling runs on one card: %s=%s is not used\n", v, x);
    if (cards_arg.empty()) return 0;
    std::vector<int> c;
    for (size_t i = 0; i < cards_arg.size();) {
        size_t k = cards_arg.find(',', i);
        if (k == std::string::npos) k = cards_arg.size();
        c.push_back(std::stoi(cards_arg.substr(i, k - i)));
        i = k + 1;
    }
    int nd = 0;
    G9_CK(hipGetDeviceCount(&nd));
    for (int d : c) if (d < 0 || d >= nd) throw std::runtime_error("--cards " + cards_arg + ": no card " + std::to_string(d));
    if (c.size() > 1) fprintf(stderr, "g9-server: Inkling runs on one card: --cards %s, card %d used (--slots for several chats)\n", cards_arg.c_str(), c[0]);
    return c[0];
}

namespace g9 { void launch_vram_default(); }   // launch_vram.cpp
int clef_main(int argc, char ** argv);
// What a kept base prompt depends on besides its tokens: the model files, this program, the KV type and every G9_ setting (those
// of the base prompts themselves aside). Anything else: its files are not used.
static std::string base_prompt_key(const std::string & model, const std::string & drafter, const std::string & mtp, int kv_type) {
    std::string k = "kv " + std::to_string(kv_type);
    std::vector<std::string> files{model, drafter, mtp, "/proc/self/exe"};
    for (auto & a : adapter_specs) {   // --lora: other weights, other states; a PEFT directory by its two files
        for (const char * in : {"", "/adapter_config.json", "/adapter_model.safetensors"}) files.push_back(a.path + in);
        k += " lora " + std::to_string(a.scale);
    }
    if (const char * e = getenv("G9_ADAPTER"); e && *e) files.push_back(e);
    if (const size_t at = model.rfind("-00001-of-"); at != std::string::npos)   // a model in several files: the others too
        for (int i = 2, n = std::min(999, atoi(model.c_str() + at + 10)); i <= n; ++i) files.push_back(std::string(model).replace(at + 1, 5, std::to_string(100000 + i).substr(1)));
    for (const std::string & f : files) {
        struct stat st{};
        if (f.empty() || ::stat(f.c_str(), &st) != 0) continue;
        k += "\n" + std::to_string((long long) st.st_size) + " " + std::to_string((long long) st.st_mtim.tv_sec) + "." + std::to_string((long) st.st_mtim.tv_nsec) + " " + std::to_string((unsigned long long) st.st_ino);
    }
    std::vector<std::string> env;
    for (char ** e = environ; *e; ++e) if (!strncmp(*e, "G9_", 3) && strncmp(*e, "G9_BASE_", 8)) env.push_back(*e);
    std::sort(env.begin(), env.end());
    for (auto & e : env) k += "\n" + e;
    return k;
}
static int run(int argc, char ** argv) {
    if (argc>1 && std::string(argv[1])=="--clef") return clef_main(argc,argv);
    std::string cards_arg = getenv("G9_CARDS") ? getenv("G9_CARDS") : "";   // --cards A,B
    g9guard::save = [] { if (BaseCache::any()) BaseCache::flush_all(); };   // base prompts not on the disk yet
    g9guard::install();
    g9diag::log_init();   // stderr unchanged; its last 200 lines kept for /v1/diag
    if (const char * e = getenv("G9_EDIT_CHECKPOINT")) edit_checkpoint = atoi(e) != 0;   // --edit-checkpoint also turns it on
    if (const char * e = getenv("G9_SYS_CHECKPOINT")) sys_checkpoint = atoi(e) != 0;     // --sys-checkpoint also turns it on
    if (const char * e = getenv("G9_CHAT_RESUME_MB")) chat_resume_mb = (size_t) std::max(0, atoi(e));   // --chat-resume MB
    auto env_n = [](const char * k, auto & v) { if (const char * e = getenv(k)) v = std::max(0, atoi(e)); };
    env_n("G9_BASE_CACHE_MB", base_mb); env_n("G9_BASE_CARD_MB", base_card_mb); env_n("G9_BASE_DISK_MB", base_disk_mb);
    env_n("G9_BASE_CARD_IDLE", base_card_idle); env_n("G9_BASE_RAM_IDLE", base_ram_idle); env_n("G9_BASE_MIN", base_min);
    if (const char * e = getenv("G9_BASE_DIR")) base_dir = e;
    if (const char * e = getenv("G9_CHAT_RESUME_MIN")) chat_resume_min = std::max(1, atoi(e));
    if (argc >= 2 && argv[1][0] == '-' && argv[1][1] == '-') return g9rag::rag_main(argc, argv);   // no chat model: --embed / --rerank only
    if (argc < 2) {
        fprintf(stderr, "usage: g9-server MODEL.gguf [--host H] [--port P] [--ctx N] [--mtp D|auto] [--mtp-file F|none] [--alias NAME] [--no-think]\n"
                        "                 [--kv q8_0|tq4] [--api-key KEY | --api-key-file F] [--slots N] [--batch-max B] [--mmproj F]\n"
                        "                 [--draft-vocab N] [--mtp-gap G] [--edit-checkpoint] [--sys-checkpoint] [--chat-resume MB]\n"
                        "                 [--base-cache MB] [--base-dir DIR] [--base-disk MB] [--base-card MB] [--base-card-idle S] [--base-ram-idle S]\n"
                        "                 [--lora PATH[:SCALE]] [--lora-scaled PATH SCALE] (repeatable, one card)\n"
                        "                 [--dflash-file F] [--dflash-n-max N]   (Muse Glimmer: DFlash-2 drafts)\n"
                        "                 [--engine auto|off|NAME] [--engine-check]   (engines written for one file and card)\n"
                        "                 [--chat-template NAME|JINJA | --chat-template-file F] [--chat-template-kwargs JSON]\n"
                        "                 [--video-fps F] [--video-max-frames N] [--video-dir D]\n"
                        "                 [--embed EMB.gguf] [--rerank RERANK.gguf] [--embed-ctx N]\n"
                        "                 [--temp T] [--top-p P] [--top-k K] [--min-p P] [--presence-penalty P]\n"
                        "                 [--frequency-penalty P] [--repeat-penalty P] [--repeat-last-n N]   (request defaults)\n"
                        "       g9-server --embed EMB.gguf [--rerank RERANK.gguf] [--host H] [--port P] ...   (embeddings / reranking only)\n");
        return 1;
    }
    if (const char * e = getenv("G9_DFLASH")) dflash_path = e;
    std::string host = "127.0.0.1", alias, mtp_file, api_key, mmproj, video_dir;
    std::string tmpl_kwargs_arg = getenv("G9_CHAT_TEMPLATE_KWARGS") ? getenv("G9_CHAT_TEMPLATE_KWARGS") : "";
    json default_tmpl_kwargs = json::object();
    VideoOpts video_def;
    int port = 8080, n_ctx = 32768, mtp_d = -1, n_slots = 1, bmax = 4;   // mtp_d -1: not given (the head file's depth, else off); -2: auto
    int vocab_arg = -1, dfl_n_max = -1;
    float gap_arg = -1;
    int kv_type = 0;
    bool think_default = true, ctx_given = false, bmax_given = false;
    bool temp_given = false, top_k_given = false;
    SamplerParams sp_def;   // --temp ... --repeat-last-n: what a request gets for the fields it leaves out
    g9rag::Rag rag;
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
        else if (a == "--mtp") { const std::string v = next(); mtp_d = v == "auto" ? -2 : std::stoi(v); }
        else if (a == "--mtp-gap") gap_arg = std::stof(next());
        else if (a == "--mtp-file") mtp_file = next();
        else if (a == "--dflash") dflash_path = next();
        else if (a == "--adapter") setenv("G9_ADAPTER", next().c_str(), 1);   // a LoRA GGUF, or off (adapter.h)
        else if (a == "--adapter-scale") setenv("G9_ADAPTER_SCALE", next().c_str(), 1);
        else if (a == "--lora" || a == "--lora-scaled") {
            try {
                const std::string path = next();
                if (a == "--lora") adapter_specs.push_back(adapter_stack_spec(path));
                else adapter_specs.push_back({path, adapter_stack_scale(next())});
            } catch (const std::exception & e) { fprintf(stderr, "%s\n", e.what()); return 1; }
        }
        else if (a == "--dflash-file") dflash_path = next();   // Muse Glimmer: the DFlash-2 drafter (Qwen4: as --dflash)
        else if (a == "--dflash-n-max") dfl_n_max = std::stoi(next());   // Muse Glimmer: drafts a DFlash-2 cycle at most (1 .. 15)
        else if (a == "--draft-vocab") vocab_arg = std::max(0, std::stoi(next()));
        else if (a == "--edit-checkpoint") edit_checkpoint = true;
        else if (a == "--sys-checkpoint") sys_checkpoint = true;
        else if (a == "--chat-resume") chat_resume_mb = (size_t) std::max(0, std::stoi(next()));
        else if (a == "--base-cache") base_mb = (size_t) std::max(0, std::stoi(next()));
        else if (a == "--base-card") base_card_mb = (size_t) std::max(0, std::stoi(next()));
        else if (a == "--base-disk") base_disk_mb = (size_t) std::max(0, std::stoi(next()));
        else if (a == "--base-dir") base_dir = next();
        else if (a == "--base-card-idle") base_card_idle = std::max(0, std::stoi(next()));
        else if (a == "--base-ram-idle") base_ram_idle = std::max(0, std::stoi(next()));
        else if (a == "--engine") engine_mode = next();   // auto, off or the name of a plugged-in engine
        else if (a == "--engine-check") engine_check = true;
        else if (a == "--no-warmup") setenv("G9_WARMUP", "0", 1);   // no load-time warm-up (Engine / InkEngine warmup)
        else if (a == "--alias") alias = next();
        else if (a == "--no-think") think_default = false;
        else if (a == "--temp") { sp_def.temp = std::stof(next()); temp_given = true; }
        else if (a == "--top-p") sp_def.top_p = std::stof(next());
        else if (a == "--top-k") { sp_def.top_k = std::stoi(next()); top_k_given = true; }
        else if (a == "--min-p") sp_def.min_p = std::stof(next());
        else if (a == "--presence-penalty") sp_def.pres_pen = std::stof(next());
        else if (a == "--frequency-penalty") sp_def.freq_pen = std::stof(next());
        else if (a == "--repeat-penalty") sp_def.rep_pen = std::stof(next());
        else if (a == "--repeat-last-n") sp_def.pen_last_n = std::stoi(next());
        else if (a == "--kv") {
            const std::string v = next();
            if (v == "f16") kv_type = 0;
            else if (v == "q8_0") kv_type = 1;
            else if (v == "tq4") kv_type = 2;
            else if (v == "f16-q8_0") kv_type = 3;   // Muse Glimmer: only V in q8_0
            else { fprintf(stderr, "g9-server: unknown --kv %s (expected f16, q8_0, tq4, or f16-q8_0 for Muse Glimmer)\n", v.c_str()); return 1; }
        }
        else if (a == "--slots") n_slots = std::max(1, std::stoi(next()));
        else if (a == "--batch-max") { bmax = std::max(1, std::stoi(next())); bmax_given = true; }
        else if (a == "--mmproj") {
            mmproj = next();
            struct stat sb;
            if (stat(mmproj.c_str(), &sb) == 0) vision_vram = (size_t) sb.st_size + vision_reserve_extra();   // and its work buffers
        }
        else if (a == "--cards") cards_arg = next();
        else if (a == "--video-fps") video_def.fps = std::stof(next());
        else if (a == "--video-max-frames") video_def.max_frames = std::max(1, std::stoi(next()));
        else if (a == "--video-dir") video_dir = next();
        else if (a == "--chat-template-file") {
            const std::string p = next();
            try { (void) Text::resolve_chat_template(p, true); } catch (const std::exception & e) { fprintf(stderr, "g9-server: %s\n", e.what()); return 1; }
            setenv("G9_CHAT_TEMPLATE_FILE", p.c_str(), 1);
            unsetenv("G9_CHAT_TEMPLATE");
        }
        else if (a == "--chat-template") {
            const std::string v = next();
            try { (void) Text::resolve_chat_template(v, false); } catch (const std::exception & e) { fprintf(stderr, "g9-server: %s\n", e.what()); return 1; }
            setenv("G9_CHAT_TEMPLATE", v.c_str(), 1);
            unsetenv("G9_CHAT_TEMPLATE_FILE");
        }
        else if (a == "--chat-template-kwargs") tmpl_kwargs_arg = next();
        else if (rag.arg(a, next)) {}
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 1; }
    }
    if (!tmpl_kwargs_arg.empty()) {
        try {
            default_tmpl_kwargs = json::parse(tmpl_kwargs_arg);
            if (!default_tmpl_kwargs.is_object()) throw std::invalid_argument("must be a JSON object");
            if (default_tmpl_kwargs.contains("enable_thinking") && !default_tmpl_kwargs["enable_thinking"].is_boolean()) throw std::invalid_argument("enable_thinking must be true or false");
        } catch (const std::exception & e) {
            fprintf(stderr, "g9-server: invalid --chat-template-kwargs / G9_CHAT_TEMPLATE_KWARGS: %s\n", e.what());
            return 1;
        }
    }
    try {
        if (adapter_specs.empty()) adapter_specs = adapter_stack_from_env();
        check_adapter_stack_mode(adapter_specs, !dflash_path.empty() || cards_arg.find(',') != std::string::npos);
    } catch (const std::exception & e) { fprintf(stderr, "%s\n", e.what()); return 1; }
    if (alias.empty()) { alias = argv[1]; alias = alias.substr(alias.find_last_of('/') + 1); }
    // embedding / reranker models first: the chat model's fit check then sees the VRAM they hold
    try {   // Qwen4 writes about 6 % faster with its launch arguments in VRAM and kernel code fetched ahead; Cascade-3 slows down. Before the first HIP call
        GGUFFile ff;
        ff.open(argv[1]);
        if (ff.arch() == "qwen4exp") g9::launch_vram_default();
    } catch (const std::exception &) {}   // said below, with the rest of the checks
    try { rag.load(); } catch (const std::exception & e) { fprintf(stderr, "g9-server: %s\n", e.what()); return 1; }
    bool cascade = false;
    bool small_schema_room = false, tool_checkpoint = false, tool_grid = false;
    bool vision_prefix = false;
    Arch arch = Arch::QWEN35;
    std::vector<int> cards;
    int ink_dev = 0;   // Inkling's card (ink_card)
    std::unique_ptr<GenEngine> engp;
    try {   // check the model fits before loading it; the default context shrinks to what fits
        vram_limit_from_env();
        GGUFFile ff;
        ff.open(argv[1]);
        const ModelConfig mc = load_config(ff);
        arch = mc.arch;
        cascade = Cascade::matches(mc);
        const bool solo = cascade || arch == Arch::NEMOCHONK || arch == Arch::GEMMA4;
        if (solo) {   // one text sequence (SoloEngine); what cannot run is said before anything loads
            const char * nm = cascade ? "Cascade-3" : arch == Arch::GEMMA4 ? "Gemma 4" : "NemoChonk";
            for (const char * v : {"G9_SPLIT", "G9_TSPLIT", "G9_RSPLIT", "G9_KV_HOST"}) {
                if (arch == Arch::NEMOCHONK && strcmp(v, "G9_RSPLIT") == 0) continue;
                if (const char * x = getenv(v); x && *x && strcmp(x, "0")) throw std::runtime_error(std::string(nm) + " runs on one card with its cache on the card: not with " + v);
            }
            if (!mmproj.empty() && arch != Arch::GEMMA4) throw std::runtime_error(std::string(nm) + " takes text only: not with --mmproj");
            if (!dflash_path.empty()) throw std::runtime_error(std::string(nm) + " has no DFlash drafter: not with --dflash");
            if (chat_resume_mb > 0) { fprintf(stderr, "g9-server: %s: --chat-resume is not used\n", nm); chat_resume_mb = 0; }
        }
        if (base_mb > 0 && arch != Arch::GLIMMER && arch != Arch::QWEN35) { fprintf(stderr, "g9-server: --base-cache: Qwen models and Muse Glimmer only, not used\n"); base_mb = 0; }
        if (base_mb > 0) { sys_checkpoint = true; base_key = base_prompt_key(argv[1], dflash_path, mtp_file, kv_type); }
        if (arch == Arch::DORY2) {   // the model card's own: temperature 1, top_p 0.95, no top_k
            if (!temp_given) sp_def.temp = 1.f;
            if (!top_k_given) sp_def.top_k = 0;
        }
        if (arch == Arch::QWEN35) kv_type = qwen_kv_type(kv_type);
        if (!adapter_specs.empty()) {
            if (arch != Arch::QWEN35) throw std::runtime_error("lora: Qwen models only");
            fit_extra = adapter_stack_budget(ff, adapter_specs);
        } else if (arch == Arch::QWEN35) adapter_plan(ff);   // --adapter: counted in the fit, applied by the engine
        // 2, the default on Qwen3.5 4B and 9B, is theirs only: Qwen3.8's template keeps the empty thinking block, so its next turn goes
        // on from the usual checkpoint
        if (arch == Arch::QWEN35 && !mc.qwen.moe && !mc.qwen.qwen4) {
            const bool small = mc.qwen.n_layer == 32 && (mc.qwen.n_embd == 2560 || mc.qwen.n_embd == 4096);
            const char * tc = getenv("G9_TOOL_CHECKPOINT");
            const int mode = tc && *tc ? atoi(tc) : small ? 2 : 0;
            tool_grid = mode == 2 && small;
            tool_checkpoint = tool_grid || (mode != 0 && mode != 2);
        }
        small_schema_room = arch == Arch::QWEN35 && !mc.qwen.moe && mc.qwen.n_embd == 2560 && mc.qwen.n_layer == 32;
        // A later image cannot retroactively checkpoint the first text turn. Require an explicit projector.
        vision_prefix = !mmproj.empty() && !sys_checkpoint && !getenv("G9_SYS_CHECKPOINT") && !edit_checkpoint &&
                        n_slots == 1 && dflash_path.empty() && arch == Arch::QWEN35 && !mc.qwen.moe && !mc.qwen.qwen4 &&
                        mc.qwen.n_layer == 32 && (mc.qwen.n_embd == 2560 || mc.qwen.n_embd == 4096);
        if (arch != Arch::QWEN35 && arch != Arch::INKLING && arch != Arch::FLINT && arch != Arch::GLIMMER && arch != Arch::NEMOCHONK && arch != Arch::GEMMA4 && arch != Arch::DORY2 && !cascade) throw std::runtime_error("unsupported architecture");
        if (const char * ad = getenv("G9_ADAPTER"); ad && *ad && strcmp(ad, "off") && arch != Arch::QWEN35)
            throw std::runtime_error("--adapter: Qwen models only");
        {   // an engine written for this file and card goes first, before any HIP call; without one everything below is as ever
            const char * ad = getenv("G9_ADAPTER");
            const bool many = cards_arg.find(',') != std::string::npos;
            std::string not_for = ad && *ad && strcmp(ad, "off") ? "--adapter" : many ? "--cards of two or more" : !dflash_path.empty() ? "--dflash" :
                                  edit_checkpoint ? "--edit-checkpoint" : sys_checkpoint ? "--sys-checkpoint" : chat_resume_mb > 0 ? "--chat-resume" : "";
            const auto set = [](const char * v) { const char * e = getenv(v); return e && *e && strcmp(e, "0"); };
            for (const char * v : {"G9_TSPLIT", "G9_RSPLIT"}) if (not_for.empty() && set(v)) not_for = v;
            unsigned need = 0;   // what only some plugged-in engines take
            std::string for_what;
            const auto needs = [&](bool on, unsigned can, const char * what) { if (on) { need |= can; for_what += (for_what.empty() ? "" : ", ") + std::string(what); } };
            needs(!mmproj.empty(), g9plug::CAN_IMAGES, "--mmproj");
            needs(set("G9_SPLIT"), g9plug::CAN_SPLIT, "G9_SPLIT");
            needs(set("G9_KV_HOST"), g9plug::CAN_HOST_KV, "G9_KV_HOST");
            // The plug-in sees the unmodified GGUF. Only the native engine applies the stack.
            if (not_for.empty() && !adapter_specs.empty()) not_for = "--lora";
            const GlimmerKvMode gl_kv = arch == Arch::GLIMMER ? glimmer_kv_env(kv_type) : GlimmerKvMode::F16;   // --kv or G9_KV
            if (not_for.empty() && gl_kv != GlimmerKvMode::F16 && gl_kv != GlimmerKvMode::Q8_0) not_for = "--kv f16-q8_0";
            // The plug-in ABI can only request f16 or q8_0.
            if (not_for.empty() && kv_type == 2) not_for = "--kv tq4";
            g9plug::Want w;
            w.path = argv[1]; w.file = &ff; w.n_ctx = n_ctx; w.ctx_given = ctx_given; w.slots = n_slots; w.drafts = mtp_d < 0 ? -1 : mtp_d;
            w.mtp_file = mtp_file; w.kv_q8 = kv_type == 1 || gl_kv == GlimmerKvMode::Q8_0; w.hip_in_use = rag.any();
            struct stat pj;
            const char * vg = getenv("G9_VISION_GPU");   // unset: auto, as below
            if (!mmproj.empty() && !(vg && !strcmp(vg, "0")) && stat(mmproj.c_str(), &pj) == 0) {
                w.pictures_first = vg && !strcmp(vg, "1");
                w.pictures = vision_gpu_need((size_t) pj.st_size, w.pictures_first);
                w.pictures_least = vision_gpu_need((size_t) pj.st_size, true) + ((size_t) g9plug::VISION_LEAST_MB << 20);
            }
            engp = plug_engine(w, plug_family(arch, cascade), many || cards_arg.empty() ? 0 : std::stoi(cards_arg), not_for, need, for_what, n_ctx, mtp_d);
            if (engine_check && !engp) { fprintf(stderr, "g9-server: --engine-check: no plugged-in engine to check\n"); return 2; }
        }
        if (!engp && arch == Arch::DORY2) throw std::runtime_error("Dory 2.0 runs on the engine dory2 only, which did not take this start");
        if (!engp) {   // the context Ruby's own engine has room for, and its drafter
        if (arch == Arch::GLIMMER) {
            if (n_slots > 8) { fprintf(stderr, "g9-server: Muse Glimmer: --slots 8 at most\n"); n_slots = 8; }
            if (!cards_arg.empty()) fprintf(stderr, "g9-server: Muse Glimmer: --cards is not used (G9_TSPLIT=a,b splits it over two cards)\n");
            // the drafter: --dflash-file / --dflash / G9_DFLASH, else an --mtp-file whose general.architecture is dflash
            if (dflash_path.empty() && !mtp_file.empty() && mtp_file != "none") {
                GGUFFile df;
                df.open(mtp_file);
                if (df.arch() == "dflash") dflash_path = mtp_file;
                else fprintf(stderr, "g9-server: Muse Glimmer has no MTP head: --mtp-file %s (architecture %s) is not used\n", mtp_file.c_str(), df.arch().c_str());
            }
            if (mtp_d == 0 && !dflash_path.empty()) { fprintf(stderr, "g9-server: --mtp 0: DFlash-2 off\n"); dflash_path.clear(); }
            if (dfl_n_max < 0) dfl_n_max = mtp_d > 0 ? std::min(mtp_d, 15) : 15;   // --mtp N (or auto: 15)
            dfl_n_max = std::max(1, std::min(15, dfl_n_max));
            struct stat sd;
            if (!dflash_path.empty()) {
                if (stat(dflash_path.c_str(), &sd) != 0) throw std::runtime_error("cannot read the DFlash-2 drafter " + dflash_path);
                // a drafter context a slot
                fit_extra = (size_t) sd.st_size + DFlash2Drafter::scratch_bytes(mc.glim.n_vocab) + (size_t) n_slots * DFlash2Ctx::bytes() * (1 + (getenv("G9_GL_CKPT_VRAM") ? std::max(0, atoi(getenv("G9_GL_CKPT_VRAM"))) : 0)) + ((size_t) 64 << 20);
            }
            const int chunk = getenv("G9_PCHUNK") ? std::max(Glimmer::NMAX + 1, atoi(getenv("G9_PCHUNK"))) : GlimmerOptions().prefill_chunk;
            n_ctx = fit_glimmer_ctx(ff, mc.glim, chunk, dflash_path.empty() ? 0 : dfl2::NTAP, n_ctx, ctx_given, argv[1], n_slots, (int) glimmer_kv_of(kv_type));
            mtp_d = dflash_path.empty() ? 0 : dfl_n_max;   // the log line's "mtp": DFlash-2 drafts a cycle
        }
        if (solo) {
            const char * nm = cascade ? "Cascade-3" : arch == Arch::GEMMA4 ? "Gemma 4" : "NemoChonk";
            if (n_slots > 1) fprintf(stderr, "g9-server: %s: one slot\n", nm);
            n_slots = 1;
            if (kv_type) fprintf(stderr, "g9-server: %s: f16 KV cache only (--kv ignored)\n", nm);
            kv_type = 0;
            const char * nemo_rs = arch == Arch::NEMOCHONK ? getenv("G9_RSPLIT") : nullptr;
            if (nemo_rs && *nemo_rs && strcmp(nemo_rs, "0")) {
                int nd = 0, a = 0, b = 1;
                G9_CK(hipGetDeviceCount(&nd));
                parse_nemochonk_rsplit(nemo_rs, nd, a, b);
                if (!cards_arg.empty()) fprintf(stderr, "g9-server: NemoChonk: --cards is not used with G9_RSPLIT=%s\n", nemo_rs);
                ink_dev = a;
                G9_CK(hipSetDevice(ink_dev));
            } else {
                ink_dev = ink_card(cards_arg);   // a HIP call: not before a plugged-in engine was asked
                if (ink_dev) G9_CK(hipSetDevice(ink_dev));   // the fit reads this card's free VRAM
            }
            if (cascade) {
                if (mtp_d > 0 || (!mtp_file.empty() && mtp_file != "none")) fprintf(stderr, "g9-server: Cascade-3: no MTP head: --mtp off\n");
                mtp_d = 0; mtp_file.clear();
                n_ctx = fit_ctx(Cascade::fit(ff, mc), std::min(n_ctx, mc.qwen.n_ctx_train), ctx_given, 1, argv[1]);
            } else if (arch == Arch::GEMMA4) {
                mtp_file = mtp_d == 0 ? "" : Gemma4::find_draft(argv[1], mc.gemma, mtp_file);
                if (mtp_d > 0 && mtp_file.empty()) fprintf(stderr, "g9-server: Gemma 4: no MTP head beside the model (--mtp-file PATH): --mtp off\n");
                mtp_d = mtp_file.empty() ? 0 : std::min(mtp_d > 0 ? mtp_d : Gemma4::draft_depth, Gemma4::few - 1);
                mtp_gap = gap_arg >= 0 ? gap_arg : Gemma4::draft_gap;
                GGUFFile head;
                if (mtp_d) { head.open(mtp_file); fprintf(stderr, "g9-server: MTP head %s, up to %d drafts a cycle\n", mtp_file.c_str(), mtp_d); }
                n_ctx = fit_ctx(Gemma4::fit(ff, mc.gemma, true, mtp_d ? &head : nullptr), std::min(n_ctx, mc.gemma.n_ctx_train), ctx_given, 1, argv[1]);
            } else {
                mtp_file = mtp_d == 0 ? "" : NemoChonk::find_draft(argv[1], mc.nemo, mtp_file);
                if (mtp_d > 1 && !mtp_file.empty()) fprintf(stderr, "g9-server: NemoChonk: its MTP head drafts one token a cycle (--mtp %d -> 1)\n", mtp_d);
                if (mtp_d > 0 && mtp_file.empty()) fprintf(stderr, "g9-server: NemoChonk: no MTP head beside the model (--mtp-file PATH): --mtp off\n");
                mtp_d = mtp_file.empty() ? 0 : 1;
                if (mtp_d) fprintf(stderr, "g9-server: MTP head %s\n", mtp_file.c_str());
                n_ctx = fit_ctx(NemoChonk::fit(ff, mc.nemo, mtp_file), std::min(n_ctx, mc.nemo.max_ctx), ctx_given, 1, argv[1]);
            }
        }
        if (arch == Arch::FLINT) {
            ink_dev = ink_card(cards_arg);
            if (ink_dev) G9_CK(hipSetDevice(ink_dev));
            if (n_slots > 1) fprintf(stderr, "g9-server: Flint: one slot\n");
            n_slots = 1;
            if (mtp_d > 0) fprintf(stderr, "g9-server: no MTP head: --mtp off\n");
            mtp_d = 0;
            if (kv_type) fprintf(stderr, "g9-server: Flint: f16 KV cache only (--kv ignored)\n");
            kv_type = 0;
            n_ctx = fit_ctx(fit_flint(ff, mc.flint, getenv("G9_FLINT_UB") ? atoi(getenv("G9_FLINT_UB")) : FlintOptions().n_ubatch,
                                      FlintEngine::flint_ckpt_vram(), FlintEngine::flint_swa_keep()), n_ctx, ctx_given, 1, argv[1]);
        }
        if (arch == Arch::INKLING) {
            ink_dev = ink_card(cards_arg);
            if (ink_dev) G9_CK(hipSetDevice(ink_dev));   // the fit reads this card's free VRAM
            if (n_slots > 8) { fprintf(stderr, "g9-server: Inkling: --slots 8 at most\n"); n_slots = 8; }
            if (mtp_d > 0) fprintf(stderr, "g9-server: no MTP head: --mtp off\n");
            mtp_d = 0;
            if (kv_type == 2) { fprintf(stderr, "g9-server: Inkling: f16 or q8_0 KV only (--kv tq4 -> q8_0)\n"); kv_type = 1; }
            const int ink_ub = getenv("G9_INK_UB") ? atoi(getenv("G9_INK_UB")) : InkOptions().n_ubatch;
            if (!dflash_path.empty() && n_slots > 1) { fprintf(stderr, "g9-server: Inkling: --dflash with one slot only, not used\n"); dflash_path.clear(); }
            FitPlan ip = fit_ink(ff, mc.ink, ink_ub, n_slots > 1 ? std::max(1, 4 / n_slots) : 4, kv_type != 0);
            if (!dflash_path.empty()) {
                struct stat sd;
                if (stat(dflash_path.c_str(), &sd) != 0) throw std::runtime_error("cannot read the DFlash2 drafter " + dflash_path);
                ip.weights += InkDFlash2::vram_bytes((size_t) sd.st_size, ink_ub);
            }
            n_ctx = fit_ctx(ip,
                            n_ctx, ctx_given, n_slots, argv[1]);
        }
        if (mc.arch == Arch::QWEN35 && mc.qwen.qwen4 && !bmax_given) bmax = n_slots;   // Qwen4 batches all its slots (up to 8)
        if (mc.arch == Arch::QWEN35) {   // the MTP head (built-in, --mtp-file, or a matching mtp-*.gguf next to the model)
            const MtpHead hd = resolve_mtp_head(argv[1], ff, mc.qwen, mtp_file);
            MtpSettings ms{};
            fprintf(stderr, "g9-server: %s\n",
                    mtp_settings(hd, mc.qwen.has_mtp || !hd.path.empty(), mtp_d, gap_arg, vocab_arg, false, true, ms).c_str());
            mtp_d = ms.depth; mtp_gap = ms.gap; draft_vocab = ms.vocab; spec_on = ms.spec; mtp_file = mtp_d > 0 ? hd.path : "";
            // G9_MTP_CLAMP (default 1; audit 2): one verify checks at most NMAX tokens, so NMAX - 1 drafts (g9-gen refuses more).
            // In 2.1.2 --mtp 8 or more at a fixed depth wrote past an MTP cycle's arrays, and every cycle failed (forward_n throws)
            if (mtp_d >= Qwen35::NMAX && (!getenv("G9_MTP_CLAMP") || atoi(getenv("G9_MTP_CLAMP")) != 0)) {
                fprintf(stderr, "g9-server: --mtp %d: a cycle checks at most %d drafts, so depth %d\n", mtp_d, Qwen35::NMAX - 1, Qwen35::NMAX - 1);
                mtp_d = Qwen35::NMAX - 1;
            }
            if (mtp_d <= 0 && !dflash_path.empty()) {   // the engine drafts only with an MTP depth: do not load what cannot run
                fprintf(stderr, "g9-server: no MTP drafts (--mtp 0 or no head): --dflash %s is not loaded\n", dflash_path.c_str());
                dflash_path.clear();
            }
            if (const char * sa = getenv("G9_SPEC_ADAPT"); mtp_d > 2 && (sa ? atoi(sa) != 0 : mc.qwen.qwen4 && spec_on))
                fprintf(stderr, "g9-server: --mtp %d: the speculation controller drafts 1 or 2 tokens a cycle and the long lookup is off "
                                "(--mtp auto: the head file's depth; G9_SPEC_ADAPT=0: depth %d)\n", mtp_d, mtp_d);
        }
        if (mc.arch == Arch::QWEN35 && mc.qwen.qwen4 && n_slots > 1 && getenv("G9_KV_HOST") && atoi(getenv("G9_KV_HOST")))
            setenv("G9_KV_SLOTS", "4096", 0);   // host KV: a smaller VRAM block cache a slot (the fit and the model read it)
        if (mc.arch == Arch::QWEN35)
        {
            for (size_t i = 0; i < cards_arg.size();) {
                size_t k = cards_arg.find(',', i);
                if (k == std::string::npos) k = cards_arg.size();
                cards.push_back(std::stoi(cards_arg.substr(i, k - i)));
                i = k + 1;
            }
            for (const char * v : {"G9_SPLIT", "G9_TSPLIT", "G9_RSPLIT"})
                if (const char * e = getenv(v); cards.size() > 1 && e && *e)
                    throw std::runtime_error(std::string("--cards puts the whole model on each card: not with ") + v);
            int nd = 0;
            G9_CK(hipGetDeviceCount(&nd));
            for (size_t i = 0; i < cards.size(); ++i) {
                if (cards[i] < 0 || cards[i] >= nd) throw std::runtime_error("--cards " + cards_arg + ": no card " + std::to_string(cards[i]));
                for (size_t k = 0; k < i; ++k) if (cards[k] == cards[i]) throw std::runtime_error("--cards " + cards_arg + ": a card twice");
            }
            if (cards.empty()) cards.push_back(0);
            const int per = (n_slots + (int) cards.size() - 1) / (int) cards.size();
            for (size_t i = cards.size(); i-- > 0;) {   // the context every card has room for
                if (cards.size() > 1 || cards[0]) G9_CK(hipSetDevice(cards[i]));
                struct stat sd;
                if (!dflash_path.empty() && stat(dflash_path.c_str(), &sd) == 0) fit_extra = DFlash2::vram_bytes((size_t) sd.st_size, per);
                n_ctx = fit_qwen_ctx(ff, mc.qwen, mtp_d > 0, kv_type, std::max(1, 4 / per), mtp_file, n_ctx, ctx_given, per, argv[1]);
            }
        }
        }
    } catch (const std::exception & e) { fprintf(stderr, "g9-server: %s\n", e.what()); return 1; }
    try {
        if (engp) {} else
#ifdef G9_TEST_ENGINE   // tests/testbed (CPU, scripted replies): never defined in the shipped server
        if ((engp = g9_test_engine(argv[1], n_ctx, n_slots))) {} else
#endif
        if (arch == Arch::QWEN35 && cards.size() > 1) engp = std::make_unique<Cards>(argv[1], n_ctx, mtp_d, mtp_file, kv_type, n_slots, bmax, cards);
        else
        if (arch == Arch::GLIMMER) engp = std::make_unique<GlimmerEngine>(argv[1], n_ctx, dflash_path, dfl_n_max, n_slots, glimmer_kv_of(kv_type));
        else if (arch == Arch::INKLING && n_slots > 1) engp = std::make_unique<InkSlots>(argv[1], n_ctx, kv_type != 0, n_slots, ink_dev);
        else if (arch == Arch::INKLING) engp = std::make_unique<InkEngine>(argv[1], n_ctx, kv_type != 0, ink_dev, dflash_path);
        else if (arch == Arch::FLINT) engp = std::make_unique<FlintEngine>(argv[1], n_ctx, ink_dev);
        else if (cascade || arch == Arch::NEMOCHONK || arch == Arch::GEMMA4) engp = std::make_unique<SoloEngine>(argv[1], n_ctx, ink_dev, mtp_file, mtp_d, mtp_gap);
        else engp = std::make_unique<Engine>(argv[1], n_ctx, mtp_d, mtp_file, kv_type, n_slots, bmax, cards.empty() ? 0 : cards[0]);
    } catch (const std::exception & e) { fprintf(stderr, "g9-server: %s\n", e.what()); return 1; }
    GenEngine & eng = *engp;
    if (!no_hip) print_vram_use("g9-server");
    Text & tx = *eng.tx;
    const bool ink_chat = tx.inkling_chat();   // Inkling-family reply blocks and reasoning_effort (Text::inkling_parse)
    std::unique_ptr<Vision> vis;   // --mmproj: image input; encoding is serialised (one mtmd context)
    std::mutex vis_mu;
    const bool glim = arch == Arch::GLIMMER;
    std::unique_ptr<GlimmerImages> gvis;   // Muse Glimmer --mmproj: its own encoder (GlimmerVisionEncoder), not mtmd
    if (!mmproj.empty() && glim) {
        if (!GlimmerImages::is_glimmer(mmproj)) {
            fprintf(stderr, "g9-server: --mmproj %s: projector type \"%s\", not muse-glimmer-1.5\n", mmproj.c_str(),
                    g9::GlimmerVisionEncoder::probe_projector_type(mmproj).c_str());
            return 1;
        }
        try { gvis = std::make_unique<GlimmerImages>(mmproj); } catch (const std::exception & e) { fprintf(stderr, "g9-server: %s\n", e.what()); return 1; }
    } else if (!mmproj.empty()) {
        // The encoder on the card when there is room (an image takes 0.3 to 4 s there, up to a minute on the CPU); G9_VISION_GPU says otherwise
        setenv("G9_VISION_GPU", "auto", 0);
        vis = std::make_unique<Vision>(mmproj, tx);
    }
    // Muse Glimmer's system prompt has "Current date: D.": fixed at start (G9_GL_DATE: another date, "" none), so a cached
    // prompt is not lost at midnight
    std::string glim_date;
    {
        const time_t now = time(nullptr);
        struct tm lt{};
        localtime_r(&now, &lt);
        char b[32];
        strftime(b, sizeof b, "%Y-%m-%d", &lt);
        glim_date = getenv("G9_GL_DATE") ? getenv("G9_GL_DATE") : b;
    }
    const std::string arch_label = cascade ? "nemotron_h_moe" : arch == Arch::NEMOCHONK ? "nemochonk" : arch == Arch::DORY2 ? "dory2" : arch == Arch::GEMMA4 ? "gemma4" : arch == Arch::INKLING ? "inkling" : arch == Arch::FLINT ? "flint" : glim ? "muse-glimmer" : "qwen35";
    g9diag::Diag diag({argv[1], alias, arch_label, glim ? glimmer_kv_name(glimmer_kv_env(kv_type)) : kv_type == 2 ? "tq4" : kv_type == 1 ? "q8_0" : "f16", mmproj, n_ctx, eng.n_slots(), mtp_d,
                       eng.kv_host(), think_default});
    diag.start([] { return g_met.inflight.load() > 0; });

    const std::string arch_name = arch_label;
    const int64_t model_bytes = file_size(argv[1]);
    std::string digest;   // Ollama lists a sha256 digest: a stable stand-in from the path and size (no hashing of GBs)
    {
        uint64_t h = 1469598103934665603ull;
        const std::string k = std::string(argv[1]) + "#" + std::to_string(model_bytes);
        for (int r = 0; r < 4; ++r) {
            for (unsigned char c : k) { h ^= c; h *= 1099511628211ull; }
            h ^= (uint64_t) r; h *= 1099511628211ull;
            char b[17]; snprintf(b, sizeof b, "%016llx", (unsigned long long) h); digest += b;
        }
    }

    // ---- error bodies in each API's own format (by path)
    auto oai_err = [](httplib::Response & res, int st, const std::string & msg, const char * type = "invalid_request_error") {
        res.status = st;
        res.set_content(json{{"error", {{"message", g9api::plain_error(msg)}, {"type", type}, {"code", st}}}}.dump(), "application/json");
    };
    auto ollama_err = [](httplib::Response & res, int st, const std::string & msg) {
        res.status = st;
        res.set_content(json{{"error", g9api::plain_error(msg)}}.dump(), "application/json");
    };
    auto anth_err = [](httplib::Response & res, int st, const std::string & msg, const char * type = "invalid_request_error") {
        res.status = st;
        res.set_content(g9api::anth_error(type, g9api::plain_error(msg)).dump(), "application/json");
    };
    auto gemini_error = [](httplib::Response & res, int code, const std::string & msg) {
        res.status = code;
        res.set_content(g9gemini::dump(g9gemini::error(code, msg)), "application/json");
    };
    auto api_of = [](const std::string & path) {   // 'o'penai, o'l'lama, 'a'nthropic
        if (g9gemini::path(path)) return 'g';
        if (path.rfind("/api/", 0) == 0) return 'l';
        if (path.rfind("/v1/messages", 0) == 0) return 'a';
        return 'o';
    };

    // API #6: per-server lifetime, shared only by authenticated Responses transports.
    const char *state_opt = getenv("G9_RESPONSES_STATE");
    const bool state_enabled = state_opt && std::string(state_opt) == "1";
    if (state_enabled && api_key.empty()) {
        fprintf(stderr, "g9-server: G9_RESPONSES_STATE=1 requires an API key\n");
        return 1;
    }
    const char * ws_opt = getenv("G9_RESPONSES_WS");
    const bool ws_enabled = ws_opt && std::string(ws_opt) == "1";
    if (ws_enabled && api_key.empty()) {
        fprintf(stderr, "g9-server: G9_RESPONSES_WS=1 requires an API key\n");
        return 1;
    }
    g9api::ResponseState response_state(state_enabled);
    httplib::Server svr;
    std::function<httplib::Server::HandlerResponse(const httplib::Request &, httplib::Response &)> auth;
    if (!api_key.empty())   // every route but /health needs "Authorization: Bearer KEY" or "x-api-key: KEY" (compared in constant time)
        auth = [&](const httplib::Request & rq, httplib::Response & res) {
            if (rq.path == "/health") return httplib::Server::HandlerResponse::Unhandled;
            auto same = [](const std::string & h, const std::string & want) {
                unsigned diff = (unsigned) (h.size() ^ want.size());
                for (size_t i = 0; i < want.size(); ++i) diff |= (unsigned) (unsigned char) want[i] ^ (unsigned) (i < h.size() ? (unsigned char) h[i] : 0);
                return diff == 0;
            };
            if (same(rq.get_header_value("Authorization"), "Bearer " + api_key) || same(rq.get_header_value("x-api-key"), api_key) ||
                (g9gemini::path(rq.path) && rq.get_header_value_count("x-goog-api-key") == 1 &&
                 same(rq.get_header_value("x-goog-api-key"), api_key)))
                return httplib::Server::HandlerResponse::Unhandled;
            const char a = api_of(rq.path);
            if (a == 'g') gemini_error(res, 401, "invalid or missing API key");
            else if (a == 'l') ollama_err(res, 401, "invalid or missing API key");
            else if (a == 'a') anth_err(res, 401, "invalid or missing API key", "authentication_error");
            else {
                res.status = 401;
                res.set_content("{\"error\":{\"message\":\"invalid or missing API key\",\"type\":\"invalid_request_error\",\"code\":\"invalid_api_key\"}}",
                                "application/json");
            }
            return httplib::Server::HandlerResponse::Handled;
        };
    else if (host != "127.0.0.1" && host != "localhost" && host != "::1")
        fprintf(stderr, "g9-server: warning: listening on %s with no --api-key; anyone who can reach this port can use it\n", host.c_str());
    // full, stuck, stopping: g9-server-guard.h
    const int queue_max = g9guard::env_int("G9_QUEUE_MAX", 256), stall_s = g9guard::env_int("G9_HEALTH_STALL", 300);
    const int places_max = queue_max ? eng.n_slots() + queue_max : 0;
    svr.set_pre_routing_handler([&](const httplib::Request & rq, httplib::Response & res) {
        using R = httplib::Server::HandlerResponse;
        if (auth && auth(rq, res) == R::Handled) return R::Handled;
        const bool stop = g9guard::stopping;
        if (rq.path == "/health" || (!stop && !g9api::generates(rq.method, rq.path))) return R::Unhandled;
        if (!stop && g9guard::enter(places_max)) return R::Unhandled;
        const std::string m = stop ? "the server is stopping" : "the server is busy: " + std::to_string(queue_max) + " requests are already waiting; try again shortly";
        res.set_header("Retry-After", "5");
        const char a = api_of(rq.path);
        if (a == 'g') gemini_error(res, stop ? 503 : 429, m);
        else if (a == 'l') ollama_err(res, 503, m);
        else if (a == 'a') anth_err(res, stop ? 503 : 529, m, "overloaded_error");
        else oai_err(res, stop ? 503 : 429, m, stop ? "server_error" : "rate_limit_error");
        return R::Handled;
    });
    svr.set_post_routing_handler([](const httplib::Request &, httplib::Response & res) {
        if (!g9guard::holds) return;
        if (!res.content_provider_) { g9guard::leave(); return; }   // the answer is ready; a stream keeps its place to the end
        res.content_provider_resource_releaser_ = [old = std::move(res.content_provider_resource_releaser_)](bool ok) { if (old) old(ok); g9guard::leave(); };
    });
    if (places_max)   // a thread for every request that may wait, and some for /health, /metrics and the rest
        svr.new_task_queue = [places_max] {
            const size_t n = CPPHTTPLIB_THREAD_POOL_COUNT;
            return new httplib::ThreadPool(n, std::max(n * 4, (size_t) places_max + 32));
        };
    // Native runtime API: register on the chat listener after its common authentication guard.
    const g9native::Capabilities native_caps{arch_name, n_ctx, eng.n_slots(),
                                            (vis && arch != Arch::FLINT) || bool(gvis),
                                            vis && arch != Arch::FLINT && vis->video(), eng.kv_host()};
    g9native::routes(svr, !api_key.empty(), native_caps, [&eng] {
        g9native::Slots slots;
        eng.native_slots(slots);
        return slots;
    }, [] {
        std::lock_guard<std::mutex> lk(g_met.mu);
        return g9native::Counters{g_met.n_prompt, g_met.n_reused, g_met.req_ok, g_met.req_err, g_met.n_gen,
                                  g_met.inflight.load(std::memory_order_relaxed)};
    }, [] { return g_met.inflight.load(std::memory_order_relaxed); }, cache_snapshot);
    rag.routes(svr);   // /v1/embeddings, /v1/rerank: 501 "not enabled" without --embed / --rerank
    // unknown paths: 404 in the path's API format
    svr.set_error_handler([&](const httplib::Request & rq, httplib::Response & res) {
        if (res.status != 404 || !res.body.empty()) return;
        const char a = api_of(rq.path);
        const std::string m = "no such endpoint: " + rq.method + " " + rq.path;
        if (a == 'g') gemini_error(res, 404, "no such Gemini endpoint");
        else if (a == 'l') ollama_err(res, 404, m);
        else if (a == 'a') anth_err(res, 404, m, "not_found_error");
        else oai_err(res, 404, m, "not_found_error");
    });
    // an exception a handler did not catch: logged, and a 500 in the path's API format (not httplib's empty body)
    svr.set_exception_handler([&](const httplib::Request & rq, httplib::Response & res, std::exception_ptr ep) {
        std::string m = "internal error";
        try { if (ep) std::rethrow_exception(ep); } catch (const std::exception & e) { m += std::string(": ") + e.what(); } catch (...) {}
        fprintf(stderr, "g9-server: %s %s: %s\n", rq.method.c_str(), rq.path.c_str(), m.c_str());
        const char a = api_of(rq.path);
        if (a == 'g') gemini_error(res, 500, "internal error");
        else if (a == 'l') ollama_err(res, 500, m);
        else if (a == 'a') anth_err(res, 500, m, "api_error");
        else oai_err(res, 500, m, "server_error");
    });
    svr.Get("/", [](const httplib::Request &, httplib::Response & res) { res.set_content("{\"status\":\"ok\"}", "application/json"); });
    svr.Get("/health", [stall_s](const httplib::Request &, httplib::Response & res) {
        const int s = g9guard::stalled_s(g_met.inflight.load(), stall_s);
        if (g9guard::stopping || s) res.status = 503;
        res.set_content((g9guard::stopping ? json{{"status", "stopping"}} : s ? json{{"status", "stuck"}, {"seconds", s}} : json{{"status", "ok"}}).dump(), "application/json");
    });
    svr.Get("/slots", [&](const httplib::Request &, httplib::Response & res) {
        res.set_content(eng.slots_json().dump(), "application/json");
    });
    diag.routes(svr);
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
        if (inf <= 0) g_pf.clear();   // nothing in flight: no read is running, whatever an engine missed
        g_pf.text(s, eng.n_slots());   // ruby_prefill_*: one HELP / TYPE a metric, unlabelled + {slot="N"} samples
        put("ruby_ctx_tokens", "gauge", "Context length of a slot.", n_ctx);
        put("ruby_slots", "gauge", "Slots.", eng.n_slots());
        put("ruby_kv_host", "gauge", "1 if the KV cache is in host RAM (--kv-host / G9_KV_HOST).", eng.kv_host() ? 1 : 0);
        size_t fr = 0, tot = 0;
        if (!no_hip && hipMemGetInfo(&fr, &tot) == hipSuccess) {
            put("ruby_vram_used_bytes", "gauge", "VRAM in use on the GPU.", (double) (tot - fr));
            put("ruby_vram_total_bytes", "gauge", "VRAM on the GPU.", (double) tot);
        }
        res.set_content(s, "text/plain; version=0.0.4");
    });
    svr.Get("/v1/models", [&](const httplib::Request &, httplib::Response & res) {
        // OpenAI's fields, plus the ones the Anthropic SDK reads (type, display_name, created_at, has_more)
        json m = {{"id", alias}, {"object", "model"}, {"created", (int64_t) time(nullptr)}, {"owned_by", "ruby"},
                  {"type", "model"}, {"display_name", alias}, {"created_at", g9api::rfc3339_now()}, {"n_ctx", n_ctx}};
        json j = {{"object", "list"}, {"data", json::array({m})}, {"has_more", false}, {"first_id", alias}, {"last_id", alias}};
        if (vis) j["data"][0]["meta"] = video_meta(*vis, video_def);   // --mmproj only: what media it reads
        if (gvis) j["data"][0]["meta"] = json{{"vision", true}, {"video", false}};
        rag.model_entries(j["data"]);
        res.set_content(j.dump(), "application/json");
    });

    // API81 management: register once after common auth, independently of /v1/models.
    {
        json inventory = json::array({g9models::ready_model(alias, "chat", n_ctx)});
        json rag_models = json::array();
        rag.model_entries(rag_models);
        g9models::append_rag(inventory, rag_models);
        g9models::routes(svr, !api_key.empty(), inventory);
    }

    // ---- an OpenAI chat body -> Prep (throws on a bad request: the caller answers 400)
    auto sampler_from = [&sp_def](const json & body, GenReq & g) {
        g.sp.temp = body.value("temperature", sp_def.temp);
        g.sp.top_p = body.value("top_p", sp_def.top_p);
        g.sp.top_k = body.value("top_k", sp_def.top_k);
        g.sp.min_p = body.value("min_p", sp_def.min_p);
        g.sp.pres_pen = body.value("presence_penalty", sp_def.pres_pen);
        g.sp.freq_pen = body.value("frequency_penalty", sp_def.freq_pen);
        g.sp.rep_pen = body.value("repeat_penalty", body.value("repetition_penalty", sp_def.rep_pen));
        g.sp.pen_last_n = body.value("repeat_last_n", sp_def.pen_last_n);
        if (!(g.sp.rep_pen > 0.f)) throw std::invalid_argument("repeat_penalty must be above 0");
        if (!(std::fabs(g.sp.pres_pen) <= 2.f) || !(std::fabs(g.sp.freq_pen) <= 2.f))
            throw std::invalid_argument("presence_penalty and frequency_penalty must be between -2 and 2");
        if (body.contains("seed") && body["seed"].is_number_integer()) g.sp.seed = (uint32_t) body["seed"].get<int64_t>();
        g.max_tokens = body.value("max_completion_tokens", body.value("max_tokens", 8192));
        if (g.max_tokens < 1) throw std::invalid_argument("max_tokens must be at least 1");
        if (body.contains("stop")) {
            if (body["stop"].is_string()) g.stop.push_back(body["stop"].get<std::string>());
            else if (body["stop"].is_array()) for (auto & s : body["stop"]) g.stop.push_back(s.get<std::string>());
            else throw std::invalid_argument("stop must be a string or a list of strings");
        }
    };
    // --sys-checkpoint: where the system prompt and tools end in a prompt's tokens. The template is rendered again with the
    // first other message's text changed; the boundary is where the two token lists part (inside that message's header,
    // the same for every conversation with this system prompt and tools). 0 when there is nothing before that message,
    // or under 256 tokens.
    // sys_boundary renders the whole conversation again and tokenizes it (130 ms at 100K tokens) to find one
    // boundary that depends only on the system messages, the tools, the first other message and the settings. The
    // answer is kept under exactly those (G9_SYS_CACHE=0: off) and reused when the prompt's tokens up to just past the
    // boundary are also the same as when it was found, so it is the boundary the render would give.
    struct SysHit { std::string key; std::vector<int32_t> head; int b; };
    static std::mutex sys_mu;
    static std::list<SysHit> sys_lru;
    static const bool sys_cache = !getenv("G9_SYS_CACHE") || atoi(getenv("G9_SYS_CACHE")) != 0;
    auto sys_boundary = [&](common_chat_templates_inputs in, const std::vector<int32_t> & toks) -> int {
        size_t i = 0;
        while (i < in.messages.size() && (in.messages[i].role == "system" || in.messages[i].role == "developer")) ++i;
        if (i >= in.messages.size() || (i == 0 && in.tools.empty())) return 0;
        std::string key;
        if (sys_cache) {
            for (size_t k = 0; k <= i; ++k) { key += in.messages[k].to_json_oaicompat().dump(); key += '\x1e'; }
            for (const auto & t : in.tools) { key += t.name; key += '\x1f'; key += t.description; key += '\x1f'; key += t.parameters; key += t.defer_loading ? "1" : "0"; key += '\x1e'; }
            char fl[64];
            snprintf(fl, sizeof fl, "%d%d%d%d%d%d%d", (int) in.add_generation_prompt, (int) in.continue_final_message, (int) in.tool_choice,
                     (int) in.parallel_tool_calls, (int) in.reasoning_format, (int) in.enable_thinking, (int) in.force_pure_content);
            key += fl;
            for (const auto & kv : in.chat_template_kwargs) { key += kv.first; key += '='; key += kv.second; key += '\x1e'; }
            const std::time_t tt = std::chrono::system_clock::to_time_t(in.now);
            std::tm tm{}; localtime_r(&tt, &tm);
            char day[16]; strftime(day, sizeof day, "%Y-%m-%d", &tm);
            key += day; key += in.grammar; key += in.json_schema;
            std::lock_guard<std::mutex> lk(sys_mu);
            for (auto it = sys_lru.begin(); it != sys_lru.end(); ++it) {
                if (it->key != key || toks.size() < it->head.size() || !std::equal(it->head.begin(), it->head.end(), toks.begin())) continue;
                sys_lru.splice(sys_lru.begin(), sys_lru, it);
                const int b = sys_lru.front().b;
                if (getenv("G9_SYS_CHECKPOINT_LOG")) fprintf(stderr, "g9-server: sys checkpoint at %d of %zu tokens (kept)\n", b, toks.size());
                return b >= 256 && b < (int) toks.size() - 1 ? b : 0;
            }
        }
        common_chat_msg & mm = in.messages[i];
        if (!mm.content.empty()) mm.content.insert(0, "~#");
        else if (!mm.content_parts.empty()) mm.content_parts[0].text.insert(0, "~#");
        else return 0;
        const auto t0 = clk::now();
        const std::vector<int32_t> alt = tx.prompt_tokens(common_chat_templates_apply(tx.templates(), in));
        const size_t lim = std::min(alt.size(), toks.size());
        const int b = (int) (std::mismatch(toks.begin(), toks.begin() + lim, alt.begin()).first - toks.begin());
        if (getenv("G9_SYS_CHECKPOINT_LOG"))
            fprintf(stderr, "g9-server: sys checkpoint at %d of %zu tokens (%.1f ms)\n", b, toks.size(),
                    std::chrono::duration<double, std::milli>(clk::now() - t0).count());
        if (sys_cache && (size_t) b < toks.size()) {   // kept with the prompt's tokens through the first one that differs
            std::lock_guard<std::mutex> lk(sys_mu);
            sys_lru.push_front(SysHit{key, std::vector<int32_t>(toks.begin(), toks.begin() + b + 1), b});
            if (sys_lru.size() > 16) sys_lru.pop_back();
        }
        return b >= 256 && b < (int) toks.size() - 1 ? b : 0;
    };
    // the client's thinking budget and closing sentence (else G9_THINK_WRAP's), for a request whose thinking may be closed early
    auto budget_from = [](const json & body, GenReq & g) {
        g.think_room = true;
        static const std::string msg = getenv("G9_THINK_WRAP") && *getenv("G9_THINK_WRAP") ? getenv("G9_THINK_WRAP") : "I have thought about this long enough; time to give my answer.";
        g.think_msg = body.contains("reasoning_budget_message") && body["reasoning_budget_message"].is_string() && body["reasoning_budget_message"].get<std::string>().size() <= 2000 ? body["reasoning_budget_message"].get<std::string>() : msg;
        for (const char * k : {"reasoning_budget_tokens", "thinking_token_budget", "thinking_budget", "thinking_budget_tokens"})
            if (body.contains(k) && body[k].is_number_integer() && body[k].get<int64_t>() > 0) { g.think_max = (int) std::min<int64_t>(body[k].get<int64_t>(), 1 << 30); break; }
    };
    // A schema without `strict` whose grammar does not load leaves the reply free: say so in the reply, not only in the log.
    auto check_schema = [&](Prep & p) {
        Sampler probe(p.g.sp, tx.n_vocab());
        if (!p.g.grammar || !probe.set_tool_grammar(tx, *p.g.grammar))
            p.warning = "This JSON schema could not be enforced, so the reply may not match it. Check the JSON, or set strict to true to get an error instead.";
    };
    auto warn = [](httplib::Response & res, const Prep & p) { if (!p.warning.empty()) res.set_header("X-Ruby-Warning", p.warning); };
    // An OpenAI request's tools (Chat or Responses); names: the Responses tools that are not plain functions.
    struct OpenAITools { const json * names = nullptr; };
    static const char * const no_tool_msg = "tool_choice requires a call, but the request has no tool that can be called here (hosted tools such as web search are skipped)";
    auto prepare = [&](json body, const OpenAITools * openai = nullptr) {
        Prep p;
        GenReq & g = p.g;
        g9api::drop_nulls(body);
        if (!body.is_object()) throw std::invalid_argument("the request body must be a JSON object");
        // before a named choice narrows the tools
        if (openai) p.tools.read(body, openai->names);
        bool strict = p.tools.strict.active() && !p.tools.strict.none;
        // tool_choice naming one function: offer only that tool, and require a call
        if (body.contains("tool_choice") && body["tool_choice"].is_object()) {
            const json & tc = body["tool_choice"];
            const std::string name = tc.contains("function") && tc["function"].is_object() ? tc["function"].value("name", "") : "";
            if (name.empty()) throw std::invalid_argument("tool_choice: an object needs function.name");
            json keep = json::array();
            if (body.contains("tools") && body["tools"].is_array())
                for (auto & t : body["tools"]) if (t.contains("function") && t["function"].value("name", "") == name) keep.push_back(t);
            if (keep.empty()) throw std::invalid_argument("tool_choice names a function that is not in tools: " + name);
            body["tools"] = keep;
            body["tool_choice"] = "required";
        }
        const json & format = body.contains("response_format") ? body.at("response_format") : json();
        const json schema = g9api::response_schema(format);
        const bool strict_answer = !schema.is_null() && format.value("type", "") == "json_schema" &&
            format.at("json_schema").contains("strict") && format.at("json_schema").at("strict") == true;
        if (glim) {   // Muse Glimmer: its own renderer and reply parser (src/text/glimmer_chat), no Jinja
            namespace gl = g9::glimmer;
            const json msgs = g9api::chat_messages(body);
            json tools = body.contains("tools") && body["tools"].is_array() ? body["tools"] : json::array();
            const std::string tchoice = body.contains("tool_choice") && body["tool_choice"].is_string() ? body["tool_choice"].get<std::string>() : "auto";
            if (tchoice == "none") tools = json::array();
            else if (tchoice == "required" && tools.empty()) throw std::invalid_argument(no_tool_msg);
            // G9_TOOL_GRAMMAR=0: sample tool calls unconstrained
            const bool tool_gmr = !(getenv("G9_TOOL_GRAMMAR") && atoi(getenv("G9_TOOL_GRAMMAR")) == 0);
            if (tchoice == "required" && !tools.empty() && !tool_gmr) {
                static std::once_flag once;
                std::call_once(once, [] { fprintf(stderr, "g9-server: Muse Glimmer: tool_choice required is not enforced (G9_TOOL_GRAMMAR=0): the model may answer in text\n"); });
            }
            gl::RenderOptions ro;
            ro.current_date = glim_date;
            ro.deferred = gl::DeferMode::Omit;   // defer_loading tools: not in the system prompt (cache stays)
            if (!schema.is_null()) ro.response_format = json{{"type", "json_schema"}, {"json_schema", {{"schema", schema}}}};
            if (body.contains("chat_template_kwargs") && !body["chat_template_kwargs"].is_object())
                throw std::invalid_argument("chat_template_kwargs must be a JSON object");
            bool think = think_default, think_set = false;   // the server's own settings give way to the request's, as below
            if (default_tmpl_kwargs.contains("enable_thinking")) think = default_tmpl_kwargs["enable_thinking"].get<bool>();
            if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].contains("enable_thinking")) { think = body["chat_template_kwargs"]["enable_thinking"].get<bool>(); think_set = true; }
            if (body.contains("enable_thinking")) { think = body["enable_thinking"].get<bool>(); think_set = true; }
            json re;
            if (default_tmpl_kwargs.contains("reasoning_effort") && !think_set) re = default_tmpl_kwargs["reasoning_effort"];
            if (body.contains("reasoning_effort")) re = body["reasoning_effort"];
            if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].contains("reasoning_effort")) re = body["chat_template_kwargs"]["reasoning_effort"];
            if (re.is_number()) {   // the Inkling 0 .. 0.99 scale: 0 off, above 0 medium
                const double v = re.get<double>();
                if (!(v >= 0 && v < 1)) throw std::invalid_argument("reasoning_effort as a number must be from 0 to 0.99");
                re = v > 0 ? "medium" : "none";
            }
            if (!re.is_null()) {
                if (!re.is_string()) throw std::invalid_argument("reasoning_effort must be a string or a number");
                const gl::EffortChoice ec = gl::effort_from_client(re.get<std::string>());   // invalid_argument: a 400
                if (think_set && think == ec.off)
                    throw std::invalid_argument("enable_thinking " + std::string(think ? "true" : "false") + " conflicts with reasoning_effort " + re.get<std::string>());
                ro.effort = ec.level;
                ro.no_think = ec.off;
            } else if (!think) { ro.effort = gl::Effort::Low; ro.no_think = true; }
            const gl::Rendered rd = gl::render(msgs, tools, ro);
            p.toks = tx.tokenize(rd.prompt, false, true);   // the prompt carries <|begin_of_text|> itself
            static const bool par_def = !getenv("G9_PARALLEL_DEFAULT") || atoi(getenv("G9_PARALLEL_DEFAULT")) != 0;
            const bool par = body.contains("parallel_tool_calls") && !body["parallel_tool_calls"].is_null()
                                 ? body["parallel_tool_calls"].get<bool>() : par_def;
            g.gl_recipient = rd.prefilled_recipient;
            // the reply's grammar, from its first token on (its reasoning is free text in it): not lazy
            gl::GrammarOptions go;
            go.prefilled_recipient = rd.prefilled_recipient;
            go.required = tchoice == "required";
            go.parallel_tool_calls = par;
            const std::string gmr = gl::reply_grammar(schema, tools, go, tool_gmr, [](const json & s) { return json_schema_to_grammar(common_json::parse(s.dump())); });
            if (!gmr.empty()) {
                auto gp = std::make_shared<common_chat_params>();
                gp->grammar = gmr;
                gp->grammar_lazy = false;
                g.grammar = gp;
            }
            if (strict_answer) {   // before the reply starts
                Sampler probe(g.sp, tx.n_vocab());
                if (!g.grammar || !probe.set_tool_grammar(tx, *g.grammar))
                    throw std::invalid_argument("strict JSON Schema requires grammar enforcement, and this schema's grammar is off or did not compile");
            } else if (!schema.is_null()) check_schema(p);
            if (strict) {
                Sampler probe(g.sp, tx.n_vocab());
                if (!g.grammar || g.grammar->grammar.empty()) p.tools.no_strict("no tool grammar for this template and tool_choice");
                else if (!probe.set_tool_grammar(tx, *g.grammar)) p.tools.no_strict("the tool grammar did not compile");
            }
            // The client's thinking budget holds by default; G9_THINK_ROOM=1 also keeps room for the answer in every reply, 0 ignores both
            static const char * const room_env = getenv("G9_THINK_ROOM");
            if (!room_env || atoi(room_env) != 0) {
                budget_from(body, g);
                g.think_room = room_env || g.think_max > 0;
                if (g.think_room) {
                    g.gl_wrap = tx.tokenize(gl::think_wrap_text(g.think_msg), false, false);
                    for (int32_t t : tx.tokenize(gl::think_wrap_close(!tools.empty()), false, true)) g.gl_wrap.push_back(t);
                }
            }
            size_t npatch = 0;
            for (int32_t t : p.toks) npatch += t == gl::tok::kPatch;
            for (int32_t t : p.toks) if (t == gl::tok::kVideo) throw std::invalid_argument("video input is not supported for Muse Glimmer yet (images only)");
            if (npatch != rd.media.size()) throw std::runtime_error("internal: " + std::to_string(npatch) + " image placeholders for " + std::to_string(rd.media.size()) + " images");
            if (npatch) {
                if (!gvis) throw std::invalid_argument("image input needs the server started with --mmproj (the Muse Glimmer projector)");
                std::vector<int32_t> out;
                size_t mi = 0;
                int hits = 0;
                double enc_ms = 0;
                const auto te = clk::now();
                for (int32_t t : p.toks) {
                    if (t != gl::tok::kPatch) { out.push_back(t); continue; }
                    std::string id;
                    bool hit = false;
                    double ms = 0;
                    const GlimmerImages::Ent e = gvis->rows(GlimmerImages::part_bytes(rd.media[mi++]), id, hit, ms);
                    hits += hit; enc_ms += ms;
                    uint64_t h = 1469598103934665603ull;   // FNV-1a of the image id and its row count, then one id a row
                    for (unsigned char c : id) { h ^= c; h *= 1099511628211ull; }
                    for (int k = 0; k < 4; ++k) { h ^= (unsigned char) (e.n >> (8 * k)); h *= 1099511628211ull; }
                    const std::vector<int32_t> sp = gl::image_tokens(e.n, -1);
                    ImgSpan im;
                    im.seq = true; im.nx = e.n; im.ny = 1; im.id = id; im.embd = e.rows;
                    for (size_t k = 0; k < sp.size(); ++k) {
                        if (sp[k] >= 0) { out.push_back(sp[k]); continue; }
                        if (im.at == 0) im.at = (int) out.size();
                        const int r0 = (int) out.size() - im.at;
                        out.push_back(-1 - (int32_t) (((h + (uint64_t) r0 * 0x9E3779B97F4A7C15ull) >> 33) & 0x3FFFFFFF));
                    }
                    g.imgs.push_back(im);
                }
                p.toks.swap(out);
                g.enc_hits = hits;
                fprintf(stderr, "g9-server: %zu image%s (%d from the encoder cache) in %.0f ms (Muse Glimmer encoder, %.0f ms encoding), %zu prompt tokens\n",
                        npatch, npatch == 1 ? "" : "s", hits, std::chrono::duration<double, std::milli>(clk::now() - te).count(), enc_ms, p.toks.size());
            }
            if (body.value("logprobs", false)) {
                const int n = body.value("top_logprobs", 0);
                if (n < 0 || n > 20) throw std::invalid_argument("top_logprobs must be 0 .. 20");
                g.logprobs = n;
            }
            p.stream = body.value("stream", false);
            sampler_from(body, g);
            for (auto & s : gl::stop_strings()) g.stop.push_back(s);   // the model opening another role's message
            gl::ParseOptions po;
            po.tools = tools.empty() ? json() : tools;
            po.parallel_tool_calls = par;
            p.tools.calls.parallel = po.parallel_tool_calls;
            po.prefilled_recipient = rd.prefilled_recipient;
            auto to_msg = [](const gl::Msg & m) {
                common_chat_msg c;
                c.role = "assistant";
                c.content = m.content;
                c.reasoning_content = m.reasoning;
                for (auto & tc : m.tool_calls) { common_chat_tool_call x; x.name = tc.name; x.arguments = tc.arguments; c.tool_calls.push_back(x); }
                return c;   // tool call ids: given by the API layer (oai_message, the stream's first delta, AnthBlocks)
            };
            p.parse = [po, to_msg](const std::string & text, bool partial) { return to_msg(gl::parse(text, po, partial)); };
            p.consumed = [po](const std::string & text) { size_t e = std::string::npos; gl::parse(text, po, false, &e); return e; };
            return p;
        }
        common_chat_templates_inputs in;
        std::vector<VisionMedia> images;   // image / video file bytes, in prompt order
        json msgs = g9api::chat_messages(body);
        for (auto & msg : msgs) {
            if (!msg.is_object() || !msg.contains("content") || !msg["content"].is_array()) continue;
            for (auto & part : msg["content"]) {
                if (part.is_object() && part.value("type", "") == "video_url") {
                    if (!vis) throw std::runtime_error("video input needs the server started with --mmproj");
                    images.push_back(video_part(part, video_def, video_dir, b64_decode));
                    part = json{{"type", "media_marker"}, {"text", vis->marker()}};
                    continue;
                }
                if (!part.is_object() || part.value("type", "") != "image_url") continue;
                if (!vis) throw std::runtime_error("image input needs the server started with --mmproj");
                const json & iu = part["image_url"];
                const std::string url = iu.is_string() ? iu.get<std::string>() : iu.value("url", "");
                const size_t comma = url.find(',');
                if (url.rfind("data:", 0) != 0 || comma == std::string::npos || url.substr(0, comma).find(";base64") == std::string::npos)
                    throw std::runtime_error("image_url: only base64 data: URLs are supported");
                images.push_back(VisionMedia{b64_decode(url.substr(comma + 1))});
                part = json{{"type", "media_marker"}, {"text", vis->marker()}};
            }
        }
        in.messages = common_chat_msgs_parse_oaicompat(common_json::parse(msgs.dump()));
        if (body.contains("tools") && !body["tools"].is_null()) in.tools = common_chat_tools_parse_oaicompat(common_json::parse(body["tools"].dump()));
        if (body.contains("tool_choice") && body["tool_choice"].is_string()) in.tool_choice = common_chat_tool_choice_parse_oaicompat(body["tool_choice"].get<std::string>());
        // parallel_tool_calls left out: what the template supports (the OpenAI default is true, and the Anthropic path
        // sends true unless disable_parallel_tool_use). 2.1.3 took false, so a request without the field got a grammar
        // that allows one call a turn. G9_PARALLEL_DEFAULT=0: false, as before
        static const bool par_tmpl = !getenv("G9_PARALLEL_DEFAULT") || atoi(getenv("G9_PARALLEL_DEFAULT")) != 0;
        const bool par_def = par_tmpl && common_chat_templates_get_caps(tx.templates()).value("supports_parallel_tool_calls", false);
        in.parallel_tool_calls = body.contains("parallel_tool_calls") && !body["parallel_tool_calls"].is_null()
                                     ? body["parallel_tool_calls"].get<bool>() : par_def;
        p.tools.calls.parallel = in.parallel_tool_calls;
        in.add_generation_prompt = true;
        in.use_jinja = true;
        in.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
        // Apply server default chat_template_kwargs, then per-request chat_template_kwargs (e.g. terse, preserve_thinking,
        // escape_special_tokens, suppress_tool_instructions). enable_thinking and reasoning_effort are handled below.
        if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_null()) body.erase("chat_template_kwargs");   // null: not given
        if (body.contains("chat_template_kwargs") && !body["chat_template_kwargs"].is_object())
            throw std::invalid_argument("chat_template_kwargs must be a JSON object");
        for (auto & [k, v] : default_tmpl_kwargs.items()) {
            if (k != "enable_thinking" && k != "reasoning_effort") in.chat_template_kwargs[k] = v.dump();
        }
        if (body.contains("chat_template_kwargs")) {
            for (auto & [k, v] : body["chat_template_kwargs"].items()) {
                if (k != "enable_thinking" && k != "reasoning_effort") in.chat_template_kwargs[k] = v.dump();
            }
        }
        bool think = think_default, think_set = false;   // think_set: the request said (not the server default)
        if (default_tmpl_kwargs.contains("enable_thinking")) think = default_tmpl_kwargs["enable_thinking"].get<bool>();
        if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].contains("enable_thinking")) { think = body["chat_template_kwargs"]["enable_thinking"].get<bool>(); think_set = true; }
        if (body.contains("enable_thinking")) { think = body["enable_thinking"].get<bool>(); think_set = true; }
        // Dory 2.0 does not close its thinking in a chat with a picture (llama.cpp's neither): off there unless someone asked for it
        if (arch == Arch::DORY2 && !images.empty() && !think_set && !default_tmpl_kwargs.contains("enable_thinking")) think = false;
        p.open_think = arch == Arch::DORY2;
        in.enable_thinking = think;
        json re;
        // the server's own effort gives way to a request that turns thinking on or off
        if (default_tmpl_kwargs.contains("reasoning_effort") && !think_set) re = default_tmpl_kwargs["reasoning_effort"];
        if (body.contains("reasoning_effort")) re = body["reasoning_effort"];
        if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].contains("reasoning_effort")) re = body["chat_template_kwargs"]["reasoning_effort"];
        if (ink_chat) {   // the Inkling template reads reasoning_effort (none .. max or 0 .. 0.99), not enable_thinking
            if (re.is_null() && !think) re = 0;
            if (!re.is_null()) in.chat_template_kwargs["reasoning_effort"] = re.dump();
        } else if (!re.is_null()) {
            // other templates: the nearest value this one takes (a template raises on any other); an effort turns
            // thinking on, none / off turns it off, and a request that says the opposite is a 400
            // a number (the Inkling 0 .. 0.99 scale, which clients and the router send to every model): 0 is off, above 0 on
            if (re.is_number()) {
                const double v = re.get<double>();
                if (!(v >= 0 && v < 1)) throw std::invalid_argument("reasoning_effort as a number must be from 0 to 0.99");
                re = v > 0 ? "medium" : "none";
            }
            if (!re.is_string()) throw std::invalid_argument("reasoning_effort must be a string or a number");
            const EffortPick e = tx.effort_for(re.get<std::string>());
            if (think_set && think == e.off)
                throw std::invalid_argument("enable_thinking " + std::string(think ? "true" : "false") + " conflicts with reasoning_effort " + re.get<std::string>());
            in.enable_thinking = !e.off;
            if (!e.value.empty()) in.chat_template_kwargs["reasoning_effort"] = json(e.value).dump();
        }
        const bool ink_tools = ink_chat && !in.tools.empty() && in.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE;
        // tool_choice required (or one named function): the reply must be a call
        if (in.tools.empty() && in.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED) throw std::invalid_argument(no_tool_msg);
        const bool need_call = !in.tools.empty() && in.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED;
        // Qwen: the template's required grammar lets text come before the call (and then the model cannot stop);
        // instead its tool-call grammar (tool_choice auto) applies from the first answer token, not lazily
        if (need_call && !ink_chat) in.tool_choice = COMMON_CHAT_TOOL_CHOICE_AUTO;
        if (!schema.is_null() && !in.tools.empty() && !need_call && in.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE) {
            // the grammar below takes a call or the JSON answer and no other text. A model that is not told so finds its
            // answer blocked and calls a tool again, without end (codex exec --output-schema)
            const std::string say = "When you are done with the tools, or need none, give your final answer as JSON only, with no other text. It must match this JSON schema:\n" + schema.dump();
            if (in.messages.empty() || (in.messages[0].role != "system" && in.messages[0].role != "developer")) {
                common_chat_msg m; m.role = "system"; m.content = say;
                in.messages.insert(in.messages.begin(), m);
            } else if (!in.messages[0].content_parts.empty()) {
                common_chat_msg_content_part t; t.type = "text"; t.text = "\n\n" + say;
                in.messages[0].content_parts.push_back(t);
            } else in.messages[0].content += "\n\n" + say;
        }
        common_chat_params & cp = *p.cp;
        cp = common_chat_templates_apply(tx.templates(), in);
        auto pp = std::make_shared<common_chat_parser_params>(cp);
        pp->parser = cp.parser;
        // Print the template's preserved tokens into the reply, as llama-server does: Qwen4 has <think>, </think>,
        // <tool_call> and </tool_call> as control tokens, and without them the parser sees neither the end of the
        // reasoning nor the tool calls.
        for (auto & t : cp.preserved_tokens) { auto v = tx.tokenize(t, false, true); if (v.size() == 1) g.keep.push_back(v[0]); }
        std::sort(g.keep.begin(), g.keep.end());
        // G9_TOOL_GRAMMAR=0: sample tool calls unconstrained (as before)
        if (!ink_chat && need_call) {
            if (!cp.grammar_lazy || cp.grammar.empty()) throw std::runtime_error("tool_choice required: this template has no tool-call grammar");
            auto gp = std::make_shared<common_chat_params>(cp);
            gp->grammar_lazy = false;   // after any thinking (free, as with response_format) the call starts at once
            const std::string req = g9api::grammar_calls_required(gp->grammar);   // and cannot be left out
            if (!req.empty()) gp->grammar = req;
            else fprintf(stderr, "g9-server: tool_choice required: no optional tool-call-root rule in the tool-call grammar; it is used as written\n");
            g.grammar = gp;
        } else if (!ink_chat && cp.grammar_lazy && !cp.grammar.empty() && !(getenv("G9_TOOL_GRAMMAR") && atoi(getenv("G9_TOOL_GRAMMAR")) == 0)) g.grammar = p.cp;
        if (!schema.is_null()) {   // response_format: the answer (after any thinking) is JSON matching the schema
            // beside tools the reply is a tool call or the JSON answer (codex exec --output-schema sends both); a required call wins
            const bool beside = !in.tools.empty() && in.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE;
            auto gp = std::make_shared<common_chat_params>();
            gp->grammar = json_schema_to_grammar(common_json::parse(schema.dump()));
            if (beside && need_call && !ink_chat) gp = nullptr;   // the grammar set above
            else if (beside && !ink_chat) {
                const std::string calls = g9api::grammar_calls_required(cp.grammar);
                if (calls.empty()) throw std::invalid_argument("response_format json_object / json_schema cannot be combined with tools on this model");
                gp->grammar = g9api::grammar_calls_or_answer(calls, gp->grammar);
                gp->grammar_lazy = false;
                gp->generation_prompt = cp.generation_prompt;
                gp->preserved_tokens = cp.preserved_tokens;
            } else if (ink_chat) {
                // Inkling's answer is a block <|content_text|>...<|end_message|> after its thinking blocks: a lazy grammar
                // from <|content_text|> (grammar literals match a control token's text) to <|end_message|>, then the end
                std::string & gm = gp->grammar;
                const size_t r0 = gm.compare(0, 9, "root ::= ") == 0 ? 0 : gm.find("\nroot ::= ");
                if (r0 == std::string::npos) throw std::runtime_error("internal: the schema grammar has no root rule");
                gm.replace(r0 == 0 ? 0 : r0 + 1, 4, "json-root");
                gm = "root ::= \"<|content_text|>\" json-root \"<|end_message|>\"\n" + gm;
                gp->grammar_lazy = true;
                common_grammar_trigger tr;
                tr.type = COMMON_GRAMMAR_TRIGGER_TYPE_WORD;
                tr.value = "<|content_text|>";
                gp->grammar_triggers.push_back(tr);
            } else {
                gp->grammar_lazy = false;
                gp->generation_prompt = cp.generation_prompt;   // the thinking the template opened stays free
            }
            if (gp) g.grammar = gp;
        }
        if (ink_chat && need_call) {
            // Inkling, tool_choice required: no text block (<|content_text|> is never sampled), and its tool block
            // <|content_invoke_tool_json|>{"name": ..., "args": ...}<|end_message|> follows one tool's schema
            json alts = json::array();
            for (const auto & t : in.tools) {
                json params = json::object();
                try { if (!t.parameters.empty()) params = json::parse(t.parameters); } catch (const std::exception &) {}
                if (!params.is_object() || params.empty()) params = {{"type", "object"}};
                alts.push_back({{"type", "object"}, {"properties", {{"name", {{"const", t.name}}}, {"args", params}}},
                                {"required", json::array({"name", "args"})}, {"additionalProperties", false}});
            }
            const json sch = alts.size() == 1 ? alts[0] : json{{"anyOf", alts}};
            auto gp = std::make_shared<common_chat_params>();
            gp->grammar = json_schema_to_grammar(common_json::parse(sch.dump()));
            std::string & gm = gp->grammar;
            const size_t r0 = gm.compare(0, 9, "root ::= ") == 0 ? 0 : gm.find("\nroot ::= ");
            if (r0 == std::string::npos) throw std::runtime_error("internal: the tool grammar has no root rule");
            gm.replace(r0 == 0 ? 0 : r0 + 1, 4, "json-root");
            gm = "root ::= \"<|content_invoke_tool_json|>\" json-root \"<|end_message|>\"\n" + gm;
            gp->grammar_lazy = true;
            common_grammar_trigger tr;
            tr.type = COMMON_GRAMMAR_TRIGGER_TYPE_WORD;
            tr.value = "<|content_invoke_tool_json|>";
            gp->grammar_triggers.push_back(tr);
            g.grammar = gp;
            // a text block, or a second thinking block (where the model would answer), opens a tool block instead
            auto one = [&](const char * t) { const auto v = tx.tokenize(t, false, true); return v.size() == 1 ? v[0] : -1; };
            g.ink_call = one("<|content_invoke_tool_json|>"); g.ink_text = one("<|content_text|>"); g.ink_think = one("<|content_thinking|>");
            if (g.ink_call < 0 || g.ink_text < 0 || g.ink_think < 0) throw std::runtime_error("internal: Inkling's block tokens not found");
        }
        if (strict_answer) {
            // Fail before SSE headers even when the sampler would otherwise allow unconstrained text.
            Sampler probe(g.sp, tx.n_vocab());
            if (!g.grammar || !probe.set_tool_grammar(tx, *g.grammar))
                throw std::invalid_argument("strict JSON Schema grammar could not be loaded. Simplify the schema");
        } else if (!schema.is_null()) check_schema(p);
        if (strict) {
            // The sampler tolerates a grammar that did not compile: look here whether there is one to hold the model to.
            Sampler probe(g.sp, tx.n_vocab());
            if (!g.grammar || g.grammar->grammar.empty()) p.tools.no_strict("no tool grammar for this template and tool_choice");
            else if (!probe.set_tool_grammar(tx, *g.grammar)) p.tools.no_strict("the tool grammar did not compile");
        }
        if (body.value("logprobs", false)) {   // OpenAI: logprobs true, top_logprobs 0 .. 20
            const int n = body.value("top_logprobs", 0);
            if (n < 0 || n > 20) throw std::invalid_argument("top_logprobs must be 0 .. 20");
            g.logprobs = n;
        }
        if (images.empty()) {
            p.toks = tx.prompt_tokens(cp);
            if (sys_checkpoint && !ink_chat) g.sys_end = sys_boundary(in, p.toks);
            // Only a long system prompt followed by a short first question. Reuse the existing snapshot
            // pool and retain the normal end checkpoint. Never split the image prefill itself.
            if (vision_prefix && cards.size() == 1 && think_set && !think && re.is_null() && schema.is_null() &&
                in.tools.empty() && in.messages.size() == 2 && in.messages[0].role == "system" &&
                in.messages[1].role == "user" && p.toks.size() >= 256) {
                const int cut = sys_boundary(in, p.toks);
                if (cut > 0 && p.toks.size() - (size_t) cut <= 32) g.sys_end = cut;
            }
            // Dense Qwen templates omit the empty thinking block from older turns, with tools or without.
            // Keep the usual end checkpoint too. Only cut on an exact token suffix. Gemma 4 leaves its empty thinking out as well: that
            // is for a plugged-in engine, Ruby's own keeps the chat where the turn starts (SoloEngine::prefill_turn).
            const bool gemma = arch == Arch::GEMMA4;
            if ((tool_checkpoint || gemma) && !g.sys_end && !think && p.toks.size() >= 256) {
                const auto suffix = tx.tokenize(gemma ? "<|channel>thought\n<channel|>" : "<think>\n\n</think>\n\n", false, true);
                if (suffix.size() > 1 && suffix.size() < p.toks.size() &&
                    std::equal(suffix.rbegin(), suffix.rend(), p.toks.rbegin()))
                    g.tool_prefix = (int) (p.toks.size() - suffix.size()), g.tool_grid = tool_grid;
            }
        }
        else {   // text tokens + image rows (encoded here, outside the engine thread)
            std::vector<VisionSeg> segs;
            const auto te = clk::now();
            int hits = 0;
            double encode_ms = 0;
            {
                std::lock_guard<std::mutex> lk(vis_mu);
                vis->video_budget = std::max(1, n_ctx - 1024);   // the videos' frames leave room for text and the reply
                segs = vis->segments(cp, images, eng.n_embd());
                for (auto & v : vis->videos) video_log(v);
                hits = vis->cache_hits;
                encode_ms = vis->encode_ms;
            }
            const double ems = std::chrono::duration<double, std::milli>(clk::now() - te).count();
            for (auto & s : segs) {
                if (!s.image) { p.toks.insert(p.toks.end(), s.toks.begin(), s.toks.end()); continue; }
                ImgSpan im;
                im.at = (int) p.toks.size(); im.nx = s.nx; im.ny = s.ny; im.seq = s.seq; im.id = s.id;
                uint64_t h = 1469598103934665603ull;   // FNV-1a of the image id (SHA-256 hex), then one id a row
                for (unsigned char c : s.id) { h ^= c; h *= 1099511628211ull; }
                // sequential spans: the row count joins the identity too (prefix reuse matches image id and rows)
                if (s.seq) for (int k = 0; k < 4; ++k) { h ^= (unsigned char) (s.nx >> (8 * k)); h *= 1099511628211ull; }
                for (int k = 0; k < s.nx * s.ny; ++k)
                    p.toks.push_back(-1 - (int32_t) (((h + (uint64_t) k * 0x9E3779B97F4A7C15ull) >> 33) & 0x3FFFFFFF));
                im.embd = std::make_shared<const std::vector<float>>(std::move(s.embd));
                g.imgs.push_back(im);
            }
            g.enc_hits = hits;
            fprintf(stderr, "g9-server: %zu image%s (%d from the encoder cache) in %.0f ms (%s encoder), %zu prompt tokens, encode %.1f ms\n",
                    images.size(), images.size() == 1 ? "" : "s", hits, ems, vis->encoder_backend(), p.toks.size(), encode_ms);
        }
        static const bool think_room = getenv("G9_THINK_ROOM") && atoi(getenv("G9_THINK_ROOM")) != 0;
        // 4B can spend the whole response on reasoning before its JSON grammar starts.
        // Keep explicit G9_THINK_ROOM=0 and all unstructured requests unchanged.
        const bool reserve_json = small_schema_room && !getenv("G9_THINK_ROOM") && !schema.is_null() && in.enable_thinking;
        if ((think_room || reserve_json) && !ink_chat) {
            auto one = [&](const char * t) { const auto v = tx.tokenize(t, false, true); return v.size() == 1 ? v[0] : -1; };
            budget_from(body, g);
            const char * t0 = "<think>", * t1 = "</think>";
            if (one(t1) < 0 && one("[/THINK]") >= 0) { t0 = "[THINK]"; t1 = "[/THINK]"; }   // NemoChonk's
            if (one(t1) < 0 && one("<channel|>") >= 0) { t0 = "<|channel>"; t1 = "<channel|>"; }   // Gemma 4's
            g.think_start = one(t0); g.think_end = one(t1);
            const size_t a = cp.generation_prompt.rfind(t0), b = cp.generation_prompt.rfind(t1);
            g.think_open = a != std::string::npos && (b == std::string::npos || b < a);
        }
        p.stream = body.value("stream", false);
        sampler_from(body, g);
        for (auto & s : cp.additional_stops) g.stop.push_back(s);
        const bool ic = ink_chat;
        const bool empty_parser = !ic && pp->parser.empty();
        const size_t think_a = cp.generation_prompt.rfind("<think>"), think_b = cp.generation_prompt.rfind("</think>");
        const bool closed = !ic && think_b != std::string::npos && (think_a == std::string::npos || think_a < think_b);   // thinking off
        p.parse = [pp, ic, empty_parser, closed, ink_tools](const std::string & text, bool partial) {
            if (ic) return Text::inkling_parse(text, ink_tools, partial);
            auto m = drop_lone_think_tag(empty_parser ? content_only_parse(text, partial, *pp) : common_chat_parse(common_chat_input(text), partial, *pp));
            return closed ? drop_stray_think_end(std::move(m), partial) : m;
        };
        // Inkling: where its last consumed <|end_message|> ends, so the final step never re-sends the delimiter
        if (ink_chat) p.consumed = [ink_tools](const std::string & text) { size_t e; Text::inkling_parse(text, ink_tools, false, &e); return e; };
        return p;
    };
    auto parse_plain = [](const std::string & text, bool) { common_chat_msg m; m.role = "assistant"; m.content = text; return m; };
    // a raw prompt: no template, the reply is plain text
    auto prepare_raw = [&](const std::string & prompt, const json & body) {
        Prep p;
        if (prompt.empty()) throw std::invalid_argument("prompt is empty");
        p.toks = tx.tokenize(prompt, true, false);
        p.stream = body.value("stream", false);
        sampler_from(body, p.g);
        if (!g9api::response_schema(body.contains("response_format") ? body["response_format"] : json()).is_null())
            throw std::invalid_argument("format is not supported with raw");
        p.parse = parse_plain;
        return p;
    };
    auto parse_body = [](const httplib::Request & rq, json & body) -> std::string {   // "" or what is wrong
        if (g9api::too_deep(rq.body)) return "bad json: nested too deeply";
        try { body = json::parse(rq.body); } catch (const std::exception & e) { return "bad json: " + g9api::plain_error(e.what()); }
        return g9api::wrong_field(body);
    };
    // G9_CTX_400 (default 1): a prompt the context cannot hold is a 400 in each API's own words before anything is sent
    // (OpenAI context_length_exceeded, Anthropic "prompt is too long: N tokens > M maximum"), which clients read as
    // "compact the chat" and do not retry. 2.1.2 found it in the engine: a 500 (streams: a 200, then an error event),
    // which agents retry as a server fault. 0: as 2.1.2. The engine's own limit: the prompt and 8 tokens.
    static const bool ctx_400 = !getenv("G9_CTX_400") || atoi(getenv("G9_CTX_400")) != 0;
    // G9_CTX_ROOM=N (default 0: off): with G9_CTX_400, a prompt that leaves fewer than N tokens for the reply (or fewer
    // than its max_tokens, when that is smaller) gets the same 400. Without it a prompt that still fits by a few hundred
    // tokens is taken and its reply is cut by the context: near the end of a long chat an agent gets turn after turn
    // cut inside the thinking (`length`, no answer) until its prompt no longer fits at all. With it the agent compacts
    // its chat at once. N is held to half the context.
    static const int ctx_room = getenv("G9_CTX_ROOM") ? std::max(0, atoi(getenv("G9_CTX_ROOM"))) : 0;
    auto reply_room = [&](const Prep & p) { return std::max(1, std::min({ctx_room, (int) n_ctx / 2, (int) p.g.max_tokens})); };
    auto too_long = [&](const Prep & p) { return ctx_400 && room_left(n_ctx, p.toks.size()) < reply_room(p); };
    auto too_long_msg = [&](const Prep & p) {
        fprintf(stderr, "g9-server: prompt of %zu tokens refused: the context holds %d and a reply needs %d of them (400)\n", p.toks.size(),
                (int) n_ctx, reply_room(p) + 8);
        return "This model's maximum context length is " + std::to_string(n_ctx) + " tokens, and a reply needs at least " + std::to_string(reply_room(p) + 8) +
               " of them. However, your messages resulted in " +
               std::to_string(p.toks.size()) + " tokens. Please reduce the length of the messages.";
    };
    auto oai_too_long = [&](httplib::Response & res, const Prep & p, const char * param = "messages") {
        res.status = 400;
        res.set_content(json{{"error", {{"message", too_long_msg(p)}, {"type", "invalid_request_error"}, {"param", param},
                                        {"code", "context_length_exceeded"}, {"n_prompt_tokens", (int) p.toks.size()}, {"n_ctx", n_ctx}}}}.dump(),
                        "application/json");
    };

    // A turn that will generate is bound to its session's prompt cache last: once, with its final prompt, when that fits.
    // Token counts, warm-ups and compaction alone never bind or reset.
    auto cache_request = [&](const httplib::Request & rq, const json & body) {
        return g9cache::validate(body, rq.get_header_value_count("X-Ruby-Session"),
            rq.get_header_value("X-Ruby-Session"), !api_key.empty());
    };
    auto cache_bind = [&](const g9cache::Request & req, Prep & p) {
        if (!too_long(p)) p.g.scope = prompt_cache.bind(req);
    };

#include "g9-fim-routes.inc"
#include "g9-gemini-routes.inc"

    // ======================================================== OpenAI: POST /v1/chat/completions
    svr.Post("/v1/chat/completions", [&](const httplib::Request & rq, httplib::Response & res) {
        json body;
        if (auto e = parse_body(rq, body); !e.empty()) { oai_err(res, 400, e); return; }
        Prep p;
        static const OpenAITools chat;
        try {
            const auto cache = cache_request(rq, body);
            g9api::check_chat_options(body);
            p = prepare(body, &chat);
            cache_bind(cache, p);
        } catch (const std::exception & e) { oai_err(res, 400, e.what()); return; }
        if (too_long(p)) { oai_too_long(res, p); return; }
        warn(res, p);
        const std::string id = rand_id("chatcmpl-");
        const int64_t created = time(nullptr);
        auto usage = [scoped = bool(p.g.scope)](const GenOut & o) {
            json u{{"prompt_tokens", o.n_prompt}, {"completion_tokens", o.n_gen}, {"total_tokens", o.n_prompt + o.n_gen}};
            if (scoped) u["prompt_tokens_details"] = {{"cached_tokens", o.n_reused}};
            return u;
        };
        auto timings = [mtp_d](const GenOut & o) {
            json t = {{"prompt_n", o.n_prompt - o.n_reused}, {"cache_n", o.n_reused}, {"prompt_ms", o.t_prompt * 1e3},
                      {"predicted_n", o.n_gen}, {"predicted_ms", o.t_gen * 1e3}, {"predicted_per_second", o.t_gen > 0 ? o.n_gen / o.t_gen : 0.0}};
            if (o.cycles) {
                t["draft_accepted_per_cycle"] = (double) o.accepted / o.cycles;
                json d = {{"max_depth", mtp_d}, {"gap", mtp_gap}, {"vocab", draft_vocab}};   // vocab 0: full, or chosen each cycle
                static const char * const who[] = {"mtp", "lookup", "dflash"};
                for (int k = 0; k < 3; ++k)
                    if (o.by[k].cycles) d[who[k]] = {{"cycles", o.by[k].cycles}, {"drafted", o.by[k].tokens}, {"accepted", o.by[k].kept}};
                t["draft"] = d;
            }
            if (o.img_rows) { t["image_rows"] = o.img_rows; t["image_rows_reused"] = o.img_rows_reused; t["image_encoder_cache_hits"] = o.enc_hits; }
            return t;
        };
        // logprobs (asked for): every generated token, reasoning and tool-call tokens included, as OpenAI's content list
        const bool want_lp = p.g.logprobs >= 0;
        auto lp_json = [&tx](const GenOut & o) {
            auto one = [&tx](int32_t id, float lp) {
                const std::string t = tx.piece(id, true);
                json b = json::array();
                for (unsigned char c : t) b.push_back((int) c);
                // a token can hold part of a UTF-8 character: the text gets U+FFFD there, bytes has the exact bytes
                const std::string tt = json::parse(json(t).dump(-1, ' ', false, json::error_handler_t::replace)).get<std::string>();
                return json{{"token", tt}, {"logprob", lp}, {"bytes", b}};
            };
            json c = json::array();
            for (const TokLogprob & x : o.lps) {
                json e = one(x.id, x.lp), top = json::array();
                for (auto & a : x.top) top.push_back(one(a.first, a.second));
                e["top_logprobs"] = top;
                c.push_back(e);
            }
            return json{{"content", c}};
        };
        p.g.gone = std::make_shared<std::atomic<bool>>(false);
        if (!p.stream) {
            Reply r;
            try { r = run_whole(eng, p, &rq); } catch (const std::exception & e) { oai_err(res, 500, e.what(), "server_error"); return; }
            const std::string fin = !r.msg.tool_calls.empty() ? "tool_calls" : r.o.finish;
            json ch = {{"index", 0}, {"message", oai_message(r.msg)}, {"finish_reason", fin}};
            if (want_lp) ch["logprobs"] = lp_json(r.o);
            json j = {{"id", id}, {"object", "chat.completion"}, {"created", created}, {"model", alias},
                      {"choices", json::array({ch})},
                      {"usage", usage(r.o)}, {"timings", timings(r.o)}};
            if (!p.warning.empty()) j["warnings"] = json::array({p.warning});
            res.set_content(j.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
            return;
        }
        res.set_header("Cache-Control", "no-cache");
        res.set_chunked_content_provider("text/event-stream", [&eng, p, id, created, alias, usage, timings, want_lp, lp_json](size_t, httplib::DataSink & sink) {
            // G9_SSE_PING: seconds of silence before a keep-alive comment (default 15, 0 off)
            const int ping = getenv("G9_SSE_PING") ? atoi(getenv("G9_SSE_PING")) : 15;
            KeepAlive ka([&sink](const char * b, size_t n) { return sink.write(b, n); }, std::chrono::seconds(ping), ":\n\n", p.g.gone, [&sink]() { return sink.is_writable(); });
            auto send = [&](const json & j) { return ka.write("data: " + j.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n"); };
            auto chunk = [&](const json & delta, const json & fin) {
                return json{{"id", id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", alias},
                            {"choices", json::array({json{{"index", 0}, {"delta", delta}, {"finish_reason", fin}}})}};
            };
            send(chunk(json{{"role", "assistant"}, {"content", nullptr}}, nullptr));
            StreamGuard guard;
            bool any_tool = false;
            GenOut o;
            try {
                o = run_streamed(eng, p, guard, [&](const common_chat_msg_diff & d) {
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
                    return delta.empty() || send(chunk(delta, nullptr));
                });
            } catch (const std::exception & e) {
                send(json{{"error", {{"message", e.what()}, {"type", "server_error"}, {"code", 500}}}}); ka.stop(); sink.done(); return false;
            }
            if (o.finish == "cancelled") { ka.stop(); sink.done(); return false; }
            if (o.finish == "stop" && guard.unfinished_call()) {
                fprintf(stderr, "g9-server: the model's tool call cannot be read to its end: stream ended with an error\n");
                send(json{{"error", {{"message", "server error: the model wrote a tool call that cannot be read to its end; do not run it, retry the request"},
                                     {"type", "server_error"}, {"code", 500}}}});
                ka.write("data: [DONE]\n\n");
                ka.stop();
                sink.done();
                return true;
            }
            if (want_lp) {   // the token log-probabilities in one chunk at the end (the deltas are parsed text, not tokens)
                json c = chunk(json::object(), nullptr);
                c["choices"][0]["logprobs"] = lp_json(o);
                send(c);
            }
            json last = chunk(json::object(), any_tool && !cut_in_call(guard, o.finish) ? std::string("tool_calls") : o.finish);
            last["usage"] = usage(o); last["timings"] = timings(o);
            if (!p.warning.empty()) last["warnings"] = json::array({p.warning});
            send(last);
            ka.write("data: [DONE]\n\n");
            ka.stop();
            sink.done();
            return true;
        });
    });

    // ======================================================== OpenAI: POST /v1/responses, /v1/responses/input_tokens
    // Stateless unless G9_RESPONSES_STATE=1: the conversation comes whole in `input` and previous_response_id is a 400.
    g9api::response_routes(svr, response_state);
    g9api::ApiRoutes<httplib::Server> routes{svr};
    // One Responses turn, for HTTP, SSE and WebSockets: its saved history is put into `body` first (state), then it is prepared
    // here, generated, and ended by g9api::end_response / finish_turn.
    struct ResponsesTurn {
        json body, base;                      // the request with its history; the response object without its output
        g9api::ResponseState::Turn state;
        g9api::RespItems items;               // the reply's output items
        Prep p;
        json compaction;                      // the compaction item that opens the reply, null: none
        bool compact_only = false;            // it is the whole reply (compaction_trigger)
        size_t compact_before = 0;            // the prompt's tokens before it
    };
    // Codex adds developer messages during a chat. Whether the template takes one there (Qwen4) or raises an error (Qwen3.8):
    const bool late_system = [&] {
        try {
            const json turn = json::parse(R"({"messages":[{"role":"user","content":"a"},{"role":"assistant","content":"b"},{"role":"system","content":"zqx"},{"role":"user","content":"c"}]})");
            std::string seen;
            for (int32_t x : prepare(turn).toks) seen += tx.piece(x, true);
            return seen.find("zqx") != std::string::npos;
        } catch (const std::exception &) { return false; }
    }();
    auto render_responses = [&](ResponsesTurn & t, const json * input = nullptr) {   // input: in place of the body's
        json b = t.body;
        if (input) b["input"] = *input;
        json oai = g9api::responses_to_oai(std::move(b), &t.items.names, late_system);
        const OpenAITools tools{&t.items.names};
        return prepare(std::move(oai), &tools);
    };
#include "responses-compact-http.inc"
    auto open_response = [&](ResponsesTurn & t) {   // the response object the reply's events carry
        t.items.new_id = [](const char * pre) { return rand_id(pre); };
        t.base = g9api::resp_object(t.body, rand_id("resp_"), alias);
        response_state.decorate(t.state, t.base);
    };
    auto prepare_responses = [&](const httplib::Request & rq, ResponsesTurn & t, bool generate) {   // generate false: checked or counted only
        const auto cache = generate ? cache_request(rq, t.body) : g9cache::Request{};
        if (compact_codec.ready()) compact_turn(rq, t, generate);
        else t.p = render_responses(t);
        if (generate && !t.compact_only) cache_bind(cache, t.p);
        open_response(t);
    };
    auto respond = [&eng, compact_usage](ResponsesTurn & t, const std::function<bool(const char *, const json &)> & end) {
        const json only = t.compact_only ? compact_usage(t.compact_before) : json();
        return g9api::stream_responses([&](StreamGuard & guard, const std::function<bool(const common_chat_msg_diff &)> & feed) {
            return run_streamed(eng, t.p, guard, feed);
        }, *t.p.g.gone, t.base, t.items, end, t.compaction, only);
    };
    routes.input_tokens([&](const httplib::Request & rq, httplib::Response & res) {
        ResponsesTurn t;
        if (auto e = parse_body(rq, t.body); !e.empty()) { oai_err(res, 400, e); return; }
        try {
            t.state = response_state.begin(t.body, g9api::response_session(rq));   // read only
            if (t.body.is_object()) t.body.erase("stream");
            prepare_responses(rq, t, false);
            res.set_content(json{{"object", "response.input_tokens"}, {"input_tokens", (int) t.p.toks.size()}}.dump(), "application/json");
        } catch (const g9api::StateError &e) { oai_err(res, e.status, e.what()); }
        catch (const compact::Error & e) { compact_error(res, e); }
        catch (const std::exception & e) { oai_err(res, 400, e.what()); }
    });
    routes.responses([&](const httplib::Request & rq, httplib::Response & res) {
        auto t = std::make_shared<ResponsesTurn>();
        if (auto e = parse_body(rq, t->body); !e.empty()) { oai_err(res, 400, e); return; }
        try {
            t->state = response_state.begin(t->body, g9api::response_session(rq));
            prepare_responses(rq, *t, true);
        } catch (const g9api::StateError &e) { oai_err(res, e.status, e.what()); return; }
        catch (const compact::Error & e) { compact_error(res, e); return; }
        catch (const std::exception & e) { oai_err(res, 400, e.what()); return; }
        Prep & p = t->p;
        if (!t->compact_only && too_long(p)) { oai_too_long(res, p, "input"); return; }
        warn(res, p);
        const bool saved = !t->state.session.empty() || !t->compaction.is_null();
        if (saved) res.set_header("Cache-Control", "private, no-store");
        p.g.gone = std::make_shared<std::atomic<bool>>(false);
        if (!p.stream) {
            Reply r;
            auto & items = t->items;
            auto finish = [&](const json & reply) {
                g9api::finish_turn(response_state, t->state, reply,
                    [&] { return !p.g.gone->load() && !rq.is_connection_closed(); },
                    [&](const json & final) { res.set_content(final.dump(-1, ' ', false, json::error_handler_t::replace), "application/json"); return true; });
            };
            if (!t->compaction.is_null()) items.output.push_back(t->compaction);
            if (t->compact_only) { finish(g9api::resp_done(t->base, items.output, "completed", compact_usage(t->compact_before))); return; }
            try { r = run_whole(eng, p, &rq); } catch (const std::exception & e) { oai_err(res, 500, e.what(), "server_error"); return; }
            const bool cut = r.o.finish == "length" && r.msg.tool_calls.empty();   // a call cut by the limit is text here (run_whole)
            if (p.g.gone->load()) return;
            if (r.o.finish == "cancelled") { oai_err(res, 503, "generation cancelled", "server_error"); return; }
            items.whole(oai_message(r.msg));
            items.close(!cut);
            if (items.invalid_call) { oai_err(res, 500, "invalid tool arguments", "server_error"); return; }
            finish(g9api::resp_done(t->base, items.output, cut ? "incomplete" : "completed",
                                    g9api::responses_usage(r.o.n_prompt, r.o.n_reused, r.o.n_gen, items.output)));
            return;
        }
        if (!saved) res.set_header("Cache-Control", "no-cache");
        res.set_chunked_content_provider("text/event-stream", [&response_state, &respond, t](size_t, httplib::DataSink & sink) {
            const int ping = getenv("G9_SSE_PING") ? atoi(getenv("G9_SSE_PING")) : 15;
            const auto gone = t->p.g.gone;
            // the keep-alive is an event, not a comment line: Codex gives up on a stream with no event for five minutes
            KeepAlive ka([&sink](const char * b, size_t n) { return sink.write(b, n); }, std::chrono::seconds(ping),
                         "event: keepalive\ndata: {\"type\": \"keepalive\"}\n\n", gone, [&sink] { return sink.is_writable(); });
            t->items.send = [&](const char * ev, const json & j) { return ka.write(std::string("event: ") + ev + "\ndata: " + j.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n"); };
            if (!respond(*t, [&](const char * type, const json & final) {
                    return !gone->load() && g9api::end_response(response_state, t->state, t->items, type, final,
                                                                [&] { return !gone->load() && sink.is_writable(); });
                })) return false;
            ka.stop();
            sink.done();
            return true;
        });
    });
#include "g9-responses-ws.inc"

    // ======================================================== /tokenize, /detokenize (llama-server's shapes)
    svr.Post("/tokenize", [&](const httplib::Request & rq, httplib::Response & res) {
        json body;
        if (auto e = parse_body(rq, body); !e.empty()) { oai_err(res, 400, e); return; }
        try {
            if (!body.is_object() || !body.contains("content") || !body["content"].is_string()) throw std::invalid_argument("content (a string) is required");
            const auto t = tx.tokenize(body["content"].get<std::string>(), body.value("add_special", false), body.value("parse_special", true));
            json out = json::array();
            if (body.value("with_pieces", false)) for (int32_t x : t) out.push_back(json{{"id", x}, {"piece", tx.piece(x, true)}});
            else for (int32_t x : t) out.push_back(x);
            res.set_content(json{{"tokens", out}}.dump(), "application/json");
        } catch (const std::exception & e) { oai_err(res, 400, e.what()); }
    });
    svr.Post("/detokenize", [&](const httplib::Request & rq, httplib::Response & res) {
        json body;
        if (auto e = parse_body(rq, body); !e.empty()) { oai_err(res, 400, e); return; }
        try {
            if (!body.is_object() || !body.contains("tokens") || !body["tokens"].is_array()) throw std::invalid_argument("tokens (a list of token ids) is required");
            std::string s;
            const int nv = tx.n_vocab();
            for (auto & x : body["tokens"]) {
                if (!x.is_number_integer() || x.get<int64_t>() < 0 || x.get<int64_t>() >= nv) throw std::invalid_argument("tokens: not a token id: " + x.dump());
                s += tx.piece(x.get<int32_t>(), body.value("special", true));
            }
            res.set_content(json{{"content", s}}.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
        } catch (const std::exception & e) { oai_err(res, 400, e.what()); }
    });

    // ======================================================== Ollama: /api/chat, /api/generate, /api/tags, /api/show, /api/ps, /api/version
    auto ollama_details = [&]() {
        return json{{"parent_model", ""}, {"format", "gguf"}, {"family", arch_name}, {"families", json::array({arch_name})},
                    {"parameter_size", ""}, {"quantization_level", ""}};
    };
    auto ollama_stats = [](json & j, const GenOut & o) {   // durations in nanoseconds
        j["total_duration"] = (int64_t) ((o.t_prompt + o.t_gen) * 1e9);
        j["load_duration"] = 0;
        j["prompt_eval_count"] = o.n_prompt;
        j["prompt_eval_duration"] = (int64_t) (o.t_prompt * 1e9);
        j["eval_count"] = o.n_gen;
        j["eval_duration"] = (int64_t) (o.t_gen * 1e9);
    };
    auto ollama_run = [&](const httplib::Request & rq, httplib::Response & res, bool gen) {
        json body;
        if (auto e = parse_body(rq, body); !e.empty()) { ollama_err(res, 400, e); return; }
        const std::string model = body.is_object() && body.contains("model") && body["model"].is_string() && !body["model"].get<std::string>().empty()
                                ? body["model"].get<std::string>() : alias;
        Prep p;
        try {
            const auto cache = cache_request(rq, body);
            if (!gen && body.is_object() && (!body.contains("messages") || body["messages"].is_null() || (body["messages"].is_array() && body["messages"].empty()))) {
                // no messages: as below
                res.set_content(json{{"model", model}, {"created_at", g9api::rfc3339_now()}, {"message", {{"role", "assistant"}, {"content", ""}}}, {"done", true},
                                     {"done_reason", "load"}}.dump(), "application/json");
                return;
            }
            if (gen) {
                g9api::drop_nulls(body);
                const bool has_img = body.is_object() && body.contains("images") && body["images"].is_array() && !body["images"].empty();
                const auto fim_suffix = g9fim::ollama_suffix(body);
                if (!fim_suffix && body.is_object() && !has_img && (!body.contains("prompt") || (body["prompt"].is_string() && body["prompt"].get<std::string>().empty()))) {
                    // no prompt: Ollama loads the model (it is loaded) and answers done
                    res.set_content(json{{"model", model}, {"created_at", g9api::rfc3339_now()}, {"response", ""}, {"done", true}, {"done_reason", "load"}}.dump(),
                                    "application/json");
                    return;
                }
                if (fim_suffix) {
                    p = prepare_fim(body.value("prompt", std::string()), *fim_suffix, g9fim::ollama_options(body));
                } else {
                    const json o = g9api::ollama_generate_to_oai(body);
                    if (body.value("raw", false)) {
                        if (has_img) throw std::invalid_argument("images are not supported with raw");
                        p = prepare_raw(body.value("prompt", std::string()), o);
                    } else p = prepare(o);
                }
            } else p = prepare(g9api::ollama_chat_to_oai(body));
            cache_bind(cache, p);
        } catch (const std::exception & e) { ollama_err(res, 400, e.what()); return; }
        if (too_long(p)) { ollama_err(res, 400, too_long_msg(p)); return; }
        warn(res, p);
        p.g.gone = std::make_shared<std::atomic<bool>>(false);
        if (!p.stream) {
            Reply r;
            try { r = run_whole(eng, p, &rq); } catch (const std::exception & e) { ollama_err(res, 500, e.what()); return; }
            json j = {{"model", model}, {"created_at", g9api::rfc3339_now()}};
            if (gen) {
                j["response"] = r.msg.content;
                if (!r.msg.reasoning_content.empty()) j["thinking"] = r.msg.reasoning_content;
            } else {
                json m = {{"role", "assistant"}, {"content", r.msg.content}};
                if (!r.msg.reasoning_content.empty()) m["thinking"] = r.msg.reasoning_content;
                if (!r.msg.tool_calls.empty()) {
                    try { m["tool_calls"] = g9api::ollama_tool_calls(oai_message(r.msg)["tool_calls"]); }
                    catch (const std::exception &) { m["content"] = r.o.text; }   // arguments not a JSON object: the text it was
                }
                j["message"] = m;
            }
            j["done"] = true;
            j["done_reason"] = g9api::ollama_done_reason(r.o.finish);
            ollama_stats(j, r.o);
            res.set_content(j.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
            return;
        }
        // NDJSON: one object a line. No keep-alive lines (NDJSON has no comment line; Ollama sends none either).
        res.set_chunked_content_provider("application/x-ndjson", [&eng, p, model, gen, ollama_stats](size_t, httplib::DataSink & sink) {
            auto write = [&sink](const char * data, size_t size) { return sink.write(data, size); };
            std::unique_ptr<KeepAlive> watch;
            if (p.g.fim.prefix >= 0)
                watch = std::make_unique<KeepAlive>(write, std::chrono::milliseconds(0), "", p.g.gone,
                                                    [&sink]() { return sink.is_writable(); });
            auto line = [&](const json & j) {
                const std::string s = j.dump(-1, ' ', false, json::error_handler_t::replace) + "\n";
                return watch ? watch->write(s) : write(s.data(), s.size());
            };
            auto part = [&](const std::string & content, const std::string & thinking) {
                json j = {{"model", model}, {"created_at", g9api::rfc3339_now()}};
                if (gen) { j["response"] = content; if (!thinking.empty()) j["thinking"] = thinking; }
                else { json m = {{"role", "assistant"}, {"content", content}}; if (!thinking.empty()) m["thinking"] = thinking; j["message"] = m; }
                j["done"] = false;
                return j;
            };
            StreamGuard guard;
            GenOut o;
            try {
                o = run_streamed(eng, p, guard, [&](const common_chat_msg_diff & d) {
                    if (!d.reasoning_content_delta.empty() && !line(part("", d.reasoning_content_delta))) return false;
                    if (!d.content_delta.empty() && !line(part(d.content_delta, ""))) return false;
                    return true;   // tool calls go out whole at the end (Ollama sends a call in one piece)
                });
            } catch (const std::exception & e) {
                line(json{{"error", e.what()}});
                watch.reset();
                sink.done();
                return false;
            }
            if (watch && (o.finish == "cancelled" || p.g.gone->load())) {
                watch.reset();
                sink.done();
                return false;
            }
            if (o.finish == "stop" && guard.unfinished_call()) {
                line(json{{"error", "server error: the model wrote a tool call that cannot be read to its end; do not run it, retry the request"}});
                sink.done();
                return true;
            }
            if (!gen && !guard.prev.tool_calls.empty() && !cut_in_call(guard, o.finish)) {
                json j = part("", "");
                try { j["message"]["tool_calls"] = g9api::ollama_tool_calls(oai_message(guard.prev)["tool_calls"]); line(j); }
                catch (const std::exception &) { line(json{{"error", "server error: the model wrote tool call arguments that are not a JSON object"}}); sink.done(); return true; }
            }
            json last = part("", "");
            last["done"] = true;
            last["done_reason"] = g9api::ollama_done_reason(o.finish);
            ollama_stats(last, o);
            line(last);
            watch.reset();
            sink.done();
            return true;
        });
    };
    svr.Post("/api/chat", [&](const httplib::Request & rq, httplib::Response & res) { ollama_run(rq, res, false); });
    svr.Post("/api/generate", [&](const httplib::Request & rq, httplib::Response & res) { ollama_run(rq, res, true); });
    svr.Get("/api/version", [](const httplib::Request &, httplib::Response & res) {
        res.set_content("{\"version\":\"0.13.0\"}", "application/json");   // an Ollama version clients accept
    });
    auto ollama_model = [&]() {
        return json{{"name", alias}, {"model", alias}, {"modified_at", g9api::rfc3339_now()}, {"size", model_bytes}, {"digest", digest},
                    {"details", ollama_details()}};
    };
    svr.Get("/api/tags", [&](const httplib::Request &, httplib::Response & res) {
        res.set_content(json{{"models", json::array({ollama_model()})}}.dump(), "application/json");
    });
    svr.Get("/api/ps", [&](const httplib::Request &, httplib::Response & res) {
        json m = ollama_model();
        m.erase("modified_at");
        size_t fr = 0, tot = 0;
        m["expires_at"] = "2999-01-01T00:00:00Z";   // never unloaded
        m["size_vram"] = !no_hip && hipMemGetInfo(&fr, &tot) == hipSuccess ? (int64_t) (tot - fr) : model_bytes;
        m["context_length"] = n_ctx;
        res.set_content(json{{"models", json::array({m})}}.dump(), "application/json");
    });
    svr.Post("/api/show", [&](const httplib::Request & rq, httplib::Response & res) {
        json body;
        if (auto e = parse_body(rq, body); !e.empty()) { ollama_err(res, 400, e); return; }
        json caps = json::array({"completion", "tools", "thinking"});
        if (vis || gvis) caps.push_back("vision");
        std::string tmpl;   // clients (Continue) send a suffix only to a model whose template has one
        if (fim.prefix >= 0) {
            caps.push_back("insert");
            tmpl = "{{ if .Suffix }}" + tx.piece(fim.prefix, true) + "{{ .Prompt }}" + tx.piece(fim.suffix, true) + "{{ .Suffix }}" + tx.piece(fim.middle, true) +
                   "{{ else }}{{ .Prompt }}{{ end }}";
        }
        json j = {{"modelfile", ""}, {"parameters", ""}, {"template", tmpl}, {"details", ollama_details()},
                  {"model_info", {{"general.architecture", arch_name}, {arch_name + ".context_length", n_ctx}}},
                  {"capabilities", caps}, {"modified_at", g9api::rfc3339_now()}};
        res.set_content(j.dump(), "application/json");
    });
    for (const char * pth : {"/api/pull", "/api/push", "/api/create", "/api/copy", "/api/embed", "/api/embeddings"})
        svr.Post(pth, [&](const httplib::Request & rq, httplib::Response & res) { ollama_err(res, 501, rq.path + " is not supported by Ruby's server"); });
    svr.Delete("/api/delete", [&](const httplib::Request &, httplib::Response & res) { ollama_err(res, 501, "/api/delete is not supported by Ruby's server"); });

    // ======================================================== Anthropic: POST /v1/messages, /v1/messages/count_tokens
    svr.Post("/v1/messages/count_tokens", [&](const httplib::Request & rq, httplib::Response & res) {
        json body;
        if (auto e = parse_body(rq, body); !e.empty()) { anth_err(res, 400, e); return; }
        try {
            json o = g9api::anthropic_to_oai(body, false);
            o.erase("stream");
            res.set_content(json{{"input_tokens", (int) prepare(o).toks.size()}}.dump(), "application/json");
        } catch (const std::exception & e) { anth_err(res, 400, e.what()); }
    });
    svr.Post("/v1/messages", [&](const httplib::Request & rq, httplib::Response & res) {
        json body;
        if (auto e = parse_body(rq, body); !e.empty()) { anth_err(res, 400, e); return; }
        Prep p;
        std::vector<std::string> user_stops;
        try {
            const auto cache = cache_request(rq, body);
            const json o = g9api::anthropic_to_oai(body);
            if (o.contains("stop")) for (auto & s : o["stop"]) user_stops.push_back(s.get<std::string>());
            p = prepare(o);
            cache_bind(cache, p);
        } catch (const std::exception & e) { anth_err(res, 400, e.what()); return; }
        if (too_long(p)) {
            too_long_msg(p);   // the log line
            anth_err(res, 400, "prompt is too long: " + std::to_string(p.toks.size()) + " tokens > " + std::to_string((int) n_ctx - reply_room(p)) + " maximum");
            return;
        }
        warn(res, p);
        const std::string id = rand_id("msg_");
        const std::string model = body.is_object() && body.contains("model") && body["model"].is_string() ? body["model"].get<std::string>() : alias;
        auto usage = [](const GenOut & o) {   // input_tokens counts the prompt tokens processed; the reused prefix is a cache read
            return json{{"input_tokens", o.n_prompt - o.n_reused}, {"cache_creation_input_tokens", 0}, {"cache_read_input_tokens", o.n_reused},
                        {"output_tokens", o.n_gen}};
        };
        auto stop_seq = [user_stops](const GenOut & o) -> std::string {
            for (auto & s : user_stops) if (s == o.stop_word) return s;
            return "";
        };
        p.g.gone = std::make_shared<std::atomic<bool>>(false);
        if (!p.stream) {
            Reply r;
            try { r = run_whole(eng, p, &rq); } catch (const std::exception & e) { anth_err(res, 500, e.what(), "api_error"); return; }
            json content;
            try { content = g9api::anth_content(oai_message(r.msg)); }
            catch (const std::exception &) { common_chat_msg m = r.msg; m.tool_calls.clear(); m.content = r.o.text; content = g9api::anth_content(oai_message(m)); }
            bool tool = false;
            for (auto & c : content) if (c["type"] == "tool_use") tool = true;
            const std::string ss = stop_seq(r.o);
            json j = {{"id", id}, {"type", "message"}, {"role", "assistant"}, {"model", model}, {"content", content},
                      {"stop_reason", g9api::anth_stop_reason(tool, r.o.finish, ss)}, {"stop_sequence", ss.empty() ? json() : json(ss)},
                      {"usage", usage(r.o)}};
            res.set_content(j.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
            return;
        }
        res.set_header("Cache-Control", "no-cache");
        res.set_chunked_content_provider("text/event-stream", [&eng, p, id, model, usage, stop_seq](size_t, httplib::DataSink & sink) {
            const int ping = getenv("G9_SSE_PING") ? atoi(getenv("G9_SSE_PING")) : 15;
            KeepAlive ka([&sink](const char * b, size_t n) { return sink.write(b, n); }, std::chrono::seconds(ping),
                         "event: ping\ndata: {\"type\": \"ping\"}\n\n", p.g.gone, [&sink] { return sink.is_writable(); });
            auto send = [&](const char * ev, const json & j) { return ka.write(std::string("event: ") + ev + "\ndata: " + j.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n"); };
            send("message_start", json{{"type", "message_start"},
                                       {"message", {{"id", id}, {"type", "message"}, {"role", "assistant"}, {"model", model}, {"content", json::array()},
                                                    {"stop_reason", nullptr}, {"stop_sequence", nullptr},
                                                    {"usage", {{"input_tokens", (int) p.toks.size()}, {"output_tokens", 0}}}}}});
            g9api::AnthBlocks blocks;
            blocks.send = send;
            blocks.new_id = [] { return rand_id("toolu_"); };
            StreamGuard guard;
            GenOut o;
            auto fail = [&](const std::string & msg) {
                blocks.close();
                send("error", g9api::anth_error("api_error", msg));
                ka.stop();
                sink.done();
            };
            try { o = run_streamed(eng, p, guard, [&](const common_chat_msg_diff & d) { return blocks.feed(d); }); }
            catch (const std::exception & e) { fail(e.what()); return false; }
            if (o.finish == "stop" && guard.unfinished_call()) {
                fail("server error: the model wrote a tool call that cannot be read to its end; do not run it, retry the request");
                return true;
            }
            blocks.close();
            const std::string ss = stop_seq(o);
            send("message_delta", json{{"type", "message_delta"},
                                       {"delta", {{"stop_reason", g9api::anth_stop_reason(blocks.any_tool && !cut_in_call(guard, o.finish), o.finish, ss)}, {"stop_sequence", ss.empty() ? json() : json(ss)}}},
                                       {"usage", usage(o)}});
            send("message_stop", json{{"type", "message_stop"}});
            ka.stop();
            sink.done();
            return true;
        });
    });
    fprintf(stderr, "g9-server: %s on http://%s:%d (ctx %d a slot, %d slots, mtp %d)\n", alias.c_str(), host.c_str(), port, n_ctx, eng.n_slots(), mtp_d);
    // httplib sets SO_REUSEPORT only (Linux): a restart could not bind over the last server's TIME_WAIT connections,
    // and two servers could share one port. SO_REUSEADDR: rebind after a restart, a live listener still blocks it.
    svr.set_socket_options([](auto s) { int one = 1; setsockopt(s, SOL_SOCKET, SO_REUSEADDR, (const char *) &one, sizeof one); });
    g9guard::serving = true;
    if (!svr.listen(host, port)) { fprintf(stderr, "g9-server: cannot listen on %s:%d\n", host.c_str(), port); return 1; }
    return 0;
}


// An unsupported or metadata-only model must be reported and exit 1, never end the process on an uncaught throw.
int main(int argc, char ** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception & e) {
        fprintf(stderr, "g9-server: %s\n", e.what());
        return 1;
    }
}
