// Two-card tensor split (G9_TSPLIT=a,b), included by qwen35.hip (inside namespace g9).
//
// Two Qwen35 instances ("ranks"), one a card, each a half-width copy of the model: half the attention heads, half the
// GDN heads, half of every FFN / expert hidden width (llama.cpp -sm tensor's cut). Norms, hc mixers, PLE, the router and
// the QSA indexer are mirrored. Only each block's output (t_, nt x n_embd floats) is partial: ts_sum adds the two halves
// after every token mixer and every FFN. Rank 0 is the object the tools hold; it runs every call on the caller's thread
// while a worker thread runs the same call on rank 1.
//
// The all-reduce goes through pinned host memory (as llama.cpp's internal one): no peer copies, which segfault on a
// box with a 16 GB BAR on one card. One kernel a rank writes its half, raises a flag, spins for the peer's flag, adds.
// Both ranks add the same two fp32 numbers, so their results are bit-identical and the mirrored state cannot drift.

constexpr int TS_NB = 8;                        // blocks of the all-reduce kernel (each with its own flag)
constexpr int TS_FS = 16;                       // ints between flags (a cache line)
constexpr size_t TS_FLOATS = (size_t) 1 << 18;  // floats a launch (1 MiB); longer sums take several

__global__ void __launch_bounds__(256) k_ts_sum(float * __restrict__ x, float * __restrict__ mine, const float * __restrict__ other,
        int n, int * f_mine, const int * f_other, int seq, int * err, unsigned long long limit) {
    const int gt = blockIdx.x * 256 + threadIdx.x, gn = gridDim.x * 256, n4 = n / 4;
    for (int i = gt; i < n4; i += gn) ((float4 *) mine)[i] = ((const float4 *) x)[i];
    if (gt < n - 4 * n4) mine[4 * n4 + gt] = x[4 * n4 + gt];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *(volatile int *) (f_mine + blockIdx.x * TS_FS) = seq;
        __threadfence_system();
        const volatile int * fo = f_other + blockIdx.x * TS_FS;
        const unsigned long long t0 = wall_clock64();
        while (*fo - seq < 0) {
            __builtin_amdgcn_s_sleep(2);
            if (wall_clock64() - t0 > limit) { *(volatile int *) err = seq; break; }   // never hang the card
        }
    }
    __syncthreads();
    __threadfence_system();
    for (int i = gt; i < n4; i += gn) {
        const float4 a = ((const float4 *) x)[i], b = ((const float4 *) other)[i];
        ((float4 *) x)[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
    if (gt < n - 4 * n4) x[4 * n4 + gt] += other[4 * n4 + gt];
}

// the pinned buffers of the all-reduce: per rank 2 slots (a rank is at most one sum ahead of its peer) and their flags
struct TsComm {
    int dev[2] = {0, 1};
    float * buf[2] = {};      // host pointers: 2 slots of TS_FLOATS a rank
    int * flags = nullptr;    // [rank][slot][TS_NB] x TS_FS
    int * err = nullptr;      // ts_wait.h: TS_ERR ints a rank
    float * dbuf[2][2] = {};  // device pointers: [card of rank r][buffer of rank q]
    int * dflags[2] = {};
    int * dfl[2][2] = {};     // [card of rank r][flags of rank q], slot 0 (rs_p2p.inc may move rank B's into A's VRAM)
    int * derr[2] = {};
    unsigned long long limit[2] = {};
    uint32_t seq[2] = {0, 0};
    // the row split's FFN kernel (qwen4_rsplit.inc): its own buffers, flags and sequence. [card of rank r][buffer of rank q]
    static constexpr size_t RS_INTS = (size_t) 1 << 18, RS_FLAGS = (size_t) 2 * 64 * TS_FS;
    int * rbuf[2] = {}, * rflg[2] = {}, * rb[2][2] = {}, * rf[2][2] = {};
    uint32_t seq2[2] = {0, 0};
    float * stg[2] = {};      // join through the copy engine: per rank [its packed half][the other half], TS_FLOATS each
    static constexpr size_t FLAG_INTS = (size_t) 2 * 2 * TS_NB * TS_FS;
    void * p2p_mem = nullptr; int p2p_dev = -1, p2p_b = -1;   // G9_RS_P2P (rs_p2p.inc): rank B's buffers in A's VRAM, B's rank
    void p2p_init();
    void p2p_free();
    int * fl(int r, int q, int slot) const { return dfl[r][q] + (size_t) slot * TS_NB * TS_FS; }

    TsComm(int a, int b) {
        dev[0] = a; dev[1] = b;
        const unsigned fl = hipHostMallocCoherent | hipHostMallocPortable | hipHostMallocMapped;
        for (int r = 0; r < 2; ++r) {
            G9_CK(hipHostMalloc((void **) &rbuf[r], RS_INTS * 4, fl));
            G9_CK(hipHostMalloc((void **) &rflg[r], RS_FLAGS * 4, fl));
            memset(rflg[r], 0, RS_FLAGS * 4);
            memset(rbuf[r], 0, RS_INTS * 4);   // k_ffn2's flags live in it
        }
        for (int r = 0; r < 2; ++r) G9_CK(hipHostMalloc((void **) &buf[r], 2 * TS_FLOATS * 4, fl));
        G9_CK(hipHostMalloc((void **) &flags, FLAG_INTS * 4, fl));
        G9_CK(hipHostMalloc((void **) &err, 2 * TS_ERR * 4, fl));
        memset(flags, 0, FLAG_INTS * 4);
        memset(err, 0, 2 * TS_ERR * 4);
        for (int r = 0; r < 2; ++r) {
            G9_CK(hipSetDevice(dev[r]));
            for (int q = 0; q < 2; ++q) G9_CK(hipHostGetDevicePointer((void **) &dbuf[r][q], buf[q], 0));
            for (int q = 0; q < 2; ++q) {
                G9_CK(hipHostGetDevicePointer((void **) &rb[r][q], rbuf[q], 0));
                G9_CK(hipHostGetDevicePointer((void **) &rf[r][q], rflg[q], 0));
            }
            G9_CK(hipHostGetDevicePointer((void **) &dflags[r], flags, 0));
            for (int q = 0; q < 2; ++q) dfl[r][q] = dflags[r] + (size_t) q * 2 * TS_NB * TS_FS;
            G9_CK(hipHostGetDevicePointer((void **) &derr[r], err, 0));
            derr[r] += r * TS_ERR;
            G9_CK(hipMalloc((void **) &stg[r], 2 * TS_FLOATS * 4));
            int khz = 0;
            G9_CK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev[r]));
            limit[r] = (unsigned long long) (khz > 0 ? khz : 100000) * 1000ull * 30ull;   // 30 s
        }
        p2p_init();
        G9_CK(hipSetDevice(dev[0]));
    }
    ~TsComm() {
        p2p_free();
        for (int r = 0; r < 2; ++r) if (buf[r]) (void) hipHostFree(buf[r]);
        for (int r = 0; r < 2; ++r) { if (rbuf[r]) (void) hipHostFree(rbuf[r]); if (rflg[r]) (void) hipHostFree(rflg[r]); }
        for (int r = 0; r < 2; ++r) if (stg[r]) (void) hipFree(stg[r]);
        if (flags) (void) hipHostFree(flags);
        if (err) (void) hipHostFree(err);
    }
    // rank r's half of x[0, n) plus the other's, in place, on stream s of rank r's card
    void sum(int r, float * x, size_t n, hipStream_t s) {
        for (size_t o = 0; o < n; o += TS_FLOATS) {
            const int m = (int) std::min(TS_FLOATS, n - o);
            const uint32_t q = ++seq[r];
            const int slot = q & 1;
            const int nb = std::max(1, std::min(TS_NB, (m + 2047) / 2048));
            int * fm = fl(r, r, slot);
            int * fo = fl(r, r ^ 1, slot);
            k_ts_sum<<<nb, 256, 0, s>>>(x + o, dbuf[r][r] + slot * TS_FLOATS, dbuf[r][r ^ 1] + slot * TS_FLOATS, m, fm, fo, (int) q,
                                        derr[r], limit[r]);
        }
    }
    void join(int r, const void * src, int64_t ss, void * dst, int64_t ds, int w, int n, hipStream_t s);   // qwen4_rsplit.inc
    void check() const {
        int e[2 * TS_ERR];
        for (int i = 0; i < 2 * TS_ERR; ++i) e[i] = ((volatile int *) err)[i];
        const std::string why = ts_wait_error(e, dev);
        if (!why.empty()) { fprintf(stderr, "g9: tensor split: %s\n", why.c_str()); abort(); }
    }
};
#include "rs_p2p.inc"   // G9_RS_P2P

// rank 1's host thread: one job at a time
// bal (G9_RS_BAL, row split, default on): the two host threads wait for each other spinning on the CPU's pause instruction
// instead of yielding. Traces of the row split's decode (kmap rounds 2c, 15-16 Dec) show both cards' kernels equally long
// (within 0.2 %): the card whose host thread is late (most often card 2, the worker's) waits less at the exchanges and the
// other waits for it. A yield on a loaded box can hand the core away, and the posted job starts late. =0: yield as before.
class TsWorker {
public:
    explicit TsWorker(int dev, bool bal = false) : bal_(bal), th_([this, dev] { loop(dev); }) {}
    ~TsWorker() {
        { std::lock_guard<std::mutex> l(m_); quit_ = true; posted_.fetch_add(1); }
        cv_.notify_one();
        th_.join();
    }
    // returns the job's ticket (wait's argument)
    uint64_t post(std::function<void()> f) {
        uint64_t t;
        { std::lock_guard<std::mutex> l(m_); job_ = std::move(f); t = posted_.fetch_add(1) + 1; }
        cv_.notify_one();
        return t;
    }
    // waits for job t; returns what it threw (null: nothing). done_ is the ticket of the job that ended last: jobs run inside
    // a job (serve) end before it, so done_ == t only once t itself ended
    std::exception_ptr wait(uint64_t t) {
        while (done_.load(std::memory_order_acquire) != t) relax();
        std::exception_ptr e = ex_;
        ex_ = nullptr;
        return e;
    }
    // row split, a prefill between two chunks (Qwen35::pf_yield). Rank 1's job (its prefill) calls serve() there: it runs
    // the jobs rank 0 posts meanwhile (rank 0's yield_fn: decode rounds, another prompt's read, each call fanned out as at
    // the top level) until rank 0 calls release(); false: rank 0's yield threw (rank 1 then stops its read too). Rank 0
    // first waits in arrive() until rank 1 is there (nothing of rank 1's chunk still runs on the host: rank 0's calls may
    // use rank 1's stream and shared state, as when the worker is idle); false: job t (rank 1's prefill) ended instead.
    bool serve() {
        arrived_.store(true, std::memory_order_release);
        for (;;) {
            const auto t0 = std::chrono::steady_clock::now();
            while (posted_.load() == seen_ && !rel_.load() && std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(2))
                relax();
            std::function<void()> f;
            uint64_t t;
            {
                std::unique_lock<std::mutex> l(m_);
                cv_.wait(l, [&] { return posted_.load() != seen_ || rel_.load(); });
                if (posted_.load() == seen_) return rel_.exchange(0) == 1;   // rank 0 posts nothing after release
                t = seen_ = posted_.load();
                f = std::move(job_);
            }
            run(f, t);
        }
    }
    bool arrive(uint64_t t) {
        for (;;) {
            if (arrived_.exchange(false, std::memory_order_acq_rel)) return true;
            if (done_.load(std::memory_order_acquire) == t) return false;
            relax();
        }
    }
    void release(bool stop) {
        { std::lock_guard<std::mutex> l(m_); rel_.store(stop ? 2 : 1); }
        cv_.notify_one();
    }
private:
    void relax() const {
        if (bal_) { for (int i = 0; i < 16; ++i) __builtin_ia32_pause(); }
        else std::this_thread::yield();
    }
    void run(std::function<void()> & f, uint64_t t) {
        try { f(); } catch (...) { ex_ = std::current_exception(); }
        done_.store(t, std::memory_order_release);
    }
    void loop(int dev) {
        G9_CK(hipSetDevice(dev));
        for (;;) {
            // spin a little (decode posts every few ms), then sleep
            const auto t0 = std::chrono::steady_clock::now();
            while (posted_.load() == seen_ && std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(2))
                relax();
            std::function<void()> f;
            uint64_t t;
            {
                std::unique_lock<std::mutex> l(m_);
                cv_.wait(l, [&] { return posted_.load() != seen_; });
                t = seen_ = posted_.load();
                if (quit_) return;
                f = std::move(job_);
            }
            run(f, t);
        }
    }
    std::mutex m_;
    std::condition_variable cv_;
    std::function<void()> job_;
    std::atomic<uint64_t> posted_{0}, done_{0};
    uint64_t seen_ = 0;                  // the worker thread's: the last job it took (loop or serve)
    std::atomic<bool> arrived_{false};   // serve: rank 1 is at the chunk boundary
    std::atomic<int> rel_{0};            // release: 1 go on, 2 stop
    std::exception_ptr ex_;
    bool quit_ = false;
    const bool bal_;
    std::thread th_;   // last: starts after the members above exist
};

// the row split's cut (G9_RSPLIT): the heads' input rows, the trunk's routed experts' and the lm head's output rows
static TensorSlice ts_slice(const QwenConfig & c, const TensorInfo & t);
static bool rs_mtp_cut(const QwenConfig & c, const TensorInfo & t);   // rs_mtp.inc
static TensorSlice rs_slice(const QwenConfig & c, const TensorInfo & t) {
    TensorSlice s;
    auto has = [&](const char * n) { return t.name.find(n) != std::string::npos; };
    if (t.name == "output.weight" || t.name == "token_embd.weight") s = {1, 2 * Qwen35::RS_RUN};
    else if (t.name.rfind("blk.", 0) != 0) return {};
    else if (has(".attn_q.weight") || has(".attn_k.weight") || has(".attn_v.weight")) s = ts_slice(c, t);   // the MTP block's too
    else if (!c.moe && (has(".ffn_gate.weight") || has(".ffn_up.weight") || has(".ffn_down.weight"))) s = {1, t.ne[1]};   // Qwen3.8-27B, its MTP block's too
    else if (rs_mtp_cut(c, t)) s = {1, t.ne[1]};   // rs_mtp.inc (G9_RS_MTP): the MTP block's routed experts, cut as the trunk's
    else if (std::stoi(t.name.substr(4)) >= c.n_layer || has(".attn_output.weight") || has(".ssm_out.weight")) return {};   // these two read whole rows of heads
    else if (has(".ffn_gate_exps.weight") || has(".ffn_up_exps.weight") || has(".ffn_down_exps.weight")) s = {1, t.ne[1]};
    else if (has(".attn_") || has(".ssm_")) s = ts_slice(c, t);
    s.same = true;
    s.full = !c.moe;
    return s;
}

// what rank 0 owns
struct TsGroup {
    TsComm comm;
    std::unique_ptr<Qwen35> peer;
    std::unique_ptr<TsWorker> worker;
    bool inside = false;   // a fanned-out call is running: its inner calls (prefill -> forward_n -> ..) stay local
    uint64_t job = 0;      // its ticket (TsWorker::post)
    TsGroup(int a, int b) : comm(a, b) {}
};

// the half-width config of a rank; throws when a dimension does not halve
static QwenConfig ts_config(const QwenConfig & c0) {
    QwenConfig c = c0;
    auto half = [](int & v, const char * what) {
        if (v % 2) throw std::runtime_error(std::string("tensor split: odd ") + what + " (" + std::to_string(v) + ")");
        v /= 2;
    };
    half(c.n_head, "attention head count");
    half(c.n_head_kv, "KV head count");
    half(c.ssm_k_heads, "GDN k head count");
    half(c.ssm_v_heads, "GDN v head count");
    half(c.ssm_inner, "GDN inner size");
    half(c.n_ff, "feed-forward width");
    if (c.moe) {
        half(c.expert_ff, "expert width");
        half(c.shexp_ff, "shared expert width");
        if (c.expert_ff % 256 || c.shexp_ff % 256) throw std::runtime_error("tensor split: half expert width % 256");
    } else if (c.n_ff % 256) throw std::runtime_error("tensor split: half feed-forward width % 256");
    if (c.n_head < 1 || c.n_head_kv < 1) throw std::runtime_error("tensor split: no attention head left");
    return c;
}

// the cut of tensor t (full config c): dim 1 rows, dim 0 row elements; every `chunk` of them is halved. dim -1: mirrored
static TensorSlice ts_slice(const QwenConfig & c, const TensorInfo & t) {
    if (t.name.rfind("blk.", 0) != 0) return {};
    const size_t dot = t.name.find('.', 4);
    if (dot == std::string::npos) return {};
    const int il = std::stoi(t.name.substr(4));
    const std::string n = t.name.substr(dot + 1);
    const int64_t hd = c.head_dim, kd = c.key_dim(), hk = c.ssm_k_heads;
    if (n == "attn_q.weight") return {1, 2 * c.n_head * hd};
    if (n == "attn_k.weight" || n == "attn_v.weight") return {1, c.n_head_kv * hd};
    if (n == "attn_output.weight") return {0, c.n_head * hd};
    if (c.is_recr[il]) {
        if (n == "attn_qkv_gate.weight" || n == "attn_qkv.weight" || n == "attn_gate.weight" || n == "ssm_conv1d.weight") return {1, kd};
        if (n == "ssm_beta_alpha.weight" || n == "ssm_beta.weight" || n == "ssm_alpha.weight") return {1, hk};
        if (n == "ssm_dt.bias" || n == "ssm_a") return {0, hk};
        if (n == "ssm_out.weight") return {0, kd};
    }
    for (const char * s : {"ffn_gate.weight", "ffn_up.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_gate_shexp.weight",
                           "ffn_up_shexp.weight"})
        if (n == s) return {1, t.ne[1]};
    if (n == "ffn_gate_up_exps.weight") return {1, c.expert_ff};
    for (const char * s : {"ffn_down.weight", "ffn_down_exps.weight", "ffn_down_shexp.weight"})
        if (n == s) return {0, t.ne[0]};
    return {};
}
