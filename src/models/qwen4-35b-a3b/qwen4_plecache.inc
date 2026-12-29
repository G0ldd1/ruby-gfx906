// G9_FN_HST (default 1; 0: qwen4_pledirect.inc exactly as before): the n-gram table read through one shared row cache.
// Measured on fn-r1 90413e4 (row split, kmap 18 Dec 08:41): each rank of the row split read every row itself (5024 rows
// in 124 MTP-3 steps on both ranks, 1.1 to 1.2 ms waited a step), and the wait showed on both cards' timelines as the
// k_hc_post -> copyBuffer gap before the PLE layer (0.58 ms a cycle, 0.37 / 0.43 ms a token). Here:
//  - G9_PLE_SHARE (default 1): one reader for both ranks (and a prompt reader on the same card): each row read once.
//  - G9_PLE_CACHE=ROWS (default 524288, ~80 MB with its index; 0: the old reader): the rows read stay in a bounded RAM
//    cache (FIFO-clock, a step's own rows pinned until its gather copied them), so a repeated n-gram is not read again.
//    Never the whole 28.8 GB table: the cache holds what was read, up to ROWS rows.
//  - G9_PLE_HINT (default 1): the MTP head's tokens at positions >= n_past are the next verify's columns (forward_n at
//    n_past): their rows are asked for while the drafts run, so forward_n's gather finds them read.
//  - one reader thread submits the reads through an io_uring (up to 256 at once; measured on the table's QLC NVMe: 16 rows
//    in 0.47 to 0.52 ms, 0.58 to 0.61 ms with 16 pread threads) and polls for 30 ms after the last request (G9_HST_SPIN),
//    so asking costs the launching thread a few microseconds instead of 40 to 100 us of thread wake-ups. Where io_uring
//    is blocked (Docker without --security-opt seccomp=unconfined): G9_PLE_IO_THREADS (16) pread threads.
// The cache is keyed by the table row, so a hint that does not match the verify only reads rows nobody uses; the gather
// copies the same bytes from the same file: the same text.
static void q4_ple_rows(const QwenConfig & c, const int64_t * all, int i, int64_t * rows);   // qwen4_host.inc

struct PleCache {
    using clk = std::chrono::steady_clock;
    static constexpr size_t PG = 4096, RB = 96, RQ = 256, BF = 2 * PG;   // rows up to RB bytes; reads in flight, their buffers
    struct Ent { int64_t row = -1; std::atomic<uint8_t> st{0}; uint32_t pin = 0; uint8_t d[RB]; };   // st 0 reading, 1 read, 2 failed
    // entries in blocks that never move (other threads read entries outside the lock); past cap only when every entry
    // is pinned or being read (a prompt chunk larger than the cache)
    static constexpr size_t BS = (size_t) 1 << 16, NBK = 4096;
    std::unique_ptr<Ent[]> blk[NBK];
    size_t nent = 0;
    Ent & at(int32_t e) const { return blk[(size_t) e / BS][(size_t) e % BS]; }
    int fd = -1;
    size_t off0 = 0, rb = 0, cap = 0, hand = 0;
    std::mutex mu;                              // map, entries' rows / pins, q, sleeping, the statistics
    std::unordered_map<int64_t, int32_t> map;   // row -> entry
    std::deque<int32_t> q;                      // asked for, not yet handed to the disk
    std::atomic<int> nq{0};                     // q.size()
    bool sleeping = false;                      // the reader thread waits on cv
    std::condition_variable cv, done_cv;
    std::atomic<int> waiters{0};
    std::atomic<bool> stop{false};
    bool spin = true;                           // poll between requests and in wait()
    std::thread io;
    int nt = 16;                                // the pool's threads
    bool ring_bad = false;                      // the ring stopped taking reads: the pool does them (the reader thread's)
    // pread pool (io_uring not available)
    std::mutex pmu;
    std::condition_variable pcv;
    std::deque<int32_t> pq;
    std::vector<std::thread> th;
    // the io_uring
    int rfd = -1;
    uint8_t * sqp = nullptr, * cqp = nullptr, * buf = nullptr;
    size_t sqsz = 0, cqsz = 0, sqesz = 0;
    io_uring_sqe * sqe = nullptr;
    io_uring_cqe * cqe = nullptr;
    unsigned * sqt = nullptr, * sqm = nullptr, * sqa = nullptr, * cqh = nullptr, * cqt = nullptr, * cqm = nullptr;
    // statistics (printed at exit, both ranks together): steps, rows asked for, found read, found being read, read then,
    // read on MTP hints
    long asked = 0, hit = 0, inflight = 0, miss = 0, hinted = 0, steps = 0;
    std::atomic<int64_t> wait_us{0};

    ~PleCache() {
        if (steps)
            fprintf(stderr, "qwen4: n-gram cache: %ld steps, %ld rows asked: %ld cached, %ld being read, %ld read then; %ld read on MTP hints; "
                    "%.1f ms waited (%.3f ms a step), %zu rows held\n", steps, asked, hit, inflight, miss, hinted,
                    wait_us.load() * 1e-3, wait_us.load() * 1e-3 / steps, nent);
        { std::lock_guard<std::mutex> l(mu); stop = true; }
        cv.notify_all();
        if (io.joinable()) io.join();
        { std::lock_guard<std::mutex> l(pmu); }
        pcv.notify_all();
        for (auto & t : th) t.join();
        ring_free();
        if (fd >= 0) close(fd);
    }

    // ---- reading
    void span(int64_t row, size_t & a, size_t & len, size_t & o) const {   // row's pages [a, a + len), its first byte o
        const size_t b = off0 + (size_t) row * rb;
        a = b & ~(PG - 1); len = (b + rb - a + PG - 1) & ~(PG - 1); o = b - a;
    }
    void finish(int32_t e, bool ok) { at(e).st.store(ok ? 1 : 2); }
    void notify_done() { if (waiters.load()) { std::lock_guard<std::mutex> l(mu); done_cv.notify_all(); } }
    void work() {   // a pool thread
        uint8_t * b = (uint8_t *) aligned_alloc(PG, BF);
        for (;;) {
            int32_t e;
            {
                std::unique_lock<std::mutex> l(pmu);
                pcv.wait(l, [&] { return stop.load() || !pq.empty(); });
                if (stop.load()) break;
                e = pq.front(); pq.pop_front();
            }
            size_t a, len, o;
            span(at(e).row, a, len, o);
            const ssize_t r = b ? pread(fd, b, len, (off_t) a) : -1;
            const bool ok = r >= (ssize_t) (o + rb);
            if (ok) memcpy(at(e).d, b + o, rb);
            finish(e, ok);
            notify_done();
        }
        free(b);
    }
    bool ring_init() {
        io_uring_params p = {};
        rfd = (int) syscall(SYS_io_uring_setup, (unsigned) RQ, &p);
        if (rfd < 0) return false;
        sqsz = p.sq_off.array + p.sq_entries * sizeof(unsigned);
        cqsz = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
        sqesz = p.sq_entries * sizeof(io_uring_sqe);
        auto mp = [&](size_t n, off_t at_) { void * v = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, rfd, at_); return v == MAP_FAILED ? nullptr : (uint8_t *) v; };
        sqp = mp(sqsz, IORING_OFF_SQ_RING); cqp = mp(cqsz, IORING_OFF_CQ_RING); sqe = (io_uring_sqe *) mp(sqesz, IORING_OFF_SQES);
        buf = (uint8_t *) aligned_alloc(PG, RQ * BF);
        if (!sqp || !cqp || !sqe || !buf) { ring_free(); return false; }
        sqt = (unsigned *) (sqp + p.sq_off.tail); sqm = (unsigned *) (sqp + p.sq_off.ring_mask); sqa = (unsigned *) (sqp + p.sq_off.array);
        cqh = (unsigned *) (cqp + p.cq_off.head); cqt = (unsigned *) (cqp + p.cq_off.tail); cqm = (unsigned *) (cqp + p.cq_off.ring_mask);
        cqe = (io_uring_cqe *) (cqp + p.cq_off.cqes);
        // one read through the ring against pread (a kernel without IORING_OP_READ, a filesystem that refuses it: the pool)
        size_t a, len, o;
        span(0, a, len, o);
        sqe_put(0, a, len);
        bool ok = syscall(SYS_io_uring_enter, rfd, 1u, 1u, (unsigned) IORING_ENTER_GETEVENTS, nullptr, (size_t) 0) == 1;
        const unsigned h = *cqh, t = __atomic_load_n(cqt, __ATOMIC_ACQUIRE);
        ok = ok && t != h && cqe[h & *cqm].res == (int) len;
        if (t != h) __atomic_store_n(cqh, t, __ATOMIC_RELEASE);
        uint8_t * b = (uint8_t *) aligned_alloc(PG, BF);
        ok = ok && b && pread(fd, b, len, (off_t) a) == (ssize_t) len && !memcmp(b, buf, len);
        free(b);
        if (!ok) ring_free();
        return ok;
    }
    void ring_free() {
        if (sqp) munmap(sqp, sqsz);
        if (cqp) munmap(cqp, cqsz);
        if (sqe) munmap(sqe, sqesz);
        if (rfd >= 0) close(rfd);
        free(buf);
        sqp = cqp = buf = nullptr; sqe = nullptr; rfd = -1;
    }
    void sqe_put(unsigned slot, size_t a, size_t len) {   // one read into buffer slot; the tail is published
        const unsigned t = *sqt, ix = t & *sqm;
        io_uring_sqe & s = sqe[ix];
        memset(&s, 0, sizeof s);
        s.opcode = IORING_OP_READ; s.fd = fd; s.off = a; s.addr = (uint64_t) (uintptr_t) (buf + slot * BF); s.len = (unsigned) len;
        s.user_data = slot;
        sqa[ix] = ix;
        __atomic_store_n(sqt, t + 1, __ATOMIC_RELEASE);
    }
    void run() {   // the reader thread: takes what is asked for, submits it, writes the rows read into their entries
        struct Slot { int32_t e; uint32_t o; } sl[RQ];
        std::vector<uint16_t> fs;   // free buffers
        for (size_t i = 0; i < RQ; ++i) fs.push_back((uint16_t) (RQ - 1 - i));
        std::vector<int32_t> take;
        unsigned infl = 0;
        auto last = clk::now();
        for (;;) {
            bool did = false;
            if (infl) {
                unsigned h = *cqh;
                const unsigned t = __atomic_load_n(cqt, __ATOMIC_ACQUIRE);
                if (h != t) {
                    for (; h != t; ++h) {
                        const io_uring_cqe & c = cqe[h & *cqm];
                        const Slot s = sl[c.user_data];
                        const bool ok = c.res >= (int) (s.o + rb);
                        if (ok) memcpy(at(s.e).d, buf + c.user_data * BF + s.o, rb);
                        fs.push_back((uint16_t) c.user_data);
                        --infl;
                        finish(s.e, ok);
                    }
                    __atomic_store_n(cqh, h, __ATOMIC_RELEASE);
                    notify_done();
                    did = true;
                }
            }
            const bool ring = rfd >= 0 && !ring_bad;
            if (nq.load() && !stop.load() && (!ring || !fs.empty())) {
                take.clear();
                {
                    std::lock_guard<std::mutex> l(mu);
                    for (size_t room = ring ? fs.size() : q.size(); room && !q.empty(); --room) { take.push_back(q.front()); q.pop_front(); }
                    nq.store((int) q.size());
                }
                if (!take.empty() && ring) {
                    for (int32_t e : take) {
                        const unsigned s = fs.back(); fs.pop_back();
                        size_t a, len, o;
                        span(at(e).row, a, len, o);
                        sl[s] = {e, (uint32_t) o};
                        sqe_put(s, a, len);
                        ++infl;
                    }
                    for (unsigned left = (unsigned) take.size(); left;) {
                        const long r = syscall(SYS_io_uring_enter, rfd, left, 0u, 0u, nullptr, (size_t) 0);
                        if (r > 0) left -= (unsigned) r;
                        else if (r == 0 || errno == EINTR || errno == EAGAIN || errno == EBUSY) std::this_thread::yield();
                        else {   // not taken (nothing enters the ring again): they fail, their request reads them afresh
                            fprintf(stderr, "qwen4: n-gram reads: io_uring_enter: %s; the pread threads take over\n", strerror(errno));
                            for (size_t k = take.size() - left; k < take.size(); ++k) { finish(take[k], false); --infl; }
                            notify_done();
                            ring_bad = true;
                            for (int i = 0; i < nt; ++i) th.emplace_back([this] { work(); });
                            break;
                        }
                    }
                } else if (!take.empty()) {
                    { std::lock_guard<std::mutex> l(pmu); pq.insert(pq.end(), take.begin(), take.end()); }
                    if (take.size() >= th.size()) pcv.notify_all(); else for (size_t k = 0; k < take.size(); ++k) pcv.notify_one();
                }
                did = did || !take.empty();
                last = clk::now();
            }
            if (did) continue;
            if (infl) {   // the disk works: poll, or sleep in the kernel until a read ends
                if (spin) for (int i = 0; i < 16; ++i) __builtin_ia32_pause();
                else (void) syscall(SYS_io_uring_enter, rfd, 0u, 1u, (unsigned) IORING_ENTER_GETEVENTS, nullptr, (size_t) 0);
                continue;
            }
            if (stop.load()) return;
            if (spin && clk::now() - last < std::chrono::milliseconds(30)) { for (int i = 0; i < 32; ++i) __builtin_ia32_pause(); continue; }
            std::unique_lock<std::mutex> l(mu);
            sleeping = true;
            cv.wait(l, [&] { return stop.load() || !q.empty(); });
            sleeping = false;
            last = clk::now();
        }
    }

    // ---- the cache
    int32_t alloc_ent() {   // under mu
        const size_t n = nent;
        if (n >= cap)
            for (size_t k = 0; k < n; ++k) {
                const size_t e = hand++ % n;
                Ent & x = at((int32_t) e);
                if (x.pin || x.st.load() == 0) continue;
                map.erase(x.row);
                return (int32_t) e;
            }
        if (n % BS == 0) {
            if (n / BS >= NBK) throw std::runtime_error("qwen4: n-gram cache: no room");
            blk[n / BS].reset(new Ent[BS]);
        }
        nent = n + 1;
        return (int32_t) n;
    }
    // asks for rows[0 .. n); pins (not null): the step's entries in order, each pinned once a mention until unpin
    void want(const int64_t * rows, size_t n, std::vector<int32_t> * pins) {
        bool wake = false;
        {
            std::lock_guard<std::mutex> l(mu);
            if (pins) { ++steps; asked += (long) n; }
            for (size_t i = 0; i < n; ++i) {
                auto it = map.find(rows[i]);
                int32_t e;
                if (it == map.end()) {
                    e = alloc_ent();
                    Ent & x = at(e);
                    x.row = rows[i]; x.st.store(0);
                    map.emplace(rows[i], e);
                    q.push_back(e);
                    if (pins) ++miss; else ++hinted;
                } else {
                    e = it->second;
                    const uint8_t s = at(e).st.load();
                    if (s == 2) { at(e).st.store(0); q.push_back(e); }   // failed before: read afresh
                    if (pins) { if (s == 1) ++hit; else ++inflight; }
                }
                if (pins) { ++at(e).pin; pins->push_back(e); }
            }
            nq.store((int) q.size());
            wake = sleeping && !q.empty();
        }
        if (wake) cv.notify_one();
    }
    // waits for the pinned entries; throws when one failed (the next request that asks for it reads it afresh)
    void wait(const std::vector<int32_t> & pins) {
        const auto t0 = clk::now();
        auto all = [&] { for (int32_t e : pins) if (at(e).st.load() == 0) return false; return true; };
        // spin first (the GPU idles meanwhile; a sleeping thread wakes tens of microseconds late), then sleep
        while (spin && !all() && clk::now() - t0 < std::chrono::milliseconds(5))
            for (int i = 0; i < 32; ++i) __builtin_ia32_pause();
        if (!all()) {
            std::unique_lock<std::mutex> l(mu);
            ++waiters;
            done_cv.wait(l, all);
            --waiters;
        }
        wait_us += std::chrono::duration_cast<std::chrono::microseconds>(clk::now() - t0).count();
        for (int32_t e : pins) if (at(e).st.load() == 2) throw std::runtime_error("qwen4: n-gram direct reads: short read");
    }
    const uint8_t * row(int32_t e) const { return at(e).d; }
    void unpin(std::vector<int32_t> & pins) {
        std::lock_guard<std::mutex> l(mu);
        for (int32_t e : pins) --at(e).pin;
        pins.clear();
    }
    // fd (O_DIRECT, owned), the table's place in it and its row bytes; nt: the pool's threads when io_uring does not work
    void start(int fd_, size_t off0_, size_t rb_, size_t rows, int nt_, bool spin_) {
        fd = fd_; off0 = off0_; rb = rb_; cap = std::max(rows, (size_t) 65536); nt = nt_; spin = spin_;
        map.reserve(cap);
        static const bool uring = !getenv("G9_PLE_URING") || atoi(getenv("G9_PLE_URING")) != 0;
        if (!uring || !ring_init())
            for (int i = 0; i < nt; ++i) th.emplace_back([this] { work(); });
        io = std::thread([this] { run(); });
    }
};

// this instance's reader of the n-gram table (fd: the table file opened O_DIRECT): the share instance's, or its own (a
// row split's rank 1 takes rank 0's in the Qwen35 ctor). false: the old reader (G9_FN_HST=0, G9_PLE_CACHE=0, wide rows)
static long pc_rows() { const char * e = getenv("G9_PLE_CACHE"); return e ? atol(e) : 524288; }
static bool pc_want(size_t rb) { return fn_hst() && pc_rows() > 0 && rb <= PleCache::RB; }

bool Qwen35::pc_init(int fd, size_t rb) {
    if (!pc_want(rb)) return false;
    if (o_.share && o_.share->pc_ && fn_hst_sw("G9_PLE_SHARE")) { close(fd); pc_ = o_.share->pc_; return true; }
    auto p = std::make_shared<PleCache>();
    p->start(fd, pemb_t_->offset, rb, (size_t) pc_rows(), getenv("G9_PLE_IO_THREADS") ? std::max(1, atoi(getenv("G9_PLE_IO_THREADS"))) : 16,
             fn_hst_sw("G9_HST_SPIN"));
    pc_ = p;
    fprintf(stderr, "qwen4: n-gram table read direct (O_DIRECT, %s, rows of %zu bytes) through a cache of %zu rows (G9_FN_HST)\n",
            p->rfd >= 0 ? "io_uring" : (std::to_string(p->nt) + " pread threads: io_uring is blocked or refused").c_str(), rb, p->cap);
    return true;
}

// G9_PLE_HINT: the tokens of an MTP call at positions >= n_past_ are the next forward_n's columns (position n_past_ + j:
// column j); their windows (ptok_, then the columns before them) are asked for now, unpinned
void Qwen35::ple_hint(const int32_t * toks, int n, int pos0) {
    static const bool on = fn_hst_sw("G9_PLE_HINT");
    if (!on || !pc_ || !toks || c_.ple_layer < 0) return;
    const QwenConfig & c = c_;
    const int NP = c.ple_ngram - 1, nh = NP * c.ple_heads_per;
    if ((int) hint_.size() <= slot_) hint_.resize(slot_ + 1);
    PleHint & H = hint_[slot_];   // a slot's own: a batched draft runs depth by depth over the slots
    if (H.np != n_past_) { H.t.clear(); H.np = n_past_; }
    int first = -1;
    for (int j = 0; j < n; ++j) {
        const int p = pos0 + j - n_past_;
        if (p < 0) continue;
        if (p > (int) H.t.size() || p >= (int) NMAX) return;   // a column before it unknown: no window
        H.t.resize(p);
        H.t.push_back(toks[j] >= 0 ? toks[j] : c.ple_img);
        if (first < 0) first = p;
    }
    if (first < 0) return;
    std::vector<int64_t> all((size_t) NP + H.t.size());
    for (int j = 0; j < NP; ++j) all[j] = ptok_[j];
    for (size_t i = 0; i < H.t.size(); ++i) all[NP + i] = H.t[i];
    std::vector<int64_t> rows((H.t.size() - first) * nh);
    int64_t r[64];
    for (int i = first; i < (int) H.t.size(); ++i) {
        q4_ple_rows(c, all.data(), i, r);
        for (int h = 0; h < nh; ++h) rows[(size_t) (i - first) * nh + h] = r[h];
    }
    pc_->want(rows.data(), rows.size(), nullptr);
}
