// The n-gram table (per_layer_token_embd) read with O_DIRECT preads of only the rows a step needs, never mapped and never
// in the page cache (as Strata's direct_file: the table, 28.8 GB on Flash-Next, cannot share a 32 GB RAM budget with the
// host experts, and a mapped table's speed depends on what the page cache kept: measured 11 K .. 404 K major faults on
// the same 3K run). A pool of threads (G9_PLE_IO_THREADS, default 16) preads each row's one or two 4 KiB pages into its
// own slot of an aligned buffer; ple_prep / decode_batch submit as soon as the windows are known, ple_gather waits.
// The same bytes as the mapped rows, so the same text. G9_PLE_DIRECT=1 / 0 forces it on / off; default on for tables
// over 16 GB (Flash-Next), off for smaller ones (Qwen4-35B, 11.5 GB: the mapped path with G9_PLE_PF as shipped).
#include <fcntl.h>
#include <cerrno>

static void q4_ple_rows(const QwenConfig & c, const int64_t * all, int i, int64_t * rows);   // qwen4_host.inc

struct FnPleDirect {
    static constexpr size_t PG = 4096, SLOT = 8192;
    int fd = -1;
    size_t off0 = 0, rb = 0;
    uint8_t * buf = nullptr;
    size_t cap = 0;                       // slots in buf
    std::vector<int64_t> rows;            // the step's rows, in gather order (token i, head h: i nh + h)
    std::vector<std::thread> th;
    std::mutex mu;
    std::condition_variable cv, done_cv;
    uint64_t gen = 0;
    std::atomic<size_t> next{0};
    size_t cnt = 0, left = 0;
    int busy = 0;   // workers inside a generation: submit / wait wait for none (a late counter increment read freed slots)
    bool stop = false;
    std::atomic<long> bad{0};
    double wait_ms = 0;
    long nreads = 0, nsteps = 0;

    ~FnPleDirect() {
        if (nsteps) fprintf(stderr, "qwen4: n-gram direct reads: %ld rows in %ld steps, %.1f ms waited (%.3f ms a step)\n", nreads, nsteps, wait_ms, wait_ms / nsteps);
        { std::lock_guard<std::mutex> l(mu); stop = true; }
        cv.notify_all();
        for (auto & t : th) t.join();
        if (fd >= 0) close(fd);
        free(buf);
    }
    void work() {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> l(mu);
                cv.wait(l, [&] { return stop || gen != seen; });
                if (stop) return;
                seen = gen;
                ++busy;
            }
            size_t k, mine = 0;
            while ((k = next.fetch_add(1)) < cnt) {
                const size_t o = off0 + (size_t) rows[k] * rb, a = o & ~(PG - 1), len = (o + rb - a + PG - 1) & ~(PG - 1);
                const ssize_t r = pread(fd, buf + k * SLOT, len, (off_t) a);
                if (r < (ssize_t) (o + rb - a)) bad.fetch_add(1);
                ++mine;
            }
            {
                std::lock_guard<std::mutex> l(mu);
                left -= mine;
                --busy;
                if (!left && !busy) done_cv.notify_all();
            }
        }
    }
    void submit() {   // rows filled by the caller; the previous step's reads are done (wait) before rows changed
        std::unique_lock<std::mutex> l(mu);
        done_cv.wait(l, [&] { return left == 0 && busy == 0; });
        if (rows.size() > cap) {
            free(buf);
            cap = std::max(rows.size(), (size_t) 256);
            buf = (uint8_t *) aligned_alloc(PG, cap * SLOT);
            if (!buf) throw std::runtime_error("qwen4: n-gram direct reads: no buffer");
        }
        cnt = rows.size();
        left = cnt;
        next.store(0);
        ++gen;
        nreads += (long) cnt;
        ++nsteps;
        l.unlock();
        if (cnt) cv.notify_all();
    }
    void wait() {
        const auto t0 = std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> l(mu);
        done_cv.wait(l, [&] { return left == 0 && busy == 0; });
        wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        // the request that met a short read fails; the count starts again, so the next request reads afresh (it stayed
        // set, so every later request failed until a restart)
        if (bad.exchange(0)) throw std::runtime_error("qwen4: n-gram direct reads: short read");
    }
    const uint8_t * row(size_t k) const { return buf + k * SLOT + ((off0 + (size_t) rows[k] * rb) & (PG - 1)); }
};

void Qwen35::pd_init() {
    if (!pemb_t_) return;
    const char * e = getenv("G9_PLE_DIRECT");
    const bool on = e ? atoi(e) != 0 : pemb_t_->nbytes > ((size_t) 16 << 30);
    if (!on) return;
    const GGUFFile & pf = pf_ ? *pf_ : f_;
    const size_t rb = ggml_row_size(pemb_t_->type, c_.ple_dim);
    if (rb + FnPleDirect::PG > FnPleDirect::SLOT) { fprintf(stderr, "qwen4: n-gram rows of %zu bytes: mapped reads\n", rb); return; }
    const int fd = open(("/proc/self/fd/" + std::to_string(pf.fd_of(*pemb_t_))).c_str(), O_RDONLY | O_DIRECT);
    if (fd < 0) { fprintf(stderr, "qwen4: n-gram table: O_DIRECT open failed (%s), mapped reads\n", strerror(errno)); return; }
    // G9_FN_HST (qwen4_plecache.inc): a row split's rank 1 gets rank 0's reader in the Qwen35 ctor (G9_PLE_SHARE)
    if (comm_ && ts_rank_ == 1 && pc_want(rb) && fn_hst_sw("G9_PLE_SHARE")) { close(fd); return; }
    if (pc_init(fd, rb)) return;
    auto p = std::make_shared<FnPleDirect>();
    p->fd = fd;
    p->off0 = pemb_t_->offset;
    p->rb = rb;
    const int nt = getenv("G9_PLE_IO_THREADS") ? std::max(1, atoi(getenv("G9_PLE_IO_THREADS"))) : 16;
    for (int i = 0; i < nt; ++i) p->th.emplace_back([q = p.get()] { q->work(); });
    pd_ = p;
    fprintf(stderr, "qwen4: n-gram table read direct (O_DIRECT, %d threads, rows of %zu bytes), not mapped\n", nt, rb);
}

// the rows of the pending step (ple_all_ / ple_bat_, as ple_gather walks them) queued for reading
void Qwen35::pd_submit() {
    const QwenConfig & c = c_;
    const int NP = c.ple_ngram - 1, nh = NP * c.ple_heads_per, n = ple_n_;
    if (pc_) {   // G9_FN_HST: the cache reader; the rows already read or being read (MTP hints) are not read again
        if (!pc_pin_.empty()) pc_->unpin(pc_pin_);   // a step that never gathered (an error between)
        std::vector<int64_t> rv((size_t) n * nh);
        int64_t rows[64];
        for (int i = 0; i < n; ++i) {
            if (ple_B_) q4_ple_rows(c, ple_bat_.data() + (size_t) i * (NP + 1), 0, rows);
            else q4_ple_rows(c, ple_all_.data(), i, rows);
            for (int h = 0; h < nh; ++h) rv[(size_t) i * nh + h] = rows[h];
        }
        pc_->want(rv.data(), rv.size(), &pc_pin_);
        pd_sub_ = true;
        return;
    }
    FnPleDirect & p = *pd_;
    {   // the previous step's slots may still be read by nobody now: ple_gather copied them out before returning
        std::unique_lock<std::mutex> l(p.mu);
        p.done_cv.wait(l, [&] { return p.left == 0 && p.busy == 0; });
    }
    p.rows.resize((size_t) n * nh);
    int64_t rows[64];
    for (int i = 0; i < n; ++i) {
        if (ple_B_) q4_ple_rows(c, ple_bat_.data() + (size_t) i * (NP + 1), 0, rows);
        else q4_ple_rows(c, ple_all_.data(), i, rows);
        for (int h = 0; h < nh; ++h) p.rows[(size_t) i * nh + h] = rows[h];
    }
    p.submit();
    pd_sub_ = true;
}
