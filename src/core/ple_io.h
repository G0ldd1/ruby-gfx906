// Direct NVMe streaming + hot RAM row cache for Qwen4 PLE (per-layer n-gram embeddings).
// Clean-room MIT implementation: avoids pinning 21.8 GB in RAM (G9_PLE_LOCK) and avoids Linux
// page-cache direct-reclaim spikes from mmap + MADV_WILLNEED by issuing asynchronous O_DIRECT
// sector-aligned reads via io_uring (with automatic pread thread-pool fallback) behind a compact
// 4-way set-associative hot row cache shared between writer and reader instances.
//
// Env knobs:
//   G9_PLE_IO=direct    (or G9_PLE_DIRECT=1): enable O_DIRECT + io_uring + hot cache (default off;
//                       automatically ignored if G9_PLE_LOCK=1 is explicitly set)
//   G9_PLE_CACHE_MB=N   hot row cache size in MiB (default 512; ~3.5M cached Q8_0 rows, 0 disables)
//   G9_PLE_URING=0      force pread thread-pool fallback instead of io_uring
//   G9_PLE_THREADS=N    worker threads for pread fallback (default 8)
#pragma once

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <vector>

#if defined(__linux__) && defined(__NR_io_uring_setup)
#include <linux/io_uring.h>
#define G9_HAS_IO_URING 1
#else
#define G9_HAS_IO_URING 0
#endif

namespace g9 {

// Lightweight striped 4-way set-associative cache mapping uint32_t row_id -> raw rb bytes.
class PleRowCache {
public:
    PleRowCache(size_t rb, size_t budget_bytes) : rb_(rb) {
        stride_ = (rb + 7u) & ~size_t(7u);
        slot_bytes_ = sizeof(uint32_t) + stride_;
        set_bytes_ = 4u * slot_bytes_ + 8u;   // 4 slots + 1B round-robin cursor + pad
        if (budget_bytes < set_bytes_ * 64u || rb == 0) return;
        n_sets_ = budget_bytes / set_bytes_;
        if (n_sets_ == 0) return;
        const size_t total = n_sets_ * set_bytes_;
        void * p = nullptr;
        if (posix_memalign(&p, 64, total) != 0 || !p) { n_sets_ = 0; return; }
        memset(p, 0, total);
        mem_ = (uint8_t *) p;
        for (auto & f : locks_) f.clear(std::memory_order_relaxed);
    }
    ~PleRowCache() { if (mem_) free(mem_); }
    PleRowCache(const PleRowCache &) = delete;
    PleRowCache & operator=(const PleRowCache &) = delete;

    bool enabled() const { return n_sets_ > 0; }
    size_t capacity_rows() const { return n_sets_ * 4u; }
    size_t bytes_used() const { return n_sets_ * set_bytes_; }

    bool get(int64_t row, uint8_t * dst) const {
        if (!n_sets_ || row < 0) return false;
        const uint32_t tag = (uint32_t) row + 1u;
        const size_t si = set_index((uint32_t) row);
        StripeGuard g(locks_[si & (N_LOCKS - 1)]);
        const uint8_t * set = mem_ + si * set_bytes_;
        for (int w = 0; w < 4; ++w) {
            const uint8_t * sl = set + (size_t) w * slot_bytes_;
            uint32_t t;
            memcpy(&t, sl, sizeof(uint32_t));
            if (t == tag) {
                memcpy(dst, sl + sizeof(uint32_t), rb_);
                return true;
            }
        }
        return false;
    }

    void put(int64_t row, const uint8_t * src) {
        if (!n_sets_ || row < 0) return;
        const uint32_t tag = (uint32_t) row + 1u;
        const size_t si = set_index((uint32_t) row);
        StripeGuard g(locks_[si & (N_LOCKS - 1)]);
        uint8_t * set = mem_ + si * set_bytes_;
        int empty = -1;
        for (int w = 0; w < 4; ++w) {
            uint8_t * sl = set + (size_t) w * slot_bytes_;
            uint32_t t;
            memcpy(&t, sl, sizeof(uint32_t));
            if (t == tag) return;   // already cached
            if (t == 0 && empty < 0) empty = w;
        }
        uint8_t & rr = set[4u * slot_bytes_];
        const int w = empty >= 0 ? empty : (int) (rr++ & 3u);
        uint8_t * sl = set + (size_t) w * slot_bytes_;
        memcpy(sl, &tag, sizeof(uint32_t));
        memcpy(sl + sizeof(uint32_t), src, rb_);
    }

private:
    static constexpr size_t N_LOCKS = 4096;
    struct StripeGuard {
        std::atomic_flag & f;
        explicit StripeGuard(std::atomic_flag & fl) : f(fl) {
            while (f.test_and_set(std::memory_order_acquire)) {
#if defined(__x86_64__) || defined(__i386__)
                __builtin_ia32_pause();
#endif
            }
        }
        ~StripeGuard() { f.clear(std::memory_order_release); }
    };

    size_t set_index(uint32_t x) const {
        // splitmix32 + Lemire fast range reduction (uses 100% of n_sets_ without power-of-2 waste)
        x += 0x9e3779b9u;
        x = (x ^ (x >> 16)) * 0x85ebca6bu;
        x = (x ^ (x >> 13)) * 0xc2b2ae35u;
        x ^= (x >> 16);
        return (size_t) (((uint64_t) x * (uint64_t) n_sets_) >> 32);
    }

    size_t rb_ = 0, stride_ = 0, slot_bytes_ = 0, set_bytes_ = 0, n_sets_ = 0;
    uint8_t * mem_ = nullptr;
    mutable std::atomic_flag locks_[N_LOCKS];
};

// Minimal zero-dependency Linux io_uring reader (single-owner per IoCtx, lock-free).
class PleIoUring {
public:
    bool init(unsigned entries) {
#if G9_HAS_IO_URING
        struct io_uring_params p;
        memset(&p, 0, sizeof(p));
        fd_ = (int) syscall(__NR_io_uring_setup, entries, &p);
        if (fd_ < 0) return false;
        sq_sz_ = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
        cq_sz_ = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
        single_mmap_ = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;
        if (single_mmap_) {
            if (cq_sz_ > sq_sz_) sq_sz_ = cq_sz_;
            cq_sz_ = sq_sz_;
        }
        sq_ptr_ = mmap(nullptr, sq_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd_, IORING_OFF_SQ_RING);
        if (sq_ptr_ == MAP_FAILED) { sq_ptr_ = nullptr; close_all(); return false; }
        if (single_mmap_) {
            cq_ptr_ = sq_ptr_;
        } else {
            cq_ptr_ = mmap(nullptr, cq_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd_, IORING_OFF_CQ_RING);
            if (cq_ptr_ == MAP_FAILED) { cq_ptr_ = nullptr; close_all(); return false; }
        }
        sqe_sz_ = p.sq_entries * sizeof(struct io_uring_sqe);
        sqes_ = (struct io_uring_sqe *) mmap(nullptr, sqe_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd_, IORING_OFF_SQES);
        if (sqes_ == MAP_FAILED) { sqes_ = nullptr; close_all(); return false; }

        uint8_t * sp = (uint8_t *) sq_ptr_;
        uint8_t * cp = (uint8_t *) cq_ptr_;
        sq_head_  = (uint32_t *) (sp + p.sq_off.head);
        sq_tail_  = (uint32_t *) (sp + p.sq_off.tail);
        sq_mask_  = *(uint32_t *) (sp + p.sq_off.ring_mask);
        sq_array_ = (uint32_t *) (sp + p.sq_off.array);
        cq_head_  = (uint32_t *) (cp + p.cq_off.head);
        cq_tail_  = (uint32_t *) (cp + p.cq_off.tail);
        cq_mask_  = *(uint32_t *) (cp + p.cq_off.ring_mask);
        cqes_     = (struct io_uring_cqe *) (cp + p.cq_off.cqes);
        cap_      = p.sq_entries;
        return true;
#else
        (void) entries;
        return false;
#endif
    }

    ~PleIoUring() { close_all(); }
    bool ok() const { return fd_ >= 0; }
    unsigned capacity() const { return cap_; }

    bool push_read(int file_fd, void * buf, uint32_t len, uint64_t off, uint64_t udata) {
#if G9_HAS_IO_URING
        const uint32_t tail = __atomic_load_n(sq_tail_, __ATOMIC_RELAXED);
        const uint32_t head = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
        if (tail - head >= cap_) return false;
        const uint32_t idx = tail & sq_mask_;
        struct io_uring_sqe & sqe = sqes_[idx];
        memset(&sqe, 0, sizeof(sqe));
        sqe.opcode    = IORING_OP_READ;
        sqe.fd        = file_fd;
        sqe.off       = off;
        sqe.addr      = (uint64_t) (uintptr_t) buf;
        sqe.len       = len;
        sqe.user_data = udata;
        sq_array_[idx] = idx;
        __atomic_store_n(sq_tail_, tail + 1u, __ATOMIC_RELEASE);
        ++pending_sub_;
        return true;
#else
        (void) file_fd; (void) buf; (void) len; (void) off; (void) udata;
        return false;
#endif
    }

    int submit() {
#if G9_HAS_IO_URING
        if (!pending_sub_) return 0;
        const unsigned to_sub = pending_sub_;
        int r = 0;
        do {
            r = (int) syscall(__NR_io_uring_enter, fd_, to_sub, 0u, 0u, nullptr, 0);
        } while (r < 0 && errno == EINTR);
        if (r > 0) {
            pending_sub_ -= (unsigned) r;
            in_flight_ += (unsigned) r;
        }
        return r;
#else
        return -1;
#endif
    }

    template <class Fn>
    void wait_all(Fn && on_cqe) {
#if G9_HAS_IO_URING
        while (in_flight_ > 0) {
            uint32_t head = __atomic_load_n(cq_head_, __ATOMIC_RELAXED);
            uint32_t tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
            if (head == tail) {
                int r;
                do {
                    r = (int) syscall(__NR_io_uring_enter, fd_, 0u, 1u, IORING_ENTER_GETEVENTS, nullptr, 0);
                } while (r < 0 && errno == EINTR);
                if (r < 0) break;
                tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
            }
            while (head != tail) {
                const struct io_uring_cqe & c = cqes_[head & cq_mask_];
                on_cqe(c.user_data, c.res);
                ++head;
                if (in_flight_ > 0) --in_flight_;
            }
            __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
        }
#else
        (void) on_cqe;
#endif
    }

    void close_all() {
#if G9_HAS_IO_URING
        if (sqes_) { munmap(sqes_, sqe_sz_); sqes_ = nullptr; }
        if (cq_ptr_ && !single_mmap_) { munmap(cq_ptr_, cq_sz_); }
        cq_ptr_ = nullptr;
        if (sq_ptr_) { munmap(sq_ptr_, sq_sz_); sq_ptr_ = nullptr; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
#endif
    }

private:
    int fd_ = -1;
    bool single_mmap_ = false;
    size_t sq_sz_ = 0, cq_sz_ = 0, sqe_sz_ = 0;
    void * sq_ptr_ = nullptr, * cq_ptr_ = nullptr;
#if G9_HAS_IO_URING
    struct io_uring_sqe * sqes_ = nullptr;
    struct io_uring_cqe * cqes_ = nullptr;
#endif
    uint32_t * sq_head_ = nullptr, * sq_tail_ = nullptr, * sq_array_ = nullptr;
    uint32_t * cq_head_ = nullptr, * cq_tail_ = nullptr;
    uint32_t sq_mask_ = 0, cq_mask_ = 0;
    unsigned cap_ = 0, pending_sub_ = 0, in_flight_ = 0;
};

// Shared direct-IO handle + hot RAM cache for one PLE table file (shared between writer & reader).
class PleDirect {
public:
    static bool requested() {
        if (getenv("G9_PLE_LOCK") && atoi(getenv("G9_PLE_LOCK")) != 0) return false;
        if (const char * v = getenv("G9_PLE_IO")) return strcmp(v, "direct") == 0 || strcmp(v, "1") == 0;
        if (const char * v = getenv("G9_PLE_DIRECT")) return atoi(v) != 0;
        return false;
    }

    PleDirect(const std::string & path, size_t tensor_off, size_t tensor_bytes, size_t rb, const uint8_t * mmap_base)
        : path_(path), tensor_off_(tensor_off), tensor_bytes_(tensor_bytes), rb_(rb), mmap_base_(mmap_base) {
        struct stat st;
        if (stat(path.c_str(), &st) == 0) file_size_ = (size_t) st.st_size;
        // Open O_DIRECT and probe minimal supported alignment (512 B on NVMe, else 4096 B, else buffered pread)
#ifdef O_DIRECT
        fd_ = ::open(path.c_str(), O_RDONLY | O_DIRECT);
        if (fd_ >= 0) {
            void * probe = nullptr;
            if (posix_memalign(&probe, 4096, 4096) == 0 && probe) {
                if (::pread(fd_, probe, 512, 0) == 512) { align_ = 512; direct_ = true; }
                else if (::pread(fd_, probe, 4096, 0) == 4096) { align_ = 4096; direct_ = true; }
                free(probe);
            }
            if (!direct_) { ::close(fd_); fd_ = -1; }
        }
#endif
        if (fd_ < 0) {
            fd_ = ::open(path.c_str(), O_RDONLY);
            align_ = 512;
            direct_ = false;
        }
        slot_bytes_ = align_ + ((rb_ + align_ - 1u) & ~(align_ - 1u));
        const int cache_mb = getenv("G9_PLE_CACHE_MB") ? std::max(0, atoi(getenv("G9_PLE_CACHE_MB"))) : 512;
        cache_ = std::make_unique<PleRowCache>(rb_, (size_t) cache_mb << 20);
        // Advise kernel not to keep the 21.8 GB mmap resident in page cache when streaming directly
        if (direct_ && mmap_base_ && tensor_bytes_ >= 4096u) {
            const uintptr_t a = (uintptr_t) mmap_base_, a0 = a & ~(uintptr_t) 4095u;
            (void) madvise((void *) a0, (a + tensor_bytes_ - a0) & ~(size_t) 4095u, MADV_DONTNEED);
        }
        PleIoUring probe_ring;
        const bool want_uring = !getenv("G9_PLE_URING") || atoi(getenv("G9_PLE_URING")) != 0;
        use_uring_ = want_uring && probe_ring.init(64);
        fprintf(stderr, "qwen4: PLE direct IO on %s (%.2f GB, O_DIRECT=%d, io_uring=%d, align=%zuB, cache=%zu MB / %zu rows)\n",
                path_.c_str(), tensor_bytes_ / 1e9, (int) direct_, (int) use_uring_, align_,
                cache_->bytes_used() >> 20, cache_->capacity_rows());
    }

    ~PleDirect() {
        const long long h = hits_.load(std::memory_order_relaxed), m = misses_.load(std::memory_order_relaxed);
        if (h + m > 0) {
            fprintf(stderr, "qwen4 ple direct cache: %lld hits / %lld total (%.1f%% hit rate, %lld NVMe reads)\n",
                    h, h + m, 100.0 * (double) h / (double) (h + m), m);
        }
        if (fd_ >= 0) ::close(fd_);
    }

    bool ok() const { return fd_ >= 0; }
    int fd() const { return fd_; }
    size_t tensor_off() const { return tensor_off_; }
    size_t rb() const { return rb_; }
    size_t align() const { return align_; }
    size_t slot_bytes() const { return slot_bytes_; }
    size_t file_size() const { return file_size_; }
    bool use_uring() const { return use_uring_; }
    const uint8_t * mmap_base() const { return mmap_base_; }
    PleRowCache & cache() { return *cache_; }
    void record_stats(long long h, long long m) {
        hits_.fetch_add(h, std::memory_order_relaxed);
        misses_.fetch_add(m, std::memory_order_relaxed);
    }

    // Per-instance / per-thread asynchronous batch reader (no mutexes, owns its own ring & bounce buffer).
    class IoCtx {
    public:
        explicit IoCtx(PleDirect & d, unsigned max_inflight = 256)
            : d_(d), max_in_(max_inflight) {
            if (d_.use_uring()) ring_.init(max_inflight);
            const size_t bsz = (size_t) max_inflight * d_.slot_bytes();
            void * p = nullptr;
            if (posix_memalign(&p, 4096, bsz) == 0) bounce_ = (uint8_t *) p;
            misses_.reserve(max_inflight);
            n_thr_ = getenv("G9_PLE_THREADS") ? std::max(1, std::min(16, atoi(getenv("G9_PLE_THREADS")))) : 8;
        }
        ~IoCtx() { if (bounce_) free(bounce_); }
        IoCtx(const IoCtx &) = delete;
        IoCtx & operator=(const IoCtx &) = delete;

        // Non-blocking submit of `count` rows (called in ple_prep BEFORE layer 0!).
        // Cache hits land immediately in `raw_out_`; unique misses are queued to NVMe via io_uring.
        void submit_rows(const int64_t * rows, int count) {
            count_ = count;
            raw_out_.resize((size_t) count * d_.rb());
            dup_of_.assign((size_t) count, -1);
            misses_.clear();
            long long hits = 0;
            const size_t rb = d_.rb();
            const size_t al = d_.align();
            const size_t sb = d_.slot_bytes();

            for (int i = 0; i < count; ++i) {
                const int64_t r = rows[i];
                if (d_.cache().get(r, raw_out_.data() + (size_t) i * rb)) {
                    ++hits;
                    continue;
                }
                // Deduplicate identical misses inside this batch
                int dup = -1;
                for (int m = 0; m < (int) misses_.size(); ++m) {
                    if (misses_[m].row == r) { dup = misses_[m].dst_idx; break; }
                }
                if (dup >= 0) {
                    dup_of_[i] = dup;
                    ++hits;
                    continue;
                }
                if ((unsigned) misses_.size() >= max_in_) {
                    // Rare: batch > max_in_ unique misses — drain synchronously before continuing
                    finish_inflight();
                }
                const uint64_t off = (uint64_t) d_.tensor_off() + (uint64_t) r * (uint64_t) rb;
                const uint64_t aoff = off & ~(uint64_t) (al - 1u);
                const uint32_t delta = (uint32_t) (off - aoff);
                uint32_t alen = (uint32_t) (((delta + rb + al - 1u) & ~(uint64_t) (al - 1u)));
                if (d_.file_size() && aoff + alen > d_.file_size()) {
                    // Align down safely or let kernel short-read at EOF
                    alen = (uint32_t) (((d_.file_size() - aoff) + al - 1u) & ~(uint64_t) (al - 1u));
                    if (alen > sb) alen = (uint32_t) sb;
                }
                const uint32_t mid = (uint32_t) misses_.size();
                misses_.push_back({r, i, delta, aoff, alen});
                if (ring_.ok() && bounce_) {
                    ring_.push_read(d_.fd(), bounce_ + (size_t) mid * sb, alen, aoff, (uint64_t) mid);
                }
            }
            d_.record_stats(hits, (long long) misses_.size());
            if (ring_.ok() && !misses_.empty()) {
                ring_.submit();
            }
        }

        // Complete pending reads (called in ple_gather right before layer 1), populate cache, and return raw buffer.
        const uint8_t * wait_rows() {
            finish_inflight();
            const size_t rb = d_.rb();
            for (int i = 0; i < count_; ++i) {
                if (dup_of_[i] >= 0) {
                    memcpy(raw_out_.data() + (size_t) i * rb, raw_out_.data() + (size_t) dup_of_[i] * rb, rb);
                }
            }
            return raw_out_.data();
        }

        // Synchronous batch read directly into caller's raw buffer (used by prefill PleAhead thread & prefetch hints).
        void read_batch_into(const int64_t * rows, int count, uint8_t * dst) {
            const size_t rb = d_.rb();
            int pos = 0;
            while (pos < count) {
                const int n = std::min<int>(count - pos, (int) max_in_);
                submit_rows(rows + pos, n);
                const uint8_t * raw = wait_rows();
                if (dst) memcpy(dst + (size_t) pos * rb, raw, (size_t) n * rb);
                pos += n;
            }
        }

    private:
        struct Miss { int64_t row; int dst_idx; uint32_t delta; uint64_t aoff; uint32_t alen; };

        void finish_inflight() {
            if (misses_.empty()) return;
            const size_t rb = d_.rb();
            const size_t sb = d_.slot_bytes();
            if (ring_.ok() && bounce_) {
                ring_.submit();
                ring_.wait_all([&](uint64_t udata, int32_t res) {
                    const size_t mid = (size_t) udata;
                    if (mid >= misses_.size()) return;
                    const Miss & m = misses_[mid];
                    uint8_t * dst = raw_out_.data() + (size_t) m.dst_idx * rb;
                    if (res >= (int32_t) (m.delta + rb)) {
                        const uint8_t * src = bounce_ + mid * sb + m.delta;
                        memcpy(dst, src, rb);
                        d_.cache().put(m.row, src);
                    } else if (d_.mmap_base()) {
                        memcpy(dst, d_.mmap_base() + (size_t) m.row * rb, rb);
                    }
                });
            } else {
                // Parallel O_DIRECT pread fallback
                const int nm = (int) misses_.size();
                const int nt = std::min(nm, n_thr_);
                auto work = [&](int tid) {
                    for (int mid = tid; mid < nm; mid += nt) {
                        const Miss & m = misses_[mid];
                        uint8_t * buf = bounce_ + (size_t) mid * sb;
                        const ssize_t r = ::pread(d_.fd(), buf, m.alen, (off_t) m.aoff);
                        uint8_t * dst = raw_out_.data() + (size_t) m.dst_idx * rb;
                        if (r >= (ssize_t) (m.delta + rb)) {
                            const uint8_t * src = buf + m.delta;
                            memcpy(dst, src, rb);
                            d_.cache().put(m.row, src);
                        } else if (d_.mmap_base()) {
                            memcpy(dst, d_.mmap_base() + (size_t) m.row * rb, rb);
                        }
                    }
                };
                if (nt <= 1) work(0);
                else {
                    std::vector<std::thread> ts;
                    ts.reserve((size_t) nt - 1u);
                    for (int t = 1; t < nt; ++t) ts.emplace_back(work, t);
                    work(0);
                    for (auto & th : ts) th.join();
                }
            }
            misses_.clear();
        }

        PleDirect & d_;
        unsigned max_in_ = 256;
        int n_thr_ = 8;
        PleIoUring ring_;
        uint8_t * bounce_ = nullptr;
        std::vector<uint8_t> raw_out_;
        std::vector<int> dup_of_;
        std::vector<Miss> misses_;
        int count_ = 0;
    };

private:
    std::string path_;
    size_t tensor_off_ = 0, tensor_bytes_ = 0, rb_ = 0, align_ = 512, slot_bytes_ = 1024, file_size_ = 0;
    const uint8_t * mmap_base_ = nullptr;
    int fd_ = -1;
    bool direct_ = false, use_uring_ = false;
    std::unique_ptr<PleRowCache> cache_;
    std::atomic<long long> hits_{0}, misses_{0};
};

} // namespace g9
