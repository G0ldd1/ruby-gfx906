#include "ckpt.h"
#include <algorithm>

namespace g9 {

CheckpointStore::CheckpointStore(std::vector<StateRegion> regions, int n_vram, size_t host_budget)
    : regions_(std::move(regions)), n_vram_(n_vram), host_budget_(host_budget) {
    for (auto & r : regions_) { per_ += r.bytes; if (r.s) n_vram_ = 0; }
    for (int i = 0; i < n_vram_; ++i) {
        void * p = nullptr;
        G9_CK(hipMalloc(&p, per_));
        free_vram_.push_back(p);
    }
}

CheckpointStore::~CheckpointStore() {
    clear();
    for (void * p : free_vram_) (void) hipFree(p);
}

void CheckpointStore::clear() {
    discard_from(0);
}

void CheckpointStore::discard_from(size_t first_length) {
    items_.remove_if([&](const Item & it) {
        if (it.prefix.size() < first_length) return false;
        if (it.vram) free_vram_.push_back(it.vram);
        if (it.host) { (void) hipHostFree(it.host); host_used_ -= per_; }
        return true;
    });
}

void CheckpointStore::copy_out(void * dst, hipMemcpyKind k, hipStream_t s) {
    uint8_t * d = (uint8_t *) dst;
    for (auto & r : regions_) { G9_CK(hipMemcpyAsync(d, r.dev, r.bytes, k, r.s ? r.s : s)); d += r.bytes; }
}

void CheckpointStore::copy_in(const void * src, hipMemcpyKind k, hipStream_t s) {
    const uint8_t * p = (const uint8_t *) src;
    for (auto & r : regions_) { G9_CK(hipMemcpyAsync(r.dev, p, r.bytes, k, r.s ? r.s : s)); p += r.bytes; }
}

void CheckpointStore::sync_all(hipStream_t s) {
    G9_CK(hipStreamSynchronize(s));
    for (auto & r : regions_) if (r.s) G9_CK(hipStreamSynchronize(r.s));
}

void * CheckpointStore::alloc_host() {
    if (per_ > host_budget_ - host_used_) return nullptr;
    void * p = nullptr;
    const hipError_t err = hipHostMalloc(&p, per_);
    if (err == hipErrorOutOfMemory) {
        (void) hipGetLastError();
        return nullptr;   // the cgroup or driver may allow less than our cache budget
    }
    G9_CK(err);
    host_used_ += per_;
    return p;
}

void CheckpointStore::save(const std::vector<int32_t> & prefix, hipStream_t s, const std::string & ident, bool before_tail) {
    // Refresh only if the state belongs to the same tokens and image spans.
    for (auto it = items_.begin(); it != items_.end(); ++it)
        if (it->prefix == prefix && it->ident == ident) {
            if (!before_tail) it->before_tail = false;
            items_.splice(items_.begin(), items_, it);
            return;
        }
    Item item;
    if (before_tail) {   // the previous before-tail checkpoint: replaced in its own buffer
        auto old = std::find_if(items_.begin(), items_.end(), [](const Item & i) { return i.before_tail; });
        if (old != items_.end()) { item = std::move(*old); items_.erase(old); }
    }
    item.prefix = prefix;
    item.ident = ident;
    item.before_tail = before_tail;
    if (!item.vram && !item.host && free_vram_.empty() && !items_.empty()) {
        // demote the least recently used VRAM checkpoint to host (or drop it when the host budget is spent)
        for (auto it = items_.rbegin(); it != items_.rend(); ++it) {
            if (!it->vram) continue;
            it->host = alloc_host();
            if (it->host) {
                G9_CK(hipMemcpyAsync(it->host, it->vram, per_, hipMemcpyDeviceToHost, s));
                G9_CK(hipStreamSynchronize(s));
                free_vram_.push_back(it->vram);
                it->vram = nullptr;
            } else {
                free_vram_.push_back(it->vram);
                items_.erase(std::next(it).base());
            }
            break;
        }
    }
    if (!item.vram && !item.host) {
        if (!free_vram_.empty()) { item.vram = free_vram_.back(); free_vram_.pop_back(); }
        else item.host = alloc_host();
    }
    if (item.vram) {
        copy_out(item.vram, hipMemcpyDeviceToDevice, s);
    } else if (item.host) {
        copy_out(item.host, hipMemcpyDeviceToHost, s);
        sync_all(s);
    } else {
        return;   // no room anywhere
    }
    items_.push_front(std::move(item));
}

size_t CheckpointStore::restore_longest(const std::vector<int32_t> & tokens, hipStream_t s) {
    return restore_longest(tokens, s, [](const std::vector<int32_t> &, const std::string & id) { return id.empty(); });
}

size_t CheckpointStore::restore_longest(const std::vector<int32_t> & tokens, hipStream_t s,
                                        const std::function<bool(const std::vector<int32_t> &, const std::string &)> & accept) {
    auto best = items_.end();
    for (auto it = items_.begin(); it != items_.end(); ++it) {
        const auto & p = it->prefix;
        if (p.size() > tokens.size() || (best != items_.end() && p.size() <= best->prefix.size())) continue;
        if (std::equal(p.begin(), p.end(), tokens.begin()) && accept(p, it->ident)) best = it;
    }
    if (best == items_.end()) return 0;
    if (best->vram) copy_in(best->vram, hipMemcpyDeviceToDevice, s);
    else { copy_in(best->host, hipMemcpyHostToDevice, s); sync_all(s); }
    const size_t n = best->prefix.size();
    items_.splice(items_.begin(), items_, best);
    return n;
}

} // namespace g9
