// Checkpoints of a sequence's recurrent state, tied to the token prefix they were taken at, for prefix reuse.
// Recurrent state cannot be rolled back, so a regenerate/edit restores the longest saved prefix and re-runs the
// rest. Qwen: GDN + conv state (~157 MB). Inkling: short-conv states + SWA ring buffers. Full-attention KV needs no
// copy (positions past the prefix are simply overwritten). Checkpoints live in VRAM (0.4 ms copy) and spill to
// pinned host RAM (~11 ms) when the VRAM slots are full; least recently used ones go first.
#pragma once
#include <cstdint>
#include <cstddef>
#include <vector>
#include <list>
#include <string>
#include <functional>
#include <hip/hip_runtime.h>
#include "device.h"

namespace g9 {

// s: the region lives on another card and is copied on that card's stream s (tensor split). A store with such a region
// keeps every checkpoint in host RAM (a VRAM copy across cards would be a peer copy).
struct StateRegion { void * dev; size_t bytes; hipStream_t s = nullptr; };

class CheckpointStore {
public:
    CheckpointStore(std::vector<StateRegion> regions, int n_vram, size_t host_budget);
    ~CheckpointStore();
    size_t bytes_per_checkpoint() const { return per_; }

    // snapshot the regions as the state after `prefix` (all tokens fed so far). `ident`: what else the state depends
    // on beyond the tokens (Inkling: the image spans below the prefix, by full identity); it stays with the bytes
    // through refresh, host spill and eviction. A checkpoint is the same one only if prefix and ident both match.
    void save(const std::vector<int32_t> & prefix, hipStream_t s, const std::string & ident = {}, bool before_tail = false);

    // --edit-checkpoint: feed tokens [from, size - 1) with a second checkpoint before the prompt's editable end, for clients
    // that edit the last message. The caller feeds the last token separately for the next logits. Checkpoints past `from`
    // are dropped first: the KV rows from there on are rewritten, and a snapshot taken over rows fed in other chunks would no
    // longer match them even for the same token ids. Off (the release path), the server feeds [from, size - 1) in one range.
    template<class Feed, class Prepare>
    void prefill(const std::vector<int32_t> & tokens, int from, hipStream_t s, Feed feed, Prepare prepare,
                 const std::function<std::string(size_t)> & identity = {}) {
        discard_from((size_t) from + 1);
        const int end = (int) tokens.size() - 1;
        if (from >= end) return;
        // leave 128 .. 255 tokens for a changing suffix on long prompts, the cut aligned so that small edits on successive
        // turns reuse the same checkpoint
        int cut = end < 256 ? end / 2 : (end / 128 - 1) * 128;
        while (cut > from && tokens[cut - 1] < 0 && tokens[cut] < 0) --cut;   // an image is one span of negative ids: not cut
        auto snapshot = [&](int n, bool before_tail) {
            prepare();
            save({tokens.begin(), tokens.begin() + n}, s, identity ? identity(n) : std::string{}, before_tail);
        };
        if (cut > from) {
            feed(from, cut);
            snapshot(cut, true);
            from = cut;
        }
        feed(from, end);
        snapshot(end, false);
    }
    // restore the longest checkpoint with an empty ident whose prefix is a prefix of `tokens` (strictly shorter or
    // equal); returns its length, 0 if none (state untouched then)
    size_t restore_longest(const std::vector<int32_t> & tokens, hipStream_t s);
    // the same among the checkpoints `accept` takes (its prefix and ident)
    size_t restore_longest(const std::vector<int32_t> & tokens, hipStream_t s,
                           const std::function<bool(const std::vector<int32_t> &, const std::string &)> & accept);
    void clear();
    size_t count() const { return items_.size(); }

private:
    struct Item { std::vector<int32_t> prefix; std::string ident; void * vram = nullptr; void * host = nullptr; bool before_tail = false; };
    void discard_from(size_t first_length);
    void * alloc_host();
    void copy_out(void * dst, hipMemcpyKind k, hipStream_t s);
    void copy_in(const void * src, hipMemcpyKind k, hipStream_t s);
    void sync_all(hipStream_t s);
    std::vector<StateRegion> regions_;
    size_t per_ = 0;
    int n_vram_;
    size_t host_budget_, host_used_ = 0;
    std::vector<void *> free_vram_;
    std::list<Item> items_;   // front = most recently used
};

} // namespace g9
