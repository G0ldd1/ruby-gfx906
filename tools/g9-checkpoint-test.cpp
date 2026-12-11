// Run with a HIP device. Each state word summarizes exactly the tokens fed so far.
#include "ckpt.h"
#include <algorithm>
#include <cstdio>
#include <numeric>
#include <stdexcept>

using namespace g9;

static uint32_t digest(uint32_t state, const std::vector<int32_t> & tokens, int a, int e) {
    while (a < e) state = state * 16777619u ^ (uint32_t) tokens[a++];
    return state;
}

static void check(bool ok, const char * what) {
    if (!ok) throw std::runtime_error(what);
}

struct Session {
    uint32_t * device = nullptr;
    std::vector<int32_t> current;
    CheckpointStore store;
    Session(int slots, size_t host_budget) : store({{allocate(), sizeof(uint32_t)}}, slots, host_budget) {}
    ~Session() { G9_CK(hipFree(device)); }

    uint32_t * allocate() {
        void * p = nullptr;
        G9_CK(hipMalloc(&p, sizeof(*device)));
        device = static_cast<uint32_t *>(p);
        return device;
    }

    int prompt(const std::vector<int32_t> & tokens, int sys_cut = 0, bool tail_cut = true) {
        size_t common = std::mismatch(current.begin(), current.end(), tokens.begin(), tokens.end()).first - current.begin();
        common = std::min(common, tokens.size() - 1);
        const int reused = (int) store.restore_longest({tokens.begin(), tokens.begin() + common}, nullptr);
        uint32_t state = 0;
        if (reused) G9_CK(hipMemcpy(&state, device, sizeof(state), hipMemcpyDeviceToHost));
        check(state == digest(0, tokens, 0, reused), "restored state belongs to a different prefix");
        int pos = reused;
        auto feed = [&](int a, int e) {
            check(pos == a && e > a, "skipped, repeated or empty prefill range");
            check(!(a && tokens[a - 1] < 0 && tokens[a] < 0), "cut an image");
            state = digest(state, tokens, a, e);
            G9_CK(hipMemcpy(device, &state, sizeof(state), hipMemcpyHostToDevice));
            pos = e;
        };
        store.prefill(tokens, reused, nullptr, feed, [] {}, {}, sys_cut, tail_cut);
        feed(pos, (int) tokens.size());
        check(state == digest(0, tokens, 0, tokens.size()), "warm continuation differs from cold");
        current = tokens;
        // The generated suffix advances the model beyond the saved prompt.
        current.push_back(123456);
        return reused;
    }
};

// The full-attention rows belong to the current branch. A checkpoint from an older
// branch can have the same token IDs even though prefill rebuilt its rows in different chunks.
static void test_recomputed_prefix(int device_slots, size_t host_budget) {
    Session s(device_slots, host_budget);
    std::vector<int32_t> first(521, 7), other(441, 7), longer(530, 7);
    first[520] = 8;
    other[300] = 9;
    check(s.prompt(first) == 0, "first branch");               // saves 384 and 520
    check(s.prompt(other) == 0, "second branch");              // saves 256 and 440
    check(s.prompt(longer) == 256, "recompute from 256");      // saves 384 and 529
    longer[520] = 10;
    check(s.prompt(longer) == 384, "restored an old checkpoint over recomputed KV rows");
}

// --sys-checkpoint: a checkpoint where the shared system part ends, so a new conversation restores there
static void test_sys_cut() {
    for (bool tail : {false, true}) {
        Session s(2, 64);   // with the tail cut, 3 checkpoints: the sys one spills to host
        std::vector<int32_t> a(9000), b;
        std::iota(a.begin(), a.end(), 3);
        b = a;
        for (size_t i = 5000; i < b.size(); ++i) b[i] = 77 + (int32_t) i;   // the first user message differs
        b.resize(8500);
        check(s.prompt(a, 4990, tail) == 0, "sys: cold");
        check(s.prompt(b, 4990, tail) == 4990, "sys: new conversation restores at the system part's end");
        check(s.prompt(a, 4990, tail) == 4990, "sys: back to the first (its tail was rewritten)");
    }
}

// chat resume: a conversation a slot lets go, kept with its KV rows; restored on another "slot"
static void test_archive() {
    const size_t MB = (size_t) 1 << 20, ROWS = 4096;
    int32_t * kv = nullptr;
    uint32_t * st = nullptr;
    G9_CK(hipMalloc((void **) &kv, ROWS * 4));
    G9_CK(hipMalloc((void **) &st, 4));
    auto fill = [&](const std::vector<int32_t> & t, size_t n) {
        std::vector<int32_t> rows(n);
        for (size_t i = 0; i < n; ++i) rows[i] = t[i] * 31 + (int32_t) i;
        G9_CK(hipMemcpy(kv, rows.data(), n * 4, hipMemcpyHostToDevice));
        uint32_t d = digest(0, t, 0, (int) n);
        G9_CK(hipMemcpy(st, &d, 4, hipMemcpyHostToDevice));
    };
    auto verify = [&](const std::vector<int32_t> & t, size_t n) {
        std::vector<int32_t> rows(n);
        G9_CK(hipMemcpy(rows.data(), kv, n * 4, hipMemcpyDeviceToHost));
        for (size_t i = 0; i < n; ++i) check(rows[i] == t[i] * 31 + (int32_t) i, "archive: KV row differs");
        uint32_t d = 0;
        G9_CK(hipMemcpy(&d, st, 4, hipMemcpyDeviceToHost));
        check(d == digest(0, t, 0, (int) n), "archive: state differs");
    };
    auto conv = [](int32_t k, size_t n) { std::vector<int32_t> t(n); for (size_t i = 0; i < n; ++i) t[i] = k * 1000 + (int32_t) (i % 977); return t; };
    // a checkpoint state copied out of the device into a host buffer, as CheckpointStore keeps it
    auto put = [&](ConvArchive & ar, const std::vector<int32_t> & t, size_t n) {
        fill(t, n);
        const uint32_t h = digest(0, t, 0, (int) (n / 2));
        return ar.put(t, {{kv, n * 4}}, {{n, st, false}, {n / 2, &h, true}}, nullptr);   // a device and a host checkpoint
    };
    {
        ConvArchive ar(96 * MB, 4);
        const auto a = conv(1, 3000), b = conv(2, 2500);
        check(put(ar, a, 2000), "archive: put a");
        fill(b, 2500);   // another conversation overwrites the slot
        auto ta = a; ta.push_back(9);
        ConvArchive::Ref r;
        check(ar.find(ta, ta.size() - 1, r) == 2000, "archive: longest point of a");
        ar.load(r, {{kv, 2000 * 4}}, {{st, 4}}, nullptr);
        verify(a, 2000);
        check(ar.find(ta, 1500, r) == 1000, "archive: shorter point under max_n");
        ar.load(r, {{kv, 1000 * 4}}, {{st, 4}}, nullptr);
        verify(a, 1000);
        auto tb = b; tb[10] = -1;
        check(ar.find(tb, tb.size() - 1, r) == 0, "archive: another conversation matched");
        check(ar.find(std::vector<int32_t>(a.begin(), a.begin() + 999), 998, r) == 0, "archive: a point past the prompt");
        check(put(ar, a, 2900) && ar.entries() == 1, "archive: an extended conversation replaces the shorter one");
        check(ar.find(ta, ta.size() - 1, r) == 2900, "archive: the extended entry");
        fill(a, 2950);   // the live state (no checkpoint) past the last checkpoint, from the state regions
        check(ar.put(a, {{kv, 2950 * 4}}, {{2900, st, false}, {2950, nullptr, false}}, nullptr, {{st, 4}}), "archive: live point");
        fill(b, 2500);
        check(ar.find(ta, ta.size() - 1, r) == 2950, "archive: the live point is the longest");
        ar.load(r, {{kv, 2950 * 4}}, {{st, 4}}, nullptr);
        verify(a, 2950);
        check(!ar.put(a, {{kv, 2960 * 4}}, {{2960, nullptr, false}}, nullptr, {{st, 2}}) && ar.entries() == 1,
              "archive: live regions that are not one state");
    }
    {   // the budget: three entries of 3 chunks (rows + 2 states) each in 7 chunks: the least recently used goes
        ConvArchive ar(7 * 32 * MB, 4);
        const auto a = conv(3, 1000), b = conv(4, 1000), c = conv(5, 1000);
        ConvArchive::Ref r;
        check(put(ar, a, 900) && put(ar, b, 900), "archive: two fit");
        check(ar.find(a, 999, r) == 900, "archive: a kept");
        ar.load(r, {{kv, 900 * 4}}, {{st, 4}}, nullptr);   // a is now the most recently used
        check(put(ar, c, 900) && ar.entries() == 2, "archive: third evicts one");
        check(ar.find(b, 999, r) == 0 && ar.find(a, 999, r) == 900 && ar.find(c, 999, r) == 900, "archive: LRU order");
        check(!ar.put(c, {{kv, 300 * MB}}, {{900, st, false}}, nullptr), "archive: larger than the budget");
        check(ar.entries() == 2 && ar.find(c, 999, r) == 900, "archive: a put that cannot fit drops nothing");
    }
    G9_CK(hipFree(kv));
    G9_CK(hipFree(st));
}

int main() {
    test_sys_cut();
    test_archive();
    test_recomputed_prefix(4, 0);
    test_recomputed_prefix(1, 64);
    for (size_t host_budget : {size_t(0), size_t(64)}) {
        Session s(2, host_budget);
        std::vector<int32_t> tokens(19874);
        std::iota(tokens.begin(), tokens.end(), 7);
        check(s.prompt(tokens) == 0, "cold prompt");
        check(s.prompt(tokens) == 19873, "identical prompt");
        auto edited = tokens;
        edited[19854] = 123;
        check(s.prompt(edited) == 19712, "Qwen4 edited tail");
        check(s.prompt(tokens) == 19712, "returned to an overwritten branch");
        check(s.prompt(edited) == 19712, "second branch edit");
        edited.push_back(333);
        check(s.prompt(edited) == 19873, "appended turn");
        std::fill(tokens.begin(), tokens.end(), 12);
        tokens.resize(18453);
        check(s.prompt(tokens) == 0, "unrelated prompt reused stale KV");
        tokens[18438] = 123;
        check(s.prompt(tokens) == 18304, "Inkling edited tail");
        tokens.resize(547);
        std::iota(tokens.begin(), tokens.end(), 1);
        s.prompt(tokens);
        tokens.resize(651);
        tokens[460] = 123;
        check(s.prompt(tokens) == 384, "short working log edit");
        tokens.resize(1);
        check(s.prompt(tokens) == 0, "one token must produce fresh logits");
        s.store.clear();
        check(s.store.count() == 0, "clear retained an entry");
        tokens.resize(500, 13);
        std::fill(tokens.begin() + 220, tokens.begin() + 320, -5);
        s.prompt(tokens);  // nominal checkpoint 256 falls inside the image
        tokens[410] = 44;
        check(s.prompt(tokens) == 220, "checkpoint did not move to image boundary");
    }
    {
        Session s(1, 0);
        std::vector<int32_t> tokens(600, 22);
        s.prompt(tokens);
        check(s.store.count() == 1 && s.prompt(tokens) == 599, "one-buffer cache lost prompt end");
    }
    std::puts("PASS checkpoint restore and cold-state parity, sys checkpoint, chat resume archive");
    return 0;
}
