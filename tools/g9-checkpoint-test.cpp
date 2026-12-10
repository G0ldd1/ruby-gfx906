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

    int prompt(const std::vector<int32_t> & tokens) {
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
        store.prefill(tokens, reused, nullptr, feed, [] {});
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

int main() {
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
    std::puts("PASS checkpoint restore and cold-state parity");
    return 0;
}
