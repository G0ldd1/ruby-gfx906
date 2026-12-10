// g9-ckpt-image-test: Inkling image checkpoints in the real CheckpointStore. Two same-size images A and B whose
// placeholder tokens are identical (the collision a hash cannot rule out, forced here) and whose full hashes differ;
// the saved state is a recognisable byte (A 11, B 22). B must restore B's bytes or miss, never A's. Runs the store
// with VRAM slots (device), with none (host only), with one (the second checkpoint spills the first to host) and with
// one VRAM and one host slot (older checkpoints are dropped: a miss is then fine, a wrong value never).
// Built with hipcc it uses the GPU; with -Itests/ckpt-image/hip_shim it runs on the CPU.
#include "ckpt.h"
#include "img_ident.h"
#include <cstdio>
#include <string>
#include <vector>

using namespace g9;

static const size_t NB = 4096;   // the "state": NB bytes, all one value
static void * g_dev = nullptr;
static hipStream_t g_s = nullptr;
static void set_state(int v) { std::vector<uint8_t> h(NB, (uint8_t) v); G9_CK(hipMemcpyAsync(g_dev, h.data(), NB, hipMemcpyHostToDevice, g_s)); G9_CK(hipStreamSynchronize(g_s)); }
static int get_state() {
    std::vector<uint8_t> h(NB);
    G9_CK(hipMemcpyAsync(h.data(), g_dev, NB, hipMemcpyDeviceToHost, g_s));
    G9_CK(hipStreamSynchronize(g_s));
    for (auto b : h) if (b != h[0]) return -1;
    return h[0];
}

// the Inkling caller: save a checkpoint of prefix p holding `spans`; restore the longest for request tokens T with `req`
struct Caller {
    CheckpointStore & ck;
    void save(const std::vector<int32_t> & p, const std::vector<ImgKey> & req) { ck.save(p, g_s, img_ident(req, p.size())); }
    size_t restore(const std::vector<int32_t> & pre, const std::vector<ImgKey> & req) {
        return ck.restore_longest(pre, g_s, [&](const std::vector<int32_t> & p, const std::string & id) { return id == img_ident(req, p.size()); });
    }
};

static int fails = 0;
// a restore that must give `want` or miss (want_hit: must hit)
static void check(const char * cfg, const char * what, size_t got_len, size_t want_len, int want, bool want_hit) {
    const int v = got_len ? get_state() : -2;
    bool ok = got_len ? (got_len == want_len && v == want) : !want_hit;
    if (got_len == 0 && get_state() != 0) ok = false;   // a miss leaves the state untouched (cleared to 0)
    printf("%-6s %-44s %-4s restored %-3s %s\n", cfg, what, got_len ? "hit" : "miss", got_len ? std::to_string(v).c_str() : "-", ok ? "PASS" : "FAIL");
    if (!ok) ++fails;
}

// A foreign image must miss and leave the decoder state untouched.
static void check_miss(const char * cfg, const char * what, size_t got_len) {
    const bool ok = got_len == 0 && get_state() == 0;
    printf("%-6s %-44s %s\n", cfg, what, ok ? "PASS" : "FAIL");
    if (!ok) ++fails;
}

int main() {
    G9_CK(hipMalloc(&g_dev, NB));
    const std::string ha(64, 'a'), hb(64, 'b');
    const ImgKey A{3, 4, ha}, B{3, 4, hb};
    // the same tokens for both images: text 1 2 3, four identical placeholders, then the question
    const std::vector<int32_t> P = {1, 2, 3, -5, -6, -7, -8};
    std::vector<int32_t> Q1 = P; Q1.insert(Q1.end(), {9, 10});    // question 1 (restore candidates: up to N - 1)
    std::vector<int32_t> Q2 = P; Q2.insert(Q2.end(), {11, 12});   // an edited question
    struct Cfg { const char * name; int n_vram; size_t host; };
    for (Cfg c : {Cfg{"device", 4, 0}, Cfg{"host", 0, 64 << 20}, Cfg{"spill", 1, 64 << 20}, Cfg{"evict", 1, NB}}) {
        const bool keep = std::string(c.name) != "evict";   // every checkpoint stays (hits are required)
        {   // the second-save collision: A saved, B at the same tokens twice, then B and A restored
            CheckpointStore ck({{g_dev, NB}}, c.n_vram, c.host);
            Caller k{ck};
            set_state(11); k.save(P, {A});
            set_state(22); k.save(P, {B});
            k.save(P, {B});
            set_state(0); check(c.name, "collision: restore B after A,B,B saves", k.restore(Q1, {B}), P.size(), 22, true);
            set_state(0); check(c.name, "collision: restore A after A,B,B saves", k.restore(Q1, {A}), P.size(), 11, false);
        }
        {   // the same image saved twice: still one hit with its bytes
            CheckpointStore ck({{g_dev, NB}}, c.n_vram, c.host);
            Caller k{ck};
            set_state(11); k.save(P, {A}); k.save(P, {A});
            set_state(0); check(c.name, "same image A saved twice, restore A", k.restore(Q1, {A}), P.size(), 11, keep);
            set_state(0); check(c.name, "unchanged A, edited question: restore", k.restore(Q2, {A}), P.size(), 11, keep);
            set_state(0); check_miss(c.name, "B against A's checkpoint", k.restore(Q1, {B}));
        }
        {   // both snapshots from --edit-checkpoint must identify the image in their prefix
            CheckpointStore ck({{g_dev, NB}}, c.n_vram, c.host);
            Caller k{ck};
            std::vector<int32_t> tokens = P;
            tokens.resize(600, 9);   // cut 384, end 599, image ends at 7
            for (const ImgKey & image : {A, B}) {
                const int v = image.id == ha ? 11 : 22;
                const ImgKey & other = v == 11 ? B : A;
                ck.prefill(tokens, 0, g_s, [&](int, int) { set_state(v); }, [] {},
                           [&](size_t n) { return img_ident({image}, n); });
                for (size_t n : {size_t(384), size_t(599)}) {
                    const std::vector<int32_t> pre(tokens.begin(), tokens.begin() + n);
                    set_state(0); check(c.name, "edited snapshot: matching image", k.restore(pre, {image}), n, v, true);
                    set_state(0); check_miss(c.name, "edited snapshot: other image", k.restore(pre, {other}));
                    set_state(0); check_miss(c.name, "edited snapshot: empty identity", ck.restore_longest(pre, g_s));
                }
            }
        }
        {   // text and images in one store; more checkpoints than VRAM slots (spill, LRU)
            CheckpointStore ck({{g_dev, NB}}, c.n_vram, c.host);
            Caller k{ck};
            const std::vector<int32_t> T = {1, 2, 3, 4, 5};
            set_state(33); k.save(T, {});
            set_state(11); k.save(P, {A});
            set_state(22); k.save(P, {B});
            std::vector<int32_t> P2 = P; P2.push_back(9);   // a longer prefix with A (the N - 1 checkpoint)
            set_state(44); k.save(P2, {A});
            std::vector<int32_t> T2 = T; T2.push_back(6);
            set_state(0); check(c.name, "text-only prefix with image checkpoints", k.restore(T2, {}), T.size(), 33, keep);
            set_state(0); check(c.name, "B among A, B, A-longer", k.restore(Q1, {B}), P.size(), 22, false);
            set_state(0); check(c.name, "A among A, B, A-longer (longest)", k.restore(Q1, {A}), P2.size(), 44, keep);
            set_state(0); check_miss(c.name, "text request on image tokens", ck.restore_longest(Q1, g_s));
        }
    }
    G9_CK(hipFree(g_dev));
    printf("%s (%d failed)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
