// g9-loader-test [QWEN4_FILE1 [HEAD.gguf [WRONG_HEAD.gguf]]]: CPU only, no GPU. The GGUF loader against crafted files:
// every truncation of a small file's header, random header corruption (each case in a child process, so a crash is a
// FAIL with the input saved), split files with a missing part (G9_GGUF_PARTS), zero head counts (no SIGFPE), blk.<i>
// names, the Qwen4 n-gram table row check, matrix types without a decode or prefill kernel (G9_LOAD_CHECK).
// With a Qwen4 file 1 (its n-gram table not beside it is fine): it opens, its config loads, every matrix has kernels;
// HEAD must pass the MTP head check and WRONG_HEAD must fail it. Last line: "loader: N checks, all passed" or FAILs.
#include "gguf_file.h"
#include "adapter.h"
#include "gguf.h"
#include "config.h"
#include "model.h"
#include "mtp_head.h"
#include "qwen35.h"
#include "fit.h"
#include "repack.h"
#include "text.h"
#include <functional>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include <stdexcept>
#include <sys/wait.h>
#include <unistd.h>

using namespace g9;

static int n_ok = 0, n_fail = 0;
static void check(bool c, const std::string & what) {
    if (c) ++n_ok; else { ++n_fail; printf("FAIL %s\n", what.c_str()); }
}

static std::string g_dir;
static std::string tmp(const std::string & n) { return g_dir + "/" + n; }

static std::vector<uint8_t> slurp(const std::string & p) {
    std::vector<uint8_t> v;
    FILE * f = fopen(p.c_str(), "rb");
    if (!f) return v;
    fseek(f, 0, SEEK_END); v.resize((size_t) ftell(f)); fseek(f, 0, SEEK_SET);
    if (!v.empty() && fread(v.data(), 1, v.size(), f) != v.size()) v.clear();
    fclose(f);
    return v;
}
static void spit(const std::string & p, const uint8_t * d, size_t n) {
    FILE * f = fopen(p.c_str(), "wb");
    if (n) fwrite(d, 1, n, f);
    fclose(f);
}

// a small GGUF: arch, extra keys (set by kv), tensors given as (name, type, ne0, ne1, ne2)
struct T { std::string name; ggml_type type; int64_t ne0, ne1, ne2; };
static void write_gguf(const std::string & path, const std::string & arch, const std::vector<T> & ts,
                       void (*kv)(gguf_context *) = nullptr) {
    ggml_init_params ip = {64 << 20, nullptr, false};
    ggml_context * ctx = ggml_init(ip);
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", arch.c_str());
    if (kv) kv(g);
    std::mt19937 rng(7);
    for (auto & t : ts) {
        ggml_tensor * x = ggml_new_tensor_3d(ctx, t.type, t.ne0, t.ne1, t.ne2);
        ggml_set_name(x, t.name.c_str());
        uint8_t * d = (uint8_t *) x->data;
        for (size_t i = 0; i < ggml_nbytes(x); ++i) d[i] = (uint8_t) (rng() & 0x3F);   // fp16 scales stay small and finite
        gguf_add_tensor(g, x);
    }
    gguf_write_to_file(g, path.c_str(), false);
    gguf_free(g);
    ggml_free(ctx);
}

// fn in a child: 0 its result, else a signal (a crash), or 99 for "threw"
static int in_child(const std::function<int()> & fn) {
    fflush(stdout);
    const pid_t p = fork();
    if (p == 0) {
        if (!getenv("G9_LT_VERBOSE")) { FILE * n = freopen("/dev/null", "w", stderr); (void) n; }
        int r = 98;
        try { r = fn(); } catch (const std::exception &) { r = 99; }
        _exit(r);
    }
    int st = 0;
    waitpid(p, &st, 0);
    return WIFEXITED(st) ? WEXITSTATUS(st) : 1000 + WTERMSIG(st);
}

static int try_open(const std::string & p) {   // 0 opened (and every tensor inside the file), 99 threw
    GGUFFile f;
    f.open(p);
    for (auto & t : f.tensors()) if (t.offset + t.nbytes > f.file_size()) return 3;
    return 0;
}

int main(int argc, char ** argv) {
    // g9-loader-test --load FILE: does this engine accept the file at load time? The answer is printed, and the exit
    // status is 0 for LOADED and 1 for REFUSED. tests/gguf_scan.py compares it with g9-ggufscan's verdict on the
    // same bytes, so the standalone scan and the load path cannot drift apart.
    if (argc >= 3 && !strcmp(argv[1], "--load")) {
        try {
            GGUFFile f;
            f.open(argv[2]);
            printf("LOADED %s: %zu tensors, %d file(s)\n", argv[2], f.tensors().size(), f.n_files());
            return 0;
        } catch (const std::exception & e) { printf("REFUSED %s: %s\n", argv[2], e.what()); return 1; }
    }
    char tpl[] = "/tmp/g9-loader-test-XXXXXX";
    if (!mkdtemp(tpl)) { printf("FAIL mkdtemp\n"); return 1; }
    g_dir = tpl;

    // ---- G9_GGUF_PARTS=0 first (its switch is read once a process): a missing part is an error, as 2.1.2
    auto qkv = [](gguf_context * g) {
        gguf_set_val_u16(g, "split.count", 2); gguf_set_val_u16(g, "split.no", 0); gguf_set_val_i32(g, "split.tensors.count", 3);
    };
    const std::vector<T> two = {{"token_embd.weight", GGML_TYPE_F32, 64, 8, 1}, {"output.weight", GGML_TYPE_Q8_0, 64, 8, 1}};
    write_gguf(tmp("q4-00001-of-00002.gguf"), "qwen4exp", two, qkv);
    check(in_child([] { setenv("G9_GGUF_PARTS", "0", 1); return try_open(tmp("q4-00001-of-00002.gguf")); }) == 99,
          "G9_GGUF_PARTS=0: a missing part is an error");

    // ---- a valid file opens; every truncation of it throws (never a crash)
    const std::vector<T> base = {{"a.weight", GGML_TYPE_Q4_K, 256, 4, 1}, {"b.weight", GGML_TYPE_F32, 16, 2, 1},
                                 {"blk.0.ffn_down_exps.weight", GGML_TYPE_IQ2_S, 256, 2, 3}};
    write_gguf(tmp("ok.gguf"), "test", base, [](gguf_context * g) {
        gguf_set_val_u32(g, "test.block_count", 1);
        const int32_t a[3] = {1, 2, 3};
        gguf_set_arr_data(g, "test.arr", GGUF_TYPE_INT32, a, 3);
        gguf_set_val_str(g, "test.s", "hello");
    });
    check(in_child([] { return try_open(tmp("ok.gguf")); }) == 0, "a valid file opens");
    const std::vector<uint8_t> ok = slurp(tmp("ok.gguf"));
    {
        GGUFFile f; f.open(tmp("ok.gguf"));
        check(f.tensors().size() == 3 && f.find("b.weight") && f.at("a.weight").nbytes == 4 * 144, "valid file: tensor table");
    }
    size_t need = 0;   // the end of the last tensor's data: past it only the alignment padding, so a cut there still opens
    { GGUFFile f; f.open(tmp("ok.gguf")); for (auto & t : f.tensors()) need = std::max(need, t.offset + t.nbytes); }
    int bad = 0, crash = 0;
    for (size_t L = 0; L < need; L += (L < 4096 ? 1 : 97)) {
        spit(tmp("cut.gguf"), ok.data(), L);
        const int r = in_child([] { return try_open(tmp("cut.gguf")); });
        if (r >= 1000) { ++crash; if (crash == 1) spit(tmp("crash-cut.gguf"), ok.data(), L); }
        else if (r != 99) ++bad;
    }
    check(crash == 0, "truncated files: " + std::to_string(crash) + " crashed (first saved as " + tmp("crash-cut.gguf") + ")");
    check(bad == 0, "truncated files: " + std::to_string(bad) + " opened anyway");

    // ---- random corruption of the header (1-4 bytes): an error or a file whose tensors are all inside it, never a crash
    {
        gguf_init_params gp = {true, nullptr};
        gguf_context * g = gguf_init_from_file(tmp("ok.gguf").c_str(), gp);
        const size_t hdr = gguf_get_data_offset(g);
        gguf_free(g);
        std::mt19937 rng(12345);
        int crashes = 0, wrong = 0, opened = 0;
        const int N = getenv("G9_LT_FUZZ") ? atoi(getenv("G9_LT_FUZZ")) : 3000;
        for (int it = 0; it < N; ++it) {
            std::vector<uint8_t> v = ok;
            const int nf = 1 + (int) (rng() % 4);
            for (int k = 0; k < nf; ++k) {
                const size_t at = rng() % hdr;
                v[at] = (rng() % 3 == 0) ? (uint8_t) 0xFF : (uint8_t) (v[at] ^ (1u << (rng() % 8)));
            }
            spit(tmp("fz.gguf"), v.data(), v.size());
            const int r = in_child([] { return try_open(tmp("fz.gguf")); });
            if (r >= 1000) { if (!crashes++) spit(tmp("crash-fuzz.gguf"), v.data(), v.size()); }
            else if (r == 0) ++opened;
            else if (r != 99) ++wrong;
        }
        printf("fuzz: %d corrupted headers: %d opened, %d errors, %d crashed\n", N, opened, N - opened - wrong - crashes, crashes);
        check(crashes == 0, "corrupted headers: " + std::to_string(crashes) + " crashed (first saved as " + tmp("crash-fuzz.gguf") + ")");
        check(wrong == 0, "corrupted headers: " + std::to_string(wrong) + " opened with a tensor past the end");
    }

    // ---- split files: a Qwen4 file 1 without its n-gram table part opens; anything else missing is an error
    {
        GGUFFile f; f.open(tmp("q4-00001-of-00002.gguf"));
        check(f.n_missing() == 1 && f.missing_files().size() == 1, "qwen4 file 1, table part missing: opens, 1 tensor missing");
        bool said = false;
        try { f.at("per_layer_token_embd.weight"); } catch (const std::exception & e) { said = strstr(e.what(), "not found") != nullptr; }
        check(said, "a tensor of the missing part: the error names the missing file");
    }
    write_gguf(tmp("q4b-00001-of-00002.gguf"), "qwen4exp", two, [](gguf_context * g) {   // two tensors missing: not just the table
        gguf_set_val_u16(g, "split.count", 2); gguf_set_val_u16(g, "split.no", 0); gguf_set_val_i32(g, "split.tensors.count", 4); });
    check(in_child([] { return try_open(tmp("q4b-00001-of-00002.gguf")); }) == 99, "qwen4 file 1, 2 tensors missing: an error");
    write_gguf(tmp("ot-00001-of-00002.gguf"), "qwen35", two, qkv);
    check(in_child([] { return try_open(tmp("ot-00001-of-00002.gguf")); }) == 99, "another arch, part missing: an error");
    write_gguf(tmp("q4c-00001-of-00002.gguf"), "qwen4exp", {two[0], two[1], {"per_layer_token_embd.weight", GGML_TYPE_F32, 16, 4, 1}},
               [](gguf_context * g) { gguf_set_val_u16(g, "split.count", 2); gguf_set_val_u16(g, "split.no", 0); gguf_set_val_i32(g, "split.tensors.count", 4); });
    check(in_child([] { return try_open(tmp("q4c-00001-of-00002.gguf")); }) == 99, "qwen4 file 1 holding the table, part missing: an error");
    // both parts present: as before
    write_gguf(tmp("q4d-00001-of-00002.gguf"), "qwen4exp", two, qkv);
    write_gguf(tmp("q4d-00002-of-00002.gguf"), "qwen4exp", {{"per_layer_token_embd.weight", GGML_TYPE_F32, 16, 4, 1}},
               [](gguf_context * g) { gguf_set_val_u16(g, "split.count", 2); gguf_set_val_u16(g, "split.no", 1); });
    {
        GGUFFile f; f.open(tmp("q4d-00001-of-00002.gguf"));
        check(f.n_missing() == 0 && f.n_files() == 2 && f.find("per_layer_token_embd.weight"), "both parts present: one table");
    }

    // ---- no tensors: the first file of some split models, and vocabularies on their own. With and without the padding at the end
    for (const char * arch : {"qwen4exp", "qwen4expx", "qwen4expxyz"}) {
        write_gguf(tmp("bare.gguf"), arch, {});
        const auto all = slurp(tmp("bare.gguf"));
        ggml_context * mc = nullptr;
        gguf_init_params gp = {true, &mc};
        gguf_context * g = gguf_init_from_file(tmp("bare.gguf").c_str(), gp);
        const size_t end = g ? gguf_get_data_offset(g) : 0;
        if (g) gguf_free(g);
        if (mc) ggml_free(mc);
        check(end > 0 && end <= all.size(), "no tensors: written");
        spit(tmp("bare-cut.gguf"), all.data(), std::min(end, all.size()));
        check(in_child([] { return try_open(tmp("bare.gguf")); }) == 0, "no tensors, padded: opens");
        check(in_child([] { return try_open(tmp("bare-cut.gguf")); }) == 0, "no tensors, no padding: opens");
        spit(tmp("bare-short.gguf"), all.data(), end - 9);
        check(in_child([] { return try_open(tmp("bare-short.gguf")); }) == 99, "no tensors, cut inside the keys: refused");
    }

    // ---- zero head counts: a config error, not SIGFPE
    auto q4keys = [](gguf_context * g) {
        gguf_set_val_u32(g, "qwen4exp.block_count", 2); gguf_set_val_u32(g, "qwen4exp.embedding_length", 64);
        gguf_set_val_u32(g, "qwen4exp.expert_count", 4); gguf_set_val_u32(g, "qwen4exp.expert_used_count", 2);
        gguf_set_val_u32(g, "qwen4exp.expert_feed_forward_length", 32); gguf_set_val_u32(g, "qwen4exp.expert_shared_feed_forward_length", 32);
        gguf_set_val_u32(g, "qwen4exp.context_length", 4096);
        gguf_set_val_u32(g, "qwen4exp.attention.head_count", 0); gguf_set_val_u32(g, "qwen4exp.attention.head_count_kv", 0);
    };
    write_gguf(tmp("heads0.gguf"), "qwen4exp", {{"token_embd.weight", GGML_TYPE_F32, 64, 8, 1}}, q4keys);
    check(in_child([] { GGUFFile f; f.open(tmp("heads0.gguf")); load_config(f); return 0; }) == 99, "head_count 0: a config error, no crash");
    write_gguf(tmp("ssm0.gguf"), "qwen4exp", {{"token_embd.weight", GGML_TYPE_F32, 64, 8, 1}}, [](gguf_context * g) {
        gguf_set_val_u32(g, "qwen4exp.block_count", 2); gguf_set_val_u32(g, "qwen4exp.embedding_length", 64);
        gguf_set_val_u32(g, "qwen4exp.expert_count", 4); gguf_set_val_u32(g, "qwen4exp.expert_used_count", 2);
        gguf_set_val_u32(g, "qwen4exp.expert_feed_forward_length", 32); gguf_set_val_u32(g, "qwen4exp.expert_shared_feed_forward_length", 32);
        gguf_set_val_u32(g, "qwen4exp.context_length", 4096);
        gguf_set_val_u32(g, "qwen4exp.attention.head_count", 2); gguf_set_val_u32(g, "qwen4exp.attention.head_count_kv", 1);
        gguf_set_val_f32(g, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
        gguf_set_val_u32(g, "qwen4exp.ssm.conv_kernel", 4); gguf_set_val_u32(g, "qwen4exp.ssm.inner_size", 64);
        gguf_set_val_u32(g, "qwen4exp.ssm.state_size", 32); gguf_set_val_u32(g, "qwen4exp.ssm.time_step_rank", 0);
        gguf_set_val_u32(g, "qwen4exp.ssm.group_count", 0);
    });
    check(in_child([] { GGUFFile f; f.open(tmp("ssm0.gguf")); load_config(f); return 0; }) == 99, "ssm heads 0: a config error, no crash");

    // ---- blk.<i> names
    check(blk_index("blk.0.attn_q.weight") == 0 && blk_index("blk.40.x") == 40, "blk_index: blk.<i>.");
    check(blk_index("blk.x.y") == -1 && blk_index("blk.5x.y") == -1 && blk_index("blk.-1.y") == -1 && blk_index("blk.7") == -1 &&
          blk_index("output.weight") == -1 && blk_index("blk.99999999999.y") == -1, "blk_index: not blk.<i>.");

    // ---- --mtp auto: Flash-Next (hyper-connections) over two cards drafts at fixed depth 3; one card and Qwen4 keep the controller
    {
        auto with_env = [](const char * n, const char * v, auto fn) {   // the variable set to v (null: unset) around fn
            const char * o = getenv(n);
            const std::string old = o ? o : "";
            if (v) setenv(n, v, 1); else unsetenv(n);
            fn();
            if (o) setenv(n, old.c_str(), 1); else unsetenv(n);
        };
        auto pick = [](int hc, int arg) {
            QwenConfig c; c.qwen4 = true; c.moe = true; c.hc = hc;
            MtpSettings s{};
            mtp_settings(resolve_mtp_head(tmp("none/model.gguf"), GGUFFile(), c, ""), true, arg, -1, -1, false, true, s);
            return s;
        };
        auto is = [](const MtpSettings & s, int depth, bool spec) { return s.depth == depth && s.spec == spec && s.vocab == 0; };
        with_env("G9_MTP_VOCAB", nullptr, [&] { with_env("G9_SPLIT", nullptr, [&] { with_env("G9_RSPLIT", nullptr, [&] {
            check(is(pick(4, -2), 2, true), "--mtp auto: Flash-Next on one card keeps the controller");
            for (const char * sp : {"G9_SPLIT", "G9_RSPLIT"}) with_env(sp, "0,1", [&] {
                check(is(pick(4, -2), 3, false), std::string("--mtp auto: Flash-Next with ") + sp + ": fixed depth 3, full vocab");
                check(is(pick(4, 2), 2, false), std::string("--mtp 2: Flash-Next with ") + sp + ": fixed depth 2");
                check(is(pick(1, -2), 2, true), std::string("--mtp auto: Qwen4 with ") + sp + " keeps the controller");
            });
            with_env("G9_RSPLIT", "", [&] { check(is(pick(4, -2), 2, true), "--mtp auto: an empty G9_RSPLIT is no split"); });
        }); }); });
    }

    // ---- the n-gram table must hold every row the heads read
    {
        QwenConfig c;
        c.ple_ngram = 3; c.ple_heads_per = 2; c.ple_dim = 16;
        c.ple_off = {0, 100, 200, 300}; c.ple_vocab = {100, 100, 100, 50};
        TensorInfo t; t.name = "per_layer_token_embd.weight"; t.type = GGML_TYPE_F32; t.ne[0] = 16; t.ne[1] = 350;
        bool threw = false;
        try { check_ple_table(c, t, "x"); } catch (const std::exception &) { threw = true; }
        check(!threw, "n-gram table with every row: accepted");
        t.ne[1] = 349; threw = false;
        try { check_ple_table(c, t, "x"); } catch (const std::exception &) { threw = true; }
        check(threw, "n-gram table one row short: refused");
        t.ne[1] = 350; t.ne[0] = 8; threw = false;
        try { check_ple_table(c, t, "x"); } catch (const std::exception &) { threw = true; }
        check(threw, "n-gram table of another row width: refused");
    }

    // ---- matrix types without a decode or prefill kernel
    {
        auto mk = [](const char * n, ggml_type ty, int64_t ne1, int64_t ne2) {
            TensorInfo t; t.name = n; t.type = ty; t.ne[0] = 2048; t.ne[1] = ne1; t.ne[2] = ne2; t.n_dims = ne2 > 1 ? 3 : 2; return t;
        };
        check(matrix_kernel_gap(mk("blk.0.attn_q.weight", GGML_TYPE_IQ2_S, 4096, 1)).empty(), "IQ2_S dense: kernels");
        check(matrix_kernel_gap(mk("blk.0.ffn_gate_exps.weight", GGML_TYPE_IQ1_M, 512, 256)).empty(), "IQ1_M experts: kernels");
        check(matrix_kernel_gap(mk("blk.0.ffn_gate_exps.weight", GGML_TYPE_Q2_0, 512, 256)).empty(), "Q2_0 experts: kernels");
        check(matrix_kernel_gap(mk("blk.0.attn_q.weight", GGML_TYPE_Q2_0, 4096, 1)).empty(), "Q2_0 dense: kernels");
        check(!matrix_kernel_gap(mk("blk.0.attn_q.weight", GGML_TYPE_MXFP4, 4096, 1)).empty(), "MXFP4 dense: no prefill kernel");
        check(!matrix_kernel_gap(mk("blk.0.ffn_gate_exps.weight", GGML_TYPE_BF16, 512, 256)).empty(), "BF16 experts: no grouped kernel");
        check(!matrix_kernel_gap(mk("blk.0.attn_q.weight", GGML_TYPE_Q8_K, 4096, 1)).empty(), "Q8_K: no kernel");
        check(matrix_kernel_gap(mk("output.weight", GGML_TYPE_Q2_0, 248320, 1)).empty(), "Q2_0 output.weight: decode only, fine");
        check(matrix_kernel_gap(mk("blk.0.ssm_beta_alpha.weight", GGML_TYPE_Q4_K, 64, 1)).empty(), "GDN alpha / beta: raw rows");
    }

    // ---- split files with a part missing in the middle: the parts after it keep their own bytes; the moved part opens alone (G9_PLE)
    {
        auto part = [](const char * n, const std::vector<T> & ts, void (*kv)(gguf_context *)) { write_gguf(tmp(n), "qwen4exp", ts, kv); };
        part("p3-00001-of-00003.gguf", two, [](gguf_context * g) {
            gguf_set_val_u16(g, "split.count", 3); gguf_set_val_u16(g, "split.no", 0); gguf_set_val_i32(g, "split.tensors.count", 4); });
        part("p3-00002-of-00003.gguf", {{"per_layer_token_embd.weight", GGML_TYPE_F32, 16, 4, 1}},
             [](gguf_context * g) { gguf_set_val_u16(g, "split.count", 3); gguf_set_val_u16(g, "split.no", 1); });
        part("p3-00003-of-00003.gguf", {{"blk.0.attn_q.weight", GGML_TYPE_F32, 64, 32, 1}},
             [](gguf_context * g) { gguf_set_val_u16(g, "split.count", 3); gguf_set_val_u16(g, "split.no", 2); });
        std::vector<uint8_t> want;
        { GGUFFile f; f.open(tmp("p3-00001-of-00003.gguf")); const TensorInfo & t = f.at("blk.0.attn_q.weight"); want.assign(f.data(t), f.data(t) + t.nbytes); }
        rename(tmp("p3-00002-of-00003.gguf").c_str(), tmp("moved-table.gguf").c_str());
        check(in_child([&] {
            GGUFFile f; f.open(tmp("p3-00001-of-00003.gguf"));
            const TensorInfo & t = f.at("blk.0.attn_q.weight");
            return f.n_missing() == 1 && !memcmp(f.data(t), want.data(), want.size()) ? 0 : 3;
        }) == 0, "part 2 of 3 missing: a matrix of part 3 keeps its bytes");
        check(in_child([] {
            GGUFFile f; f.open_part(tmp("moved-table.gguf"));
            const TensorInfo & t = f.at("per_layer_token_embd.weight");
            return t.offset + t.nbytes <= f.file_size() ? 0 : 3;
        }) == 0, "part 2, moved and renamed: opens on its own (G9_PLE)");
        check(in_child([] { return try_open(tmp("moved-table.gguf")); }) == 99, "part 2 as the model: refused");
    }

    // ---- GDN alpha and beta in two types: both load as fp32 rows, and one of them changed by an adapter too
    {
        write_gguf(tmp("gdn.gguf"), "qwen35", {{"blk.0.ssm_alpha.weight", GGML_TYPE_Q8_0, 256, 32, 1}, {"blk.0.ssm_beta.weight", GGML_TYPE_BF16, 256, 32, 1},
                                               {"blk.1.ssm_alpha.weight", GGML_TYPE_Q8_0, 256, 32, 1}, {"blk.1.ssm_beta.weight", GGML_TYPE_Q8_0, 256, 32, 1},
                                               {"blk.2.ssm_alpha.weight", GGML_TYPE_F32, 256, 32, 1}, {"blk.2.ssm_beta.weight", GGML_TYPE_Q4_K, 256, 32, 1}});
        GGUFFile f; f.open(tmp("gdn.gguf"));
        auto raw = [&](int l, const char * w) { const TensorInfo & t = f.at("blk." + std::to_string(l) + ".ssm_" + w + ".weight"); return gdn_ab_raw(t.type, t.name, t.ne[1], 1, t.f32); };
        check(raw(0, "alpha") == GGML_TYPE_F32 && raw(0, "beta") == GGML_TYPE_F32, "alpha Q8_0, beta BF16: both fp32");
        check(raw(1, "alpha") == GGML_TYPE_COUNT && raw(1, "beta") == GGML_TYPE_COUNT, "alpha and beta Q8_0: as they are");
        check(raw(2, "alpha") == GGML_TYPE_F32 && raw(2, "beta") == GGML_TYPE_F32, "alpha F32, beta Q4_K: both fp32, as before");
        f.replace("blk.1.ssm_beta.weight", GGML_TYPE_F32, std::vector<uint8_t>(256 * 32 * 4));
        check(raw(1, "alpha") == GGML_TYPE_F32 && raw(1, "beta") == GGML_TYPE_F32, "beta replaced by another type: both fp32");
    }

    // ---- packing a matrix in pieces gives the same bytes as packing it whole (Weights::load's staging buffer)
    {
        std::mt19937 rng(11);
        bool same = true, small = true;
        int n = 0;
        for (ggml_type ty : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_IQ3_S, GGML_TYPE_IQ2_S, GGML_TYPE_BF16})
            for (int64_t N : {1, 63, 64, 65, 200})
                for (int64_t m : {1, 5})
                    for (int lay = 0; lay < 3; ++lay) {
                        if (lay == 2 && !r4_type(ty)) continue;
                        if (lay == 0 && !v4_supported(ty)) continue;
                        const V4Layout L = lay == 0 ? v4_layout(ty, 512, N, m) : lay == 1 ? row_layout(ty, 512, N, m) : row4_layout(ty, 512, N, m);
                        std::vector<uint8_t> src(ggml_row_size(ty, 512) * (size_t) (N * m)), a(L.bytes, 0xAA), b(L.bytes, 0x55);
                        for (auto & x : src) x = (uint8_t) (rng() & 0x3F);
                        v4_pack(L, src.data(), a.data());
                        if (lay != 1) {   // no byte is left as it was
                            std::vector<uint8_t> z(L.bytes, 0x55);
                            v4_pack(L, src.data(), z.data());
                            same &= a == z;
                        }
                        for (size_t limit : {(size_t) 1, (size_t) 40000, (size_t) 1 << 30}) {
                            std::fill(b.begin(), b.end(), 0x55);
                            for (const PackPiece & p : v4_pieces(L, limit)) {
                                std::vector<uint8_t> h(p.L.bytes, 0x33);
                                v4_pack(p.L, src.data() + p.src, h.data());
                                small &= p.L.bytes <= limit || p.L.N <= 64 || (m > 1 && p.L.n_mat == 1);   // one group of rows, or one matrix of a stack
                                memcpy(b.data() + p.dst, h.data(), h.size());
                            }
                            same &= a == b; ++n;
                        }
                    }
        check(same && n > 300, "matrices packed in pieces: the same bytes, " + std::to_string(n) + " cases");
        check(small, "packed pieces stay under the limit");
    }

    // ---- the memory check (fit.h) against what the loader allocates
    {
        QwenConfig c;
        c.qwen4 = c.moe = true; c.n_layer = c.n_layer_all = 40; c.n_embd = 2048; c.n_head = 16; c.n_head_kv = 2; c.head_dim = 256; c.n_ff = c.expert_ff = 512;
        c.ssm_v_heads = 32; c.ssm_k_heads = 16; c.ssm_state = 128; c.ssm_inner = 4096; c.ssm_conv = 4; c.n_expert = 256; c.n_expert_used = 8;
        c.idx_pool = 4; c.idx_dim = 128; c.idx_topk = 2048;
        for (int i = 0; i < 40; ++i) c.role.push_back(i % 4 != 3 ? LayerRole::Recurrent : LayerRole::Attention);
        GGUFFile f; f.open(tmp("ok.gguf"));
        // host KV: at a context the sparse attention does not use, every KV row is on the card (n_ctx rows, not a window)
        for (const char * v : {"G9_QSA", "G9_QSA_DENSE", "G9_KV_HOST"}) unsetenv(v);
        const size_t kv = 10 * 2 * 2 * 256 * 2;   // 10 attention layers, K and V, fp16
        auto est = [&](int n) { return fit_qwen_est(f, c, false, 0, 0, "", 0, 40, true, nullptr, n); };
        auto rows = [&](int n) { QwenOptions o; o.n_ctx = n; return Qwen35::qsa_kv_rows(c, o); };
        const size_t dev = est(2048).per_token;
        setenv("G9_KV_HOST", "1", 1);
        check(est(2048).per_token == dev && rows(2048) == 2048, "host KV, --ctx 2048: rows counted on the card, as they are allocated");
        check(est(2051).per_token == dev && rows(2051) == 2051, "host KV, the last context without the sparse attention");
        check(est(2052).per_token + kv <= dev && est(32768).per_token + kv <= dev && est(0).per_token + kv <= dev, "host KV above it: rows on the host");
        setenv("G9_QSA", "0", 1);
        check(est(65536).per_token == dev && rows(65536) == 65536, "host KV with G9_QSA=0: every row on the card, the buffer holds the context");
        unsetenv("G9_QSA"); unsetenv("G9_KV_HOST");

        // an adapter is counted before the engine applies it
        auto lora = [](gguf_context * g) {
            gguf_set_val_str(g, "general.type", "adapter"); gguf_set_val_str(g, "adapter.type", "lora"); gguf_set_val_f32(g, "adapter.lora.alpha", 4.0f); };
        write_gguf(tmp("fm.gguf"), "qwen35", {{"output.weight", GGML_TYPE_Q8_0, 512, 64, 1}, {"blk.0.ffn_up.weight", GGML_TYPE_Q4_K, 512, 1024, 1},
            {"blk.0.attn_output.weight", GGML_TYPE_Q4_K, 512, 1024, 1}, {"blk.0.ffn_down.weight", GGML_TYPE_Q4_K, 1024, 512, 1}});
        write_gguf(tmp("fa.gguf"), "qwen35", {{"blk.0.ffn_up.weight.lora_a", GGML_TYPE_F16, 512, 6, 1}, {"blk.0.ffn_up.weight.lora_b", GGML_TYPE_F16, 6, 1024, 1}}, lora);
        QwenConfig d;
        d.n_layer = d.n_layer_all = 1; d.n_embd = 512; d.n_head = 2; d.n_head_kv = 2; d.head_dim = 256; d.n_ff = 1024; d.role = {LayerRole::Attention};
        d.ssm_v_heads = d.ssm_k_heads = 2; d.ssm_state = 128; d.ssm_inner = 256; d.ssm_conv = 4;
        for (const char * v : {"G9_ADAPTER", "G9_ADAPTER_SCALE", "G9_ADAPTER_BESIDE"}) unsetenv(v);
        setenv("G9_ADAPTER", tmp("fa.gguf").c_str(), 1);
        for (int beside : {1, 0}) {
            setenv("G9_ADAPTER_BESIDE", beside ? "1" : "0", 1);
            GGUFFile m0, m1, m2;
            m0.open(tmp("fm.gguf")); m1.open(tmp("fm.gguf")); m2.open(tmp("fm.gguf"));
            adapter_plan(m1); adapter_from_env(m2);
            const size_t w0 = fit_qwen_est(m0, d, false, 0, 0, "", 0, 1, true).weights, w1 = fit_qwen_est(m1, d, false, 0, 0, "", 0, 1, true).weights,
                         w2 = fit_qwen_est(m2, d, false, 0, 0, "", 0, 1, true).weights;
            const size_t beside_bytes = 8 * (512 + 1024) * 2;   // rank 6, in rows of four
            check(beside ? w1 >= w0 + beside_bytes && w1 >= w2 : w1 == w2 && w1 > w0,
                  std::string("--adapter counted before it is applied, ") + (beside ? "beside the matrix" : "in the matrix"));
            check(!m1.at("blk.0.ffn_up.weight").own && m1.low_rank.empty(), "the plan changes no tensor");
        }
        unsetenv("G9_ADAPTER"); unsetenv("G9_ADAPTER_BESIDE");

        // the tensor split: each card holds half of what is cut, the head on the first only
        GGUFFile m; m.open(tmp("fm.gguf"));
        const FitPlan w = fit_qwen_est(m, d, false, 0, 0, "", 0, 1, true), r0 = fit_qwen_est(m, d, false, 0, 0, "", 0, 1, true, nullptr, 0, 0),
                      r1 = fit_qwen_est(m, d, false, 0, 0, "", 0, 1, true, nullptr, 0, 1);
        const size_t head = r0.weights - r1.weights;
        check(head > 512 * 64 && head < 512 * 64 * 2, "tensor split: the output matrix on the first card only");
        check(r0.weights + r1.weights >= w.weights && r0.weights + r1.weights < w.weights + 8192 && r0.per_token * 2 == w.per_token, "tensor split: half the matrices and half the KV a card");
    }

    // ---- the vocabulary of a split model is in file 1: the other parts are not needed
    if (argc > 1) {   // the given model's header, tokenizer included, as file 1 of 3; parts 2 and 3 are not there
        gguf_init_params gp = {true, nullptr};
        gguf_context * s = gguf_init_from_file(argv[1], gp);
        check(s != nullptr, "the given model's header opens");
        if (s) {
            gguf_context * g = gguf_init_empty();
            gguf_set_kv(g, s);
            gguf_set_val_u16(g, "split.count", 3); gguf_set_val_u16(g, "split.no", 0); gguf_set_val_i32(g, "split.tensors.count", 5);
            gguf_write_to_file(g, tmp("voc-00001-of-00003.gguf").c_str(), true);
            gguf_free(g); gguf_free(s);
            check(in_child([] { Text t(tmp("voc-00001-of-00003.gguf")); return t.tokenize("hello", false, false).empty() ? 3 : 0; }) == 0, "file 1 alone: the tokenizer loads");
        }
    }

    // ---- a real Qwen4 file 1 (CPU: header, config, kernels, MTP head match)
    // ---- LoRA adapters (adapter.h): W + alpha / r * B * A on a Q8_0, an fp32 and a Q4_K matrix; refusals change nothing
    {
        const std::vector<T> m = {{"blk.0.q.weight", GGML_TYPE_F32, 256, 6, 1}, {"blk.0.k.weight", GGML_TYPE_Q8_0, 256, 4, 1},
                                  {"blk.0.v.weight", GGML_TYPE_Q4_K, 256, 4, 1}, {"blk.1.q.weight", GGML_TYPE_Q8_0, 256, 4, 1}};
        auto lora = [](gguf_context * g) {
            gguf_set_val_str(g, "general.type", "adapter"); gguf_set_val_str(g, "adapter.type", "lora"); gguf_set_val_f32(g, "adapter.lora.alpha", 4.0f);
        };
        write_gguf(tmp("m.gguf"), "test", m);
        const std::vector<T> ab = {{"blk.0.q.weight.lora_a", GGML_TYPE_F16, 256, 2, 1}, {"blk.0.q.weight.lora_b", GGML_TYPE_F16, 2, 6, 1},
                                   {"blk.0.k.weight.lora_a", GGML_TYPE_F16, 256, 2, 1}, {"blk.0.k.weight.lora_b", GGML_TYPE_F16, 2, 4, 1},
                                   {"blk.0.v.weight.lora_a", GGML_TYPE_F16, 256, 2, 1}, {"blk.0.v.weight.lora_b", GGML_TYPE_F16, 2, 4, 1}};
        write_gguf(tmp("a.gguf"), "test", ab, lora);
        auto f32 = [](const GGUFFile & f, const std::string & n) {
            const TensorInfo & t = f.at(n);
            std::vector<float> v((size_t) (t.ne[0] * t.ne[1]));
            if (t.type == GGML_TYPE_F32) memcpy(v.data(), f.data(t), v.size() * 4); else ggml_get_type_traits(t.type)->to_float(f.data(t), v.data(), (int64_t) v.size());
            return v;
        };
        try {
            GGUFFile o, f, a;
            o.open(tmp("m.gguf")); f.open(tmp("m.gguf")); a.open(tmp("a.gguf"));
            const AdapterInfo in = apply_adapter(f, tmp("a.gguf"), 0.5f);
            check(in.matrices == 3 && in.rank == 2, "adapter: three matrices of rank 2");
            check(f.at("blk.0.v.weight").type == GGML_TYPE_Q8_0 && in.grown == 4 * (272 - 144), "adapter: a Q4_K matrix becomes Q8_0");
            const TensorInfo & u = f.at("blk.1.q.weight");
            check(!memcmp(f.data(u), o.data(o.at("blk.1.q.weight")), u.nbytes), "adapter: other matrices keep their bytes");
            for (const char * n : {"blk.0.q.weight", "blk.0.k.weight", "blk.0.v.weight"}) {
                const std::vector<float> w = f32(o, n), g = f32(f, n), A = f32(a, std::string(n) + ".lora_a"), B = f32(a, std::string(n) + ".lora_b");
                bool ok = true;
                for (int64_t r = 0; r < o.at(n).ne[1]; ++r) {
                    std::vector<double> want(256);
                    double big = 0;
                    for (int k = 0; k < 256; ++k) {
                        want[k] = w[r * 256 + k] + 0.5 * 4.0 / 2.0 * ((double) B[r * 2] * A[k] + (double) B[r * 2 + 1] * A[256 + k]);
                        big = std::max(big, std::fabs(want[k]));
                    }
                    const double tol = !strcmp(n, "blk.0.q.weight") ? 1e-5 * big + 1e-12 : big / 127 * 0.5 + big / 2048 + 1e-6 * big + 1e-12;   // half a Q8_0 step, and the step's own rounding to fp16 (2^-11)
                    for (int k = 0; k < 256; ++k) ok &= std::fabs(g[r * 256 + k] - want[k]) <= tol;
                }
                check(ok, std::string("adapter: W + s B A in ") + n);
            }
        } catch (const std::exception & e) { check(false, std::string("adapter: ") + e.what()); }
        try {   // the dense Qwen model: smaller types keep their bytes, B A runs beside them; s B A as in the file
            write_gguf(tmp("mq.gguf"), "qwen35", {{"blk.0.ffn_up.weight", GGML_TYPE_Q4_K, 256, 4, 1}, {"blk.0.attn_q.weight", GGML_TYPE_Q8_0, 256, 4, 1}});
            write_gguf(tmp("aq.gguf"), "qwen35", {{"blk.0.ffn_up.weight.lora_a", GGML_TYPE_F16, 256, 2, 1}, {"blk.0.ffn_up.weight.lora_b", GGML_TYPE_F16, 2, 4, 1},
                                                  {"blk.0.attn_q.weight.lora_a", GGML_TYPE_F16, 256, 2, 1}, {"blk.0.attn_q.weight.lora_b", GGML_TYPE_F16, 2, 4, 1}}, lora);
            GGUFFile f, a, g;
            f.open(tmp("mq.gguf")); a.open(tmp("aq.gguf")); g.open(tmp("mq.gguf"));
            const AdapterInfo in = apply_adapter(f, tmp("aq.gguf"));
            check(in.matrices == 2 && in.beside == 1 && in.grown == 0 && f.low_rank.size() == 1, "adapter: one matrix changed, one beside");
            check(f.at("blk.0.ffn_up.weight").type == GGML_TYPE_Q4_K && !f.at("blk.0.ffn_up.weight").own, "adapter: beside keeps the matrix");
            const auto & terms = f.low_rank.at("blk.0.ffn_up.weight");
            check(terms.size() == 1, "adapter: a single pair beside the matrix");
            const LowRank & l = terms.at(0);
            const std::vector<float> A = f32(a, "blk.0.ffn_up.weight.lora_a"), B = f32(a, "blk.0.ffn_up.weight.lora_b");
            bool ok = l.K == 256 && l.N == 4 && l.r == 2 && l.s == 2.0f;
            for (int j = 0; ok && j < 2; ++j) {
                for (int k = 0; k < 256; ++k) ok &= ggml_fp16_to_fp32(l.A[j * 256 + k]) == A[j * 256 + k];
                for (int n = 0; n < 4; ++n) ok &= ggml_fp16_to_fp32(l.B[j * 4 + n]) == B[n * 2 + j];
            }
            check(ok, "adapter: the pair beside is the file's");
            const AdapterInfo in0 = apply_adapter(g, tmp("aq.gguf"), 1, 1 << 20, 0);
            check(in0.beside == 0 && g.low_rank.empty() && g.at("blk.0.ffn_up.weight").type == GGML_TYPE_Q8_0, "adapter: beside off");
        } catch (const std::exception & e) { check(false, std::string("adapter beside: ") + e.what()); }
        auto refused = [&](const std::vector<T> & t, const char * arch, void (*kv)(gguf_context *), int64_t grow, const std::string & what) {
            write_gguf(tmp("bad.gguf"), arch, t, kv);
            GGUFFile f; f.open(tmp("m.gguf"));
            bool threw = false;
            try { apply_adapter(f, tmp("bad.gguf"), 1, grow); } catch (const std::exception &) { threw = true; }
            check(threw && !f.replaced(), "adapter: refused, " + what);
        };
        refused(ab, "other", lora, 1 << 20, "another architecture");
        refused(ab, "test", nullptr, 1 << 20, "not an adapter");
        refused(ab, "test", lora, 100, "too much growth");
        refused({ab[0]}, "test", lora, 1 << 20, "half a pair");
        refused({ab[0], ab[1], {"blk.9.q.weight.lora_a", GGML_TYPE_F16, 256, 2, 1}, {"blk.9.q.weight.lora_b", GGML_TYPE_F16, 2, 6, 1}}, "test", lora, 1 << 20, "a matrix the model lacks");
        refused({{"blk.0.q.weight.lora_a", GGML_TYPE_F16, 128, 2, 1}, ab[1]}, "test", lora, 1 << 20, "another shape");
    }

    if (argc > 1) {
        const std::string mp = argv[1];
        try {
            GGUFFile f; f.open(mp);
            const ModelConfig mc = load_config(f);
            check(mc.arch == Arch::QWEN35 && mc.qwen.qwen4, mp + ": a qwen4exp config");
            int gaps = 0;
            for (auto & t : f.tensors())
                if (qwen35_is_mat(t, true) && t.name != "token_embd.weight" && t.name != "per_layer_token_embd.weight" && !matrix_kernel_gap(t).empty()) { ++gaps; printf("  %s %s: %s\n", t.name.c_str(), ggml_type_name(t.type), matrix_kernel_gap(t).c_str()); }
            check(gaps == 0, mp + ": every matrix has decode and prefill kernels");
            printf("%s: %zu tensors, %d files, %lld missing (%s)\n", mp.c_str(), f.tensors().size(), f.n_files(), (long long) f.n_missing(),
                   f.missing_files().empty() ? "-" : f.missing_files()[0].c_str());
            if (argc > 2) {
                bool threw = false; std::string why;
                try { resolve_mtp_head(mp, f, mc.qwen, argv[2]); } catch (const std::exception & e) { threw = true; why = e.what(); }
                check(!threw, std::string(argv[2]) + ": matches the model" + (why.empty() ? "" : " (" + why + ")"));
            }
            if (argc > 3) {
                bool threw = false; std::string why;
                try { resolve_mtp_head(mp, f, mc.qwen, argv[3]); } catch (const std::exception & e) { threw = true; why = e.what(); }
                printf("  wrong head: %s\n", why.c_str());
                check(threw, std::string(argv[3]) + ": refused for this model");
            }
        } catch (const std::exception & e) { check(false, mp + ": " + e.what()); }
    }

    if (n_fail) printf("loader: %d of %d checks FAILED (inputs in %s)\n", n_fail, n_ok + n_fail, g_dir.c_str());   // a temp dir: gone with the container
    else printf("loader: %d checks, all passed\n", n_ok);
    return n_fail ? 1 : 0;
}
