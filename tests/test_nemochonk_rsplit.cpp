// CPU unit test for NemoChonk two-card split (G9_RSPLIT=a,b):
//   - parse_nemochonk_rsplit validation
//   - split_nemochonk_config divisibility & halving
//   - merge_nemochonk_argmax tie-breaking and non-finite propagation
//   - slice_nemochonk_tensor for NONE, DIM0, DIM1, SCALAR_HALF, GDP_STEP_DIM1, GDP_CONV1D
#include "nemochonk_config.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace g9;

static int g_pass = 0, g_fail = 0;

static void check(bool cond, const char * name) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        fprintf(stderr, "FAIL: %s\n", name);
    }
}

template <class Fn>
static void check_throws(Fn && fn, const char * name) {
    try {
        fn();
        ++g_fail;
        fprintf(stderr, "FAIL (expected throw): %s\n", name);
    } catch (const std::exception &) {
        ++g_pass;
    }
}

static NemoChonkConfig make_cfg() {
    NemoChonkConfig c;
    c.layers = 4;
    c.nextn = 0;
    c.width = 512;
    c.vocab = 4096;
    c.max_ctx = 8192;
    c.heads = 16;
    c.head_dim = 128;
    c.index_heads = 4;
    c.index_dim = 128;
    c.index_top = 64;
    c.gdp_heads = 8;
    c.experts = 8;
    c.active_experts = 2;
    c.latent = 256;
    c.rms_eps = 1e-6f;
    c.index_eps = 1e-6f;
    c.expert_scale = 1.0f;
    c.kv_heads = {0, 1, 0, 1};
    c.dense_ff = {1024, 0, 0, 0};
    c.expert_ff = {0, 1024, 1024, 1024};
    return c;
}

static void test_parse_rsplit() {
    int a = -1, b = -1;
    check(!parse_nemochonk_rsplit(nullptr, 2, a, b), "parse nullptr -> false");
    check(!parse_nemochonk_rsplit("", 2, a, b), "parse empty -> false");
    check(!parse_nemochonk_rsplit("0", 2, a, b), "parse '0' -> false");
    check(parse_nemochonk_rsplit("0,1", 2, a, b) && a == 0 && b == 1, "parse '0,1'");
    check(parse_nemochonk_rsplit("1,0", 2, a, b) && a == 1 && b == 0, "parse '1,0'");
    check(parse_nemochonk_rsplit("2,3", 4, a, b) && a == 2 && b == 3, "parse '2,3' with 4 devs");
    check_throws([&] { parse_nemochonk_rsplit("0,0", 2, a, b); }, "parse duplicate cards throws");
    check_throws([&] { parse_nemochonk_rsplit("0,2", 2, a, b); }, "parse out-of-range card throws");
    check_throws([&] { parse_nemochonk_rsplit("-1,0", 2, a, b); }, "parse negative card throws");
    check_throws([&] { parse_nemochonk_rsplit("0,1,2", 4, a, b); }, "parse 3 cards throws");
    check_throws([&] { parse_nemochonk_rsplit("0,1x", 2, a, b); }, "parse trailing junk throws");
    check_throws([&] { parse_nemochonk_rsplit("bad", 2, a, b); }, "parse non-numeric throws");
}

static void test_split_config() {
    const auto full = make_cfg();
    const auto half = split_nemochonk_config(full);
    check(half.heads == 8 && half.gdp_heads == 4 && half.vocab == 2048, "split halves heads, gdp_heads, vocab");
    check(half.dense_ff[0] == 512 && half.expert_ff[1] == 512, "split halves dense_ff and expert_ff");
    check(half.width == full.width && half.latent == full.latent && half.experts == full.experts, "split keeps width/latent/experts");
    check(half.conv_channels() == full.conv_channels() / 2, "split halves conv_channels");

    auto odd = full; odd.heads = 15;
    check_throws([&] { (void) split_nemochonk_config(odd); }, "odd heads rejected");
    odd = full; odd.gdp_heads = 7;
    check_throws([&] { (void) split_nemochonk_config(odd); }, "odd gdp_heads rejected");
    odd = full; odd.vocab = 4095;
    check_throws([&] { (void) split_nemochonk_config(odd); }, "odd vocab rejected");
    odd = full; odd.dense_ff[0] = 1023;
    check_throws([&] { (void) split_nemochonk_config(odd); }, "odd dense_ff rejected");
    odd = full; odd.expert_ff[1] = 1023;
    check_throws([&] { (void) split_nemochonk_config(odd); }, "odd expert_ff rejected");
}

static void test_merge_argmax() {
    check(merge_nemochonk_argmax({2.0f, 5}, {1.0f, 2050}) == 5, "argmax rank 0 wins");
    check(merge_nemochonk_argmax({1.0f, 5}, {2.0f, 2050}) == 2050, "argmax rank 1 wins");
    check(merge_nemochonk_argmax({1.5f, 5}, {1.5f, 2050}) == 5, "argmax tie picks lower index (rank 0)");
    check(merge_nemochonk_argmax({1.5f, 2050}, {1.5f, 5}) == 5, "argmax tie picks lower index (reversed)");
    check(merge_nemochonk_argmax({1.0f, -1}, {2.0f, 10}) == -1, "argmax propagates rank 0 error");
    check(merge_nemochonk_argmax({2.0f, 10}, {1.0f, -1}) == -1, "argmax propagates rank 1 error");
    const float nanv = std::numeric_limits<float>::quiet_NaN();
    const float infv = std::numeric_limits<float>::infinity();
    check(merge_nemochonk_argmax({nanv, 5}, {1.0f, 10}) == -1, "argmax rejects NaN");
    check(merge_nemochonk_argmax({1.0f, 5}, {infv, 10}) == -1, "argmax rejects +Inf");
    check(merge_nemochonk_argmax({-infv, 5}, {1.0f, 10}) == -1, "argmax rejects -Inf");
}

static void test_slice_dim1_and_dim0() {
    const auto full = make_cfg();
    // Stacked expert matrix: DIM1 [K=64, N=8, M=3], Q8_0 (2 blocks/row = 68 B/row)
    {
        TensorInfo t;
        t.name = "blk.1.ffn_up_exps.weight";
        t.type = GGML_TYPE_Q8_0;
        t.ne[0] = 64; t.ne[1] = 8; t.ne[2] = 3; t.ne[3] = 1;
        const size_t rb = ggml_row_size(t.type, 64);
        t.nbytes = rb * 8 * 3;
        std::vector<uint8_t> src(t.nbytes);
        for (size_t i = 0; i < src.size(); ++i) src[i] = uint8_t((i * 37 + 11) & 0xff);
        NemoChonkWeight w;
        w.tensor = &t; w.slice = NemoSlice::DIM1; w.full_k = 64; w.full_n = 8;
        std::vector<uint8_t> r0, r1;
        slice_nemochonk_tensor(w, src.data(), 0, full, r0);
        slice_nemochonk_tensor(w, src.data(), 1, full, r1);
        check(r0.size() == t.nbytes / 2 && r1.size() == t.nbytes / 2, "DIM1 stacked size");
        bool ok = true;
        for (int m = 0; m < 3; ++m) {
            ok &= std::memcmp(r0.data() + m * 4 * rb, src.data() + (m * 8 + 0) * rb, 4 * rb) == 0;
            ok &= std::memcmp(r1.data() + m * 4 * rb, src.data() + (m * 8 + 4) * rb, 4 * rb) == 0;
        }
        check(ok, "DIM1 stacked expert halves match exact GGUF bytes");
    }
    // Stacked expert matrix: DIM0 [K=512, N=6, M=2], Q4_K (2 superblocks/row = 288 B/row)
    {
        TensorInfo t;
        t.name = "blk.1.ffn_down_exps.weight";
        t.type = GGML_TYPE_Q4_K;
        t.ne[0] = 512; t.ne[1] = 6; t.ne[2] = 2; t.ne[3] = 1;
        const size_t full_rb = ggml_row_size(t.type, 512);
        const size_t half_rb = ggml_row_size(t.type, 256);
        t.nbytes = full_rb * 6 * 2;
        std::vector<uint8_t> src(t.nbytes);
        for (size_t i = 0; i < src.size(); ++i) src[i] = uint8_t((i * 53 + 7) & 0xff);
        NemoChonkWeight w;
        w.tensor = &t; w.slice = NemoSlice::DIM0; w.full_k = 512; w.full_n = 6;
        std::vector<uint8_t> r0, r1;
        slice_nemochonk_tensor(w, src.data(), 0, full, r0);
        slice_nemochonk_tensor(w, src.data(), 1, full, r1);
        check(r0.size() == t.nbytes / 2 && r1.size() == t.nbytes / 2, "DIM0 stacked Q4_K size");
        bool ok = true;
        for (int row = 0; row < 12; ++row) {
            ok &= std::memcmp(r0.data() + row * half_rb, src.data() + row * full_rb, half_rb) == 0;
            ok &= std::memcmp(r1.data() + row * half_rb, src.data() + row * full_rb + half_rb, half_rb) == 0;
        }
        check(ok, "DIM0 stacked Q4_K row halves match exact GGUF bytes");
    }
}

static void test_slice_gdp_and_conv1d() {
    const auto full = make_cfg(); // gdp_heads = 8 -> h_loc = 4
    // GDP_STEP_DIM1: ssm_beta [K=32, N=3*8=24], F32
    {
        TensorInfo t;
        t.name = "blk.0.ssm_beta.weight";
        t.type = GGML_TYPE_F32;
        t.ne[0] = 32; t.ne[1] = 24; t.ne[2] = 1; t.ne[3] = 1;
        const size_t rb = 32 * sizeof(float);
        t.nbytes = 24 * rb;
        std::vector<float> src(24 * 32);
        for (int r = 0; r < 24; ++r)
            for (int c = 0; c < 32; ++c) src[r * 32 + c] = float(r * 100 + c);
        NemoChonkWeight w;
        w.tensor = &t; w.slice = NemoSlice::GDP_STEP_DIM1; w.full_k = 32; w.full_n = 24;
        std::vector<uint8_t> r0, r1;
        slice_nemochonk_tensor(w, reinterpret_cast<const uint8_t *>(src.data()), 0, full, r0);
        slice_nemochonk_tensor(w, reinterpret_cast<const uint8_t *>(src.data()), 1, full, r1);
        check(r0.size() == 12 * rb && r1.size() == 12 * rb, "GDP_STEP_DIM1 size");
        const float * f0 = reinterpret_cast<const float *>(r0.data());
        const float * f1 = reinterpret_cast<const float *>(r1.data());
        bool ok = true;
        for (int s = 0; s < 3; ++s) {
            for (int h = 0; h < 4; ++h) {
                ok &= f0[(s * 4 + h) * 32] == float((s * 8 + h) * 100);
                ok &= f1[(s * 4 + h) * 32] == float((s * 8 + 4 + h) * 100);
            }
        }
        check(ok, "GDP_STEP_DIM1 preserves [step=3, head_loc=4] layout");
    }
    // GDP_CONV1D: ssm_conv1d [4, conv_channels], F32
    {
        const int conv = full.conv_channels(); // 8 * (4*128 + 3*64) = 5632
        TensorInfo t;
        t.name = "blk.0.ssm_conv1d.weight";
        t.type = GGML_TYPE_F32;
        t.ne[0] = 4; t.ne[1] = conv; t.ne[2] = 1; t.ne[3] = 1;
        t.nbytes = size_t(conv) * 4 * sizeof(float);
        std::vector<float> src(size_t(conv) * 4);
        for (int ch = 0; ch < conv; ++ch)
            for (int k = 0; k < 4; ++k) src[ch * 4 + k] = float(ch * 10 + k);
        NemoChonkWeight w;
        w.tensor = &t; w.slice = NemoSlice::GDP_CONV1D; w.full_k = 4; w.full_n = conv;
        std::vector<uint8_t> r0, r1;
        slice_nemochonk_tensor(w, reinterpret_cast<const uint8_t *>(src.data()), 0, full, r0);
        slice_nemochonk_tensor(w, reinterpret_cast<const uint8_t *>(src.data()), 1, full, r1);
        check(r0.size() == t.nbytes / 2 && r1.size() == t.nbytes / 2, "GDP_CONV1D size");
        const float * f0 = reinterpret_cast<const float *>(r0.data());
        const float * f1 = reinterpret_cast<const float *>(r1.data());
        const int qk = full.gdp_heads * 128, vv = full.gdp_heads * 64;
        const int secs[7] = {qk, qk, qk, qk, vv, vv, vv};
        int src_off = 0, dst_off = 0;
        bool ok = true;
        for (int sec : secs) {
            const int half = sec / 2;
            for (int i = 0; i < half; ++i) {
                for (int k = 0; k < 4; ++k) {
                    ok &= f0[(dst_off + i) * 4 + k] == float((src_off + i) * 10 + k);
                    ok &= f1[(dst_off + i) * 4 + k] == float((src_off + half + i) * 10 + k);
                }
            }
            src_off += sec;
            dst_off += half;
        }
        check(ok, "GDP_CONV1D slices all 7 Q/K0..2/V0..2 sections cleanly");
    }
    // SCALAR_HALF: ssm_norm [h*64] F16
    {
        TensorInfo t;
        t.name = "blk.0.ssm_norm.weight";
        t.type = GGML_TYPE_F16;
        t.ne[0] = 512; t.ne[1] = 1; t.ne[2] = 1; t.ne[3] = 1;
        t.nbytes = 512 * 2;
        std::vector<uint16_t> src(512);
        for (int i = 0; i < 512; ++i) src[i] = uint16_t(i + 100);
        NemoChonkWeight w;
        w.tensor = &t; w.slice = NemoSlice::SCALAR_HALF; w.full_k = 512; w.full_n = 1;
        std::vector<uint8_t> r0, r1;
        slice_nemochonk_tensor(w, reinterpret_cast<const uint8_t *>(src.data()), 0, full, r0);
        slice_nemochonk_tensor(w, reinterpret_cast<const uint8_t *>(src.data()), 1, full, r1);
        check(r0.size() == 256 * 2 && r1.size() == 256 * 2, "SCALAR_HALF F16 size");
        check(std::memcmp(r0.data(), src.data(), 256 * 2) == 0 &&
              std::memcmp(r1.data(), src.data() + 256, 256 * 2) == 0, "SCALAR_HALF F16 halves match");
    }
}

int main() {
    test_parse_rsplit();
    test_split_config();
    test_merge_argmax();
    test_slice_dim1_and_dim0();
    test_slice_gdp_and_conv1d();
    printf("test_nemochonk_rsplit: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
