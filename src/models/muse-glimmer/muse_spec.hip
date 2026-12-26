// The verified k_dm_attn and norm_rope have internal linkage. Build the
// existing implementation once in this TU so both consumers use those kernels.
#include "../qwen4-35b-a3b/dflash2.hip"
#include "muse_spec.h"
#include <numeric>

namespace g9 {
namespace muse_spec {
constexpr int D = 6656, G = D / 16;
__global__ void rms(const float *x, const float *w, float *y) {
    int j = threadIdx.x;
    size_t off = blockIdx.x * D;
    float s = 0;
    for (int i = j; i < D; i += 64)
        s += x[off + i] * x[off + i];
    s = rsqrtf(wsum(s) / D + 1e-5f);
    for (int i = j; i < D; i += 64)
        y[off + i] = s * x[off + i] * w[i];
}
__global__ void convolve(const float *x, const float *d, const float *b, float *y, int side) {
    int r = blockIdx.x;
    d += (r * 4 + side * 2) * G;
    b += side * 2 * D;
    for (int i = threadIdx.x; i < D; i += 256) {
        int j = r * D + i;
        float a = (d[i / 16] + b[i]) * x[j];
        if (r)
            a += (d[G + i / 16] + b[D + i]) * x[j - D];
        y[j] = side ? y[j] + a : a;
    }
}
__global__ void rotate(float *x, const float *w, int pos, float scale) {
    auto h = x + (blockIdx.y * gridDim.x + blockIdx.x) * 128;
    auto p = norm_rope(h, w, 1e-5f, 500000.f, pos + blockIdx.y);
    h[threadIdx.x] = p.x * scale;
    h[threadIdx.x + 64] = p.y * scale;
}
__global__ void store(float *ring, const float *k, const float *v, int layer, int pos) {
    int r = blockIdx.y, h = blockIdx.x;
    int src = (r * 8 + h) * 128 + threadIdx.x;
    size_t dst = (((layer * 8 + h) * 2) * 2048 + (pos + r) % 2048) * 128 + threadIdx.x;
    ring[dst] = k[src];
    ring[dst + 2048 * 128] = v[src];
}
__global__ void glu(float *x, const float *y) {
    int i = blockIdx.x * 256 + threadIdx.x;
    float a = x[i];
    x[i] = a / (1 + expf(-a)) * y[i];
}
} // namespace muse_spec
MuseDraft::MuseDraft(const std::string &path, hipStream_t stream, bool fast) : st(stream), mm(st) {
    mm.set_speculative_packed(fast);
    mm.set_packed_generation(fast);
    const char * compact_env = getenv("G9_MUSE_SPEC_COMPACT_DRAFT");
    compact = fast && compact_env && !strcmp(compact_env, "1");
    file.open(path);
    auto &f = file;
    auto check = [](bool ok) {
        if (!ok)
            throw std::runtime_error("Muse DFlash-2: unexpected sidecar metadata");
    };
    check(f.arch() == "dflash" && f.tensors().size() == 81 && f.get_int(".block_count") == 5 &&
          f.get_int(".block_size") == T && f.get_int(".embedding_length") == E &&
          f.get_int(".feed_forward_length") == F && f.get_int(".attention.head_count") == 32 &&
          f.get_int(".attention.head_count_kv") == 8 && f.get_int(".attention.key_length") == 128 &&
          f.get_int(".attention.value_length") == 128 && f.get_int(".attention.sliding_window") == W &&
          !f.get_int(".attention.causal") && f.get_int(".selector_rank") == 256 &&
          f.get_int(".selector_top_k") == 16 && f.get_int(".conv_kernel_size") == 2 &&
          f.get_int(".conv_group_size") == 16 &&
          f.get_int_arr(".target_layers") == std::vector<int64_t>{2, 14, 26, 38, 50} &&
          f.get_int("tokenizer.ggml.mask_token_id") == 201818 && f.get_f(".rope.freq_base") == 500000 &&
          float(f.get_f(".attention.layer_norm_rms_epsilon")) == 1e-5f);
    auto aux = f.at("selector_hidden.weight").type;
    check(aux == GGML_TYPE_BF16 || aux == GGML_TYPE_Q4_K);
    auto tensor = [&](std::string name, int cols, int rows, ggml_type type = GGML_TYPE_Q4_K, int planes = 1) {
        auto &t = f.at(name);
        const bool mixed = aux == GGML_TYPE_Q4_K && t.type == GGML_TYPE_Q6_K &&
                           (name.find(".attn_v.weight") != std::string::npos ||
                            name.find(".ffn_down.weight") != std::string::npos);
        if ((t.type != type && !mixed) || t.ne[0] != cols || t.ne[1] != rows || t.ne[2] != planes || t.ne[3] != 1)
            throw std::runtime_error("Muse DFlash-2 shape/type: " + name);
    };
    tensor("fc.weight", 5 * E, E);
    for (auto name : {"enc.output_norm.weight", "output_norm.weight"})
        tensor(name, E, 1, GGML_TYPE_F32);
    tensor("selector_hidden.weight", E, 256, aux);
    for (auto name : {"selector_predecessor.weight", "selector_successor.weight"})
        tensor(name, 256, V, aux);
    for (int l = 0; l < 5; l++) {
        for (auto sub : {"attn", "ffn"}) {
            std::string p = B(l, sub);
            tensor(p + "_norm.weight", E, 1, GGML_TYPE_F32);
            tensor(p + "_conv_base", E, 2, GGML_TYPE_F32, 2);
            tensor(p + "_conv_proj.weight", E, E / 4, aux);
        }
        tensor(B(l, "attn_q.weight"), E, 4096);
        tensor(B(l, "attn_k.weight"), E, 1024);
        tensor(B(l, "attn_v.weight"), E, 1024);
        tensor(B(l, "attn_output.weight"), 4096, E);
        for (auto n : {"attn_q_norm.weight", "attn_k_norm.weight"})
            tensor(B(l, n), 128, 1, GGML_TYPE_F32);
        tensor(B(l, "ffn_gate.weight"), E, F);
        tensor(B(l, "ffn_up.weight"), E, F);
        tensor(B(l, "ffn_down.weight"), F, E);
    }
    weights.load(
        f, [](const TensorInfo &t) { return t.type != GGML_TYPE_F32; },
        [](const TensorInfo &t) {
            return t.name == "selector_predecessor.weight" || t.name == "selector_successor.weight";
        },
        false);
    state.ring.alloc(DflashMuse::ring_bytes());
    logits.alloc(T * V * 4);
}
void MuseDraft::project(const std::string &name, float *in, float *out, int rows) {
    auto &m = weights.mat(name);
    mm.run(m, in, m.L.K, out, m.L.N, rows);
}
void MuseDraft::project_group(const DevMat * const * matrices, float * const * outputs, int n,
                              float * input, int rows) {
    if (mm.packed_generation() && mm.try_packed(matrices, n, input, matrices[0]->L.K, outputs, rows))
        return;
    for (int i = 0; i < n; ++i)
        mm.run(*matrices[i], input, matrices[i]->L.K, outputs[i], matrices[i]->L.N, rows);
}

void MuseDraft::capture(int layer, const float *hidden, int rows) {
    if (layer < 2 || (layer - 2) % 12 || layer > 50)
        return;
    int i = (layer - 2) / 12;
    if (!i) {
        if (staged || rows <= 0)
            throw std::logic_error("unfinished Muse tap batch");
        staged = rows;
        captured = 0;
    }
    if (i != captured++ || rows != staged)
        throw std::logic_error("Muse taps out of order");
    int n = std::min(rows, W);
    auto grow = [n](DevBuf &b, int width) {
        size_t bytes = size_t(std::max(n, T)) * width * 4;
        if (b.n < bytes)
            b.alloc(bytes);
    };
    if (!i) {
        grow(taps, E * 5);
        grow(x, E);
        grow(norm, E);
        grow(k, 1024);
        grow(v, 1024);
        grow(inter, E);
        grow(dyn, E / 4);
        grow(q, 4096);
        grow(o, E);
        grow(gate, F);
        grow(up, F);
    }
    G9_CK(hipMemcpy2DAsync(taps.as<float>() + i * E, 5 * E * 4, hidden + size_t(rows - n) * E, E * 4, E * 4, n,
                           hipMemcpyDeviceToDevice, st));
}
void MuseDraft::muse_rewind(int pos) {
    if (captured != 5 || pos < state.hi || pos > state.hi + staged || staged > T)
        throw std::logic_error("Muse draft rewind outside tentative taps");
    staged = pos - state.hi;
}
void MuseDraft::feed(int pos) {
    if (pos != state.hi || captured != 5 || staged < 1)
        throw std::logic_error("Muse draft feed gap");
    int n = std::min(staged, W), first = pos + staged - n;
    mm.begin();
    project("fc.weight", taps.as<float>(), x.as<float>(), n);
    muse_spec::rms<<<n, 64, 0, st>>>(x.as<float>(), weights.vec("enc.output_norm.weight"), norm.as<float>());
    state.ring_busy = true;
    for (int l = 0; l < 5; l++) {
        const DevMat * kv[] = {&weights.mat(B(l, "attn_k.weight")), &weights.mat(B(l, "attn_v.weight"))};
        float * kv_out[] = {k.as<float>(), v.as<float>()};
        project_group(kv, kv_out, 2, norm.as<float>(), n);
        muse_spec::rotate<<<dim3(8, n), 64, 0, st>>>(k.as<float>(), weights.vec(B(l, "attn_k_norm.weight")), first,
                                                     1);
        muse_spec::store<<<dim3(8, n), 128, 0, st>>>(state.ring.as<float>(), k.as<float>(), v.as<float>(), l,
                                                     first);
    }
    G9_CK(hipGetLastError());
    G9_CK(hipStreamSynchronize(st));
    state.ring_busy = false;
    state.hi = state.cap = pos + staged;
    state.lo = std::max(0, state.hi - W);
    staged = 0;
}
std::vector<int32_t> MuseDraft::propose(int anchor, int pos, int count, const GGUFFile &target,
                                        const TensorInfo &emb, const DevMat &head) {
    if (pos != state.hi || staged || pos < 1 || count < 1 || count >= T || anchor < 0 || anchor >= V)
        throw std::logic_error("Muse draft position or width");
    const int active = compact ? count + 1 : T;
    std::vector<float> input(active * E);
    embed_row(target, emb, anchor, input.data());
    embed_row(target, emb, 201818, input.data() + E);
    for (int i = 2; i < active; i++)
        std::copy_n(input.data() + E, E, input.data() + i * E);
    auto X = x.as<float>(), N = norm.as<float>(), A = inter.as<float>(), D = dyn.as<float>(), O = o.as<float>(),
         Q = q.as<float>(), K = k.as<float>(), L = v.as<float>();
    G9_CK(hipMemcpyAsync(X, input.data(), active * E * 4, hipMemcpyHostToDevice, st));
    mm.begin();
    state.ring_busy = true;
    for (int l = 0; l < 5; l++) {
        auto mix = [&](const char *name, int side) {
            auto p = B(l, name);
            if (!side) {
                muse_spec::rms<<<active, 64, 0, st>>>(X, weights.vec(p + "_norm.weight"), N);
                project(p + "_conv_proj.weight", N, D, active);
            }
            muse_spec::convolve<<<active, 256, 0, st>>>(side ? O : N, D, weights.vec(p + "_conv_base"), side ? X : A,
                                                   side);
        };
        mix("attn", 0);
        const DevMat * qkv[] = {&weights.mat(B(l, "attn_q.weight")), &weights.mat(B(l, "attn_k.weight")),
                               &weights.mat(B(l, "attn_v.weight"))};
        float * qkv_out[] = {Q, K, L};
        project_group(qkv, qkv_out, 3, A, active);
        muse_spec::rotate<<<dim3(32, active), 64, 0, st>>>(Q, weights.vec(B(l, "attn_q_norm.weight")), pos,
                                                      1.f / sqrtf(128.f));
        muse_spec::rotate<<<dim3(8, active), 64, 0, st>>>(K, weights.vec(B(l, "attn_k_norm.weight")), pos, 1);
        if (compact)
            k_dm_attn<true><<<active * 32, 32, 0, st>>>(Q, K, L, state.ring.as<float>(), N, state.lo, state.hi, pos, l, active);
        else
            k_dm_attn<><<<T * 32, 32, 0, st>>>(Q, K, L, state.ring.as<float>(), N, state.lo, state.hi, pos, l);
        project(B(l, "attn_output.weight"), N, O, active);
        mix("attn", 1);
        mix("ffn", 0);
        const DevMat * ff[] = {&weights.mat(B(l, "ffn_gate.weight")), &weights.mat(B(l, "ffn_up.weight"))};
        float * ff_out[] = {gate.as<float>(), up.as<float>()};
        project_group(ff, ff_out, 2, A, active);
        muse_spec::glu<<<active * F / 256, 256, 0, st>>>(gate.as<float>(), up.as<float>());
        project(B(l, "ffn_down.weight"), gate.as<float>(), O, active);
        mix("ffn", 1);
    }
    muse_spec::rms<<<active, 64, 0, st>>>(X, weights.vec("output_norm.weight"), N);
    // Row zero is the anchor. The selector walks the top-16 candidates
    // for each mask row, conditioned on the preceding selected token.
    project("selector_hidden.weight", N + E, D, count);
    mm.run(head, N + E, E, logits.as<float>(), V, count);
    G9_CK(hipGetLastError());
    std::vector<float> gates(count * 256), scores(count * V);
    G9_CK(hipMemcpyAsync(gates.data(), D, gates.size() * 4, hipMemcpyDeviceToHost, st));
    G9_CK(hipMemcpyAsync(scores.data(), logits.p, scores.size() * 4, hipMemcpyDeviceToHost, st));
    G9_CK(hipStreamSynchronize(st));
    state.ring_busy = false;
    std::vector<int32_t> result;
    auto &pr = file.at("selector_predecessor.weight"), &su = file.at("selector_successor.weight");
    auto read = [&](const TensorInfo &t, int id, float *out) {
        ggml_get_type_traits(t.type)->to_float(file.data(t) + id * t.row_bytes(), out, 256);
    };
    std::vector<int> ids(V);
    std::iota(ids.begin(), ids.end(), 0);
    for (int i = 0; i < count; i++) {
        auto row = scores.data() + i * V;
        for (int j = 0; j < V; j++)
            if (!std::isfinite(row[j]))
                throw std::runtime_error("nonfinite draft logit");
        std::partial_sort(ids.begin(), ids.begin() + 16, ids.end(),
                          [&](int a, int b) { return row[a] == row[b] ? a < b : row[a] > row[b]; });
        float p[256], s[256];
        read(pr, anchor, p);
        for (int j = 0; j < 256; j++)
            p[j] *= gates[i * 256 + j];
        float best = -INFINITY;
        for (int j = 0; j < 16; j++) {
            int id = ids[j];
            read(su, id, s);
            float sc = row[id] + std::inner_product(p, p + 256, s, 0.f);
            if (!std::isfinite(sc))
                throw std::runtime_error("nonfinite draft selector");
            if (sc > best) {
                best = sc;
                anchor = id;
            }
        }
        result.push_back(anchor);
    }
    return result;
}

MuseUndo::MuseUndo(MuseKvCache &c, hipStream_t stream, int pos, int n, DevBuf * reusable)
    : cache(c), st(stream), start(pos), rows(n), shadow(reusable ? *reusable : local_shadow) {
    if (n < 1 || n > 16 || pos < 0 || pos > c.capacity - n || c.poisoned || c.phys_hw > pos ||
        !std::all_of(c.filled.begin(), c.filled.end(), [&](int h) { return h == pos; }))
        throw std::logic_error("Muse verification frontier");
    {
        if (c.bounded && n > c.ring_rows)
            throw std::logic_error("Muse verification exceeds ring");
        const size_t bytes = size_t(n) * c.layers * (c.k_row_bytes + c.v_row_bytes);
        if (shadow.n < bytes) shadow.alloc(bytes);
        transfer(false, 0);
    }
}
void MuseUndo::transfer(bool restore, int keep) {
    auto &c = cache;
    auto p = shadow.as<char>();
    for (int l = 0; l < c.layers; l++) {
        int depth = c.bounded && c.swa[l] ? c.ring_rows : c.capacity;
        auto copy = [&](void *plane, size_t stride) {
            for (int j = keep; j < rows;) {
                int slot = (start + j) % depth;
                int n = std::min(rows - j, depth - slot);
                auto live = static_cast<char *>(plane) + slot * stride;
                auto saved = p + j * stride;
                G9_CK(hipMemcpyAsync(restore ? live : saved, restore ? saved : live, n * stride,
                                     hipMemcpyDeviceToDevice, st));
                j += n;
            }
            p += rows * stride;
        };
        // Quantized planes store contiguous codes followed by separate scales.
        auto plane = [&](void *base, MuseKvKind kind) {
            if (kind == MuseKvKind::f16)
                copy(base, c.kv_dim * 2);
            else {
                copy(base, c.kv_dim);
                copy(static_cast<char *>(base) + size_t(depth) * c.kv_dim, c.kv_dim / 32 * 2);
            }
        };
        plane(c.k[l], c.kinds.k);
        plane(c.v[l], c.kinds.v);
    }
    G9_CK(hipStreamSynchronize(st));
}
void MuseUndo::commit(int keep) {
    auto &c = cache;
    if (keep < 0 || keep > rows || c.poisoned ||
        !std::all_of(c.filled.begin(), c.filled.end(), [&](int h) { return h == start + rows; }) ||
        std::any_of(c.in_flight.begin(), c.in_flight.end(), [](char x) { return x != 0; }))
        throw std::logic_error("incomplete Muse verification");
    if (keep == rows)
        return;
    if (shadow.p)
        transfer(true, keep);
    if (c.bounded)
        c.phys_hw = start + keep;
    std::fill(c.filled.begin(), c.filled.end(), start + keep);
}
} // namespace g9
