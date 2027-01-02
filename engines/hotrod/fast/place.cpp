// Weights::load of the engine's core, taking its place at link time: one expert's gate, up and down lie together, so that reading an expert
// needs one or two address lookups instead of three to six (G9_EXPERT_PLACE=0: each matrix apart, as before).
#include "model.h"
#include "repack.h"
#include "gemm.h"
#include "place.h"
#include <cstdlib>
#include <map>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>

namespace g9 {

static std::map<const uint8_t*,size_t> slots_;
size_t expert_slot(const uint8_t*w){auto i=slots_.find(w);return i==slots_.end()?0:i->second;}
static size_t extra_=0;
size_t expert_extra(){return extra_;}   // bytes the new layout adds to the weights
static size_t align256(size_t n) { return (n + 255) & ~(size_t) 255; }

V4Layout weight_layout(const TensorInfo & t) {
    V4Layout L = pick_layout(t.type, t.ne[0], t.ne[1], t.ne[2] * t.ne[3]);
    // GDN alpha / beta: raw bf16 / fp32 rows for the fused k_gdn_head (qwen35.hip; gdn_ab_raw in repack.h)
    const ggml_type raw = gdn_ab_raw(t.type, t.name, t.ne[1], t.ne[2] * t.ne[3]);
    if (raw != GGML_TYPE_COUNT) L = row_layout(raw, t.ne[0], t.ne[1], 1);
    return L;
}

void Weights::load(const GGUFFile & f, const std::function<bool(const TensorInfo &)> & is_mat,
                   const std::function<bool(const TensorInfo &)> & skip, bool verbose,
                   const std::function<TensorSlice(const TensorInfo &)> & slice, int part, const std::set<std::string> & r11,
                   const std::function<V4Layout(const TensorInfo &)> & layout_fn) {
    auto t0 = std::chrono::steady_clock::now();
    struct Item { const TensorInfo * t; bool mat; V4Layout L; size_t off, bytes; bool deq = false; TensorSlice cut; TensorInfo sh; };
    std::vector<Item> items;
    size_t total = 0, stage = 0, repacked = 0;
    for (auto & t : f.tensors()) {
        if (skip(t)) continue;
        Item it{&t, is_mat(t), {}, 0, 0};
        it.sh = t;
        if (slice) it.cut = slice(t);
        if (it.cut.dim >= 0) {
            const int d = it.cut.dim;
            const int64_t C = it.cut.chunk, blk = ggml_blck_size(t.type);
            if (d > 1 || C < 2 || C % 2 || t.ne[d] % C || (d == 0 && (C / 2) % blk))
                throw std::runtime_error("weights: cannot halve " + t.name);
            it.sh.ne[d] = t.ne[d] / 2;
        }
        {
        const TensorInfo & t = it.sh;
        if (it.mat) {
            it.L = layout_fn ? layout_fn(t) : weight_layout(t);
            if (!layout_fn && it.cut.dim == 1 && it.cut.full && t.ne[1] > 64) {   // the layout goes by the row count: the whole matrix's
                const V4Layout F = weight_layout(*it.t);
                const int64_t nm = t.ne[2] * t.ne[3];
                it.L = F.r4 ? row4_layout(t.type, t.ne[0], t.ne[1], nm) : F.row ? row_layout(t.type, t.ne[0], t.ne[1], nm) : v4_layout(t.type, t.ne[0], t.ne[1], nm);
            }
            if (it.cut.dim == 1 && it.cut.same) it.L.cut = 2;
            // fp32 rows of a GDN alpha / beta of another type (Q4_K, ...): dequantised by ggml at load (gdn_ab_raw)
            const ggml_type raw = gdn_ab_raw(t.type, t.name, t.ne[1], t.ne[2] * t.ne[3]);
            it.deq = raw != GGML_TYPE_COUNT && raw != t.type;
            it.bytes = it.L.bytes;
            if (!r11.empty() && r11.count(t.name)) {
                it.L.r11 = true;
                repacked += it.bytes;
            }
        } else {
            it.bytes = (size_t) t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3] * 4;
        }
        }
        it.off = total;
        total += align256(it.bytes) + 256;   // slack: kernels may read a full superblock past a partial one
        stage = std::max(stage, it.bytes);
        items.push_back(it);
    }
    constexpr size_t PAGE=size_t(2)<<20;
    struct Trio{int k[3]={-1,-1,-1};size_t at[3]={},slot=0,off=0,bytes=0;};std::vector<Trio> trios;std::vector<char> placed(items.size());
    static const int place=getenv("G9_EXPERT_PLACE")?atoi(getenv("G9_EXPERT_PLACE")):19;   // 0: as before; 1: 2 MB pages (slower); 2 and up: no gap, plus (n-2) x 256 bytes between experts
    if(place&&!slice){
        std::map<std::string,Trio> m;const char*end[3]={"ffn_gate_exps.weight","ffn_up_exps.weight","ffn_down_exps.weight"};
        for(size_t i=0;i<items.size();++i)if(items[i].mat&&items[i].L.r11)for(int j=0;j<3;++j){const std::string&n=items[i].t->name;const size_t p=n.find(end[j]);if(p!=n.npos)m[n.substr(0,p)].k[j]=(int)i;}
        for(auto&x:m){Trio&t=x.second;if(t.k[0]<0||t.k[1]<0||t.k[2]<0)continue;size_t s=0;const int64_t ne=items[t.k[0]].L.n_mat;bool ok=true;
            for(int j=0;j<3;++j){const V4Layout&L=items[t.k[j]].L;ok&=L.n_mat==ne&&!L.row&&L.mat_bytes%256==0;t.at[j]=s;s+=L.mat_bytes;}
            if(!ok)continue;
            t.slot=place>1?s+(size_t)(place-2)*256:s<=PAGE?PAGE:s;t.bytes=t.slot*ne;for(int k:t.k)placed[k]=1;trios.push_back(t);stage=std::max(stage,t.bytes);}
        const size_t before=total;total=0;for(size_t i=0;i<items.size();++i)if(!placed[i]){items[i].off=total;total+=align256(items[i].bytes)+256;}
        for(auto&t:trios){total=(total+PAGE-1)/PAGE*PAGE;t.off=total;total+=t.bytes;
            for(int j=0;j<3;++j){auto&it=items[t.k[j]];it.off=t.off+t.at[j];it.L.mat_bytes=t.slot;it.L.bytes=t.bytes;}}
        if(trios.empty())total=before;else{total+=PAGE+256;extra_=total-before;}}
    arena_.alloc(total);
    uint8_t*const base=arena_.as<uint8_t>()+(trios.empty()?0:(PAGE-(uintptr_t)arena_.as<uint8_t>()%PAGE)%PAGE);
    void * host = nullptr;
    G9_CK(hipHostMalloc(&host, stage));
    uint8_t * h = (uint8_t *) host;
    std::vector<uint8_t> cutbuf;
    for(auto&x:trios){
        for(int j=0;j<3;++j){auto&it=items[x.k[j]];v4_pack(it.L,f.data(*it.t),h+x.at[j]);uint8_t*d=base+it.off;mats_[it.t->name]=DevMat{it.L,d};slots_[d]=x.slot;}
        G9_CK(hipMemcpy(base+x.off,h,x.bytes,hipMemcpyHostToDevice));}
    if(!trios.empty())fprintf(stderr,"qwen4: experts of %zu layers lie one behind the other, %zu at 2 MB each\n",trios.size(),(size_t)std::count_if(trios.begin(),trios.end(),[](const Trio&t){return t.slot==PAGE;}));
    for (auto & it : items) {
        if(placed[&it-items.data()])continue;
        const TensorInfo & t = it.sh;
        const uint8_t * src = f.data(*it.t);
        if (it.cut.dim >= 0) {   // the kept half, in the file's own type
            const TensorInfo & full = *it.t;
            const size_t rb = ggml_row_size(full.type, full.ne[0]), orb = ggml_row_size(t.type, t.ne[0]);
            const int64_t nmat = full.ne[2] * full.ne[3], half = it.cut.chunk / 2;
            cutbuf.resize(orb * (size_t) (t.ne[1] * nmat));
            uint8_t * o = cutbuf.data();
            for (int64_t m = 0; m < nmat; ++m) {
                const uint8_t * mp = src + (size_t) (m * full.ne[1]) * rb;
                if (it.cut.dim == 1) {
                    for (int64_t c0 = 0; c0 < full.ne[1]; c0 += it.cut.chunk, o += (size_t) half * rb)
                        memcpy(o, mp + (size_t) (c0 + part * half) * rb, (size_t) half * rb);
                } else {
                    const size_t hb = ggml_row_size(full.type, half);
                    for (int64_t r = 0; r < full.ne[1]; ++r)
                        for (int64_t c0 = 0; c0 < full.ne[0]; c0 += it.cut.chunk, o += hb)
                            memcpy(o, mp + (size_t) r * rb + ggml_row_size(full.type, c0 + part * half), hb);
                }
            }
            src = cutbuf.data();
        }
        if (it.mat) {
            if (it.deq) ggml_get_type_traits(t.type)->to_float(src, (float *) h, t.ne[0] * t.ne[1]);
            else v4_pack(it.L, src, h);
        } else {
            const int64_t n = t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3];
            if (t.type == GGML_TYPE_F32) memcpy(h, src, n * 4);
            else {
                const auto * tr = ggml_get_type_traits(t.type);
                if (!tr->to_float) throw std::runtime_error("weights: cannot convert " + t.name);
                tr->to_float(src, (float *) h, n);
            }
        }
        uint8_t * d = base + it.off;
        G9_CK(hipMemcpy(d, h, it.bytes, hipMemcpyHostToDevice));
        if (it.mat) mats_[t.name] = DevMat{it.L, d};
        else vecs_[t.name] = (const float *) d;
    }
    G9_CK(hipHostFree(host));
    if (repacked) fprintf(stderr, "qwen4: G9_R11_PACK=1 active (%zu repacked bytes)\n", repacked);
    if (verbose) {
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "weights: %zu matrices + %zu arrays, %.2f GB on the device, %.1f s\n", mats_.size(), vecs_.size(), total / 1e9, s);
    }
}

void Weights::add_row_view(const std::string & src, const std::string & name, int64_t r0, int64_t n) {
    const DevMat & m = mat(src);
    if (m.L.n_mat != 1 || r0 < 0 || n < 1 || r0 + n > m.L.N) throw std::runtime_error("weights: bad row view " + name + " of " + src);
    DevMat v = m;
    v.L.N = n;
    if (m.L.row) {
        v.d = m.d + (size_t) r0 * m.L.row_bytes;
        v.L.mat_bytes = (size_t) n * m.L.row_bytes;
    } else {
        if (r0 % 64) throw std::runtime_error("weights: row view " + name + " not on a 64-row group");
        v.d = m.d + (size_t) (r0 / 64) * m.L.rg_bytes;
        v.L.n_rg = (n + 63) / 64;
        v.L.mat_bytes = (size_t) v.L.n_rg * m.L.rg_bytes;
    }
    v.L.bytes = v.L.mat_bytes;
    mats_[name] = v;
}

const DevMat * Weights::find_mat(const std::string & n) const { auto it = mats_.find(n); return it == mats_.end() ? nullptr : &it->second; }
const float * Weights::find_vec(const std::string & n) const { auto it = vecs_.find(n); return it == vecs_.end() ? nullptr : it->second; }

const DevMat & Weights::mat(const std::string & n) const {
    const DevMat * m = find_mat(n);
    if (!m) throw std::runtime_error("weights: missing matrix " + n);
    return *m;
}

const float * Weights::vec(const std::string & n) const {
    const float * v = find_vec(n);
    if (!v) throw std::runtime_error("weights: missing array " + n);
    return v;
}

std::string matrix_kernel_gap(const TensorInfo & t) {
    const int64_t n_mat = t.ne[2] * t.ne[3];
    const std::string ty = ggml_type_name(t.type);
    if (!v4_supported(t.type)) return "no kernel for " + ty + " matrices";
    if (n_mat > 1) return ggml_blck_size(t.type) > 1 ? "" : "no grouped expert kernel for " + ty + " experts";
    if (t.name == "output.weight" || t.name == "token_embd.weight") return "";
    if (gdn_ab_raw(t.type, t.name, t.ne[1], n_mat) != GGML_TYPE_COUNT) return "";
    if (t.type == GGML_TYPE_Q8_0 && t.ne[1] <= 64) return "";   // pick_layout: raw rows for the fused GDN kernel
    return dq_supported(t.type) ? "" : "decode only: the prefill has no kernel for " + ty + " matrices";
}

void embed_row(const GGUFFile & f, const TensorInfo & emb, int64_t token, float * out) {
    if (token < 0 || token >= emb.ne[1]) throw std::runtime_error("embed: token out of range");
    const size_t rb = ggml_row_size(emb.type, emb.ne[0]);
    const uint8_t * row = f.data(emb) + (size_t) token * rb;
    if (emb.type == GGML_TYPE_F32) { memcpy(out, row, emb.ne[0] * 4); return; }
    ggml_get_type_traits(emb.type)->to_float(row, out, emb.ne[0]);
}

} // namespace g9
