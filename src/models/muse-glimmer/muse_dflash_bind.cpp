#include "muse_dflash_bind.h"
#include "gguf_file.h"

#include <cstdio>
#include <cstring>

namespace g9 {
namespace {

constexpr const char * kDrafterArch = "dflash";
constexpr const char * kTargetArch = "muse-glimmer";

std::string num(int64_t v) {
    char b[32];
    std::snprintf(b, sizeof b, "%lld", (long long) v);
    return b;
}

std::string bytes_line(const char * key, int64_t v) {
    return std::string(key) + "=" + num(v);
}

std::string dims_str(const TensorInfo & t) {
    std::string s;
    for (int i = 0; i < t.n_dims; i++) {
        if (i) s += "x";
        s += num(t.ne[i]);
    }
    return s;
}

bool dims_match(const TensorInfo & t, const std::vector<int64_t> & want) {
    for (int i = 0; i < 4; i++) {
        int64_t w = i < (int) want.size() ? want[i] : 1;
        int64_t g = i < t.n_dims ? t.ne[i] : 1;
        if (w != g) return false;
    }
    return true;
}

} // namespace

std::string MuseDflashBinding::summary() const {
    std::string s;
    auto line = [&s](const std::string & l) { if (!s.empty()) s += "\n"; s += l; };
    line("arch=" + arch_drafter + " target_arch=" + arch_target);
    line("block_count=" + num(block_count) + " head_count=" + num(head_count) +
         " head_count_kv=" + num(head_count_kv) + " key_length=" + num(key_length) +
         " value_length=" + num(value_length));
    line("block_size=" + num(block_size) + " causal=" + num(causal) +
         " conv_kernel=" + num(conv_kernel) + " conv_group=" + num(conv_group) +
         " selector_rank=" + num(selector_rank) + " selector_top_k=" + num(selector_top_k));
    std::string taps;
    for (size_t i = 0; i < target_layers.size(); i++) taps += (i ? "," : "") + num(target_layers[i]);
    line("taps=" + taps);
    line("emb_drafter=" + num(emb_drafter) + " emb_target=" + num(emb_target) +
         " ffn_drafter=" + num(ffn_drafter) + " target_block_count=" + num(target_block_count));
    line("vocab_target=" + num(vocab_target) + " vocab_drafter=" + num(vocab_drafter) +
         " vocab_target_key=" + num(vocab_target_key) + " lm_head_tied=" + (lm_head_tied ? "1" : "0"));
    line("publisher=" + publisher);
    line("required_tensors=" + num((int64_t) required_tensors.size()) + " extras=" + num(extras));
    line(bytes_line("weight_bytes", weight_bytes) + " " + bytes_line("row_ring_bytes", row_ring_bytes) +
         " " + bytes_line("total_bytes", total_bytes));
    return s;
}

MuseDflashBinding muse_dflash_bind(const GGUFFile & drafter, const GGUFFile & target) {
    using namespace muse_dflash;
    MuseDflashBinding b;
    auto err = [&b](const std::string & s) { b.errors.push_back(s); };
    b.arch_drafter = drafter.arch();
    b.arch_target = target.arch();
    if (b.arch_drafter != kDrafterArch) {
        err("architecture '" + b.arch_drafter + "': a Muse sidecar drafter must declare general.architecture " +
            std::string(kDrafterArch));
        return b;
    }
    if (b.arch_target != kTargetArch) {
        err("architecture '" + b.arch_target + "': this binding pairs a dflash drafter with a " +
            std::string(kTargetArch) + " target");
        return b;
    }

    struct Key { const char * key; int64_t * dst; };
    const Key keys[] = {
        {".block_count", &b.block_count},        {".attention.head_count", &b.head_count},
        {".attention.head_count_kv", &b.head_count_kv}, {".attention.key_length", &b.key_length},
        {".attention.value_length", &b.value_length},   {".block_size", &b.block_size},
        {".attention.causal", &b.causal},        {".conv_kernel_size", &b.conv_kernel},
        {".conv_group_size", &b.conv_group},     {".selector_rank", &b.selector_rank},
        {".selector_top_k", &b.selector_top_k},  {".embedding_length", &b.emb_drafter},
        {".feed_forward_length", &b.ffn_drafter},
    };
    for (const Key & k : keys) {
        if (!drafter.has(k.key)) {
            err("dflash." + std::string(k.key + 1) + ": required metadata missing");
        } else {
            *k.dst = drafter.get_int(k.key);
        }
    }
    if (!drafter.has(".target_layers")) {
        err("dflash.target_layers: required metadata missing");
    } else if (!drafter.is_array(".target_layers")) {
        err("dflash.target_layers: an array is required");
    } else {
        b.target_layers = drafter.get_int_arr(".target_layers");
    }
    if (!target.has(".block_count")) err("muse-glimmer.block_count: required metadata missing");
    else b.target_block_count = target.get_int(".block_count");
    if (!target.has(".embedding_length")) err("muse-glimmer.embedding_length: required metadata missing");
    else b.emb_target = target.get_int(".embedding_length");
    if (target.has(".vocab_size")) b.vocab_target_key = target.get_int(".vocab_size");
    b.vocab_drafter = drafter.arr_len("tokenizer.ggml.tokens");
    b.vocab_target = target.arr_len("tokenizer.ggml.tokens");
    b.publisher = drafter.get_str("general.base_model.0.name") + " / " +
                  drafter.get_str("general.base_model.0.organization");

    struct Expect { const char * what; int64_t got; int64_t want; };
    const Expect expects[] = {
        {"dflash.block_count", b.block_count, NL},
        {"dflash.attention.head_count", b.head_count, NH},
        {"dflash.attention.head_count_kv", b.head_count_kv, NKV},
        {"dflash.attention.key_length", b.key_length, HD},
        {"dflash.attention.value_length", b.value_length, HD},
        {"dflash.block_size", b.block_size, T},
        {"dflash.attention.causal", b.causal, 0},
        {"dflash.conv_kernel_size", b.conv_kernel, CONV_K},
        {"dflash.conv_group_size", b.conv_group, CONV_G},
        {"dflash.selector_rank", b.selector_rank, RK},
        {"dflash.selector_top_k", b.selector_top_k, TOP_K},
    };
    for (const Expect & e : expects) {
        if (e.got != e.want) err(e.what + std::string(" = ") + num(e.got) + ", must be " + num(e.want));
    }
    if (b.emb_drafter != b.emb_target || b.emb_target <= 0) {
        err("embedding length: drafter " + num(b.emb_drafter) + ", target " + num(b.emb_target));
    }

    const int64_t E = b.emb_target > 0 ? b.emb_target : b.emb_drafter;
    const int64_t F = b.ffn_drafter;
    if ((int) b.target_layers.size() != NL) {
        err("dflash.target_layers: " + num((int64_t) b.target_layers.size()) + " entries, must be " + num(NL));
    } else {
        bool ordered = true, published = true, in_range = true;
        for (int i = 0; i < NL; i++) {
            if (i && b.target_layers[i] <= b.target_layers[i - 1]) ordered = false;
            if (b.target_layers[i] != TAPS[i]) published = false;
            if (b.target_layers[i] < 1 || b.target_layers[i] > b.target_block_count) in_range = false;
        }
        std::string got;
        for (size_t i = 0; i < b.target_layers.size(); i++) got += (i ? "," : "") + num(b.target_layers[i]);
        if (!ordered) err("dflash.target_layers " + got + ": taps must strictly increase");
        if (!in_range) err("dflash.target_layers " + got + ": taps must lie in 1.." + num(b.target_block_count));
        if (ordered && in_range && !published) {
            err("dflash.target_layers " + got + ": this binding is published for taps 2,14,26,38,50");
        }
    }

    int64_t head_vocab = -1;
    const TensorInfo * head = target.find("output.weight");
    if (head) {
        head_vocab = head->ne[1];
    } else {
        b.lm_head_tied = true;
        const TensorInfo * emb = target.find("token_embd.weight");
        if (!emb) err("target has neither output.weight nor token_embd.weight to score with");
        else head_vocab = emb->ne[1];
    }
    if (head && (head->ne[0] != E || head->ne[1] <= 0)) {
        err("output.weight shape " + dims_str(*head) + ": expected " + num(E) + "x<vocab>");
    }
    const TensorInfo * onorm = target.find("output_norm.weight");
    if (!onorm) err("target tensor output_norm.weight missing");
    else if (!dims_match(*onorm, {E})) err("output_norm.weight shape " + dims_str(*onorm) + ": expected " + num(E));
    if (b.vocab_target_key >= 0 && head_vocab >= 0 && b.vocab_target_key != head_vocab) {
        err("vocab: muse-glimmer.vocab_size " + num(b.vocab_target_key) + ", output head " + num(head_vocab));
    }
    const int64_t V = head_vocab;
    if (V <= 0) {
        err("vocab: the target states no head width");
    } else {
        if (b.vocab_target >= 0 && b.vocab_target != V) {
            err("vocab: tokenizer.ggml.tokens " + num(b.vocab_target) + " rows, output head " + num(V));
        }
        if (b.vocab_drafter >= 0 && b.vocab_drafter != V) {
            err("vocab: the drafter's tokenizer.ggml.tokens " + num(b.vocab_drafter) +
                ", the target's " + num(V));
        }
    }

    struct Req { std::string name; std::vector<int64_t> dims; };
    std::vector<Req> req;
    req.push_back({"enc.output_norm.weight", {E}});
    req.push_back({"output_norm.weight", {E}});
    req.push_back({"fc.weight", {(int64_t) NL * E, E}});
    req.push_back({"selector_hidden.weight", {E, RK}});
    req.push_back({"selector_predecessor.weight", {RK, V}});
    req.push_back({"selector_successor.weight", {RK, V}});
    const int64_t conv_out = E > 0 ? E * CONV_K * CONV_K / CONV_G : 0;
    for (int i = 0; i < NL; i++) {
        const std::string p = "blk." + num(i) + ".";
        req.push_back({p + "attn_norm.weight", {E}});
        req.push_back({p + "attn_q_norm.weight", {HD}});
        req.push_back({p + "attn_k_norm.weight", {HD}});
        req.push_back({p + "attn_q.weight", {E, (int64_t) NH * HD}});
        req.push_back({p + "attn_k.weight", {E, (int64_t) NKV * HD}});
        req.push_back({p + "attn_v.weight", {E, (int64_t) NKV * HD}});
        req.push_back({p + "attn_output.weight", {(int64_t) NH * HD, E}});
        req.push_back({p + "attn_conv_base", {E, CONV_K, CONV_K}});
        req.push_back({p + "attn_conv_proj.weight", {E, conv_out}});
        req.push_back({p + "ffn_norm.weight", {E}});
        req.push_back({p + "ffn_gate.weight", {E, F}});
        req.push_back({p + "ffn_up.weight", {E, F}});
        req.push_back({p + "ffn_down.weight", {F, E}});
        req.push_back({p + "ffn_conv_base", {E, CONV_K, CONV_K}});
        req.push_back({p + "ffn_conv_proj.weight", {E, conv_out}});
    }
    int missing = 0;
    for (const Req & r : req) {
        const TensorInfo * t = drafter.find(r.name);
        if (!t) {
            if (++missing <= 8) err("required tensor missing: " + r.name);
            continue;
        }
        b.required_tensors.push_back({r.name, type_name(t->type), dims_str(*t),
            (int64_t) t->row_bytes() * t->ne[1] * t->ne[2] * t->ne[3]});
        if (!dims_match(*t, r.dims)) {
            std::string want;
            for (size_t j = 0; j < r.dims.size(); j++) want += (j ? "x" : "") + num(r.dims[j]);
            err(r.name + " shape " + dims_str(*t) + ": expected " + want);
        }
    }
    for (const TensorInfo & t : drafter.tensors()) {
        bool known = false;
        for (const Req & r : req) {
            if (r.name == t.name) { known = true; break; }
        }
        if (!known) {
            b.extras++;
            if (b.extras_sample.size() < 200) {
                b.extras_sample += (b.extras_sample.empty() ? "" : " ") + t.name;
            }
        }
    }

    for (const TensorInfo & t : drafter.tensors()) {
        if (t.ne[0] > 0 && t.row_bytes() > 0) {
            b.weight_bytes += (int64_t) t.row_bytes() * t.ne[1] * t.ne[2] * t.ne[3];
        }
    }
    b.row_ring_bytes = ROW_RING_BYTES;
    b.total_bytes = b.weight_bytes + b.row_ring_bytes;
    return b;
}

} // namespace g9
