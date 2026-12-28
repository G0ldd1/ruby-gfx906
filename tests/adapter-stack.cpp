// CPU-only regression for the #96 input and composition contract.
#include "adapter.h"
#include "gguf.h"
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>

using namespace g9;
using json = nlohmann::json;
namespace fs = std::filesystem;
namespace {

void need(bool ok, const char * why) {
    if (!ok) throw std::runtime_error(why);
}

template <class F> void reject(const char * expected, F f) {
    try { f(); } catch (const std::exception & e) {
        need(std::string(e.what()).find(expected) != std::string::npos, e.what());
        return;
    }
    throw std::runtime_error(std::string("expected rejection: ") + expected);
}

struct Tensor {
    std::string name;
    int k, n;
    ggml_type type = GGML_TYPE_F32;
    std::vector<float> values;
};

void gguf(const fs::path & path, const char * arch, bool adapter, const std::vector<Tensor> & tensors) {
    auto * g = gguf_init_empty();
    auto * ctx = ggml_init({(size_t) 1 << 20, nullptr, false});
    gguf_set_val_str(g, "general.architecture", arch);
    if (adapter) {
        gguf_set_val_str(g, "general.type", "adapter");
        gguf_set_val_str(g, "adapter.type", "lora");
        gguf_set_val_f32(g, "adapter.lora.alpha", 2);
    } else {
        gguf_set_val_u32(g, (std::string(arch) + ".ssm.inner_size").c_str(), 2);
        gguf_set_val_u32(g, (std::string(arch) + ".block_count").c_str(), 4);
    }
    for (const auto & d : tensors) {
        auto * t = ggml_new_tensor_2d(ctx, d.type, d.k, d.n);
        ggml_set_name(t, d.name.c_str());
        auto values = d.values;
        if (values.empty()) values.assign((size_t) d.k * d.n, 0);
        if (d.type == GGML_TYPE_F32) memcpy(t->data, values.data(), values.size() * 4);
        else ggml_quantize_chunk(d.type, values.data(), t->data, 0, d.n, d.k, nullptr);
        gguf_add_tensor(g, t);
    }
    need(gguf_write_to_file(g, path.c_str(), false), "write fixture");
    gguf_free(g);
    ggml_free(ctx);
}

void peft(const fs::path & dir, const std::string & mod, int k, int n,
          bool overlap = false, bool unpaired = false, bool invalid = false) {
    fs::create_directory(dir);
    std::ofstream(dir / "adapter_config.json") << R"({"peft_type":"LORA","r":1,"lora_alpha":2,"bias":"none","rank_pattern":{},"alpha_pattern":{}})";
    const auto a = mod + ".lora_A.default.weight";
    const auto b = mod + ".lora_B.default.weight";
    const uint64_t a_bytes = (uint64_t) k * 4, b_bytes = (uint64_t) n * 2;
    const json ma = {{"dtype","F32"},{"shape",{1,k}},{"data_offsets",{0,a_bytes}}};
    const json mb = {{"dtype","BF16"},{"shape",{n,1}},
                     {"data_offsets",{overlap ? a_bytes - 2 : a_bytes,
                                      overlap ? a_bytes + b_bytes - 2 : a_bytes + b_bytes}}};
    json meta = {{a, ma}};
    if (!unpaired) meta[b] = mb;
    const auto header = meta.dump();
    const uint64_t size = header.size();
    std::ofstream out(dir / "adapter_model.safetensors", std::ios::binary);
    out.write((const char *) &size, 8);
    out.write(header.data(), header.size());
    for (int i = 0; i < k; ++i) {
        const float v = invalid && i == 0 ? INFINITY : float(i + 1);
        out.write((const char *) &v, 4);
    }
    const uint16_t b_value = 0x3f80; // BF16 1.0
    for (int i = 0; i < n; ++i) out.write((const char *) &b_value, 2);
}

float at(const GGUFFile & f, const std::string & name, size_t i) {
    const auto & t = f.at(name);
    need(t.type == GGML_TYPE_F32 && i < t.nbytes / 4, "unexpected fixture tensor");
    float x;
    memcpy(&x, f.data(t) + i * 4, 4);
    return x;
}

void run(const fs::path & files) {
    need(fs::create_directory(files), "fixture directory must be new");
    const std::string q = "blk.3.attn_q.weight", merged = "blk.0.attn_qkv_gate.weight";
    const auto q4 = files / "target.gguf", adapter = files / "adapter.gguf";
    gguf(q4, "qwen4exp", false, {{q,4,2,GGML_TYPE_F32,{1,1,1,1,1,1,1,1}},
                                 {merged,4,4,GGML_TYPE_F32,{1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1}}});
    gguf(adapter, "qwen4exp", true, {{q+".lora_a",4,1,GGML_TYPE_F32,{1,0,1,0}},
                                      {q+".lora_b",1,2,GGML_TYPE_F32,{1,2}}});
    const auto p = files / "peft";
    peft(p, "base_model.model.layers.3.self_attn.q_proj", 4, 2);
    const auto alias = files / "merged-alias";
    peft(alias, "base_model.model.layers.0.linear_attn.in_proj_z", 4, 2);
    const auto fused = files / "merged-fused";
    peft(fused, "base_model.model.layers.0.linear_attn.in_proj_qkvz", 4, 4);
    const auto bad = files / "bad-offset";
    peft(bad, "base_model.model.layers.3.self_attn.q_proj", 4, 2, true);
    const auto lonely = files / "half-pair";
    peft(lonely, "base_model.model.layers.3.self_attn.q_proj", 4, 2, false, true);
    const auto infinity = files / "infinite";
    peft(infinity, "base_model.model.layers.3.self_attn.q_proj", 4, 2, false, false, true);

    // Rank 0 releases mapped pages after upload. Rank 1 must still see all replacement bytes.
    const auto pages = files / "pages.gguf";
    constexpr size_t count = 256 * 128;
    gguf(pages, "qwen35", false, {{q,256,128,GGML_TYPE_F32,std::vector<float>(count, 1.0f)}});
    GGUFFile split;
    split.open(pages);
    const auto & tensor = split.at(q);
    split.discard_pages(tensor);
    need(at(split, q, count / 2) == 1, "file-backed weight changed on reread");
    const std::vector<uint8_t> replacement(count * sizeof(float), 0x5a);
    split.replace(q, GGML_TYPE_F32, std::vector<uint8_t>(replacement));
    need(tensor.own && tensor.nbytes == replacement.size(), "expected owned replacement");
    split.discard_pages(tensor);
    need(!memcmp(split.data(tensor), replacement.data(), replacement.size()), "discard corrupted adapter weight");

    GGUFFile stacked;
    stacked.open(q4);
    const std::vector<AdapterSpec> specs = {{p, 0.5f}, {adapter, -0.25f}, {alias, 1}};
    need(adapter_stack_budget(stacked, specs) == 0, "F32 changed fit");
    apply_adapter_stack(stacked, specs);
    const std::vector<float> expected = {1.5f,3,3.5f,5,1,3,3,5};
    for (size_t i = 0; i < expected.size(); ++i) need(at(stacked, q, i) == expected[i], "mixed PEFT/GGUF math");
    need(at(stacked, merged, 0) == 1 && at(stacked, merged, 7) == 1 &&
         at(stacked, merged, 8) == 3 && at(stacked, merged, 15) == 9, "merged tensor slice");
    GGUFFile combined;
    combined.open(q4);
    apply_adapter_stack(combined, {{fused, 1}});
    for (size_t i = 0; i < 16; ++i)
        need(at(combined, merged, i) == 1 + 2 * (i % 4 + 1), "fused PEFT slice order");

    GGUFFile zero;
    zero.open(q4);
    apply_adapter_stack(zero, {{p, 0}, {adapter, 0}});
    need(!zero.replaced() && !zero.stacked_adapters && at(zero, q, 0) == 1, "zero mutated base");
    reject("overlapping safetensors", [&] { apply_adapter_stack(zero, {{adapter, 1}, {bad, 1}}); });
    reject("incomplete PEFT", [&] { apply_adapter_stack(zero, {{lonely, 1}}); });
    reject("non-finite", [&] { apply_adapter_stack(zero, {{adapter, 1}, {infinity, 1}}); });
    need(!zero.replaced() && zero.low_rank.empty() && at(zero, q, 0) == 1, "failed stage changed base");
    reject("invalid scale", [&] { adapter_stack_scale("1x"); });
    reject("invalid scale", [&] { adapter_stack_scale("nan"); });
    reject("require one card", [&] { check_adapter_stack_mode({{adapter, 1}}, true); });
    setenv("G9_ADAPTER", "legacy.gguf", 1);
    reject("cannot combine", [&] { check_adapter_stack_mode({{adapter, 1}}); });
    unsetenv("G9_ADAPTER");

    GGUFFile legacy;
    legacy.open(q4);
    const auto old = apply_adapter(legacy, adapter, 0.25f);
    GGUFFile single;
    single.open(q4);
    apply_adapter_stack(single, {{adapter, 0.25f}});
    need(old.matrices == 1 && !legacy.stacked_adapters &&
         memcmp(legacy.data(legacy.at(q)), single.data(single.at(q)), legacy.at(q).nbytes) == 0,
         "legacy single-adapter result changed");

    const auto dense = files / "dense.gguf", g = files / "dense-adapter.gguf", d = files / "dense-peft";
    gguf(dense, "qwen35", false, {{q,32,2,GGML_TYPE_Q4_0,{}}});
    gguf(g, "qwen35", true, {{q+".lora_a",32,1,GGML_TYPE_F32,{}},
                               {q+".lora_b",1,2,GGML_TYPE_F32,{1,1}}});
    peft(d, "model.layers.3.self_attn.q_proj", 32, 2);
    GGUFFile beside;
    beside.open(dense);
    const std::vector<AdapterSpec> both = {{d, 0.5f}, {g, -0.25f}};
    need(adapter_stack_budget(beside, both) == (8u << 20) + 2 * 4 * (32 + 2) * 2,
         "padded low-rank fit budget");
    apply_adapter_stack(beside, both);
    const auto & slices = beside.low_rank.at(q);
    need(!beside.replaced() && beside.at(q).type == GGML_TYPE_Q4_0 && slices.size() == 2 &&
         slices[0].s == 1 && slices[1].s == -0.5f &&
         ggml_fp16_to_fp32(slices[0].A[31]) == 32.0f && ggml_fp16_to_fp32(slices[0].B[1]) == 1.0f,
         "dense beside stack shape/order/scale");
}

} // namespace
int main(int argc, char ** argv) {
    try {
        if (argc >= 4 && std::string(argv[1]) == "--plan") {
            GGUFFile f;
            f.open(argv[2]);
            std::vector<AdapterSpec> specs;
            for (int i = 3; i < argc; ++i) specs.push_back(adapter_stack_spec(argv[i]));
            const auto budget = adapter_stack_budget(f, specs);
            std::cout << "PASS adapter stack model/target plan, extra bytes " << budget << "\n";
            return 0;
        }
        need(argc == 2, "usage: g9-adapter-stack-test NEW_FIXTURE_DIRECTORY | --plan MODEL ADAPTER...");
        run(argv[1]);
        std::cout << "PASS adapter stack: PEFT/GGUF, legacy, fused rows, refusal atomicity, dense beside and fit\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL adapter stack: " << e.what() << "\n";
        return 1;
    }
}
