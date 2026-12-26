#include "chat.h"
#include "chat-auto-parser.h"
#include "config.h"
#include "device.h"
#include "llama.h"
#include "nemochonk.h"
#include "text.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <string>

using namespace g9;
using Clock = std::chrono::steady_clock;

namespace {

void require(bool pass, const char * message) {
    if (!pass) throw std::runtime_error(message);
}

void template_regression() {
    const common_chat_template tpl("{{ 3 - 2 }}:{{ 0 if false else -1 }}:{{ 0 if false else +7 }}:{{ [3, 8][-1] }}", "", "");
    const std::string rendered = common_chat_template_direct_apply(tpl, {}).str();
    require(rendered == "1:-1:7:8", ("jinja parser unexpected render: " + rendered).c_str());
    puts("PASS jinja parser signed operands after else, binary minus and negative subscript");
}

void inspect(const char * path) {
    GGUFFile file;
    file.open(path);
    const auto config = load_config(file);
    require(config.arch == Arch::NEMOCHONK, "wrong model architecture");
    const auto & c = config.nemo;
    const auto fit = fit_nemochonk(file, c);
    const auto raw = file.get_str("tokenizer.chat_template");
    Text text(path);
    const char * loaded = llama_model_chat_template(text.model(), nullptr);
    require(loaded && !raw.empty() && raw == loaded, "GGUF template was replaced or missing");
    require(text.n_vocab() == c.vocab, "loader and tokenizer vocab disagree");
    std::string prompt;
    const auto ids = text.chat_tokens({{"system", "Be concise."}, {"user", "Say hello."}}, true, true, &prompt);
    require(!ids.empty() && prompt.find("Say hello.") != std::string::npos, "real GGUF template did not render user content");
    if (raw.find("ns.strip_idx") != std::string::npos) {
        require(prompt.find("[MODEL_SETTINGS]") != std::string::npos, "Mistral v15 settings missing from real render");
        const auto turn = text.chat_tokens({{"user", "One."}, {"assistant", "Two.  "}, {"user", "Three."}}, true, true, &prompt);
        require(!turn.empty() && prompt.find("Two.  ") == std::string::npos, "assistant trailing-space rule failed");
    }
    std::map<ggml_type, std::pair<int, size_t>> inventory;
    size_t tensor_bytes = 0;
    for (const auto & t : file.tensors()) {
        auto & item = inventory[t.type];
        ++item.first;
        item.second += t.nbytes;
        tensor_bytes += t.nbytes;
    }
    printf("%s\n%s", path, config.summary().c_str());
    printf("file_bytes=%zu tensors=%zu tensor_bytes=%zu\n", file.file_size(), file.tensors().size(), tensor_bytes);
    for (const auto & [type, item] : inventory)
        printf("  %s count=%d bytes=%zu\n", type_name(type), item.first, item.second);
    printf("fit: weights=%zu state=%zu scratch=%zu cache_per_token=%zu reserve=%zu bytes_at_4096=%zu"
           " max_ctx_at_32GiB=%d\n",
           fit.weights, fit.state, fit.scratch, fit.cache_per_token, fit.reserve, fit.bytes(4096),
           fit.max_ctx(32ull << 30, c.max_ctx));
    printf("PASS GGUF shapes, fit and original chat template (%zu bytes, %zu prompt tokens)\n", raw.size(), ids.size());
}

int greedy(const std::vector<float> & logits) {
    for (float x : logits)
        if (!std::isfinite(x)) throw std::runtime_error("non-finite generation logit");
    return int(std::max_element(logits.begin(), logits.end()) - logits.begin());
}

// Exercise a pair straddling the dense/sparse boundary, followed by sparse
// graph replays. Score the same continuation with sequential target calls.
void sparse_mtp(const char * path, const char * sidecar) {
    GGUFFile file;
    file.open(path);
    const auto cfg = load_nemochonk_config(file);
    const int prefix = cfg.index_top - 1;
    require(prefix > 0 && prefix + 32 <= cfg.max_ctx, "insufficient sparse test context");
    NemoChonk model(file, prefix + 32, sidecar);
    int next = 0;
    for (int i = 0; i < prefix; ++i)
        next = greedy(model.decode((1000 + 37*i) % cfg.vocab));
    model.save_prompt();
    std::vector<int> reference;
    for (int i = 0; i < 24; ++i) {
        reference.push_back(next);
        next = greedy(model.decode(next));
    }
    for (int trial = 0; trial < 2; ++trial) {
        NemoGreedy pair;
        int token = greedy(model.restore_prompt());
        for (int expected : reference) {
            require(token == expected, "sparse MTP differs from sequential decode");
            pair.advance(model, token);
            token = pair.next;
        }
        require(token == next, "sparse MTP final token differs");
        pair.stats.report();
    }
    printf("PASS sparse MTP boundary at %d and two checkpoint replays\n", cfg.index_top);
}

void generate(const char * path, int ctx, int count, const std::string & prompt) {
    GGUFFile file;
    file.open(path);
    Text text(path);
    const auto ids = text.tokenize(prompt, true, true);
    require(!ids.empty() && ctx > 0 && count > 0 && ids.size() + size_t(count) <= size_t(ctx), "prompt or count exceeds context");
    const auto start = Clock::now();
    NemoChonk model(file, ctx);
    const auto loaded = Clock::now();
    auto logits = model.prefill(ids);
    const auto prefilled = Clock::now();
    const int first = greedy(logits);
    model.save_prompt();
    std::string generated;
    std::vector<int32_t> generated_ids;
    int steps = 0;
    for (int i = 0; i < count; ++i) {
        const int token = greedy(logits);
        if (text.is_eog(token)) break;
        generated_ids.push_back(token);
        generated += text.piece(token, true);
        logits = model.decode(token);
        ++steps;
    }
    const auto finish = Clock::now();
    require(!generated_ids.empty(), "empty completion");
    const auto restored = model.restore_prompt();
    require(greedy(restored) == first, "prompt restore changed the first token");
    auto resumed = restored;
    for (auto id : generated_ids) resumed = model.decode(id);
    require(resumed == logits, "prompt restore changed decode logits");
    puts("PASS GDP and indexed KV checkpoint replay");
    model.reset();
    const auto replay = model.prefill(ids);
    require(greedy(replay) == first, "reset replay changed the first token");
    model.reset();
    for (auto token : ids) logits = model.decode(token);
    require(replay == logits, "prefill and sequential decode logits differ after reset");
    const double load = std::chrono::duration<double>(loaded - start).count();
    const double prefill = std::chrono::duration<double>(prefilled - loaded).count();
    const double decode = std::chrono::duration<double>(finish - prefilled).count();
    printf("prompt IDs:");
    for (int id : ids) printf(" %d", id);
    printf("\ngenerated IDs:");
    for (int id : generated_ids) printf(" %d", id);
    printf("\n%s\nload %.3fs, prefill %zu tokens %.3fs %.3f tok/s, decode %d steps %.3fs %.3f tok/s\n",
           generated.c_str(), load, ids.size(), prefill, ids.size() / prefill, steps, decode, steps / decode);
    puts("PASS finite logits, greedy completion, reset and bit-identical prefill/decode replay");
}

} // namespace

int main(int argc, char ** argv) {
    try {
        if (argc >= 2 && std::string(argv[1]) == "--cpu") {
            template_regression();
            for (int i = 2; i < argc; ++i) inspect(argv[i]);
        } else if (argc == 2 && std::string(argv[1]) == "--gpu-math") {
            std::string reason;
            require(device_visible_count() == 1, "expected exactly one visible HIP device");
            if (!kernels_match_device(reason)) throw std::runtime_error(reason);
            printf("%s\n", device_caps_line().c_str());
            test_nemochonk_gpu_math();
        } else if (argc == 4 && std::string(argv[1]) == "--gpu-mtp-sparse") {
            require(device_visible_count() == 1, "expected exactly one visible HIP device");
            sparse_mtp(argv[2], argv[3]);
        } else if (argc == 6 && std::string(argv[1]) == "--gpu") {
            require(device_visible_count() == 1, "expected exactly one visible HIP device");
            generate(argv[2], std::stoi(argv[3]), std::stoi(argv[4]), argv[5]);
        } else {
            fprintf(stderr, "usage: g9-nemochonk-test --cpu [MODEL...] | --gpu-math | --gpu-mtp-sparse MODEL SIDECAR | --gpu MODEL CTX N PROMPT\n");
            return 2;
        }
    } catch (const std::exception & e) {
        fprintf(stderr, "g9-nemochonk-test: %s\n", e.what());
        return 1;
    }
}
