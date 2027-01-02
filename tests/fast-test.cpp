// CPU test of G9_FAST: which switches, for which model, and that a user's own setting wins.
#include "../src/core/fast.h"
#include "../src/core/fast_layout.h"
#include <map>
#include <fstream>
#include <sstream>
using namespace g9;
struct Table {
    struct Tensor { ggml_type type; int n_dims; std::vector<int> ne; };
    std::map<std::string, Tensor> data;
    const auto & tensors() const { return data; }
    const Tensor * find(const std::string & name) const {
        auto it = data.find(name);
        return it == data.end() ? nullptr : &it->second;
    }
};
struct Head : Table {
    std::vector<uint8_t> payload;
    const uint8_t * single_file_data() const { return payload.data(); }
    size_t file_size() const { return payload.size(); }
    std::string a = "qwen4exp", name = "Qwen4-35B-A3B MTP head (2026-12-07 update)", src = "Qwen/Qwen4-35B-A3B@e45bb9529f2e6c3f4c2c91984926a3e1619f296d mtp.* (Apache-2.0)";
    std::string arch() const { return a; }
    std::string get_str(const char * k) const { return strcmp(k, "general.name") ? src : name; }
};
static int bad = 0, n = 0;
static void ok(bool v, const char * what) { ++n; if (!v) { ++bad; printf("FAIL %s\n", what); } }
static const char * const ALL[] = {"G9_R3_MOE", "G9_R5_ROUTER", "G9_R6_HC", "G9_R8_FUSE", "G9_R9_VER", "G9_R11_PACK",
    "G9_R12_DOWN", "G9_R13_ATTN", "G9_R13_GDN", "G9_R17_COMMIT", "G9_R17_KV", "G9_R17_ATTN", "G9_R17_HC", "G9_R19_CAP", "G9_R19_IC", "G9_R19_HEAD",
    "G9_R20_ATTN", "G9_R20_GDN", "G9_R22_SEG", "G9_R23_QGRID", "G9_R23_TAIL4", "G9_R25_ASM", "G9_R27_HC", "G9_Q6_EXACT", "G9_MOE_DEV", "G9_Q6_FUSE", "G9_Q6_STATIC_PAIR"};
static void clear() { for (auto v : ALL) unsetenv(v); }
static std::string env(const char * v) { const char * x = getenv(v); return x ? x : "-"; }
int main(int argc, char ** argv) {
    {   // the separate MTP head
        Head h;
        for (auto k : {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_shexp", "nextn.eh_proj"}) h.data[std::string("blk.40.") + k + ".weight"] = {GGML_TYPE_Q8_0, 0, {}};
        while (h.data.size() < 30) h.data["other." + std::to_string(h.data.size())] = {GGML_TYPE_F32, 0, {}};
        ok(fast_head_metadata(h), "stock metadata");
        // SHA-256 test vector. Same identity, size and metadata across payload changes.
        const char * digest = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        h.payload = {'a','b','c'};
        ok(fast_head_matches(h, 3, digest), "matching bytes");
        h.payload.back() ^= 1;
        ok(!fast_head_matches(h, 3, digest), "changed bytes");
        h.payload.back() ^= 1;
        ok(fast_head_matches(h, 3, digest), "recheck on next load");
        ok(!fast_head(h), "metadata alone cannot qualify a short file");
        // Optional real-file check. Mutate only the in-memory payload, leaving its GGUF metadata intact.
        if (argc >= 2 && strcmp(argv[1], "-")) {
            std::ifstream in(argv[1], std::ios::binary);
            h.payload.resize(915170816);
            if (!in.read(reinterpret_cast<char *>(h.payload.data()), h.payload.size()) || in.peek() != EOF) return 2;
            ok(fast_head(h), "the head ruby pull fetches");
            h.payload[h.payload.size()/2] ^= 1;
            ok(!fast_head(h), "same metadata and size, changed real payload");
            h.payload.clear();
        }
        auto x = h; x.name = "Qwen4-35B-A3B"; ok(!fast_head_metadata(x), "another head's name"); x = h; x.src = "other"; ok(!fast_head_metadata(x), "a head from other weights");
        x = h; x.name = "Qwen4-35B-A3B MTP head (trained for Ruby, 2027-01-02)"; ok(!fast_head_metadata(x), "the trained heads name on Qwens weights");
        x.src += ", trained further"; ok(fast_head_metadata(x), "the trained head");
        x.data["blk.40.ffn_gate_exps.weight"].type = x.data["blk.40.ffn_up_exps.weight"].type = GGML_TYPE_Q4_K; ok(!fast_head_metadata(x), "only two of its expert matrices smaller");
        x.data["blk.40.ffn_down_exps.weight"].type = GGML_TYPE_Q5_K; ok(fast_head_metadata(x), "the trained head with smaller experts");
        x.name = h.name; x.src = h.src; ok(!fast_head_metadata(x), "Qwen's head with smaller experts"); x = h; x.a = "dflash"; ok(!fast_head_metadata(x), "a DFlash drafter");
        x = h; x.data["blk.40.ffn_down_exps.weight"].type = GGML_TYPE_Q4_K; ok(!fast_head_metadata(x), "a head with other expert types");
        x = h; x.data["extra"] = {GGML_TYPE_F32, 0, {}}; ok(!fast_head_metadata(x), "a head with more tensors");
    }
    ok(!fast_cache(true, true, 65536), "1207 stock vocabulary");
    ok(fast_cache(true, true, 98304) && fast_cache(true, true, 98241), "R19 rounded view");
    ok(!fast_cache(true, true, 98240) && !fast_cache(true, true, 98305), "outside R19 view");
    ok(fast_cache(true, true, 0) && !fast_cache(false, true, 98304) && !fast_cache(true, false, 98304), "adaptive Q5 MTP only");
    unsetenv("G9_FAST");
    ok(fast_on(), "on by default");
    for (auto v : {"0", "", "false", "-1", "01", "1 ", "2"}) {
        clear(); setenv("G9_FAST", v, 1); setenv("G9_R9_VER", "1", 1);
        ok(!fast_on() && fast_apply().empty() && env("G9_R11_PACK") == "-" && env("G9_R9_VER") == "1", "fail closed; manual switches survive");
    }
    setenv("G9_FAST", "1", 1); ok(fast_on(), "explicit on");
    for (auto k : {"G9_SPLIT", "G9_TSPLIT", "G9_RSPLIT", "G9_TUNE", "G9_MOE_LOOP", "G9_MOE_FUSE", "G9_MOE_MMQ"}) unsetenv(k);
    ok(fast_single(1) && !fast_single(2) && !fast_single(0), "one replica only");
    for (auto k : {"G9_SPLIT", "G9_TSPLIT", "G9_RSPLIT", "G9_TUNE", "G9_MOE_LOOP", "G9_MOE_FUSE", "G9_MOE_MMQ"}) {
        setenv(k, "0,1", 1); ok(!fast_single(1), k); unsetenv(k);
    }
    setenv("G9_MOE_LOOP", "", 1); ok(!fast_single(1), "presence-based loop override"); unsetenv("G9_MOE_LOOP");
    const size_t gib = size_t(1) << 30, cache = 204u << 20;
    ok(fast_device("gfx906:sramecc+:xnack-", 24*gib+cache, 24*gib, true), "exact fit");
    ok(!fast_device("gfx906", 24*gib+cache-1, 24*gib, true), "R19 short by one");
    ok(!fast_device("gfx906", 16*gib, 24*gib, false), "16 GiB below model estimate");
    ok(fast_device("gfx906", 16*gib, 16*gib, false), "budget based on need");
    for (auto a : {"", "gfx900", "gfx9060", "gfx906:unknown", "gfx90a"}) ok(!fast_device(a, 32*gib, 24*gib, false), "other architecture");
    const char * name = "Qwen4-35B-A3B";
    ok(fast_identity("qwen4exp", name, 256) && !fast_identity("clef2", name, 256) &&
       !fast_identity("qwen4exp", "Qwen4-35B-A3B-other", 256) && !fast_identity("qwen4exp", name, 128), "exact identity");
    for (bool q5 : {false, true}) {
        Table f;
        fast_layout(q5, [&](const std::string & k, ggml_type type, std::initializer_list<int> dims) {
            return f.data.emplace(k, Table::Tensor{type, int(dims.size()), dims}).second;
        });
        ok(fast_matches(f, q5) && !fast_matches(f, !q5), "only one XL layout");
        auto & a = f.data.at("blk.0.ffn_gate_exps.weight");
        auto & b = f.data.at("blk.39.ffn_gate_exps.weight");
        std::swap(a.type, b.type); ok(!fast_matches(f, q5), "same counts in wrong layers"); std::swap(a.type, b.type);
        --a.ne[2]; ok(!fast_matches(f, q5), "wrong expert dimension"); ++a.ne[2];
        for (auto k : {"blk.3.attn_q.weight", "blk.40.ffn_up_exps.weight", "blk.24.ffn_up_shexp.weight", "output.weight"}) {
            auto & t = f.data.at(k); auto old = t.type; t.type = GGML_TYPE_F16;
            ok(!fast_matches(f, q5), k); t.type = old;
        }
        f.data.erase("per_layer_token_embd.weight"); ok(!fast_matches(f, q5), "missing sibling table");
    }
    for (bool q5 : {false, true}) {   // Agnes 3.1 Flash: 48 layers, 16 to 19 three times, each with its source layer's types
        Table f;
        fast_layout(q5, [&](const std::string & k, ggml_type type, std::initializer_list<int> dims) {
            return f.data.emplace(k, Table::Tensor{type, int(dims.size()), dims}).second;
        }, 48);
        ok(fast_matches(f, q5, 48) && !fast_matches(f, !q5, 48) && !fast_matches(f, q5), "Agnes: its own layer count only");
        ok(f.data.count("blk.48.nextn.eh_proj.weight") && !f.data.count("blk.40.nextn.eh_proj.weight"), "Agnes: the draft block is 48");
        for (int i : {20, 23, 24, 27})
            ok(f.data.at("blk." + std::to_string(i) + ".ffn_down_exps.weight").type == f.data.at("blk." + std::to_string(16 + i % 4) + ".ffn_down_exps.weight").type, "Agnes: a repeat has its first run's type");
        if (q5) ok(f.data.at("blk.39.ffn_gate_exps.weight").type == GGML_TYPE_Q5_K && f.data.at("blk.40.ffn_gate_exps.weight").type == GGML_TYPE_Q6_K, "Agnes: Q6_K from source layer 32");
        for (auto & x : AGNES_FILES) ok(!fast_agnes_file(f, x.file_type), "an XL layout is none of the listed files");
        ok(fast_types(f).empty() && fast_types(f, 48).size() == 64, "a digest per layer count");
    }
    {
        int want[48]; for (int i = 0; i < 48; ++i) want[i] = i < 20 ? i : i < 24 ? i - 4 : i < 28 ? i - 8 : i - 8;
        bool same = true; for (int i = 0; i < 48; ++i) same &= fast_source_layer(i, 48) == want[i];
        for (int i = 0; i < 40; ++i) same &= fast_source_layer(i, 40) == i;
        ok(same && fast_source_layer(48, 48) == 40 && fast_source_layer(40, 40) == 40, "source layers");
        ok(fast_agnes("qwen4exp", "Agnes-3.1-Flash", 256) && !fast_agnes("qwen4exp", "Qwen4-35B-A3B", 256) && !fast_agnes("qwen4exp", "Agnes-3.1-Flash", 512) &&
           !fast_identity("qwen4exp", "Agnes-3.1-Flash", 256), "Agnes by name");
    }
    {   // the five smaller files: known by one digest of their tensor types
        Table f;
        fast_layout(false, [&](const std::string & k, ggml_type type, std::initializer_list<int> dims) {
            return f.data.emplace(k, Table::Tensor{type, int(dims.size()), dims}).second;
        });
        ok(fast_types(f) == "c61bed8973002f271f6a8bc446a12ccfb2da45969828602422bae0c771132168", "the digest of the real Q4_K_XL file");
        for (auto & x : FAST_FILES) ok(!fast_file(f, x.file_type), "Q4_K_XL is none of the five");
        auto & t = f.data.at("blk.7.ffn_up_exps.weight");
        const auto was = fast_types(f); t.type = GGML_TYPE_IQ3_XXS; ok(fast_types(f) != was, "one tensor of another type"); t.type = GGML_TYPE_Q4_K;
        --t.ne[2]; ok(fast_types(f).empty(), "one tensor of another shape"); ++t.ne[2];
        f.data["extra"] = t; ok(fast_types(f).empty(), "one tensor more"); f.data.erase("extra");
        if (argc == 3) {   // FILE: a table of real files, "=label file_type", then "name type dims..." lines
            std::ifstream in(argv[2]); std::string word, label; int ft = -1, files = 0; Table g;
            auto end = [&] { if (label.empty()) return; const auto * x = fast_file(g, ft); ok(x && label == x->name, label.c_str()); ok(!fast_file(g, ft + 1), "another file type"); ++files; };
            for (std::string line; std::getline(in, line);) {
                std::istringstream ls(line);
                if (line[0] == '=') { end(); g.data.clear(); ls.get(); ls >> label >> ft; continue; }
                int type, d; Table::Tensor y{GGML_TYPE_F32, 0, {}}; ls >> word >> type; while (ls >> d) y.ne.push_back(d);
                y.type = ggml_type(type); y.n_dims = int(y.ne.size()); g.data[word] = y;
            }
            end(); ok(files == 5, "all five files");
        }
    }
    {
        clear(); fast_apply();
        ok(env("G9_R3_MOE") == "3" && env("G9_R8_FUSE") == "1" && env("G9_R9_VER") == "1" && env("G9_R11_PACK") == "1", "the four measured switches");
        for (auto v : ALL) {
            const bool off = !strcmp(v, "G9_R5_ROUTER") || !strcmp(v, "G9_R6_HC") || !strcmp(v, "G9_R17_HC") || !strcmp(v, "G9_Q6_FUSE") || !strcmp(v, "G9_Q6_STATIC_PAIR");
            ok(off ? env(v) == "-" : env(v) == (strcmp(v, "G9_R3_MOE") ? "1" : "3"), v);
        }
        ok(fast_apply().empty(), "a second engine changes nothing");
    }
    ok(!fast_layer_split(1), "no layer split without G9_SPLIT");
    setenv("G9_SPLIT", "0,1", 1); ok(fast_layer_split(1) && !fast_layer_split(2) && !fast_single(1), "a layer split");
    setenv("G9_RSPLIT", "0,1", 1); ok(!fast_layer_split(1), "not with a row split"); unsetenv("G9_RSPLIT"); unsetenv("G9_SPLIT");
    clear(); setenv("G9_R9_VER", "0", 1); setenv("G9_R6_HC", "1", 1); fast_apply();
    ok(env("G9_R9_VER") == "0" && env("G9_R6_HC") == "1" && env("G9_R11_PACK") == "1", "a user's setting wins");
    for (auto v : ALL) if (strcmp(v, "G9_R5_ROUTER")) { clear(); setenv(v, "0", 1); fast_apply(); ok(env(v) == "0", "each setting can be turned off alone"); }
    clear(); setenv("G9_R9_VER", "", 1); fast_apply(); ok(env("G9_R9_VER") == "", "explicit empty override preserved");
    printf("%s: %d checks, %d failed\n", bad ? "FAIL" : "PASS", n, bad); return bad != 0;
}
