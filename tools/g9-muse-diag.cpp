// g9-muse-diag - the diagnostic ladder for muse-glimmer on Ruby's own g9core/HIP path. Diagnostic only: it does not
// add a Muse runtime, and the public tools (g9-gen, g9-server, g9-info) keep refusing a Muse file. It exists so each
// stage of a Ruby forward can be matched against the pinned reference capture by operation and inputs, keyed by
// absolute position and sequence id, and so the record says which device and which kernel path produced it.
//
//   g9-muse-diag --model FILE --ids FILE --out DIR [--gpu N] [--expect-bdf 0000:0f:00.0] [--tokens a,b,c]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

#include "device.h"
#include "muse_diag.h"

static int usage(const char * argv0) {
    fprintf(stderr,
            "usage: %s --model FILE --out DIR (--ids FILE | --tokens a,b,c) [--gpu N] [--expect-bdf BDF]\n"
            "  diagnostic ladder for muse-glimmer on Ruby's own HIP path; writes DIR/ruby_stages.tsv and the stage\n"
            "  values, and exits nonzero if the run lands on a device other than --expect-bdf or any stage is partial.\n",
            argv0);
    return 1;
}

static std::string join_ne(const std::vector<int64_t> & ne) {
    std::string s;
    for (size_t i = 0; i < ne.size(); ++i) { if (i) s += ","; s += std::to_string(ne[i]); }
    return s;
}

int main(int argc, char ** argv) {
    std::string model, ids_file, out_dir, want_bdf, tok_str;
    int gpu = -1;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char * what) -> std::string {
            if (i + 1 >= argc) { fprintf(stderr, "g9-muse-diag: %s needs a value\n", what); exit(1); }
            return argv[++i];
        };
        if (a == "--model") model = next("--model");
        else if (a == "--ids") ids_file = next("--ids");
        else if (a == "--out") out_dir = next("--out");
        else if (a == "--tokens") tok_str = next("--tokens");
        else if (a == "--expect-bdf") want_bdf = next("--expect-bdf");
        else if (a == "--gpu") gpu = std::stoi(next("--gpu"));
        else { fprintf(stderr, "g9-muse-diag: unknown arg %s\n", a.c_str()); return usage(argv[0]); }
    }
    if (model.empty() || out_dir.empty() || (ids_file.empty() && tok_str.empty())) return usage(argv[0]);

    std::vector<int32_t> toks;
    auto feed = [&](const std::string & blob) {
        std::string cur;
        for (char ch : blob) {
            if (ch == ',' || ch == ' ' || ch == '\n' || ch == '\r' || ch == '\t') {
                if (!cur.empty()) { toks.push_back((int32_t) std::strtol(cur.c_str(), nullptr, 10)); cur.clear(); }
            } else cur += ch;
        }
        if (!cur.empty()) toks.push_back((int32_t) std::strtol(cur.c_str(), nullptr, 10));
    };
    if (!tok_str.empty()) feed(tok_str);
    else {
        std::ifstream in(ids_file);
        if (!in) { fprintf(stderr, "g9-muse-diag: cannot read %s\n", ids_file.c_str()); return 1; }
        std::string blob((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        feed(blob);
    }
    if (toks.empty()) { fprintf(stderr, "g9-muse-diag: no token ids read from %s\n", ids_file.c_str()); return 1; }

    if (gpu >= 0) {
        const hipError_t e = hipSetDevice(gpu);
        if (e != hipSuccess) { fprintf(stderr, "g9-muse-diag: hipSetDevice(%d): %s\n", gpu, hipGetErrorString(e)); return 4; }
    }
    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);
    if (ec) { fprintf(stderr, "g9-muse-diag: cannot create %s: %s\n", out_dir.c_str(), ec.message().c_str()); return 1; }

    g9::DiagReport R;
    try {
        R = g9::muse_diagnostic(model, toks, out_dir);
    } catch (const std::exception & e) {
        fprintf(stderr, "g9-muse-diag: %s\n", e.what());
        return 3;
    }

    printf("device: index %d, bus id %s, name %s, arch %s, target %s, matrix units %s\n",
           R.device_index, R.device_bdf.c_str(), R.device_name.c_str(), R.device_arch.c_str(),
           R.device_target.c_str(), R.matrix_units.c_str());
    if (!want_bdf.empty() && R.device_bdf != want_bdf) {
        fprintf(stderr, "g9-muse-diag: ran on bus id %s but %s was required - these numbers are not reported\n",
                R.device_bdf.c_str(), want_bdf.c_str());
        return 5;
    }
    printf("model: %s, %d tokens at absolute positions 0..%d, sequence id 0\n",
           model.c_str(), R.tokens, R.tokens - 1);
    printf("matrices and the kernel path each took:\n");
    for (const auto & m : R.matrices)
        printf("   %-28s %-8s %-10s int8-activations=%-3s kernel gap: %s\n", m.name.c_str(), m.type.c_str(),
               m.layout.c_str(), m.int8_path ? "yes" : "no", m.kernel_gap.empty() ? "none" : m.kernel_gap.c_str());

    const std::string tsv = out_dir + "/ruby_stages.tsv";
    FILE * f = fopen(tsv.c_str(), "wb");
    if (!f) { fprintf(stderr, "g9-muse-diag: cannot write %s\n", tsv.c_str()); return 3; }
    fputs("name\top\tlayer\tdtype\tne\tbytes\tfnv64\tseq_id\tpos_first\tpos_last\tinputs\tfile\n", f);
    for (const auto & s : R.stages) {
        fprintf(f, "%s\t%s\t%d\t%s\t%s\t%lld\t%016llx\t%d\t%d\t%d\t%s\t%s\n",
                s.name.c_str(), s.op.c_str(), s.layer, s.dtype.c_str(), join_ne(s.ne).c_str(), s.bytes,
                s.fnv64, (int) s.seq_id, (int) s.pos_first, (int) s.pos_last, s.inputs.c_str(), s.file.c_str());
        printf("   stage %-12s %-9s layer %2d  ne=%-16s bytes=%-10lld fnv64=%016llx  pos %d..%d\n",
               s.name.c_str(), s.op.c_str(), s.layer, join_ne(s.ne).c_str(), s.bytes, s.fnv64, s.pos_first, s.pos_last);
    }
    const int wc = fclose(f);
    if (wc != 0) { fprintf(stderr, "g9-muse-diag: closing %s failed\n", tsv.c_str()); return 3; }
    printf("stages: %zu, table: %s\n", R.stages.size(), tsv.c_str());
    if (R.stages.empty()) { fprintf(stderr, "g9-muse-diag: no stages produced\n"); return 3; }
    return 0;
}
