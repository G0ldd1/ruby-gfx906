// g9-muse-diag - the diagnostic ladder for muse-glimmer on Ruby's own g9core/HIP path. Diagnostic only: it does not
// add a Muse runtime, and the public tools (g9-gen, g9-server, g9-info) keep refusing a Muse file. It exists so each
// stage of a Ruby forward can be matched against the pinned reference capture by operation and inputs, keyed by
// absolute position and sequence id, and so the record says which device and which kernel path produced it.
//
//   g9-muse-diag --model FILE --ids FILE --out DIR [--gpu N] [--expect-bdf 0000:0f:00.0] [--tokens a,b,c]
//                [--blocks N] [--decode-one | --decode-n K] [--seq-cap N]
//   g9-muse-diag --model FILE --out DIR --attn-edge-check [--gpu N] [--expect-bdf 0000:0f:00.0]
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <sstream>
#include <vector>

#include <hip/hip_runtime.h>

#include "device.h"
#include "muse_diag.h"

static int usage(const char * argv0) {
    fprintf(stderr,
            "usage: %s --model FILE --out DIR (--ids FILE | --tokens a,b,c) [--gpu N] [--expect-bdf BDF] [--blocks N] [--seq-cap N]\n"
            "       %s --model FILE --out DIR --attn-edge-check [--gpu N] [--expect-bdf BDF]\n"
            "  diagnostic ladder for muse-glimmer on Ruby's own HIP path; writes DIR/ruby_stages.tsv and the stage\n"
            "  values, and exits nonzero if the run lands on a device other than --expect-bdf or any stage is partial.\n"
            "  --blocks N: 1 (the default) runs block 0 only, which is the accepted bring-up; 4 runs the short prefill\n"
            "  through blocks 0, 1, 2 and 3, each block reading the previous block's residual on the device; 52 runs\n"
            "  every block of a file that declares 52 and then the logits head, writing DIR/logits.f32.bin (every\n"
            "  position's row), DIR/logits_precap.f32.bin (before the scale and cap), one file for the last position,\n"
            "  and DIR/ruby_logits.tsv in the reference driver's per-position row format. Only the checkpoint grid\n"
            "  (blocks 0-3, every 8th, the last, and result_norm) has its values copied back and written at depth; the\n"
            "  other stages keep their rows and say in the table that their values stayed on the device. Any other\n"
            "  value is refused by the diagnostic rather than rounded, because the byte comparison for a block is\n"
            "  written against the block's own attention class.\n"
            "  --decode-one: after the full-depth prefill and its logits, keep every layer's K and V on the card and\n"
            "  feed ONE further token - the id this run's own logits rank first at the last prefill position - in at\n"
            "  absolute position <tokens>, reading the retained rows as its prefix. Nothing already run is re-run:\n"
            "  each projection of that step multiplies one row and each attention call reads <tokens> keys of which it\n"
            "  computed one, and the diagnostic refuses the run if any recorded row of that step describes more than\n"
            "  one token. Its rows are named `<stage>-dec`, its logits land in DIR/logits-dec.f32.bin and\n"
            "  DIR/logits_precap-dec.f32.bin, its one-row table in DIR/ruby_logits_decode.tsv and the per-layer cache\n"
            "  state in DIR/kv_cache.tsv. Requires the full --blocks value: a route that never reaches the logits has\n"
            "  no first greedy token to feed in. Without this flag the run is exactly the run before it - scratch KV,\n"
            "  the same files, the same table.\n"
            "  --decode-n K: the same retained KV run through K greedy single-token steps instead of one. Step 1 feeds\n"
            "  what --decode-one feeds; every later step feeds the id the PREVIOUS step's own logits ranked first, at\n"
            "  the next absolute position, appending one row per layer per step. K is a positive decimal integer, it\n"
            "  is refused together with --decode-one (say it twice: --decode-n 1), and the whole request - prompt plus\n"
            "  K - must stay inside the configured attention window and inside a position count, checked before the KV\n"
            "  is sized. The last step's values keep the `-dec` names above; the FIRST step of a multi-step run keeps\n"
            "  parallel `-dec1` files (logits-dec1.f32.bin, logits_precap-dec1.f32.bin) so its numbers read against a\n"
            "  single-step run's; middle steps record their rows with their extents but write no values. Every step's\n"
            "  row lands in DIR/ruby_logits_decode.tsv keyed by its own position, the ordered trace (step, position,\n"
            "  fed id, next id, margin) in DIR/ruby_decode_trace.tsv, the K consumed ids one per line in\n"
            "  DIR/decode_generated_ids.txt - feed that file plus the prompt to the full recomputation of the same\n"
            "  sequence, never ids copied by hand - and the still-unfed prediction five deep in the printed output.\n"
            "  --seq-cap N: the declared sequence bound, in keys, for a bounded long-context run (CTX-1). Un-given it\n"
            "  is 0, which is the file's own window and every accepted comparison written that way. A bound at least\n"
            "  the window's makes prompt + K keys fit inside the BOUND instead of the window: the retained KV is\n"
            "  sized to it, the sliding blocks clamp per query to the window, and the full-attention blocks read the\n"
            "  whole prefix. A clamped block states the clamp in its own row text (window_applied=left-clamp-per-query\n"
            "  with the visible count and first visible key at the last query). The diagnostic re-validates the bound\n"
            "  against the file's metadata and its ceiling, and refuses a run whose KV + prefill logits would not fit\n"
            "  the card before sizing any of it.\n"
            "  --attn-edge-check: CTX-4's numerical proof of the window clamp, through the actual attention path\n"
            "  (Gemm::attn and the softmax kernel a Muse block calls) on synthetic exact inputs: every key zero, so\n"
            "  the softmax over the VISIBLE keys is uniform and each marked key's one-hot value row must read back\n"
            "  in its own output dimension as its share, while a key dropped by the clamp or by causality reads back\n"
            "  as exact 0.0f. It shows key 0 contributing at query position 2047 and excluded at 2048 in sliding\n"
            "  mode, key 1 included as the new first key there, key 0 retained at 2048 in full (win 0) mode, the\n"
            "  position-2049 key excluded as future at 2048 and visible at 2049, on a nonzero position offset\n"
            "  (pbase 3). Writes DIR/muse_attn_edge.tsv, one row per assertion, and exits nonzero naming the first\n"
            "  failed one. It uploads no weights and needs no prompts; --ids, --tokens, --blocks, --decode-one,\n"
            "  --decode-n and --seq-cap belong to the ladder route it replaces and are refused beside it.\n",
            argv0, argv0);
    return 1;
}

static std::string join_ne(const std::vector<int64_t> & ne) {
    std::string s;
    for (size_t i = 0; i < ne.size(); ++i) { if (i) s += ","; s += std::to_string(ne[i]); }
    return s;
}

// Generation-path prompt batches using a fixed token prefix and a reused
// handle. No cached verification or DFlash proposal is included in these times.
static int packed_widths(int argc, char ** argv) try {
    if (argc != 4) throw std::runtime_error("--packed-widths requires MODEL and comma-separated IDs");
    std::vector<int32_t> ids;
    std::istringstream input(argv[3]);
    for (std::string field; std::getline(input, field, ',');) {
        size_t consumed = 0;
        const int token = std::stoi(field, &consumed);
        if (consumed != field.size() || token < 0) throw std::runtime_error("invalid token ID");
        ids.push_back(token);
    }
    if (ids.size() < 16) throw std::runtime_error("at least 16 token IDs required");
    g9::MuseModel model(argv[2]);
    printf("device,%s\n", model.device_line().c_str());
    printf("M,median_prefill_ms,pending_id,pending_margin\n");
    for (int width : {1, 2, 4, 6, 8, 12, 16}) {
        g9::MuseRunReq req;
        req.ids.assign(ids.begin(), ids.begin() + width);
        req.stop_at = [](int32_t) { return true; };
        const auto warm = model.run(req);
        if (warm.pending < 0 || !warm.ids.empty()) throw std::runtime_error("unexpected prompt-only result");
        std::array<double, 3> ms;
        for (double & value : ms) {
            const auto r = model.run(req);
            if (r.pending != warm.pending || !r.ids.empty()) throw std::runtime_error("unstable prompt-only result");
            value = r.prefill_s * 1000;
        }
        std::sort(ms.begin(), ms.end());
        printf("%d,%.6f,%d,%.9g\n", width, ms[1], warm.pending, warm.pending_margin);
    }
    return 0;
} catch (const std::exception & e) {
    fprintf(stderr, "packed-widths: %s\n", e.what());
    return 1;
}

int main(int argc, char ** argv) {
    if (argc >= 2 && !strcmp(argv[1], "--packed-widths")) return packed_widths(argc, argv);
    std::string model, ids_file, out_dir, want_bdf, tok_str;
    int gpu = -1, blocks = 1;      // 1 = the accepted one-block bring-up, so an unchanged command line is unchanged
    // The cached pass is opt-in and off by default: an unchanged command line cannot ask for retained KV, so
    // it cannot produce a run whose stage table says something different about the cache than the
    // accepted runs do. --decode-one is exactly --decode-n 1; both spellings are tracked until all arguments
    // are parsed, so a request that states the step count in both ways is refused rather than one winning.
    bool decode_one = false;
    int decode_n = 0;
    int seq_cap = 0;   // CTX-1: declared sequence bound in keys; 0 is the file's own window, as every accepted run
    bool attn_edge = false;   // CTX-4: run only the deterministic attention-path edge probe, then exit
    std::string dec_n_txt;   // empty = --decode-n was not given; kept verbatim for the conflict message's text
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
        else if (a == "--blocks") {
            // Compared as text, never parsed. std::stoi accepts numeric prefixes ("4x", "1.9") and throws on
            // anything too large, so parsing here would either start the route the caller did not type or end
            // the process in an uncaught exception before the diagnostic's own handler could name the problem.
            // The full-depth value is spelled from the same constant the diagnostic checks against the file's own
            // block_count, so the command line and the run cannot disagree about what 52 means.
            const std::string v = next("--blocks");
            const std::string full = std::to_string(g9::MUSE_BLOCKS_FULL);
            if (v != "1" && v != "4" && v != full) {
                fprintf(stderr, "g9-muse-diag: --blocks takes exactly 1, 4 or %s, got %s\n", full.c_str(), v.c_str());
                return usage(argv[0]);
            }
            blocks = (v == "4") ? 4 : (v == full) ? g9::MUSE_BLOCKS_FULL : 1;
        }
        else if (a == "--decode-one") {
            if (decode_one) { fprintf(stderr, "g9-muse-diag: --decode-one given twice\n"); return usage(argv[0]); }
            decode_one = true;
        }
        else if (a == "--decode-n") {
            // Compared as text before anything is parsed, the rule --blocks already follows: std::stoi accepts "4x"
            // and "1.9" and throws on the too-long, so parsing first would start a route the caller did not type or
            // end the process before the diagnostic could name the problem. Only a bare positive decimal is a step
            // count; the sequence bound (window, position sum, KV sizing) belongs to the diagnostic, which owns the
            // file metadata this check cannot see. The cap here only refuses absurd lengths on the way in.
            const std::string v = next("--decode-n");
            if (!dec_n_txt.empty()) {
                fprintf(stderr, "g9-muse-diag: --decode-n given more than once (%s then %s)\n",
                        dec_n_txt.c_str(), v.c_str());
                return usage(argv[0]);
            }
            dec_n_txt = v;
            size_t d = 0;
            while (d < v.size() && v[d] >= '0' && v[d] <= '9') ++d;
            if (d == 0 || d != v.size()) {
                fprintf(stderr, "g9-muse-diag: --decode-n takes a positive decimal step count, got %s\n", v.c_str());
                return usage(argv[0]);
            }
            const long long n = std::strtoll(v.c_str(), nullptr, 10);
            if (n < 1 || n > 1000000) {
                fprintf(stderr, "g9-muse-diag: --decode-n takes at least 1 step (0 is what not passing the option "
                                "means) and a sane number; got %s\n", v.c_str());
                return usage(argv[0]);
            }
            decode_n = (int) n;
        }
        else if (a == "--seq-cap") {
            // CTX-1: the declared sequence bound. Text before parsing, the rule --decode-n follows: only a bare
            // positive decimal reaches the diagnostic, which owns whether the bound is at least the file's window,
            // within its ceiling, and covers prompt + steps - this tool cannot see the file's metadata.
            const std::string v = next("--seq-cap");
            size_t d = 0;
            while (d < v.size() && v[d] >= '0' && v[d] <= '9') ++d;
            if (d == 0 || d != v.size()) {
                fprintf(stderr, "g9-muse-diag: --seq-cap takes a positive decimal key count, got %s\n", v.c_str());
                return usage(argv[0]);
            }
            const long long n = std::strtoll(v.c_str(), nullptr, 10);
            if (n < 1 || (int) n > g9::MUSE_SEQ_CAP_MAX) {
                fprintf(stderr, "g9-muse-diag: --seq-cap takes a key count between 1 and %d; got %s\n",
                        g9::MUSE_SEQ_CAP_MAX, v.c_str());
                return usage(argv[0]);
            }
            seq_cap = (int) n;
        }
        else if (a == "--attn-edge-check") attn_edge = true;
        else { fprintf(stderr, "g9-muse-diag: unknown arg %s\n", a.c_str()); return usage(argv[0]); }
    }
    if (attn_edge) {
        // CTX-4: the probe is its own route. It asks the attention path numerical questions and answers nothing
        // else, so the options belonging to the ladder (--ids/--tokens/--blocks/--decode-one/--decode-n/--seq-cap)
        // are refused by name rather than accepted and ignored, exactly as every other mismatch on this tool is.
        if (model.empty() || out_dir.empty()) {
            fprintf(stderr, "g9-muse-diag: --attn-edge-check needs --model FILE (for its window) and --out DIR\n");
            return usage(argv[0]);
        }
        if (!ids_file.empty() || !tok_str.empty() || blocks != 1 || !dec_n_txt.empty() || decode_one || seq_cap != 0) {
            fprintf(stderr, "g9-muse-diag: --attn-edge-check runs only the attention-path edge probe; --ids, --tokens,"
                            " --blocks, --decode-one, --decode-n and --seq-cap belong to the ladder route it replaces\n");
            return usage(argv[0]);
        }
    } else if (model.empty() || out_dir.empty() || (ids_file.empty() && tok_str.empty())) return usage(argv[0]);
    // A step count spelled two ways is a count nobody agreed on: --decode-one IS --decode-n 1, so a command line
    // carrying both states two intentions - even when the text says 1 - and refusal beats choosing. Exactly one
    // spelling survives as the diagnostic's integer; neither gives the prefill-only run it always was.
    if (decode_one && !dec_n_txt.empty()) {
        fprintf(stderr, "g9-muse-diag: --decode-one and --decode-n %s conflict; --decode-one is --decode-n 1, so "
                        "say the count once\n", dec_n_txt.c_str());
        return usage(argv[0]);
    }
    if (decode_one) decode_n = 1;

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
    if (!attn_edge) {
        if (!tok_str.empty()) feed(tok_str);
        else {
            std::ifstream in(ids_file);
            if (!in) { fprintf(stderr, "g9-muse-diag: cannot read %s\n", ids_file.c_str()); return 1; }
            std::string blob((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            feed(blob);
        }
    }
    if (!attn_edge && toks.empty()) { fprintf(stderr, "g9-muse-diag: no token ids read from %s\n", ids_file.c_str()); return 1; }

    if (gpu >= 0) {
        const hipError_t e = hipSetDevice(gpu);
        if (e != hipSuccess) { fprintf(stderr, "g9-muse-diag: hipSetDevice(%d): %s\n", gpu, hipGetErrorString(e)); return 4; }
    }
    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);
    if (ec) { fprintf(stderr, "g9-muse-diag: cannot create %s: %s\n", out_dir.c_str(), ec.message().c_str()); return 1; }

    if (attn_edge) {
        // CTX-4: the numerical proof of the window clamp through the actual attention path. Same discipline as the
        // ladder: the run's own device bus id must equal --expect-bdf or the numbers are not reported.
        try {
            g9::muse_attn_edge_check(model, out_dir);
        } catch (const std::exception & e) {
            fprintf(stderr, "g9-muse-diag: %s\n", e.what());
            return 3;
        }
        const g9::DeviceCaps caps = g9::device_caps();
        if (!want_bdf.empty() && caps.bdf != want_bdf) {
            fprintf(stderr, "g9-muse-diag: ran on bus id %s but %s was required - these numbers are not reported\n",
                    caps.bdf.c_str(), want_bdf.c_str());
            return 5;
        }
        printf("attn-edge: the window clamp's numerical checks were written to %s/muse_attn_edge.tsv (bus id %s)\n",
               out_dir.c_str(), caps.bdf.c_str());
        return 0;
    }

    g9::DiagReport R;
    try {
        R = g9::muse_diagnostic(model, toks, out_dir, blocks, decode_n, seq_cap);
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
    // The chain, stated by the run itself in the order the blocks executed: which block ran, whether it rotated,
    // which attention class it took, and which tensor it read as its input and its residual. This is the line a
    // reader of a four-block run looks at first, because "block 2 fed block 3" is the claim under test and the
    // stage table alone does not say it (every block's rows carry the same names with a different suffix).
    printf("blocks run, in order, each reading the previous block's device output:\n");
    for (const auto & b : R.blocks) printf("   %s\n", b.c_str());
    // The split the file's own pattern produced, counted rather than asserted. On the full-depth route this belongs
    // next to the block list, because "all 52 layers" for this architecture is a claim about two attention classes.
    if (!R.pattern.empty()) printf("pattern of the blocks run: %s\n", R.pattern.c_str());

    const std::string tsv = out_dir + "/ruby_stages.tsv";
    FILE * f = fopen(tsv.c_str(), "wb");
    if (!f) { fprintf(stderr, "g9-muse-diag: cannot write %s\n", tsv.c_str()); return 3; }
    fputs("name\top\tlayer\tdtype\tne\tbytes\tfnv64\tseq_id\tpos_first\tpos_last\tinputs\tfile\n", f);
    size_t stayed = 0;
    for (const auto & s : R.stages) {
        if (s.file.rfind("not-saved", 0) == 0) ++stayed;
        fprintf(f, "%s\t%s\t%d\t%s\t%s\t%lld\t%016llx\t%d\t%d\t%d\t%s\t%s\n",
                s.name.c_str(), s.op.c_str(), s.layer, s.dtype.c_str(), join_ne(s.ne).c_str(), s.bytes,
                s.fnv64, (int) s.seq_id, (int) s.pos_first, (int) s.pos_last, s.inputs.c_str(), s.file.c_str());
        printf("   stage %-12s %-9s layer %2d  ne=%-16s bytes=%-10lld fnv64=%016llx  pos %d..%d\n",
               s.name.c_str(), s.op.c_str(), s.layer, join_ne(s.ne).c_str(), s.bytes, s.fnv64, s.pos_first, s.pos_last);
    }
    const int wc = fclose(f);
    if (wc != 0) { fprintf(stderr, "g9-muse-diag: closing %s failed\n", tsv.c_str()); return 3; }
    printf("stages: %zu, table: %s\n", R.stages.size(), tsv.c_str());
    // Say it out loud rather than leaving a table where some hash columns mean nothing: a row that stayed on the
    // device carries no file and no hash, and its bytes column is the size the stage WOULD have written.
    if (stayed)
        printf("stages whose values stayed on the device (row recorded, no file, no hash): %zu\n", stayed);
    if (R.stages.empty()) { fprintf(stderr, "g9-muse-diag: no stages produced\n"); return 3; }

    // The logits head, on the route that runs it. The row table is written with NO header line and in the reference
    // driver's own per-position format (`<pos> top1=<id> bits=<f32 bits> margin=<top1-top2> rowhash=<fnv64>`), so it
    // sits next to the reference's rows.txt and is read line against line: agreement is top-1 identity with the
    // margin stated where they disagree. The fingerprint below carries the driver's own label because the driver
    // prints one and a reader will look for it, but it is an observation of the whole tensor, not the grade.
    if (!R.logit_rows.empty()) {
        const std::string lf = out_dir + "/ruby_logits.tsv";
        FILE * g = fopen(lf.c_str(), "wb");
        if (!g) { fprintf(stderr, "g9-muse-diag: cannot write %s\n", lf.c_str()); return 3; }
        for (const auto & l : R.logit_rows) fprintf(g, "%s\n", l.c_str());
        if (fclose(g) != 0) { fprintf(stderr, "g9-muse-diag: closing %s failed\n", lf.c_str()); return 3; }
        printf("logits: %s\n   %s\n", R.logits_file.c_str(), R.logits_note.c_str());
        printf("   pre-cap copy (after the projection, before the scale and cap): %s\n",
               R.logits_precap_file.c_str());
        printf("   last position kept separately: %s\n", R.logits_last_file.c_str());
        printf("   logits fingerprint (all positions, raw float bits): %s\n", R.logits_fingerprint.c_str());
        printf("   per-position rows: %zu, table: %s (no header: it diffs line against the reference's rows.txt)\n",
               R.logit_rows.size(), lf.c_str());
        // The last prefill row ranked five deep, from this run's own capped logits. The row table gives the first two
        // places; a next token that differs from another run's is only interpretable against how far behind the third,
        // fourth and fifth actually were.
        if (!R.logit_top5.empty()) {
            printf("   position %d ranked five deep (margin_from_top1 in logit units):\n", R.tokens - 1);
            for (const auto & l : R.logit_top5) printf("      %s\n", l.c_str());
        }
    }

    // The cached greedy pass, if it ran. Its logits table is written in the same headerless format as the prefill's
    // and holds one line PER STEP, each keyed by that step's OWN absolute position, so the rows read against the
    // prefill rows before them without any row being reinterpreted or renumbered; the step trace beside it is the
    // loop's ordered result at one line per step.
    if (R.decode_ran) {
        // The LAST step's block lines, under their own heading: the list above belongs to the prefill chain, a
        // reader counts that list to check the depth, and every step of the pass ran the same block sequence
        // (decode_note states that in the run's own words). Same function, same format, so the two lists read line
        // against line and show the same pattern deciding rotary and the mask a token at a time.
        printf("cached pass blocks run (the LAST step; every step ran the same sequence), each reading the "
               "previous block's device output:\n");
        for (const auto & b : R.decode_blocks) printf("   %s\n", b.c_str());
        const std::string df = out_dir + "/ruby_logits_decode.tsv";
        FILE * g = fopen(df.c_str(), "wb");
        if (!g) { fprintf(stderr, "g9-muse-diag: cannot write %s\n", df.c_str()); return 3; }
        for (const auto & l : R.decode_logit_rows) fprintf(g, "%s\n", l.c_str());
        if (fclose(g) != 0) { fprintf(stderr, "g9-muse-diag: closing %s failed\n", df.c_str()); return 3; }
        // The trace table on disk was written by the diagnostic (one strict writer for the pass' own text
        // siblings); here it is echoed so the run's output can be read without opening the directory.
        printf("cached greedy pass: %d step(s), last token (id %d) fed at absolute position %d through the retained KV\n",
               R.decode_steps, (int) R.decode_token, (int) R.decode_pos);
        printf("   %s\n", R.decode_note.c_str());
        printf("   ordered trace (step pos fed next margin), table: %s\n", R.decode_trace_file.c_str());
        printf("      %s\n", "step\tabs_pos\tfed_id\tnext_id\tmargin_top1_minus_top2");
        for (const auto & l : R.decode_trace) printf("      %s\n", l.c_str());
        printf("   consumed ids, one per line (prompt + these = the sequence a full recomputation must rerun): %s\n",
               R.decode_generated_ids_file.c_str());
        printf("   last step's logits: %s\n", R.decode_logits_file.c_str());
        printf("   pre-cap copy (after the projection, before the scale and cap): %s\n", R.decode_precap_file.c_str());
        printf("   its final norm: %s\n",
               R.decode_result_norm_file.empty() ? "row recorded, values not in the checkpoint grid"
                                                 : R.decode_result_norm_file.c_str());
        if (!R.decode_first_logits_file.empty()) {
            // Only a multi-step pass has these: the first step kept its own files precisely so its numbers can be
            // put against a single-step run's `-dec` bytes at the same position.
            printf("   first step's logits (against a single-step run's `-dec` pair): %s\n",
                   R.decode_first_logits_file.c_str());
            printf("   first step's pre-cap copy: %s\n", R.decode_first_precap_file.c_str());
            printf("   first step's final norm: %s\n",
                   R.decode_first_result_norm_file.empty() ? "row recorded, values not in the checkpoint grid"
                                                           : R.decode_first_result_norm_file.c_str());
        }
        printf("   per-step rows: %zu entries, table: %s (no header: it diffs line against the reference's rows.txt)\n",
               R.decode_logit_rows.size(), df.c_str());
        if (!R.decode_top5.empty()) {
            printf("   position %d ranked five deep (margin_from_top1 in logit units): NOT FED, this pass' next "
                   "prediction\n", (int) R.decode_pos);
            for (const auto & l : R.decode_top5) printf("      %s\n", l.c_str());
        }
        printf("retained KV: %s\n   %s\n", R.decode_kv_tsv.c_str(), R.kv_note.c_str());
    }
    return 0;
}
