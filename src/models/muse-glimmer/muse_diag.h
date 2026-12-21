// Diagnostic forward for muse-glimmer on Ruby's own g9core/HIP path. This is NOT a runtime: g9-gen, g9-server and
// g9-info keep refusing a Muse file ("metadata parsed, no runtime wired"), nothing here is reachable from generation,
// and the only entry point is tools/g9-muse-diag. It runs the first rungs of the parity ladder - the Q3_K embedding row
// decode and the unweighted embedding RMSNorm, then block 0's pre-attention norm and its four IQ2_S projections
// (q, k, v, gate) - and writes every stage's rows keyed by absolute position and sequence id, so a stage can be matched
// against the pinned reference's capture by operation and inputs rather than by a name either side invented.
// It also states which device it ran on (PCI bus id) and which kernel path each matrix actually took.
#pragma once
#include <string>
#include <vector>
#include <cstdint>

namespace g9 {

struct StageRow {
    std::string name;         // this diagnostic's own label
    std::string op;           // the operation that produced it: GET_ROWS, RMS_NORM, MULMAT
    int layer = -1;
    std::string dtype;        // f32 for every stage this writes
    std::vector<int64_t> ne;  // logical extents, rows outermost
    long long bytes = 0;
    unsigned long long fnv64 = 0;
    int32_t seq_id = 0;
    int32_t pos_first = -1, pos_last = -1;
    std::string inputs;       // the tensors this stage consumed, which is what makes it matchable
    std::string file;         // stage values, raw f32, written under the out directory
};

struct DiagMatrix {
    std::string name;         // the GGUF tensor
    std::string type;         // ggml type name
    std::string layout;       // how Weights::load uploaded it
    std::string kernel_gap;   // "" when the engine has decode and prefill kernels for it, else why not
    bool int8_path = false;   // the prefill runs on quantised activations
};

struct DiagReport {
    int device_index = -1;
    std::string device_name, device_bdf, device_arch, device_target, matrix_units;
    int tokens = 0;
    std::vector<StageRow> stages;
    std::vector<DiagMatrix> matrices;
};

// Runs the diagnostic over `tokens` at absolute positions 0 .. n-1 for sequence id 0, writing stage values and a
// ruby_stages.tsv under out_dir. Throws if the file is not muse-glimmer, if a stage cannot be produced, or if any
// write does not land in full - a partial stage file is a failure, never a smaller success.
DiagReport muse_diagnostic(const std::string & model_path, const std::vector<int32_t> & tokens,
                           const std::string & out_dir);

} // namespace g9
