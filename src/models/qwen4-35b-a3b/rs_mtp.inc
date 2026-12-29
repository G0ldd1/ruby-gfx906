// rs_mtp.inc (included by qwen35.hip after qwen4_rsplit.inc, inside namespace g9): Qwen4's MTP draft head on the two-card
// row split (G9_RSPLIT). Switch G9_RS_MTP, default on; G9_RS_MTP=0 is v2's path exactly (nothing below runs, nothing is cut).
//
// 1. The head's input h. v2 (ts_h) sends rank 0's rows to rank 1 through k_ts_sum: an exchange at the start of every draft
//    step, so each card waits for the other before the step can start. When h is a row of the engine's own h buffers
//    (h_n / h_dec: hbuf_, the trunk's final residual; mtp_h: mtph_, the head's own), rank 1 already holds the same bits in
//    its own copy (the residual is mirrored: both cards run the same kernels on the same whole inputs), so each rank reads
//    its own and neither waits. k_rs_mtp_h writes h + 0.0f, which is what k_ts_sum forms from h and the zeroed half
//    (-0 -> +0, every other value unchanged): the same bits as v2. Rows a caller assembled on rank 0 alone (hcat, hpend,
//    a server's own buffers) still go through ts_h. Rank 0 decides from the caller's pointer before the fan-out
//    (rs_mtp_tag), so both ranks take the same path and the exchange sequence numbers stay in step.
// 2. The head's routed experts (G9_RS_MTP_MOE, default on with G9_RS_MTP). v2 keeps them whole on both cards: both read
//    every chosen expert in full and each card holds all 256. With an all-Q8_0 head file (mtp-*-Q8_0.gguf) they are now
//    cut by output rows like the trunk's (rs_slice) and run in k_ffn (q4_moe_rs): each card reads half of each chosen
//    expert, router + experts + shared expert + both exchanges in one launch, and each card holds half of the head's
//    experts. k_ffn's Q8_0 sums are k_q4_gu<Q8_0> / k_q4_down<Q8_0>'s (same superblock order, same 8-wave reduction, same
//    weighted sum) and its router is k_q4_router(_b)'s, as for the trunk: bit for bit. A head's pairs over more than
//    mv_cols_ columns (prompt chunks) take layer_moe's row-split path, as the trunk's do.
//    G9_RS_MTP_MOE=0: the experts stay whole (part 1 only).
// 3. A head on a model k_ffn does not take (G9_RS_MTP_GEN, default on with G9_RS_MTP): Flash-Next (512 experts, top 10,
//    ff 640, E 2560; its head file's routed experts are Q8_0, 3 x 0.89 GB mirrored on both cards today) has them cut
//    by output rows as the trunk's, and layer_moe's generic row-split path runs them (grouped matvecs on this card's
//    half rows, SwiGLU on Fr rows, the halves joined before down: the trunk's path on such a model, branch fn-rs).
//    Each number is still computed whole by one card with the one-card kernel, so the drafts are those of the mirrored
//    head; each card holds half (~1.34 GB a card back). Without that generic path (fn-2card alone) a cut head throws
//    as the trunk does. G9_RS_MTP_GEN=0: mirrored, as before.

static bool rs_mtp_on() {
    static const bool on = !getenv("G9_RS_MTP") || atoi(getenv("G9_RS_MTP")) != 0;
    return on;
}
static bool rs_mtp_moe_on() {
    static const bool on = rs_mtp_on() && (getenv("G9_RS_MTP_MOE") && atoi(getenv("G9_RS_MTP_MOE")) != 0);
    return on;
}
static bool rs_mtp_gen_on() {
    static const bool on = rs_mtp_on() && (!getenv("G9_RS_MTP_GEN") || atoi(getenv("G9_RS_MTP_GEN")) != 0);
    return on;
}
// the experts k_ffn takes (Qwen4's): their MTP block is cut under G9_RS_MTP_MOE; any other qwen4 MoE model's under
// G9_RS_MTP_GEN (part 3)
static bool rs_mtp_kffn_shape(const QwenConfig & c) {
    return c.n_expert == rs::NE && c.n_expert_used == rs::KX && c.expert_ff == rs::FF && c.n_embd == Q4_E;
}
static bool rs_mtp_cut_on(const QwenConfig & c) {
    if (!c.qwen4 || !c.moe || c.gate_up_merged) return false;
    return rs_mtp_kffn_shape(c) ? rs_mtp_moe_on() : rs_mtp_gen_on() && c.expert_ff % 128 == 0;   // Fr: whole 64-row groups
}

namespace rsm {
// which engine buffer the h of the running fanned mtp() call is in: 0 hbuf_, 1 mtph_ (-1: none, ts_h). Rank 0 writes it
// before ts_run posts the job (the post's mutex orders the write before rank 1 reads it) and clears it after both returned.
struct Tag { const TsComm * c = nullptr; int buf = -1; size_t off = 0; };
static Tag tag;
struct Scope { ~Scope() { tag = Tag{}; } };
} // namespace rsm

// d = s + 0.0f: k_ts_sum's sum with a zero half (fadd x, +0.0 is not folded without no-signed-zeros: -0 -> +0 as there)
__global__ void __launch_bounds__(256) k_rs_mtp_h(const float * __restrict__ s, float * __restrict__ d, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) d[i] = s[i] + 0.0f;
}

// rs_slice's hook: the MTP block's routed experts, cut as the trunk's: an all-Q8_0 head of k_ffn's shape (part 2), any quantized head of another qwen4 MoE model (part 3)
static bool rs_mtp_cut(const QwenConfig & c, const TensorInfo & t) {
    if (!rs_mtp_cut_on(c)) return false;
    if (rs_mtp_kffn_shape(c) ? t.type != GGML_TYPE_Q8_0 : !ggml_is_quantized(t.type)) return false;   // k_ffn: Q8_0; the generic path: any quant
    if (t.name.rfind("blk.", 0) != 0 || std::stoi(t.name.substr(4)) != c.n_layer) return false;
    const std::string & n = t.name;
    auto ends = [&](const char * s) { const size_t k = strlen(s); return n.size() >= k && n.compare(n.size() - k, k, s) == 0; };
    return ends(".ffn_gate_exps.weight") || ends(".ffn_up_exps.weight") || ends(".ffn_down_exps.weight");
}

// rank 0, before a fanned mtp(): which engine buffer h is in (null: clear)
void Qwen35::rs_mtp_tag(const float * h) {
    rsm::tag = rsm::Tag{};
    if (!h || !rs_ || !comm_ || ts_rank_ != 0 || !c_.qwen4 || !rs_mtp_on()) return;
    auto in = [&](const DevBuf & b) { const float * p = b.as<float>(); return b.p && h >= p && h < p + b.n / 4; };
    if (in(hbuf_)) rsm::tag = rsm::Tag{comm_, 0, (size_t) (h - hbuf_.as<float>())};
    else if (in(mtph_)) rsm::tag = rsm::Tag{comm_, 1, (size_t) (h - mtph_.as<float>())};
}

// q4_mtp's input rows: this rank's own copy when rank 0 tagged one (no exchange), else ts_h
const float * Qwen35::rs_mtp_h(const float * h, size_t n) {
    const rsm::Tag t = rsm::tag;
    if (!comm_ || !rs_ || t.c != comm_ || t.buf < 0) return ts_h(h, n);
    const DevBuf & b = t.buf ? mtph_ : hbuf_;   // the same sizes on both ranks: the same decision
    if (t.off + n > b.n / 4 || n * 4 > ts_hin_.n) return ts_h(h, n);
    float * d = ts_hin_.as<float>();
    k_rs_mtp_h<<<(unsigned) ((n + 255) / 256), 256, 0, st_>>>(b.as<float>() + t.off, d, (int) n);
    return d;
}

// layer_moe's hook: the MTP block's experts were cut at load (rs_mtp_cut): its FFN runs as a row-split layer
bool Qwen35::rs_mtp_moe(int il) const {
    if (!rs_ || il != c_.n_layer || !rs_mtp_cut_on(c_)) return false;
    const std::string n = L(il, "ffn_gate_exps.weight");
    const DevMat * W = w_.find_mat(n);
    if (!W && mf_) W = mw_.find_mat(n);
    return W && 2 * W->L.N == c_.expert_ff;
}
