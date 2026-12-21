#!/usr/bin/env python3
"""Metadata fixtures for the muse-glimmer record in src/core/config.cpp: every case states the outcome the parser must
produce, and the suite checks the outcome exactly - the process status and the diagnostic - not merely that the process
"did something".

Reference semantics under test (llama.cpp v1.2.0): src/models/muse-glimmer.cpp:13 calls load_swa_pattern(ml, 4);
src/llama-model.cpp:4325-4332 returns as soon as the pattern is an array, and its array reader copies only the values a
file supplies, so a short array is never tiled; only a non-array key takes the scalar interval of
src/llama-hparams.cpp set_swa_pattern (full attention every Nth block), defaulting to 4.

A successful case asserts parsed values: the block census, the vocabulary, the exact list of full-attention indices, and
the numeric constants the record is supposed to fix. A failed case asserts the specific reason, the exit status 1, and
that the tool did not crash (a signal is a failure of the suite, not a rejection).

Run: python3 -I tests/museneg.py    (REPO defaults to this checkout; scratch is a fresh directory per run)
"""
import os
import shutil
import struct
import subprocess
import sys
import tempfile

REPO = os.environ.get("G9_REPO", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ARCH = "muse-glimmer"
P = ARCH + "."
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf_fixture import STR, U32, I32, ARR, F32, U64, I64, F64, kv, write_gguf, s

N_LAYER, EMBD, FF, VOCAB = 52, 32, 16, 8
N_HEAD, N_KV, HEAD_DIM, SWA = 4, 2, 4, 4          # grouped-query: 4 q heads over 2 kv heads, q_dim 16 within embd 32
TOKENS = ["t%d" % i for i in range(VOCAB)]


def arr_bool(key, vals):
    """an array of bool elements, the type the shipped files use."""
    return s(key) + struct.pack("<I", ARR) + struct.pack("<I", 7) + struct.pack("<Q", len(vals)) + \
        b"".join(struct.pack("<b", 1 if v else 0) for v in vals)


def arr_str(key, vals):
    return s(key) + struct.pack("<I", ARR) + struct.pack("<I", STR) + struct.pack("<Q", len(vals)) + b"".join(s(v) for v in vals)


def full_at_four():
    """the shipped pattern: the fourth block of every group of four is full attention."""
    return [i % 4 != 3 for i in range(N_LAYER)]


def meta(swa="array4", rope_swa=None, post_key=None, eps=None, softcap=True, scale=None, dims=None,
         vocab_key=True, tokens=True, head=N_HEAD, kvh=N_KV, vlen=None, klen=None, override=None, extra=None):
    hd = HEAD_DIM if klen is None else klen
    spec = [("general.architecture", STR, ARCH),
            (P + "block_count", U32, N_LAYER),
            (P + "embedding_length", U32, EMBD),
            (P + "feed_forward_length", U32, FF),
            (P + "context_length", U32, 4096),
            (P + "attention.head_count", U32, head),
            (P + "attention.head_count_kv", U32, kvh),
            (P + "attention.key_length", U32, hd),
            (P + "attention.value_length", U32, hd if vlen is None else vlen),
            (P + "attention.sliding_window", U32, SWA),
            (P + "attention.layer_norm_rms_epsilon", F32, 1e-5 if eps is None else eps),
            (P + "logit_scale", F32, 0.1961161345243454 if scale is None else scale),
            (P + "rope.freq_base", F32, 500000.0)]
    if override:                       # replace a base entry with a wider type, U64 (tag 10) or I64 (tag 11)
        spec = [x for x in spec if x[0] not in override] + [(k, t, v) for k, (t, v) in override.items()]
    m = [kv(*x) for x in spec]
    if softcap:
        m.append(kv(P + "final_logit_softcapping", F32, 20.0))
    if swa == "array4":
        m.append(arr_bool(P + "attention.sliding_window_pattern", full_at_four()))
    elif swa == "short_array":
        m.append(arr_bool(P + "attention.sliding_window_pattern", full_at_four()[:4]))
    elif swa == "wrong_len":
        m.append(arr_bool(P + "attention.sliding_window_pattern", full_at_four()[:50]))
    elif swa == "uniform":
        m.append(arr_bool(P + "attention.sliding_window_pattern", [True] * N_LAYER))
    elif swa == "scalar":
        m.append(kv(P + "attention.sliding_window_pattern", U32, 4))
    elif swa == "scalar3":
        m.append(kv(P + "attention.sliding_window_pattern", U32, 3))
    # swa == "absent": no pattern key at all, the reference default of 4 applies
    if rope_swa is not None:
        m.append(kv(P + "rope.freq_base_swa", F32, rope_swa))
    if post_key is not None:
        m.append(kv(P + "post_norm_rms_epsilon", F32, post_key))
    if dims is not None:
        m.append(kv(P + "rope.dimension_count", U32, dims))
    if vocab_key:
        m.append(kv(P + "vocab_size", U32, VOCAB if vocab_key is True else vocab_key))
    if tokens:
        m.append(arr_str("tokenizer.ggml.tokens", TOKENS))
    if extra:
        m.extend(extra)
    return m


def tensors(drop=(), tied=False, q_in=None, q_out=None, extra_dims=False, embd_rows=None, out_rows=None,
            gate_w=None, norm_w=None, hd=None):
    hd = HEAD_DIM if hd is None else hd
    t = [("token_embd.weight", [EMBD, embd_rows or VOCAB]), ("output_norm.weight", [EMBD])]
    if not tied:
        t.append(("output.weight", [EMBD, out_rows or embd_rows or VOCAB]))
    for b in range(N_LAYER):
        p = "blk.%d." % b
        want = [(p + "attn_norm.weight", [EMBD]),
                (p + "attn_q.weight", [EMBD if q_in is None else q_in, N_HEAD * hd if q_out is None else q_out]),
                (p + "attn_k.weight", [EMBD, N_KV * hd]),
                (p + "attn_v.weight", [EMBD, N_KV * hd]),
                (p + "attn_gate.weight", [EMBD, N_HEAD * hd if gate_w is None else gate_w]),
                (p + "attn_output.weight", [N_HEAD * hd, EMBD]),
                (p + "attn_q_norm.weight", [hd]),
                (p + "attn_k_norm.weight", [hd]),
                (p + "post_attention_norm.weight", [EMBD if norm_w is None else norm_w]),
                (p + "ffn_norm.weight", [EMBD]),
                (p + "ffn_up.weight", [EMBD, FF]),
                (p + "ffn_gate.weight", [EMBD, FF]),
                (p + "ffn_down.weight", [FF, EMBD]),
                (p + "post_ffw_norm.weight", [EMBD])]
        for n, ne in want:
            if n in drop:
                continue
            t.append((n, ne + [2, 1] if extra_dims and n.endswith("attn_q.weight") else ne))
    return t


FULL_ARRAY = " ".join(str(i) for i in range(3, N_LAYER, 4))        # the array pattern: 3, 7, 11, ...
# set_swa_pattern with dense_first = false (llama-hparams.cpp:15, the default at llama-hparams.h:483): a block is
# windowed when b % iv < iv - 1, so the full blocks land on the last position of each group - 3, 7, ... for iv 4.
FULL_SCALAR = " ".join(str(i) for i in range(3, N_LAYER, 4))       # set_swa_pattern(4): 3, 7, 11, ...
FULL_THREE = " ".join(str(i) for i in range(2, N_LAYER, 3))        # set_swa_pattern(3): 2, 5, 8, ...
KV_DIM = N_KV * HEAD_DIM
N_FULL, N_SWA = N_LAYER // 4, N_LAYER - N_LAYER // 4
KV_ALL = 2 * N_LAYER * KV_DIM * 2 / 1024.0        # the same arithmetic the record does
KV_GROW = 2 * N_FULL * KV_DIM * 2 / 1024.0
RING_MB = 2 * N_SWA * SWA * KV_DIM * 2 / 1e6
GOOD_SHAPE = ["muse-glimmer: 52 layers, embd 32, ff 16, vocab 8 (untied output), ctx 4096",
              "attention: 4 q / 2 kv heads x 4 (grouped x2), gate on every block, qk-norm, rope 4 of 4 dims",
              "sliding window 4 on 39 blocks (RoPE), full attention with NoPE on 13: " + FULL_ARRAY + "  (every fourth block)",
              "cache: f16 KV %g KiB/token if every block kept its history (all-layer equivalent), %g KiB/token growing"
              " with the prompt on the 13 full blocks, plus %g MB of fixed windows (39 x 4)" % (KV_ALL, KV_GROW, RING_MB),
              "logits: scale 0.196116 then tanh(x/20.000000)*20.000000, rope base 500000.000000, eps 1e-05 and post-norm 1e-08"]

CASES = [
    # (name, what must happen, expected status, expected fragments, metadata, tensors)
    ("good_array", "a 52-element boolean array is the shipped form", 0, GOOD_SHAPE, meta(), tensors()),
    ("scalar_interval", "a scalar pattern takes the reference interval, dense_first false: full at 3, 7, 11 ...", 0,
     ["full attention with NoPE on 13: " + FULL_SCALAR], meta(swa="scalar"), tensors()),
    ("interval_three", "a second interval proves the phase comes from the rule, not from a hardcoded four", 0,
     ["full attention with NoPE on 17: " + FULL_THREE + "  (not the every-fourth form)"],
     meta(swa="scalar3"), tensors()),
    ("pattern_absent", "no pattern key: the reference default interval of 4, full at 3, 7, ...", 0,
     ["full attention with NoPE on 13: " + FULL_SCALAR], meta(swa="absent"), tensors()),
    ("short_array", "a 4-element array is never tiled; this port requires one flag per block", 1,
     ["must hold one flag per block"], meta(swa="short_array"), tensors()),
    ("wrong_len_array", "50 flags for 52 blocks", 1, ["must hold one flag per block"], meta(swa="wrong_len"), tensors()),
    ("uniform_array", "every block the same kind", 1, ["the pattern makes every block the same kind"],
     meta(swa="uniform"), tensors()),
    ("rope_freq_swa", "distinct base and windowed frequencies, both reported", 0,
     ["rope base 500000.000000 / windowed 1000000.000000"], meta(rope_swa=1e6), tensors()),
    ("post_key_ignored", "a file stating a different post-norm epsilon does not change the effective value", 0,
     ["post-norm 1e-08 (the reference constant; a file key of the same name is ignored)"],
     meta(post_key=0.5), tensors()),
    ("rope_dims_explicit", "an explicit rotary width of the head width", 0, ["rope 4 of 4 dims"],
     meta(dims=HEAD_DIM), tensors()),
    ("rope_dims_odd", "an odd rotary width is rejected before narrowing", 1, ["even width no larger than the head width"],
     meta(dims=3), tensors()),
    ("rope_dims_wide", "a rotary width larger than the head is rejected by the bound before narrowing", 1,
     ["dimension_count out of range"], meta(dims=HEAD_DIM + 4), tensors()),
    ("vocab_conflict", "vocab_size and both tables say 9 while the token table holds 8", 1,
     ["vocab_size != tokenizer.ggml.tokens length"], meta(vocab_key=9), tensors(embd_rows=VOCAB + 1)),
    ("no_token_table", "neither vocab_size nor a token table: the vocabulary cannot be derived", 1,
     ["tokenizer.ggml.tokens is absent or not a string array"], meta(vocab_key=False, tokens=False), tensors()),
    ("kv_ne_q", "value_length differs from key_length", 1, ["key_length != value_length"], meta(vlen=HEAD_DIM + 2), tensors()),
    ("gqa_indivisible", "head_count is not a multiple of head_count_kv", 1, ["not a multiple of head_count_kv"],
     meta(head=5), tensors(q_out=5 * HEAD_DIM)),
    ("odd_head_dim", "an odd head width cannot rotate in pairs", 1, ["must be even"], meta(klen=3), tensors(hd=3)),
    ("q_input_width", "the wrong input width with the right output width is caught on the input axis", 1,
     ["blk.0.attn_q.weight shape vs the published dimensions"], meta(), tensors(q_in=EMBD + 1)),
    ("q_output_width", "the wrong output width is caught on the output axis", 1,
     ["blk.0.attn_q.weight shape vs the published dimensions"], meta(), tensors(q_out=N_HEAD * HEAD_DIM + 1)),
    ("extra_dims", "a projection with a non-singleton third dimension", 1,
     ["blk.0.attn_q.weight has extra non-singleton dimensions"], meta(), tensors(extra_dims=True)),
    ("gate_width", "the gate is wider than head_count x key_length", 1,
     ["blk.0.attn_gate.weight shape vs the published dimensions"], meta(), tensors(gate_w=N_HEAD * HEAD_DIM + 1)),
    ("norm_width", "a post-attention norm of the wrong width", 1,
     ["blk.0.post_attention_norm.weight must be one vector of the published width"], meta(), tensors(norm_w=EMBD + 1)),
    ("tied_output", "no output.weight", 1, ["no output.weight (this arch publishes an untied output)"],
     meta(), tensors(tied=True)),
    ("embd_rows", "token_embd has one row more than the vocabulary", 1,
     ["token_embd.weight shape vs the published dimensions"], meta(), tensors(embd_rows=VOCAB + 1)),
    ("missing_norm", "block 7 has no post_ffw_norm.weight", 1, ["missing tensor blk.7.post_ffw_norm.weight"],
     meta(), tensors(drop=("blk.7.post_ffw_norm.weight",))),
    ("eps_zero", "a metadata epsilon of 0", 1, ["attention.layer_norm_rms_epsilon must be a number in (0, 1)"],
     meta(eps=0.0), tensors()),
    ("eps_f64_huge", "an epsilon written as a double that float cannot hold", 1, ["representable as float"],
     meta(override={P + "attention.layer_norm_rms_epsilon": (F64, 1e300)}), tensors()),
    ("scale_negative", "a negative logit scale", 1, ["logit_scale must be a positive number"],
     meta(scale=-1.0), tensors()),
    # the double clears its own bound and the float it becomes does not: each of these is a legal-looking number in
    # the file that would reach the runtime as zero, and zero means something else entirely for each key
    ("eps_underflow", "an epsilon of 1e-50 is above zero as a double and 0.0f in the runtime", 1,
     ["attention.layer_norm_rms_epsilon underflows to zero as float"],
     meta(override={P + "attention.layer_norm_rms_epsilon": (F64, 1e-50)}), tensors()),
    ("scale_underflow", "a logit scale of 1e-50 would reach the sampler as a zero scale", 1,
     ["logit_scale underflows to zero as float"],
     meta(override={P + "logit_scale": (F64, 1e-50)}), tensors()),
    ("softcap_underflow", "a softcap of 1e-50 would become the 0 that means no cap at all", 1,
     ["final_logit_softcapping underflows to zero as float"],
     meta(softcap=False, override={P + "final_logit_softcapping": (F64, 1e-50)}), tensors()),
    ("rope_base_rounds_one", "a rope base of 1 + 1e-10 is above one as a double and exactly 1.0f in the runtime", 1,
     ["rope.freq_base rounds to exactly 1.0 as float"],
     meta(override={P + "rope.freq_base": (F64, 1.0 + 1e-10)}), tensors()),
    ("rope_swa_rounds_one", "the windowed rope base is guarded on its own, not only through the primary key", 1,
     ["rope.freq_base_swa rounds to exactly 1.0 as float"],
     meta(override={P + "rope.freq_base_swa": (F64, 1.0 + 1e-10)}), tensors()),
    ("no_softcap", "no softcap key: the logits line says so and nothing divides by zero", 0,
     ["logits: scale 0.196116 (no softcap)"], meta(softcap=False), tensors()),
    ("fit_refused", "an explicit fit request names the gap and returns a distinct status, not silence", 2,
     ["muse-glimmer: no fit estimate is available for this architecture yet"], meta(), tensors()),
    # validated before narrowing: each value would fold into a plausible int32 dimension through a cast
    ("embd_wide", "an embedding length of 2^32 + 32 narrows to the fixture width", 1, ["embedding_length out of range"],
     meta(override={P + "embedding_length": (U64, (1 << 32) + EMBD)}), tensors()),
    ("block_count_wide", "a block count of 2^32 + 52 is bounded before any array is expanded", 1,
     ["block_count out of range"], meta(override={P + "block_count": (U64, (1 << 32) + N_LAYER)}), tensors()),
    ("key_len_wide", "a key length of 2^32 + 4 would fold to a valid head width", 1, ["key_length out of range"],
     meta(override={P + "attention.key_length": (U64, (1 << 32) + HEAD_DIM),
                    P + "attention.value_length": (U64, (1 << 32) + HEAD_DIM)}), tensors()),
    ("rot_wide", "a rotary width of 2^32 + 4 is bounded before the cast", 1, ["dimension_count out of range"],
     meta(override={P + "rope.dimension_count": (U64, (1 << 32) + 4)}), tensors()),
    ("ctx_wide", "a context length of 2^40 is out of range", 1, ["context_length out of range"],
     meta(override={P + "context_length": (U64, 1 << 40)}), tensors()),
    ("window_wide", "a sliding window of 2^40 is bounded before it reaches the cache arithmetic", 1,
     ["sliding_window out of range"], meta(override={P + "attention.sliding_window": (U64, 1 << 40)}), tensors()),
    # the signed sibling of the wide tests above: gguf INT64 is tag 11, not tag 10, and a negative width must be
    # refused by its own value rather than surviving a cast or wrapping into a plausible dimension
    ("embd_signed_neg", "an embedding length of -1 written as INT64 is refused, not folded into a width", 1,
     ["embedding_length out of range"], meta(override={P + "embedding_length": (I64, -1)}), tensors()),
    ("block_count_signed_neg", "a block count of -52 written as INT64 is refused before any array is read", 1,
     ["block_count out of range"], meta(override={P + "block_count": (I64, -52)}), tensors()),
]

# The names the suite must cover, spelled out independently of CASES: a count alone would let a duplicate stand in for
# an omitted case.
REQUIRED = {
    "good_array", "scalar_interval", "interval_three", "pattern_absent", "short_array", "wrong_len_array",
    "uniform_array", "rope_freq_swa", "post_key_ignored", "rope_dims_explicit", "rope_dims_odd", "rope_dims_wide",
    "vocab_conflict", "no_token_table", "kv_ne_q", "gqa_indivisible", "odd_head_dim", "q_input_width",
    "q_output_width", "extra_dims", "gate_width", "norm_width", "tied_output", "embd_rows", "missing_norm",
    "eps_zero", "eps_f64_huge", "scale_negative", "no_softcap", "fit_refused", "embd_wide", "block_count_wide",
    "key_len_wide", "rot_wide", "ctx_wide", "window_wide", "embd_signed_neg", "block_count_signed_neg",
    "eps_underflow", "scale_underflow", "softcap_underflow", "rope_base_rounds_one", "rope_swa_rounds_one",
}

# a case that needs more than the bare path on the command line
ARGS = {"fit_refused": ["--fit", "30"]}


def run(name, path, want_status, want_frags, args=()):
    """one case: exact status, exact diagnostic, and no crash accepted as a rejection."""
    try:
        r = subprocess.run(["bash", "scripts/run.sh", "build/bin/g9-info", path] + list(args), cwd=REPO,
                           capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        return "timeout after 900 s"
    except FileNotFoundError as e:
        return "cannot start the tool: %s" % e
    out, err = r.stdout or "", r.stderr or ""
    if r.returncode < 0:
        return "killed by signal %d (a crash is not a rejection)" % -r.returncode
    if want_status == 0:
        if r.returncode != 0:
            return "expected exit 0, got %d: %s" % (r.returncode, (err.strip().splitlines() or [""])[0][:120])
        miss = [x for x in want_frags if x not in out]
        if miss:
            return "loaded, but the report is missing: %s" % miss[0][:120]
        return ""
    if r.returncode != want_status:
        return "expected exit %d, got %d" % (want_status, r.returncode)
    hit = [x for x in want_frags if x in (err + "\n" + out)]
    if len(hit) != len(want_frags):
        want = want_frags[0]
        said = (err.strip().splitlines() or ["<no output>"])[-1][:160]
        return "refused, but not with the expected reason (want %r, said %r)" % (want[:60], said[:120])
    return ""


SCRATCH_PREFIX = "museneg-"


def make_scratch():
    """Allocate scratch. G9_MUSE_WORK, when given, is only ever a PARENT: the suite creates a unique child it owns and
    removes that child and nothing else. A caller-supplied existing directory is never deleted."""
    parent = os.path.abspath(os.environ.get("G9_MUSE_WORK") or os.path.join(REPO, "build"))
    os.makedirs(parent, exist_ok=True)          # creating a parent is safe; deleting one is not
    return tempfile.mkdtemp(prefix=SCRATCH_PREFIX, dir=parent)


def parent_dir():
    """The scratch parent must be passed in; it is never defaulted. A silent default could point cleanup at a shared
    directory the suite did not create."""
    p = os.environ.get("G9_MUSE_WORK")
    if not p:
        raise RuntimeError("G9_MUSE_WORK must name the parent directory for fixtures "
                           "(for example: G9_MUSE_WORK=$PWD/build python3 -I tests/museneg.py)")
    return os.path.abspath(p)


def make_scratch():
    parent = parent_dir()
    os.makedirs(parent, exist_ok=True)          # creating a parent is safe; deleting one is not
    return tempfile.mkdtemp(prefix=SCRATCH_PREFIX, dir=parent)


def drop_scratch(work):
    """Remove only a directory this process created under the parent, and say so if that did not happen."""
    try:
        parent = parent_dir()
    except RuntimeError as e:
        return str(e)
    if not work.startswith(parent + os.sep):
        return "refused to remove %s: not under the parent %s" % (work, parent)
    if not os.path.basename(work).startswith(SCRATCH_PREFIX):
        return "refused to remove %s: the name does not carry this suite's prefix %s" % (work, SCRATCH_PREFIX)
    shutil.rmtree(work, ignore_errors=True)
    if os.path.exists(work):
        return "the owned scratch %s survived cleanup" % work
    return ""


def scratch_is_scoped():
    """Safety check for the cleanup rule itself. Three things must hold: an existing directory holding a sentinel
    survives the cycle; a path outside the parent, or one without our prefix, is refused; and a child that somehow
    survives release is reported as a failure rather than ignored."""
    parent = parent_dir()
    os.makedirs(parent, exist_ok=True)
    victim = tempfile.mkdtemp(prefix="museneg-victim-", dir=parent)
    sent = os.path.join(victim, "keep.txt")
    open(sent, "w").write("x")
    child = make_scratch()
    why = ""
    if not child.startswith(parent + os.sep) or child == victim:
        why = "child not allocated under the parent"
    rel = drop_scratch(child)
    if rel:
        why = why or ("release of our own child reported: " + rel)
    if os.path.isdir(child):
        why = why or "the owned child was left behind"
    if not os.path.isfile(sent) or not os.path.isdir(victim):
        why = "CLEANUP ESCAPED THE OWNED CHILD: the parent directory was disturbed"
    # the two refusals, checked rather than assumed
    foreign = os.path.abspath(parent + os.sep + os.pardir)
    if not drop_scratch(foreign):
        why = why or "a path outside the parent (%s) was not refused" % foreign
    misnamed = os.path.join(parent, "not-ours")
    os.makedirs(misnamed, exist_ok=True)
    if not drop_scratch(misnamed):
        why = why or "a child without our prefix was not refused"
    os.rmdir(misnamed)
    shutil.rmtree(victim, ignore_errors=True)    # this helper's own temporary, removed by name
    return why


def main():
    # the fixtures must be inside the mounted tree: scripts/run.sh runs g9-info in a container that sees the checkout,
    # not the host's /tmp. The caller names the parent explicitly; the suite owns one uniquely named child and cleans
    # only that.
    try:
        scoped = scratch_is_scoped()
    except RuntimeError as e:
        print("== museneg scratch: NOT CONFIGURED - %s" % e)
        return 2
    if scoped:
        print("== museneg scratch: UNSAFE - %s" % scoped)
        return 2
    print("== museneg scratch: scoped ok")
    work = make_scratch()
    bad = []
    leak = ""
    try:
        for name, what, status, frags, m, t in CASES:
            p = os.path.join(work, name + ".gguf")
            write_gguf(p, m, t)
            why = run(name, p, status, frags, ARGS.get(name, ()))
            print("  %-4s %-18s exit %d expected, %s%s" %
                  ("ok" if not why else "FAIL", name, status, what, ("" if not why else "  <- " + why)))
            if why:
                bad.append(name)
    finally:
        leak = drop_scratch(work)

    # Named coverage, not a count: every required case must appear exactly once. A duplicate standing in for an
    # omitted case keeps the total the same, so the name list is what is checked.
    got = [c[0] for c in CASES]
    dup = sorted({n for n in got if got.count(n) > 1})
    missing = sorted(REQUIRED - set(got))
    extra = sorted(set(got) - REQUIRED)
    ok_names = sorted(set(got) & REQUIRED)
    struct_bad = []
    if leak:
        struct_bad.append(leak)
    if dup:
        struct_bad.append("duplicate case name(s): %s" % ", ".join(dup))
    if missing:
        struct_bad.append("missing required case(s): %s" % ", ".join(missing))
    if extra:
        struct_bad.append("case(s) not in the required set: %s" % ", ".join(extra))
    for msg in struct_bad:
        print("  FAIL %-18s %s" % ("coverage", msg))
    print("== museneg: %d/%d cases as expected   mandatory %d/%d" %
          (len(CASES) - len(bad), len(CASES), len(ok_names) - len([n for n in bad if n in ok_names]), len(REQUIRED)))
    print("   names: %s" % ", ".join(sorted(REQUIRED)))
    print("   present: %d   required: %d   duplicates: %d   omissions: %d" %
          (len(set(got)), len(REQUIRED), len(dup), len(missing)))
    if bad:
        print("   failing: %s" % ", ".join(bad))
    return 0 if (not bad and not struct_bad) else 1


if __name__ == "__main__":
    sys.exit(main())
