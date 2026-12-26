#!/bin/bash
# CPU tests for the Muse DFlash-2 sidecar binding: both real drafter pairs bind with the published
# geometry and a weight charge an independent reader computes from the file and from ggml.h; a mislabelled or
# edited file is refused with the reason. No GPU, no device access. Run from anywhere; paths absolute.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BIN=${BIN:-$ROOT/build/bin/g9-muse-dflash-bind}
M=${MUSE_MODELS:-/mnt/nvme/llm/models}
IG=$M/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF
MG=$M/muse-glimmer-1.5-30b
ISTA_DRAFTER=$IG/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf
ISTA_TARGET=$IG/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf
META_DRAFTER=$MG/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
META_TARGET=$MG/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
MMPROJ=$MG/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf
QWEN_DFLASH=$(ls "$M"/*/dflash-*[Qq]wen*.gguf "$M"/*[Qq]wen*/dflash-*.gguf 2>/dev/null | head -1)
WORK=$(mktemp -d /tmp/muse-dflash-bind.XXXXXX)
trap 'rm -rf "$WORK"' EXIT
PASS=0 FAIL=0 SKIP=0

T() { # T <desc> <want_exit> <want_re> <cmd...>
  local desc=$1 want=$2 re=$3; shift 3
  local out code
  out=$("$@" 2>&1); code=$?
  if [[ $code == $want ]] && { [[ -z $re ]] || grep -qE -- "$re" <<<"$out"; }; then
    PASS=$((PASS + 1)); echo "PASS: $desc"
  else
    FAIL=$((FAIL + 1)); echo "FAIL: $desc (exit $code want $re='$re')"
    sed 's/^/    | /' <<<"$out" | head -6
  fi
}
S() { echo "SKIP: $1"; SKIP=$((SKIP + 1)); }
G() { # G <desc> <re> <text>
  if grep -qE -- "$2" <<<"$3"; then PASS=$((PASS + 1)); echo "PASS: $1";
  else FAIL=$((FAIL + 1)); echo "FAIL: $1 (no /$2/ in the binding's output)"; fi
}

NE() { python3 "$ROOT/tests/muse_dflash_neg_edit.py" "$@"; }

for f in "$BIN" "$ISTA_DRAFTER" "$ISTA_TARGET" "$META_DRAFTER" "$META_TARGET" "$MMPROJ"; do
  [[ -f $f ]] || { echo "Muse DFlash binding: missing $f" >&2; exit 2; }
done

T "ista pair binds" 0 'bound:' "$BIN" "$ISTA_DRAFTER" "$ISTA_TARGET"
IST_OUT=$("$BIN" "$ISTA_DRAFTER" "$ISTA_TARGET" 2>&1)
G "ista geometry NL=5 NH=32 NKV=8 HD=128" 'block_count=5 head_count=32 head_count_kv=8 key_length=128 value_length=128' "$IST_OUT"
G "ista T=16 noncausal + conv + selector" 'block_size=16 causal=0 conv_kernel=2 conv_group=16 selector_rank=256 selector_top_k=16' "$IST_OUT"
G "ista taps 2,14,26,38,50" 'taps=2,14,26,38,50' "$IST_OUT"
G "ista vocab matches the target" 'vocab_target=202048 vocab_drafter=202048' "$IST_OUT"
G "ista all 81 tensors accounted" 'required_tensors=81 extras=0' "$IST_OUT"
G "ista reports the per-tensor quant type (q4_K/q6_K)" '^tensor blk\.2\.attn_v\.weight +(q4_[kK]|q6_[kK]) ' "$IST_OUT"
G "selector spans the target vocab 202048" '^tensor selector_predecessor\.weight +\S+ +256x202048' "$IST_OUT"
G "row ring charge = 5x8x2x2048x128 f16" 'row_ring_bytes=41943040' "$IST_OUT"

T "meta pair binds" 0 'bound:' "$BIN" "$META_DRAFTER" "$META_TARGET"
META_OUT=$("$BIN" "$META_DRAFTER" "$META_TARGET" 2>&1)
G "meta pair same geometry" 'block_count=5 head_count=32 head_count_kv=8 key_length=128 value_length=128' "$META_OUT"
G "meta pair all 81 tensors accounted" 'required_tensors=81 extras=0' "$META_OUT"

# the weight charge, recomputed by an independent reader of the same bytes: it parses the type ids against the
# ggml.h enum of this tree and multiplies ggml's own block sizes, with no g9 code involved
WB() { python3 - "$1" "$ROOT/third_party/llama.cpp/ggml/include/ggml.h" <<'EOF'
import re, struct, sys
src = open(sys.argv[2]).read()
body = re.sub(r"//[^\n]*", "", re.search(r"enum ggml_type \{(.*?)\n    \};", src, re.S).group(1))
NAME, cur = {}, -1
for m in re.finditer(r"GGML_TYPE_(\w+)(?:\s*=\s*(\d+))?", body):
    cur = int(m.group(2)) if m.group(2) else cur + 1
    NAME[cur] = m.group(1)
BS = {"F32": (4, 1), "F16": (2, 1), "BF16": (2, 1),
      "Q2_K": (84, 256), "Q3_K": (110, 256), "Q4_K": (144, 256), "Q5_K": (176, 256), "Q6_K": (210, 256),
      "Q8_0": (32, 32), "IQ4_NL": (32, 32), "IQ4_XS": (272, 256), "IQ3_XXS": (96, 256), "IQ2_XXS": (64, 256),
      "IQ2_XS": (82, 256), "IQ2_S": (86, 256), "IQ3_S": (110, 256), "IQ1_S": (50, 256), "IQ1_M": (56, 256)}
F = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
b = open(sys.argv[1], "rb").read()
def rs(o):
    n = struct.unpack_from("<Q", b, o)[0]
    if n > 256 * 1024 * 1024: raise SystemExit("implausible string length")
    return b[o + 8:o + 8 + n], o + 8 + n
def vb(o, t):
    if t in F: return o + struct.calcsize(F[t])
    if t == 8: return rs(o)[1]
    if t == 9:
        at = struct.unpack_from("<I", b, o)[0]; c = struct.unpack_from("<Q", b, o + 4)[0]
        if c > 16 * 1024 * 1024: raise SystemExit("implausible array length")
        o += 12
        for _ in range(c): o = vb(o, at)
        return o
    raise SystemExit("unknown ggml value type %d" % t)
n_tensors, n_kv = struct.unpack_from("<QQ", b, 8)
o = 24
for _ in range(n_kv):
    _, o = rs(o)
    o = vb(o + 4, struct.unpack_from("<i", b, o)[0])
tot = 0
for _ in range(n_tensors):
    nm, o = rs(o)
    nd = struct.unpack_from("<I", b, o)[0]; o += 4
    ne = [struct.unpack_from("<Q", b, o + 8 * j)[0] for j in range(4)] if nd == 4 else [struct.unpack_from("<Q", b, o + 8 * j)[0] for j in range(nd)] + [1] * (4 - nd)
    o += 8 * nd
    tt = struct.unpack_from("<I", b, o)[0]; o += 12
    name = NAME.get(tt)
    if name is None or name not in BS:
        raise SystemExit("%s: ggml type %s not in the block-size table" % (nm.decode(), name))
    rb, blk = BS[name]
    n = (ne[0] + blk - 1) // blk * rb
    for x in ne[1:4]: n *= x
    tot += n
print(tot)
EOF
}
for pair in "$ISTA_DRAFTER|$ISTA_TARGET" "$META_DRAFTER|$META_TARGET"; do
  dr=${pair%|*} tt=${pair##*|}
  want=$(WB "$dr") || { FAIL=$((FAIL + 1)); echo "FAIL: independent reader on $dr"; continue; }
  got=$("$BIN" "$dr" "$tt" | grep -oE 'weight_bytes=[0-9]+' | head -1)
  if [[ $got == "weight_bytes=$want" ]]; then
    PASS=$((PASS + 1)); echo "PASS: weight charge $(basename "$dr") = $want B, matches the independent sum"
  else
    FAIL=$((FAIL + 1)); echo "FAIL: weight charge $(basename "$dr"): tool '$got', independent sum $want"
  fi
done

D=$WORK/drafter.gguf; TT=$WORK/target.gguf
NE rename "$ISTA_DRAFTER" "$D" blk.2.ffn_gate.weight blk.2.ffn_gatx.weight
T "renamed tensor refused" 1 'required tensor missing: blk\.2\.ffn_gate\.weight' "$BIN" "$D" "$ISTA_TARGET"
T "the renamed tensor shows as an extra" 1 'extras: blk\.2\.ffn_gatx\.weight' "$BIN" "$D" "$ISTA_TARGET"
NE swapdims "$ISTA_DRAFTER" "$D" blk.0.attn_q.weight
T "wrong shape refused" 1 'blk\.0\.attn_q\.weight shape 4096x6656: expected 6656x4096' "$BIN" "$D" "$ISTA_TARGET"
NE taps "$ISTA_DRAFTER" "$D" 2,14,26,38,49
T "wrong tap value refused" 1 'published for taps' "$BIN" "$D" "$ISTA_TARGET"
NE taps "$ISTA_DRAFTER" "$D" 2,14,26,38
T "wrong tap count refused" 1 'target_layers: 4 entries, must be 5' "$BIN" "$D" "$ISTA_TARGET"
NE taps "$ISTA_DRAFTER" "$D" 2,14,26,38,14
T "unordered taps refused" 1 'taps must strictly increase' "$BIN" "$D" "$ISTA_TARGET"
SZ=$(stat -c%s "$ISTA_DRAFTER")
NE trunc "$ISTA_DRAFTER" "$D" $((SZ * 9 / 10))
T "truncated drafter refused" 2 'error:' "$BIN" "$D" "$ISTA_TARGET"
NE kvset "$ISTA_DRAFTER" "$D" dflash.embedding_length 6144
T "embedding length vs target refused" 1 'embedding length: drafter 6144, target 6656' "$BIN" "$D" "$ISTA_TARGET"
NE toktrim "$ISTA_TARGET" "$TT" 1
T "head vs tokenizer vocab refused" 1 'vocab: tokenizer\.ggml\.tokens 202047 rows, output head 202048' "$BIN" "$ISTA_DRAFTER" "$TT"
T "target refused as a drafter" 1 'architecture' "$BIN" "$ISTA_TARGET" "$ISTA_TARGET"
T "mmproj refused as a drafter" 1 'architecture' "$BIN" "$MMPROJ" "$ISTA_TARGET"
if [[ -n $QWEN_DFLASH ]]; then
  T "a Qwen DFlash-2 file refused" 1 'architecture|must be|embedding' "$BIN" "$QWEN_DFLASH" "$ISTA_TARGET"
else
  S "no Qwen dflash GGUF under $M"
fi

echo "Muse DFlash binding tests: $PASS passed, $FAIL failed, $SKIP skipped"
[[ $FAIL == 0 ]]
