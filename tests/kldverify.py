#!/usr/bin/env python3
"""Verify one KLD reference base against this repository's record. Read-only: it never writes and never updates
expectations. tests/full.sh runs it before g9-kld consumes the base, blessing included.

  kldverify.py --records FILE --row GATE_ROW --base PATH --model-abs PATH
               [--bases-root DIR] [--models-root DIR] [--ref-root DIR] [--repo-root DIR]
               [--metadata-only] [--list]

Binding is by gate row, not by file name. The record states which base file and which model file the row must use; the
exact path handed to --base is the file that gets hashed and the exact path handed to --model-abs is the file whose
bytes are hashed, so a same-name file in another directory cannot pass and a changed model cannot pass under an
unchanged path. Managed rows require both digests. Rows listed in legacy_rows are verified structurally and reported
as unpinned; a row with neither a record nor a legacy entry fails rather than falling back to unpinned behaviour.
--metadata-only skips byte digests and is labelled as a diagnostic, never an acceptance.

Vocabulary binding: only the architectures named in PADDED_VOCAB_ARCHS are read through a padded-vocabulary contract -
declared storage height plus an unpadded logical width, both declared integers with 0 < logical <= storage, corroborated
by a string token table of exactly the logical length and by both named rank-two vocabulary tensors carrying the storage
height. Every other architecture resolves its vocabulary exactly as before, and the recorder may still populate
model_vocab_storage there with the declared width without changing how that row is verified. In both cases the base header
n_vocab must equal the resolved logical width. On a MANAGED row whose parsed architecture is one of PADDED_VOCAB_ARCHS,
model_vocab_storage is additionally required to be an exact positive integer - missing, null, Boolean and floating values
are all refused - and must equal the height measured from the two named tensors.
"""
import argparse, hashlib, json, os, struct, sys

MAGICS = ("_logits_", "_logtail")
TOK_CHUNK = 1 << 18            # token ids validated in bounded chunks, always, whatever the total
# Only these architectures declare a padded vocabulary, where the declared key is a storage
# height and only the unpadded key is the logical class count. Any other architecture keeps
# its original precedence, and the unpadded key is not consulted there at all.
PADDED_VOCAB_ARCHS = ("inkling2", "inkling2_loop")
VOCAB_TENSORS = ("output.weight", "token_embd.weight")
_digest_cache = {}


def sha256(path, block=1 << 20):
    if path in _digest_cache:
        return _digest_cache[path]
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    _digest_cache[path] = h.hexdigest()
    return _digest_cache[path]


def rd(f, n, what, errs):
    b = f.read(n)
    if len(b) != n:
        errs.append(f"truncated read: {what} wanted {n} bytes, got {len(b)}")
        return None
    return b


def read_base(path, errs):
    """Parse the base header, validate every token id in bounded chunks, and derive the exact expected length."""
    with open(path, "rb") as f:
        magic = rd(f, 8, "magic", errs)
        if magic is None:
            return None
        if magic.decode("latin-1") not in MAGICS:
            errs.append(f"magic {magic!r} is not one of {list(MAGICS)}")
            return None
        hdr = rd(f, 12, "header (n_ctx, n_vocab, n_chunk)", errs)
        if hdr is None:
            return None
        n_ctx, n_vocab, n_chunk = struct.unpack("<III", hdr)
        if not (1 <= n_ctx <= 65536 and 1 <= n_vocab <= (1 << 24) and 1 <= n_chunk <= 4096):
            errs.append(f"header out of range: ctx={n_ctx} vocab={n_vocab} chunks={n_chunk}")
            return None
        ntok = n_ctx * n_chunk
        first, bad_ids = None, 0
        left = ntok
        while left:
            take = min(TOK_CHUNK, left)
            buf = rd(f, 4 * take, f"token ids ({take})", errs)
            if buf is None:
                return None
            for t in struct.unpack("<%di" % take, buf):
                if t < 0 or t >= n_vocab:
                    bad_ids += 1
            left -= take
        if magic == b"_logtail":
            b = rd(f, 4, "tail first-position", errs)
            if b is None:
                return None
            first = struct.unpack("<i", b)[0]
    if first is None:
        first = n_ctx // 2
    rows = n_chunk * (n_ctx - 1 - first)
    nv = 2 * ((n_vocab + 1) // 2) + 4
    size = 20 + 4 * ntok + (4 if magic == b"_logtail" else 0) + rows * 2 * nv
    if rows < 1 or nv < 8:
        errs.append(f"degenerate geometry: rows={rows} nv={nv}")
    if bad_ids:
        errs.append(f"{bad_ids} token id(s) outside [0, {n_vocab})")
    return dict(magic=magic.decode(), n_ctx=n_ctx, n_vocab=n_vocab, n_chunk=n_chunk, ntok=ntok,
                first=first, rows=rows, nv=nv, expected_bytes=size)


def read_gguf_head(path, errs):
    """Architecture, vocabulary and block count from a GGUF's metadata. Missing or unreadable is a failure, not a None."""
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                errs.append("model is not a GGUF file")
                return None
            ver = struct.unpack("<I", rd(f, 4, "GGUF version", errs) or b"\0\0\0\0")[0]
            raw_nt = rd(f, 8, "tensor counts", errs)
            n_tensors = struct.unpack("<Q", raw_nt)[0] if raw_nt else 0
            if n_tensors > (1 << 20):
                errs.append(f"GGUF tensor count {n_tensors} is implausible")
                return None
            raw = rd(f, 8, "metadata count", errs)
            if raw is None:
                return None
            n_kv = struct.unpack("<Q", raw)[0]
            if n_kv < 1 or n_kv > 200000:
                errs.append(f"GGUF metadata count {n_kv} is implausible")
                return None
            SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

            def rstr():
                ln = struct.unpack("<Q", rd(f, 8, "string length", errs) or b"\0" * 8)[0]
                if ln > 1 << 26:
                    errs.append(f"implausible metadata string length {ln}")
                    return None
                b = rd(f, ln, "string body", errs)
                return None if b is None else b.decode("utf-8", "replace")

            def vocab_tensor_heights(pos):
                """Storage heights of the two vocabulary tensors, read from the tensor-info
                section reached at byte offset pos. The padded-vocabulary contract needs BOTH
                named tables, each declared exactly once as a rank-two tensor. GGUF stores
                dimensions column-major, so for a rank-two table the last dimension is the row
                count; a rank-one or rank-three entry is not evidence of a storage height."""
                heights, seen = {}, {}
                f.seek(pos)
                for _ in range(n_tensors):
                    nm = rstr()
                    if nm is None:
                        return None
                    db = rd(f, 4, f"n_dims for tensor {nm}", errs)
                    if db is None:
                        return None
                    nd = struct.unpack("<I", db)[0]
                    if nd > 16:
                        errs.append(f"implausible n_dims {nd} for tensor {nm}")
                        return None
                    dims = []
                    for _d in range(nd):
                        rb = rd(f, 8, f"a dimension of tensor {nm}", errs)
                        if rb is None:
                            return None
                        dims.append(struct.unpack("<Q", rb)[0])
                    if rd(f, 4, f"type for tensor {nm}", errs) is None:
                        return None
                    if rd(f, 8, f"offset for tensor {nm}", errs) is None:
                        return None
                    if nm in VOCAB_TENSORS:
                        seen[nm] = seen.get(nm, 0) + 1
                        if seen[nm] > 1:
                            errs.append(f"{nm} appears {seen[nm]} times in the tensor list: the vocabulary "
                                        f"contract needs each named table exactly once")
                            return None
                        if nd != 2:
                            errs.append(f"{nm} is rank {nd}, not the rank-two table the vocabulary contract needs")
                            return None
                        heights[nm] = dims[-1]
                for want in VOCAB_TENSORS:
                    if want not in heights:
                        errs.append(f"{want} is absent: the vocabulary contract needs both {VOCAB_TENSORS[0]} and "
                                    f"{VOCAB_TENSORS[1]} present to carry the storage height")
                        return None
                return heights

            out = {}
            for _ in range(n_kv):
                k = rstr()
                tb = rd(f, 4, f"metadata type for {k}", errs)
                if k is None or tb is None:
                    return None
                t = struct.unpack("<I", tb)[0]
                if t == 8:
                    s = rstr()
                    if s is None:
                        return None
                    out[k] = s
                elif t == 9:
                    eb = rd(f, 4, f"array element type in {k}", errs)
                    nb = rd(f, 8, f"array length in {k}", errs)
                    if eb is None or nb is None:
                        return None
                    et, n = struct.unpack("<I", eb)[0], struct.unpack("<Q", nb)[0]
                    if n > (1 << 26):
                        errs.append(f"implausible array length {n} in {k}")
                        return None
                    if et == 8:
                        for _ in range(n):
                            if rstr() is None:
                                return None
                    elif et in SZ:
                        if rd(f, n * SZ[et], f"array body in {k}", errs) is None:
                            return None
                    else:
                        errs.append(f"unknown array element type {et} in {k}")
                        return None
                    out[k] = ("array", et, n)
                elif t in SZ:
                    v = rd(f, SZ[t], f"metadata value for {k}", errs)
                    if v is None:
                        return None
                    out[k] = struct.unpack(FMT[t], v)[0]
                else:
                    errs.append(f"unknown metadata type {t} in {k}")
                    return None
            tensor_info_pos = f.tell()
            arch = out.get("general.architecture")
            if not isinstance(arch, str) or not arch.strip():
                errs.append("general.architecture missing or empty")
                return None
            vocab, src = out.get(f"{arch}.vocab_size"), f"{arch}.vocab_size"
            storage = vocab if isinstance(vocab, int) and not isinstance(vocab, bool) else None
            storage_measured = None
            # A declared model may pad its embedding and output tensors past the logical
            # vocabulary. The declared key is then the storage height, not the number of
            # classes a comparison is defined over: only the unpadded key is logical. That
            # reading applies only to PADDED_VOCAB_ARCHS; every other architecture keeps its
            # original precedence, where the declared key is the vocabulary and the unpadded
            # key is not consulted.
            if arch in PADDED_VOCAB_ARCHS:
                declared = out.get(f"{arch}.vocab_size")
                unpadded = out.get(f"{arch}.vocab_size_unpadded")
                for key, val in ((f"{arch}.vocab_size", declared), (f"{arch}.vocab_size_unpadded", unpadded)):
                    if not isinstance(val, int) or isinstance(val, bool):
                        errs.append(f"{arch}: {key} must be present and declared as an integer")
                        return None
                if not (0 < unpadded <= declared):
                    errs.append(f"{arch}: logical vocabulary {unpadded} is not inside storage {declared} "
                                f"(need 0 < logical <= storage)")
                    return None
                toks = out.get("tokenizer.ggml.tokens")
                if not (isinstance(toks, tuple) and toks[1] == 8):
                    errs.append(f"{arch}: tokenizer.ggml.tokens is absent or is not an array of strings")
                    return None
                if toks[2] != unpadded:
                    errs.append(f"{arch}: token table holds {toks[2]} entries, not the {unpadded} logical classes")
                    return None
                ttype = out.get("tokenizer.ggml.token_type")
                if ttype is not None and not (isinstance(ttype, tuple) and ttype[2] == unpadded):
                    errs.append(f"{arch}: tokenizer.ggml.token_type is present but is not an array of exactly "
                                f"{unpadded} entries")
                    return None
                heights = vocab_tensor_heights(tensor_info_pos)
                if heights is None:
                    return None
                storage_measured = heights["token_embd.weight"]
                for tname, h in sorted(heights.items()):
                    if h != declared:
                        errs.append(f"{arch}: declared storage height {declared} disagrees with the recorded "
                                    f"height {h} of {tname}")
                        return None
                src = (f"{arch}.vocab_size {declared} (storage) + "
                       f"{arch}.vocab_size_unpadded {unpadded} (logical); "
                       f"token table {toks[2]}; tensor heights "
                       + ", ".join(f"{t}={h}" for t, h in sorted(heights.items())))
                vocab, storage = unpadded, declared
            if not isinstance(vocab, int) or isinstance(vocab, bool):
                vocab = src = None
                for key in ("tokenizer.ggml.tokens", "tokenizer.ggml.token_type"):
                    v = out.get(key)
                    if isinstance(v, tuple) and v[2]:
                        vocab, src = v[2], key + " length"
                        break
            nb = out.get(f"{arch}.block_count")
            if not isinstance(vocab, int) or vocab < 1:
                errs.append(f"{arch}: vocabulary size cannot be determined from the metadata")
                return None
            if not isinstance(nb, int) or nb < 1:
                errs.append(f"{arch}.block_count missing")
                return None
            if errs:
                return None
            return dict(arch=arch, vocab_size=vocab, vocab_storage=storage,
                        vocab_storage_measured=storage_measured, vocab_source=src,
                        n_block=nb, version=ver)
    except (OSError, struct.error) as e:
        errs.append(f"model header unreadable: {e}")
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    ap.add_argument("--row")
    ap.add_argument("--base", help="the exact base file the gate will hand to g9-kld")
    ap.add_argument("--model-abs", help="the exact model file the gate will hand to g9-kld")
    ap.add_argument("--bases-root", default="")
    ap.add_argument("--models-root", default="")
    ap.add_argument("--ref-root", default="")
    ap.add_argument("--repo-root", default="", help="repo root, to resolve the recorded corpus path")
    ap.add_argument("--metadata-only", action="store_true", help="diagnostic only: skip byte digests")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    repo_root = a.repo_root or os.path.dirname(os.path.dirname(os.path.abspath(a.records)))

    if not os.path.isfile(a.records):
        print(f"FAIL record file absent: {a.records}")
        return 1
    try:
        rec = json.load(open(a.records))
    except Exception as e:
        print(f"FAIL record file unreadable: {a.records}: {e}")
        return 1
    rows = rec.get("records") or []
    legacy = rec.get("legacy_rows") or {}
    if not rows and not legacy:
        print(f"FAIL empty inventory: {a.records} records nothing, so no pair can be shown pinned")
        return 1
    if a.list:
        for r in rows:
            print(f"  managed  {r['row']:<26} {r['base_file']}")
        for k in sorted(legacy):
            print(f"  legacy   {k:<26} {legacy[k]['base_file']}")
        print(f"INVENTORY ONLY, not a verification: {len(rows)} managed + {len(legacy)} legacy rows in "
              f"{os.path.basename(a.records)}; a row counts as verified only through --row with --base and --model-abs")
        return 0
    if not a.row or not a.base or not a.model_abs:
        print("FAIL --row, --base and --model-abs are all required (or use --list)")
        return 1

    managed = [r for r in rows if r.get("row") == a.row]
    if len(managed) > 1:
        print(f"FAIL {a.row}: {len(managed)} managed records for one row: the record file is ambiguous")
        return 1
    if managed:
        r, pinned = managed[0], True
    elif a.row in legacy:
        r, pinned = legacy[a.row], False
    else:
        print(f"FAIL {a.row}: no record row and no explicit legacy policy: refusing to fall back to unpinned behaviour")
        return 1

    errs = []
    base = a.base if os.path.isabs(a.base) else os.path.join(a.bases_root or ".", a.base)
    if not os.path.isfile(base):
        print(f"FAIL {a.row}: base file absent: {base}")
        return 1
    if os.path.basename(base) != r.get("base_file"):
        errs.append(f"selected base {os.path.basename(base)} is not the recorded {r.get('base_file')}")
    if a.bases_root and os.path.realpath(base) != os.path.realpath(os.path.join(a.bases_root, r.get("base_file", ""))):
        errs.append(f"{base} is not the recorded file under --bases-root")

    h = read_base(base, errs)
    if h is None:
        print(f"FAIL {a.row}: base rejected: " + "; ".join(errs))
        return 1
    real = os.path.getsize(base)
    if pinned:
        for k in ("magic", "n_ctx", "n_vocab", "n_chunk", "first", "rows", "nv"):
            if h[k] != r.get(k):
                errs.append(f"{k} {h[k]} != recorded {r.get(k)}")
        if real != r.get("base_bytes"):
            errs.append(f"base length {real} != recorded {r['base_bytes']}")
    if real != h["expected_bytes"]:
        errs.append(f"base length {real} != the format formula {h['expected_bytes']} "
                    f"(20 + 4*{h['ntok']} + rows*2*{h['nv']}{'+4 for _logtail' if h['magic'] == '_logtail' else ''})")
    base_digest = sha256(base)
    if pinned and base_digest != r.get("base_sha256"):
        errs.append(f"base sha256 != recorded {str(r.get('base_sha256'))[:16]}...")

    merrs = []
    gm = read_gguf_head(a.model_abs, merrs)
    if gm is None:
        errs.extend(merrs)
        print(f"FAIL {a.row}: model rejected: " + "; ".join(errs))
        return 1
    if os.path.basename(a.model_abs) != os.path.basename(r.get("model_file", "")):
        errs.append(f"model file {os.path.basename(a.model_abs)} is not the recorded {os.path.basename(r.get('model_file', ''))}")
    for key, lbl, val in (("model_arch", "architecture", gm["arch"]),
                          ("model_vocab", "vocab", gm["vocab_size"]),
                          ("model_block_count", "block_count", gm["n_block"])):
        if pinned and val != r.get(key):
            errs.append(f"model {lbl} {val} != recorded {r.get(key)}")
    if not pinned and r.get("model_vocab") and gm["vocab_size"] != r.get("model_vocab"):
        errs.append(f"model vocab {gm['vocab_size']} != recorded {r.get('model_vocab')}")
    if h["n_vocab"] != gm["vocab_size"]:
        errs.append(f"base header n_vocab {h['n_vocab']} is not the resolved model logical vocabulary "
                    f"{gm['vocab_size']} (from {gm['vocab_source']})")
    if pinned and gm["arch"] in PADDED_VOCAB_ARCHS:
        want = r.get("model_vocab_storage")
        if isinstance(want, bool) or not isinstance(want, int):
            errs.append(f"managed {gm['arch']} record must carry an exact positive integer model_vocab_storage, "
                        f"found {type(want).__name__} {want!r}")
        elif want < 1:
            errs.append(f"managed {gm['arch']} model_vocab_storage {want} is not a positive storage height")
        elif gm.get("vocab_storage_measured") is None:
            errs.append(f"managed {gm['arch']} record names storage {want} but the model yields no measured "
                        f"tensor height")
        elif gm["vocab_storage_measured"] != want:
            errs.append(f"measured model storage height {gm['vocab_storage_measured']} != recorded "
                        f"model_vocab_storage {want}")
    if pinned and not a.metadata_only:
        md = sha256(a.model_abs)
        if md != r.get("model_sha256"):
            errs.append(f"model sha256 != recorded {str(r.get('model_sha256'))[:16]}... (bytes changed under the same path)")
    elif a.metadata_only:
        errs.append("--metadata-only skips byte digests: a diagnostic, never an acceptance")

    if pinned or r.get("corpus_sha256"):
        cp = rec.get("corpus_repo_path") or r.get("corpus_repo_path")
        want = rec.get("corpus_sha256") or r.get("corpus_sha256")
        if not cp or not want:
            errs.append("corpus path or digest not recorded")
        else:
            full = cp if os.path.isabs(cp) else os.path.join(repo_root, cp)
            if not os.path.isfile(full):
                errs.append(f"recorded corpus not found: {full}")
            elif sha256(full) != want:
                errs.append("corpus sha256 != recorded")
    if pinned:
        pins = rec.get("reference_commits", {})
        if pins.get(r.get("reference")) != r.get("reference_commit"):
            errs.append(f"reference {r.get('reference')} is not pinned to {r.get('reference_commit')} in this record file")
        if rec.get("image") != r.get("image"):
            errs.append("record image differs from the record file's pinned image")
        for key in ("reference_binary_sha256", "reference_tarball_sha256"):
            if not r.get(key):
                errs.append(f"{key} not recorded")
                continue
            rel = r.get(key.replace("_sha256", "_rel"), "")
            p = os.path.join(a.ref_root, rel) if a.ref_root and rel else ""
            if p and os.path.isfile(p) and sha256(p) != r[key]:
                errs.append(f"{rel}: the file on disk no longer matches the recorded {key}")
        if int(r.get("rc", -1)) != 0:
            errs.append(f"generation did not succeed (rc={r.get('rc')})")
        for k in ("backend", "params_normalized", "source_revision", "generated_utc", "model_sha256", "base_sha256"):
            if not r.get(k):
                errs.append(f"{k} not recorded")
    if errs:
        print(f"FAIL {a.row}: " + "; ".join(errs))
        return 1

    mode = ("legacy policy: base and model bytes are not pinned" if not pinned
            else ("metadata-only diagnostic" if a.metadata_only else "base and model bytes hashed, one hash per unique path"))
    print(f"PASS {a.row}: {'managed' if pinned else 'legacy'} pair verified against {os.path.basename(a.records)}: "
          f"base {real} B {base_digest[:16]}, geometry ctx={h['n_ctx']} vocab={h['n_vocab']} chunks={h['n_chunk']} "
          f"first={h['first']} rows={h['rows']} nv={h['nv']}, all {h['ntok']} token ids in range; "
          f"model {os.path.basename(a.model_abs)} arch={gm['arch']} vocab={gm['vocab_size']} (from {gm['vocab_source']}) "
          f"blocks={gm['n_block']}; {mode}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
