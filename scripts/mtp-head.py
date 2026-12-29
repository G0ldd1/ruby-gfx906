#!/usr/bin/env python3
"""Ruby's separate MTP head for Qwen4-35B-A3B: the 2026-12-07 MTP update from Qwen, as a small GGUF.

Put the head file next to the model (any Qwen4-35B-A3B GGUF, e.g. unsloth's UD quants) and Ruby picks it up: it then
drafts with this head instead of the one built into the model file, at the depth, gap and draft vocab recorded in it.

  mtp-head.py build OUT.gguf --like MODEL.gguf [--work DIR]
      Fetch the 31 mtp.* tensors of Qwen/Qwen4-35B-A3B at the pinned commit below (1.6 GiB of BF16: HTTP byte ranges of
      3 of the 33 shards, nothing else), convert them to blk.40 the way llama.cpp's convert_hf_to_gguf.py --mtp
      --outtype q8_0 does, and write the head. MODEL.gguf gives the architecture metadata (no tensors are read from it).
  mtp-head.py strip IN.gguf OUT.gguf
      Keep only the blk.<n_layer>.* tensors of an existing GGUF (e.g. a llama.cpp --mtp export, which also carries
      token_embd and output) and add the metadata below.
  mtp-head.py compare A.gguf B.gguf
      Compare the blk.<n_layer>.* tensors of two files byte for byte.
  mtp-head.py experts HEAD.gguf SRC.gguf OUT.gguf
      HEAD (a Ruby head of any qwen4 model, e.g. mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf) with its three routed-expert
      tensors taken from SRC, a Strata tools/mtp_pack.py GGUF of the same MTP layer (mtp.layers.0.mlp.experts.gate_up_proj,
      gate rows first, and .down_proj; Q2_0, Q4_0 or Q8_0). Every other tensor and every key of HEAD is kept, plus
      ruby.mtp.experts (what was swapped in). Only the expert quant differs from HEAD: an A/B of expert precision for the
      drafts at a fraction of the VRAM (Flash-Next: 2.67 GB of Q8_0 experts -> 0.71 GB of Q2_0).

Metadata added: ruby.mtp.depth 3, ruby.mtp.gap 4, ruby.mtp.draft_vocab 65536 (measured best on gfx906, see docs/mtp-head.md),
ruby.mtp.source. Needs Python 3 and numpy only.
"""
import argparse, hashlib, json, os, struct, sys, time, urllib.request
import numpy as np

REPO = "Qwen/Qwen4-35B-A3B"
COMMIT = "e45bb9529f2e6c3f4c2c91984926a3e1619f296d"   # 2026-12-07: "Update MTP weights"; the later c93e56b leaves them as is
SHARDS = ["model-%05d-of-00033.safetensors" % i for i in (31, 32, 33)]
RUBY = [("ruby.mtp.depth", 3), ("ruby.mtp.gap", 4.0), ("ruby.mtp.draft_vocab", 65536),
        ("ruby.mtp.source", "%s@%s mtp.* (Apache-2.0)" % (REPO, COMMIT))]

# ---- GGUF ------------------------------------------------------------------------------------------------------------
U8, I8, U16, I16, U32, I32, F32, BOOL, STR, ARR, U64, I64, F64 = range(13)
FIX = {U8: 1, I8: 1, U16: 2, I16: 2, U32: 4, I32: 4, F32: 4, BOOL: 1, U64: 8, I64: 8, F64: 8}
T_F32, T_Q8_0, T_BF16, T_Q4_0, T_Q2_0 = 0, 8, 30, 2, 42


def read_gguf(path):
    """(kvs: list of (key, type, raw value bytes), tensors: dict name -> (dims, type, offset), data start)"""
    with open(path, "rb") as f:
        b = f.read(64 << 20)
    if b[:4] != b"GGUF":
        sys.exit("%s: not a GGUF file" % path)

    def skip(p, t):
        if t in FIX: return p + FIX[t]
        if t == STR: return p + 8 + struct.unpack_from("<Q", b, p)[0]
        et, n = struct.unpack_from("<IQ", b, p); p += 12
        if et in FIX: return p + n * FIX[et]
        for _ in range(n): p = skip(p, et)
        return p
    ver, nt, nkv = struct.unpack_from("<IQQ", b, 4)
    p, kvs, align = 24, [], 32
    for _ in range(nkv):
        kl = struct.unpack_from("<Q", b, p)[0]; key = b[p + 8:p + 8 + kl].decode(); t = struct.unpack_from("<I", b, p + 8 + kl)[0]
        v0 = p + 12 + kl; p = skip(v0, t)
        kvs.append((key, t, b[v0:p]))
        if key == "general.alignment": align = struct.unpack_from("<I", b, v0)[0]
    T = {}
    for _ in range(nt):
        nl = struct.unpack_from("<Q", b, p)[0]; name = b[p + 8:p + 8 + nl].decode(); p += 8 + nl
        nd = struct.unpack_from("<I", b, p)[0]; dims = list(struct.unpack_from("<%dQ" % nd, b, p + 4)); p += 4 + 8 * nd
        t, o = struct.unpack_from("<IQ", b, p); p += 12
        T[name] = (dims, t, o)
    return kvs, T, p + (-p) % align


def kv_val(kvs, key, default=None):
    for k, t, raw in kvs:
        if k == key:
            if t == STR: return raw[8:].decode()
            if t in (U32, I32, U64, I64, U8, I8, U16, I16, BOOL):
                return int.from_bytes(raw, "little", signed=t in (I8, I16, I32, I64))
            if t == F32: return struct.unpack("<f", raw)[0]
    return default


def tensor_nbytes(dims, t):
    n = int(np.prod(dims))
    if t == T_F32: return 4 * n
    if t == T_BF16: return 2 * n
    if t == T_Q8_0: return n // 32 * 34
    if t == T_Q4_0: return n // 32 * 18
    if t == T_Q2_0: return n // 64 * 18
    sys.exit("tensor type %d: only F32, BF16 and Q8_0 heads are handled" % t)


def enc_kv(key, v):
    kb = key.encode()
    if isinstance(v, str): vb = struct.pack("<I", STR) + struct.pack("<Q", len(v.encode())) + v.encode()
    elif isinstance(v, float): vb = struct.pack("<If", F32, v)
    else: vb = struct.pack("<II", U32, v)
    return struct.pack("<Q", len(kb)) + kb + vb


def write_gguf(path, kvs, tensors):
    """kvs: list of encoded KV bytes; tensors: list of (name, dims, type, bytes)"""
    hdr = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)))
    for k in kvs: hdr += k
    off, offs = 0, []
    for name, dims, t, q in tensors:
        nb = name.encode()
        hdr += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dims)) + struct.pack("<%dQ" % len(dims), *dims) + struct.pack("<IQ", t, off)
        offs.append(off); off += len(q); off += (-off) % 32
    hdr += b"\0" * ((-len(hdr)) % 32)
    tmp = path + ".part"
    with open(tmp, "wb") as w:
        w.write(hdr)
        for (name, dims, t, q), o in zip(tensors, offs):
            w.seek(len(hdr) + o); w.write(q)
        w.truncate(len(hdr) + off)
    os.replace(tmp, path)


def head_kvs(src_kvs):
    """a fixed set of keys (what a runtime checks a head against), so build and strip write the same bytes, plus Ruby's"""
    arch = kv_val(src_kvs, "general.architecture")
    keep = [enc_kv("general.architecture", arch), enc_kv("general.name", "Qwen4-35B-A3B MTP head (2026-12-07 update)"),
            enc_kv("general.license", "apache-2.0")]
    for k in ("block_count", "nextn_predict_layers", "embedding_length"):
        keep.append(enc_kv(arch + "." + k, kv_val(src_kvs, arch + "." + k)))
    keep += [enc_kv("general.file_type", 7), enc_kv("general.quantization_version", 2)]
    keep += [enc_kv(k, v) for k, v in RUBY]
    return keep


def n_trunk(kvs):
    arch = kv_val(kvs, "general.architecture")
    return kv_val(kvs, arch + ".block_count") - kv_val(kvs, arch + ".nextn_predict_layers", 0)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""): h.update(c)
    return h.hexdigest()


def report(path):
    print("wrote %s: %d bytes, sha256 %s" % (path, os.path.getsize(path), sha256(path)))


# ---- strip / compare -------------------------------------------------------------------------------------------------
def head_tensors(path):
    kvs, T, ds = read_gguf(path)
    pre = "blk.%d." % n_trunk(kvs)
    out = []
    with open(path, "rb") as f:
        for name in sorted(n for n in T if n.startswith(pre)):
            dims, t, o = T[name]
            f.seek(ds + o); out.append((name, dims, t, f.read(tensor_nbytes(dims, t))))
    if not out: sys.exit("%s: no %s tensors" % (path, pre))
    return kvs, out


def cmd_strip(a):
    kvs, out = head_tensors(a.src)
    write_gguf(a.out, head_kvs(kvs), out)
    report(a.out)


def cmd_compare(a):
    _, x = head_tensors(a.a); _, y = head_tensors(a.b)
    X = {n: (d, t, q) for n, d, t, q in x}; Y = {n: (d, t, q) for n, d, t, q in y}
    bad = 0
    for n in sorted(set(X) | set(Y)):
        if n not in X or n not in Y: print("%-40s only in %s" % (n, a.a if n in X else a.b)); bad += 1; continue
        same = X[n] == Y[n]
        bad += not same
        print("%-40s %s" % (n, "identical" if same else "DIFFERENT (type %d/%d, dims %s/%s)" % (X[n][1], Y[n][1], X[n][0], Y[n][0])))
    print("%d of %d tensors differ" % (bad, len(set(X) | set(Y))))
    sys.exit(1 if bad else 0)


def enc_raw(key, t, raw):
    kb = key.encode()
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<I", t) + raw


def cmd_experts(a):
    kvs, T, ds = read_gguf(a.head)
    pre = "blk.%d." % n_trunk(kvs)
    names = sorted(n for n in T if n.startswith(pre))
    if not names: sys.exit("%s: no %s tensors" % (a.head, pre))
    _, S, sds = read_gguf(a.src)
    gu, dn = S.get("mtp.layers.0.mlp.experts.gate_up_proj"), S.get("mtp.layers.0.mlp.experts.down_proj")
    if not gu or not dn: sys.exit("%s: no mtp.layers.0.mlp.experts.gate_up_proj / down_proj (not a Strata mtp_pack file)" % a.src)
    hg, hu, hd = (T.get(pre + "ffn_%s_exps.weight" % k) for k in ("gate", "up", "down"))
    if not hg or not hu or not hd: sys.exit("%s: separate gate / up / down experts expected" % a.head)
    (gd, gt, go), (dd, dt, do) = gu, dn
    if gd != [hg[0][0], 2 * hg[0][1], hg[0][2]] or dd != hd[0] or hu[0] != hg[0]:
        sys.exit("shapes differ: SRC gate_up %s down %s, HEAD gate %s down %s" % (gd, dd, hg[0], hd[0]))
    F = hg[0][1]
    with open(a.src, "rb") as f:
        f.seek(sds + go); g = np.frombuffer(f.read(tensor_nbytes(gd, gt)), np.uint8).reshape(gd[2], gd[1], -1)
        f.seek(sds + do); d = f.read(tensor_nbytes(dd, dt))
    rep = {pre + "ffn_gate_exps.weight": (hg[0], gt, g[:, :F].tobytes()), pre + "ffn_up_exps.weight": (hg[0], gt, g[:, F:].tobytes()),
           pre + "ffn_down_exps.weight": (hd[0], dt, d)}
    out = []
    with open(a.head, "rb") as f:
        for n in names:
            if n in rep: out.append((n,) + rep[n]); continue
            dims, t, o = T[n]
            f.seek(ds + o); out.append((n, dims, t, f.read(tensor_nbytes(dims, t))))
    tn = {T_Q2_0: "Q2_0", T_Q4_0: "Q4_0", T_Q8_0: "Q8_0"}
    note = "gate/up %s, down %s from %s (sha256 %s)" % (tn.get(gt, gt), tn.get(dt, dt), os.path.basename(a.src), sha256(a.src)[:16])
    kb = [enc_raw(k, t, raw) for k, t, raw in kvs if k != "ruby.mtp.experts"] + [enc_kv("ruby.mtp.experts", note)]
    write_gguf(a.out, kb, out)
    report(a.out)


# ---- build from the upstream safetensors -----------------------------------------------------------------------------
def http(url, rng, tries=6):
    for i in range(tries):
        try:
            r = urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=%d-%d" % rng, "User-Agent": "ruby-mtp-head"}), timeout=60)
            d = r.read()
            if len(d) == rng[1] - rng[0] + 1: return d
        except Exception as e:
            err = e
        time.sleep(2 * (i + 1))
    sys.exit("download failed: %s bytes %d-%d" % (url, *rng))


def fetch(work):
    """the mtp.* tensors as raw BF16 files in work/, and work/index.json (name -> dtype, shape)"""
    os.makedirs(work, exist_ok=True)
    idx_path = os.path.join(work, "index.json")
    if os.path.exists(idx_path): idx = json.load(open(idx_path))
    else:
        idx = {}
        for s in SHARDS:
            url = "https://huggingface.co/%s/resolve/%s/%s" % (REPO, COMMIT, s)
            n = struct.unpack("<Q", http(url, (0, 7)))[0]
            H = json.loads(http(url, (8, 7 + n)))
            for k, v in H.items():
                if k.startswith("mtp."):
                    a, b = v["data_offsets"]
                    idx[k] = {"shard": s, "dtype": v["dtype"], "shape": v["shape"], "start": 8 + n + a, "end": 8 + n + b}
        json.dump(idx, open(idx_path, "w"), indent=1, sort_keys=True)
    total = sum(v["end"] - v["start"] for v in idx.values())
    print("%d mtp tensors, %.1f MiB, %s@%s" % (len(idx), total / 2 ** 20, REPO, COMMIT[:7]))
    got = 0
    for k, v in sorted(idx.items()):
        if v["dtype"] != "BF16": sys.exit("%s: dtype %s, expected BF16" % (k, v["dtype"]))
        fn = os.path.join(work, k + ".bf16"); size = v["end"] - v["start"]
        if not (os.path.exists(fn) and os.path.getsize(fn) == size):
            url = "https://huggingface.co/%s/resolve/%s/%s" % (REPO, COMMIT, v["shard"])
            with open(fn + ".part", "wb") as w:
                for a in range(v["start"], v["end"], 64 << 20):
                    w.write(http(url, (a, min(a + (64 << 20), v["end"]) - 1)))
            os.replace(fn + ".part", fn)
        got += size
        print("\r  %.0f / %.0f MiB" % (got / 2 ** 20, total / 2 ** 20), end="", flush=True)
    print()
    return idx


def bf16_raw(work, idx, k):
    return np.fromfile(os.path.join(work, k + ".bf16"), dtype=np.uint16).reshape(idx[k]["shape"])


def f32(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)


def np_roundf(n):   # gguf-py quants.np_roundf
    a = np.abs(n); fl = np.floor(a)
    return np.sign(n) * (fl + np.floor(2 * (a - fl)))


def q8_0(x):   # gguf-py quants.Q8_0.quantize_blocks: bit-exact with ggml's reference
    blocks = x.astype(np.float32).reshape(-1, 32)
    d = abs(blocks).max(axis=1, keepdims=True) / 127
    with np.errstate(divide="ignore"):
        idn = np.where(d == 0, 0, 1 / d)
    qs = np_roundf(blocks * idn)
    return np.concatenate([d.astype(np.float16).view(np.uint8), qs.astype(np.int8).view(np.uint8)], axis=1).tobytes()


def cmd_build(a):
    work = a.work or os.path.join(os.path.dirname(os.path.abspath(a.out)), "mtp-head-work")
    idx = fetch(work)
    like_kvs, _, _ = read_gguf(a.like)
    if kv_val(like_kvs, "general.architecture") != "qwen4exp": sys.exit("--like: not a Qwen4-35B-A3B GGUF")
    L = n_trunk(like_kvs)
    R = lambda k: bf16_raw(work, idx, "mtp." + k)
    out = []

    def add(name, u16, kind):   # kind: q8 (Q8_0 of the f32 values), f32, bf16 (as is), norm (w + 1 in f32, as the converter)
        name = "blk.%d.%s.weight" % (L, name)
        dims = list(u16.shape[::-1])
        if kind == "q8": out.append((name, dims, T_Q8_0, q8_0(f32(u16))))
        elif kind == "f32": out.append((name, dims, T_F32, f32(u16).tobytes()))
        elif kind == "bf16": out.append((name, dims, T_BF16, np.ascontiguousarray(u16).tobytes()))
        elif kind == "norm": out.append((name, dims, T_F32, (f32(u16) + np.float32(1)).tobytes()))

    l0 = "layers.0."
    add("nextn.eh_proj", np.concatenate([R("fc_embedding.weight"), R("fc_hidden.weight")], axis=1), "q8")
    add("nextn.enorm", R("pre_fc_norm_embedding.weight"), "norm")
    add("nextn.hnorm", R("pre_fc_norm_hidden.weight"), "norm")
    add("nextn.hc_head_norm", R("hyper_connection_mixer.hc_norm.weight"), "norm")
    add("nextn.hc_head_down", R("hyper_connection_mixer.input_mix_weight_down.weight"), "q8")
    add("nextn.hc_head_up", R("hyper_connection_mixer.input_mix_weight_up.weight"), "q8")
    for g, h in (("attn", "attn_hyper_connection"), ("ffn", "mlp_hyper_connection")):
        add("hc_%s_down_inject" % g, np.concatenate([R(l0 + h + ".input_mix_weight_down.weight"), R(l0 + h + ".block_inject_weight.weight")], axis=0), "q8")
        add("hc_%s_norm" % g, R(l0 + h + ".hc_norm.weight"), "norm")
        add("hc_%s_up" % g, R(l0 + h + ".input_mix_weight_up.weight"), "q8")
    sa = l0 + "self_attn."
    for g, h in (("attn_q", "q_proj"), ("attn_k", "k_proj"), ("attn_v", "v_proj"), ("attn_output", "o_proj")):
        add(g, R(sa + h + ".weight"), "q8")
    add("attn_q_norm", R(sa + "q_norm.weight"), "norm")
    add("attn_k_norm", R(sa + "k_norm.weight"), "norm")
    qk = R(sa + "indexer.index_qk_proj.weight")
    nq = kv_val(like_kvs, "qwen4exp.attention.indexer.head_count") * kv_val(like_kvs, "qwen4exp.attention.indexer.key_length")
    add("indexer.q_proj", qk[:nq], "bf16")
    add("indexer.k_proj", qk[nq:], "bf16")
    add("indexer.q_norm", R(sa + "indexer.q_layernorm.weight"), "norm")
    add("indexer.k_norm", R(sa + "indexer.k_layernorm.weight"), "norm")
    mlp = l0 + "mlp."
    gu = R(mlp + "experts.gate_up_proj"); nf = gu.shape[1] // 2
    add("ffn_gate_exps", gu[:, :nf], "q8")
    add("ffn_up_exps", gu[:, nf:], "q8")
    add("ffn_down_exps", R(mlp + "experts.down_proj"), "q8")
    add("ffn_gate_inp", R(mlp + "gate.weight"), "f32")
    add("ffn_gate_inp_shexp", R(mlp + "shared_expert_gate.weight").reshape(-1), "f32")
    for g in ("gate", "up", "down"):
        add("ffn_%s_shexp" % g, R(mlp + "shared_expert.%s_proj.weight" % g), "q8")
    out.sort(key=lambda t: t[0])
    write_gguf(a.out, head_kvs(like_kvs), out)
    report(a.out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    b = s.add_parser("build"); b.add_argument("out"); b.add_argument("--like", required=True); b.add_argument("--work")
    b.set_defaults(fn=cmd_build)
    t = s.add_parser("strip"); t.add_argument("src"); t.add_argument("out"); t.set_defaults(fn=cmd_strip)
    c = s.add_parser("compare"); c.add_argument("a"); c.add_argument("b"); c.set_defaults(fn=cmd_compare)
    e = s.add_parser("experts"); e.add_argument("head"); e.add_argument("src"); e.add_argument("out"); e.set_defaults(fn=cmd_experts)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
