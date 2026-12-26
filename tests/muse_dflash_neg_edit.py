#!/usr/bin/env python3
"""Craft one negative drafter/target for the Muse DFlash sidecar binding tests: read a GGUF, change one thing, write a copy.
The header's value-type field is int32 in the files this repo ships. Only the metadata (KV section and tensor
table) is parsed and rewritten; the data section is streamed through, so a 12 GB target costs no more memory
than a 1 GB drafter. Tensor offsets are relative to data_start, and emit re-pads the header, so KV edits stay
valid. No edit here changes any tensor's byte size: rename keeps the name length, swapdims exchanges two dims
whose product is the same, so every tensor offset is still the file's own."""
import struct, sys, shutil

MAX_HEAD = 320 * 1024 * 1024

def rd_str(b, o):
    n = struct.unpack_from("<Q", b, o)[0]
    if n > 256 * 1024 * 1024:
        raise ValueError("string length %d implausible" % n)
    if o + 8 + n > len(b):
        raise ValueError("string runs past the prefix read")
    return b[o + 8:o + 8 + n], o + 8 + n

FIXED = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

def val_bytes(b, o, t):
    if t in FIXED:
        n = struct.calcsize(FIXED[t])
        return o, o + n
    if t == 8:
        _, e = rd_str(b, o)
        return o, e
    if t == 9:
        at = struct.unpack_from("<I", b, o)[0]
        cnt = struct.unpack_from("<Q", b, o + 4)[0]
        if cnt > 16 * 1024 * 1024:
            raise ValueError("array length %d implausible" % cnt)
        s = o + 12
        e = s
        for _ in range(cnt):
            _, e = val_bytes(b, e, at)
        return o, e
    raise ValueError("value type %d" % t)

def parse(path):
    with open(path, "rb") as f:
        b = f.read(MAX_HEAD)
    assert b[:4] == b"GGUF", path
    ver = struct.unpack_from("<I", b, 4)[0]
    n_tensors, n_kv = struct.unpack_from("<QQ", b, 8)
    o = 24
    kv = []
    for _ in range(n_kv):
        k, v0 = rd_str(b, o)
        t = struct.unpack_from("<i", b, v0)[0]
        v_start, v_end = val_bytes(b, v0 + 4, t)
        kv.append([k, t, b[v_start:v_end]])
        o = v_end
    tin = []
    for _ in range(n_tensors):
        nm, o = rd_str(b, o)
        nd = struct.unpack_from("<I", b, o)[0]; o += 4
        if o + 8 * nd > len(b):
            raise ValueError("tensor table runs past the prefix read: enlarge MAX_HEAD")
        ne = [struct.unpack_from("<Q", b, o + 8 * i)[0] for i in range(nd)]
        o += 8 * nd
        tt = struct.unpack_from("<I", b, o)[0]; o += 4
        off = struct.unpack_from("<Q", b, o)[0]; o += 8
        tin.append([nm, nd, ne, tt, off])
    align = 32
    for k, t, v in kv:
        if k == b"general.alignment":
            align = struct.unpack(FIXED[t], v)[0]
    data_start = (o + align - 1) // align * align
    return dict(b=b, ver=ver, kv=kv, tin=tin, align=align, data_start=data_start)

def emit(d, src, path):
    out = bytearray(b"GGUF" + struct.pack("<IQQ", d["ver"], len(d["tin"]), len(d["kv"])))
    for k, t, v in d["kv"]:
        out += struct.pack("<Q", len(k)) + k + struct.pack("<i", t) + v
    for nm, nd, ne, tt, off in d["tin"]:
        out += struct.pack("<Q", len(nm)) + nm + struct.pack("<I", nd)
        out += b"".join(struct.pack("<Q", ne[i]) for i in range(nd)) + struct.pack("<I", tt) + struct.pack("<Q", off)
    out += b"\0" * ((-len(out)) % d["align"])
    with open(path, "wb") as g:
        g.write(out)
        with open(src, "rb") as f:
            f.seek(d["data_start"])
            shutil.copyfileobj(f, g, 1 << 22)

def find_kv(d, key):
    for i, (k, t, v) in enumerate(d["kv"]):
        if k == key:
            return i
    raise SystemExit("no such key: " + key.decode())

def main():
    mode, src, dst = sys.argv[1], sys.argv[2], sys.argv[3]
    if mode == "trunc":
        n = int(sys.argv[4])
        b = open(src, "rb").read(n)
        open(dst, "wb").write(b)
        return
    d = parse(src)
    if mode == "rename":
        old, new = sys.argv[4].encode(), sys.argv[5].encode()
        assert len(old) == len(new), "same-length names keep every offset valid"
        hit = 0
        for t in d["tin"]:
            if t[0] == old:
                t[0] = new; hit += 1
        assert hit == 1, hit
    elif mode == "swapdims":
        nm = sys.argv[4].encode()
        hit = [t for t in d["tin"] if t[0] == nm]
        assert len(hit) == 1, nm
        assert hit[0][1] >= 2, "swapdims needs a matrix"
        hit[0][2][0], hit[0][2][1] = hit[0][2][1], hit[0][2][0]
    elif mode == "toktrim":
        drop = int(sys.argv[4])
        i = find_kv(d, b"tokenizer.ggml.tokens")
        k, t, v = d["kv"][i]
        assert t == 9
        at = struct.unpack_from("<I", v, 0)[0]
        cnt = struct.unpack_from("<Q", v, 4)[0]
        assert at == 8 and cnt > drop, "tokenizer.ggml.tokens must be a string array longer than the trim"
        p = 12
        for _ in range(cnt):
            n = struct.unpack_from("<Q", v, p)[0]
            p += 8 + n
        assert p == len(v), "the tokens array did not walk end to end"
        p = 12
        keep_bytes = 0
        for j in range(cnt - drop):
            n = struct.unpack_from("<Q", v, p)[0]
            p += 8 + n
            keep_bytes = p
        d["kv"][i] = [k, t, struct.pack("<IQ", at, cnt - drop) + v[12:keep_bytes]]
    elif mode == "taps":
        i = find_kv(d, b"dflash.target_layers")
        k, t, v = d["kv"][i]
        assert t == 9
        at = struct.unpack_from("<I", v, 0)[0]
        cnt = struct.unpack_from("<Q", v, 4)[0]
        want = [int(x) for x in sys.argv[4].split(",")] if sys.argv[4] != "" else []
        esz = struct.calcsize(FIXED[at])
        nv = struct.pack("<IQ", at, len(want)) + b"".join(struct.pack(FIXED[at], x) for x in want)
        d["kv"][i] = [k, t, nv]
    elif mode == "kvset":
        key = sys.argv[4].encode()
        i = find_kv(d, key)
        k, t, v = d["kv"][i]
        assert t in FIXED, t
        d["kv"][i] = [k, t, struct.pack(FIXED[t], int(sys.argv[5]))]
    else:
        raise SystemExit("unknown mode " + mode)
    emit(d, src, dst)

main()
