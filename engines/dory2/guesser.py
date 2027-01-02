#!/usr/bin/env python3
"""The DFlash2 guesser for Dory 2.0 as one GGUF file (Q8_0 matrices, F16 word tables): guesser.py MODEL.safetensors CONFIG.json OUT.gguf"""
import json, struct, sys
import numpy as np

src, cfg, out = sys.argv[1:4]
c = json.load(open(cfg)); d = c["dflash_config"]
f = open(src, "rb")
n, = struct.unpack("<Q", f.read(8))
head = json.loads(f.read(n)); base = 8 + n

def tensor(name):
    t = head[name]; a, b = t["data_offsets"]
    assert t["dtype"] == "BF16", name
    f.seek(base + a)
    return (np.frombuffer(f.read(b - a), "<u2").astype("<u4") << 16).view("<f4").reshape(t["shape"])

def q8(x):
    b = x.reshape(-1, 32)
    s = np.abs(b).max(1) / 127
    q = np.where(s[:, None] > 0, b / np.where(s > 0, s, 1)[:, None], 0)
    o = np.zeros(len(b), np.dtype([("d", "<f2"), ("q", "i1", 32)]))
    o["d"] = s; o["q"] = np.trunc(q + np.copysign(0.5, q))
    return o.tobytes()

tensors = []
for name in head:
    if name == "__metadata__": continue
    x = tensor(name)
    if name.endswith("_codebook"): kind, data = 1, x.astype("<f2").tobytes()
    elif x.ndim == 2: kind, data = 8, q8(x)
    else: x = x.reshape(-1); kind, data = 0, x.astype("<f4").tobytes()
    tensors.append((name, kind, x.shape[::-1], data))

def s(t): b = t.encode(); return struct.pack("<Q", len(b)) + b
def u32(k, v): return s(k) + struct.pack("<II", 4, v)
def ints(k, v): return s(k) + struct.pack("<IIQ", 9, 5, len(v)) + struct.pack(f"<{len(v)}i", *v)
A = "dory2-dflash2"
kv = [s("general.architecture") + struct.pack("<I", 8) + s(A), u32(A + ".embedding_length", c["hidden_size"]), u32(A + ".feed_forward_length", c["intermediate_size"]),
      u32(A + ".block_count", c["num_hidden_layers"]), u32(A + ".attention.head_count", c["num_attention_heads"]), u32(A + ".attention.head_count_kv", c["num_key_value_heads"]),
      u32(A + ".block_size", c["block_size"]), u32(A + ".target_visits", c["num_target_layers"]), u32(A + ".mask_token_id", d["mask_token_id"]),
      u32(A + ".conv_group_size", d["conv_group_size"]), u32(A + ".selector_rank", d["selector_rank"]), u32(A + ".rope_base", int(c["rope_theta"])),
      ints(A + ".target_layers", d["target_layer_ids"])]
pad = lambda k: -k % 32
with open(out, "wb") as o:
    o.write(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)) + b"".join(kv))
    at = 0
    for name, kind, shape, data in tensors:
        o.write(s(name) + struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *shape) + struct.pack("<IQ", kind, at))
        at += len(data) + pad(len(data))
    o.write(b"\0" * pad(o.tell()))
    for *_, data in tensors: o.write(data + b"\0" * pad(len(data)))
