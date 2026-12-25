#!/usr/bin/env python3
"""peft_to_gguf.py ADAPTER_DIR OUT.gguf --arch qwen4exp --name NAME: a PEFT LoRA (adapter_model.safetensors, adapter_config.json) as an
fp16 GGUF adapter for G9_ADAPTER. Attention and dense MLP projections of a Qwen model. Python 3.8 and numpy, no other packages."""
import argparse, json, re, struct
from pathlib import Path
import numpy as np

NAMES = {"self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output",
         "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down"}


def text(s): b = s.encode(); return struct.pack("<Q", len(b)) + b


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("dir", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("--arch", required=True); ap.add_argument("--name", required=True); a = ap.parse_args()
    cfg = json.loads((a.dir / "adapter_config.json").read_text())
    for k in ("use_dora", "use_rslora", "fan_in_fan_out", "modules_to_save", "rank_pattern", "alpha_pattern"):
        if cfg.get(k): raise SystemExit("not supported: " + k)
    if cfg.get("bias", "none") != "none" or cfg.get("peft_type") != "LORA": raise SystemExit("not a plain LoRA")
    raw = (a.dir / "adapter_model.safetensors").read_bytes(); n = struct.unpack("<Q", raw[:8])[0]; head = json.loads(raw[8:8 + n]); out = []
    for k, v in head.items():
        if k == "__metadata__": continue
        m = re.search(r"\.layers\.(\d+)\.(\w+\.\w+)\.lora_([AB])(?:\.default)?\.weight$", k)
        if not m or m[2] not in NAMES: raise SystemExit("unknown matrix: " + k)
        b, e = v["data_offsets"]; t = np.frombuffer(raw[8 + n + b:8 + n + e], {"F32": "<f4", "F16": "<f2"}[v["dtype"]]).reshape(v["shape"])
        if t.shape[0 if m[3] == "A" else 1] != cfg["r"]: raise SystemExit("rank of " + k)
        h = t.astype("<f2")
        if not np.isfinite(h).all(): raise SystemExit("not finite in fp16: " + k)
        out.append(("blk.%s.%s.weight.lora_%s" % (m[1], NAMES[m[2]], m[3].lower()), h))
    out.sort(key=lambda x: x[0])
    kv = [("general.architecture", a.arch), ("general.type", "adapter"), ("adapter.type", "lora"), ("general.name", a.name)]
    o = struct.pack("<4sIQQ", b"GGUF", 3, len(out), len(kv) + 1) + b"".join(text(k) + struct.pack("<I", 8) + text(v) for k, v in kv)
    o += text("adapter.lora.alpha") + struct.pack("<If", 6, cfg["lora_alpha"]); at = 0
    for name, h in out:
        o += text(name) + struct.pack("<I2QIQ", 2, h.shape[1], h.shape[0], 1, at); at += (h.nbytes + 31) // 32 * 32
    with open(a.out, "wb") as f:
        f.write(o + bytes(-len(o) % 32))
        for _, h in out: f.write(h.tobytes() + bytes(-h.nbytes % 32))
    print("%s: %d matrices, rank %d, %.1f MB" % (a.out, len(out) // 2, cfg["r"], a.out.stat().st_size / 1e6))


if __name__ == "__main__": main()
