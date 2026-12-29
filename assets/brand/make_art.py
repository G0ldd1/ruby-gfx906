#!/usr/bin/env python3
"""Ruby repo art from the logo SVGs in this folder. No dependencies.

Writes, next to this script:
  banner-dark.svg, banner-light.svg     README header (1280 x 320)
  social-preview.svg                    GitHub social card (1280 x 640); rasterise with
                                        rsvg-convert -o social-preview.png social-preview.svg
and docs/architecture-dark.svg / -light.svg (repo root relative: ../../docs).
"""
import math
import os
import random
import re

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.normpath(os.path.join(HERE, "..", "..", "docs"))
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
RUBY = ["#7E0C22", "#9B111E", "#B8122F", "#D4143F", "#E8336A"]

THEMES = {
    "dark": dict(bg="#14161A", card="#1C1F24", line="#2A2E35", trace="#262A31", ink="#F0EFEC", ink2="#B9B8B0",
                 muted="#8A8984", accent="#E8336A", logo="ruby-logo-dark.svg"),
    "light": dict(bg="#F6F6F4", card="#FFFFFF", line="#D9D8D2", trace="#E7E6E1", ink="#14161A", ink2="#4A4945",
                  muted="#76746E", accent="#C8102E", logo="ruby-logo-light.svg"),
}


def inner(name):
    """(viewBox, inner markup) of one of the logo files."""
    s = open(os.path.join(HERE, name), encoding="utf-8").read()
    vb = re.search(r'viewBox="([^"]+)"', s).group(1)
    body = re.sub(r"^.*?<svg[^>]*>", "", s, count=1, flags=re.S)
    body = re.sub(r"</svg>\s*$", "", body)
    body = re.sub(r"<title>.*?</title>", "", body, flags=re.S)
    return vb, body


def place(name, x, y, w):
    vb, body = inner(name)
    _, _, vw, vh = (float(v) for v in vb.split())
    return f'<svg x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{w * vh / vw:.1f}" viewBox="{vb}">{body}</svg>', w * vh / vw


def traces(W, H, color, seed, n=26, keep_out=None):
    """Faint PCB traces with 45-degree bends and square pads, kept out of a central box."""
    rnd = random.Random(seed)
    out = []
    for _ in range(n):
        side = rnd.choice("lrtb")
        if side in "lr":
            x, y = (0 if side == "l" else W), rnd.randrange(20, H - 20, 10)
            dx = 1 if side == "l" else -1
            l1, d = rnd.randrange(60, 260, 10), rnd.choice((-1, 1)) * rnd.randrange(20, 70, 10)
            l2 = rnd.randrange(40, 180, 10)
            pts = [(x, y), (x + dx * l1, y), (x + dx * (l1 + abs(d)), y + d), (x + dx * (l1 + abs(d) + l2), y + d)]
        else:
            x, y = rnd.randrange(20, W - 20, 10), (0 if side == "t" else H)
            dy = 1 if side == "t" else -1
            l1, d = rnd.randrange(30, 120, 10), rnd.choice((-1, 1)) * rnd.randrange(20, 60, 10)
            l2 = rnd.randrange(20, 80, 10)
            pts = [(x, y), (x, y + dy * l1), (x + d, y + dy * (l1 + abs(d))), (x + d, y + dy * (l1 + abs(d) + l2))]
        ex, ey = pts[-1]
        if keep_out and keep_out[0] < ex < keep_out[2] and keep_out[1] < ey < keep_out[3]:
            continue
        out.append(f'<polyline points="{" ".join(f"{a},{b}" for a, b in pts)}" fill="none" stroke="{color}" '
                   f'stroke-width="2" stroke-linejoin="miter"/>'
                   f'<rect x="{ex - 4}" y="{ey - 4}" width="8" height="8" fill="{color}"/>')
    return "".join(out)


def svg(W, H, body, title):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
            f'font-family="{FONT}"><title>{title}</title>{body}</svg>\n')


def banner(t):
    W, H = 1280, 320
    logo, lh = place(t["logo"], 0, 0, 470)
    lx, ly = (W - 470) / 2, 54
    logo, lh = place(t["logo"], lx, ly, 470)
    b = [f'<rect width="{W}" height="{H}" rx="16" fill="{t["bg"]}"/>',
         traces(W, H, t["trace"], 7, keep_out=(lx - 60, 20, lx + 530, H - 20)), logo,
         f'<text x="{W / 2}" y="{ly + lh + 44}" font-size="24" text-anchor="middle" fill="{t["ink2"]}">'
         f'Fast LLM inference for AMD gfx906 GPUs</text>']
    return svg(W, H, "".join(b), "Ruby: fast LLM inference for AMD gfx906 GPUs")


SOCIAL_LINES = [
    ("Fast LLM inference for AMD gfx906 GPUs", FONT, 30, "ink"),
    ("AMD gfx906 GPU 向けの高速 LLM 推論",
     "'Noto Sans CJK JP','Hiragino Sans','Yu Gothic UI','Meiryo',sans-serif", 26, "ink2"),
    ("面向 AMD gfx906 GPU 的高速 LLM 推理",
     "'Noto Sans CJK SC','PingFang SC','Microsoft YaHei',sans-serif", 26, "ink2"),
    ("Быстрый инференс LLM на GPU AMD gfx906", FONT, 26, "ink2"),
]


def social():
    """GitHub social card: logo, the tagline in English, Japanese, Chinese and Russian, the supported cards."""
    t = THEMES["dark"]
    W, H = 1280, 640
    lw = 520
    lx = (W - lw) / 2
    ly = 64
    logo, lh = place(t["logo"], lx, ly, lw)
    y = ly + lh + 66
    txt = []
    for s, fam, size, ink in SOCIAL_LINES:
        txt.append(f'<text x="{W / 2}" y="{y:.0f}" font-size="{size}" font-family="{fam}" '
                   f'text-anchor="middle" fill="{t[ink]}">{s}</text>')
        y += size + 22
    chips = ["Instinct MI50", "Instinct MI60", "Radeon VII", "Radeon Pro VII"]
    cw = [40 + 10.2 * len(c) for c in chips]
    gap = 12
    cx = (W - sum(cw) - gap * (len(chips) - 1)) / 2
    cy = y + 6
    ch = []
    for c, w in zip(chips, cw):
        ch.append(f'<rect x="{cx:.1f}" y="{cy:.0f}" width="{w:.1f}" height="36" rx="18" fill="{t["card"]}" stroke="{t["line"]}"/>'
                  f'<text x="{cx + w / 2:.1f}" y="{cy + 24:.0f}" font-size="18" text-anchor="middle" fill="{t["ink2"]}">{c}</text>')
        cx += w + gap
    b = [f'<rect width="{W}" height="{H}" fill="{t["bg"]}"/>',
         traces(W, H, t["trace"], 11, n=40, keep_out=(lx - 140, 40, lx + lw + 140, cy + 56)), logo,
         "".join(txt), "".join(ch)]
    return svg(W, H, "".join(b), "Ruby: fast LLM inference for AMD gfx906 GPUs")


def arrow(x1, y1, x2, y2, c):
    a = math.atan2(y2 - y1, x2 - x1)
    p = [(x2, y2), (x2 - 9 * math.cos(a - 0.45), y2 - 9 * math.sin(a - 0.45)),
         (x2 - 9 * math.cos(a + 0.45), y2 - 9 * math.sin(a + 0.45))]
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2 - 6 * math.cos(a):.1f}" y2="{y2 - 6 * math.sin(a):.1f}" '
            f'stroke="{c}" stroke-width="2"/><polygon points="{" ".join(f"{u:.1f},{v:.1f}" for u, v in p)}" fill="{c}"/>')


def box(x, y, w, h, title, lines, t, accent=False):
    o = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{t["card"]}" '
         f'stroke="{t["accent"] if accent else t["line"]}" stroke-width="{2 if accent else 1.5}"/>',
         f'<text x="{x + 16}" y="{y + 28}" font-size="15" font-weight="600" fill="{t["ink"]}">{title}</text>']
    for i, ln in enumerate(lines):
        o.append(f'<text x="{x + 16}" y="{y + 52 + 19 * i}" font-size="13" fill="{t["ink2"]}">{ln}</text>')
    return "".join(o)


def architecture(t):
    W, H = 1200, 640
    a = t["muted"]
    o = [f'<rect width="{W}" height="{H}" rx="12" fill="{t["bg"]}"/>',
         f'<text x="32" y="44" font-size="20" font-weight="600" fill="{t["ink"]}">How Ruby runs a model</text>',
         f'<text x="32" y="68" font-size="14" fill="{t["muted"]}">Qwen3.8-27B shown: 64 layers (48 Gated DeltaNet + 16 attention) plus one MTP layer</text>']
    # band labels
    for y, lab in ((96, "LOAD"), (268, "RUN ON THE GPU (gfx906)"), (500, "SERVE")):
        o.append(f'<text x="32" y="{y}" font-size="12" font-weight="600" letter-spacing="1.5" fill="{t["accent"]}">{lab}</text>')
    # load row
    o.append(box(32, 108, 250, 110, "GGUF file", ["Any llama.cpp quant", "(IQ, K and legacy types,", "f16 / bf16 / f32)"], t))
    o.append(box(342, 108, 400, 110, "Loader + lossless repacker",
                 ["Weights rewritten into GPU-friendly layouts", "(v4, ROW, R4), bit-exact with the GGUF;",
                  "llama.cpp's dequantisers are the oracle"], t))
    o.append(box(802, 108, 366, 110, "Layout table", ["Picks v4, ROW or R4 per matrix", "from measured kernel speeds;", "prefill chunks sized to fit VRAM"], t))
    o.append(arrow(282, 163, 342, 163, a) + arrow(742, 163, 802, 163, a))
    # run row
    o.append(box(32, 280, 360, 150, "Decode", ["Native-quant matvecs, weights read once", "Fused GDN head, add + norm + q8",
                                               "Split-K attention, f16 or q8_0 KV", "GPU top-K sampling"], t, accent=True))
    o.append(box(420, 280, 360, 150, "Prefill", ["int8 dot4 tile GEMMs (q8_1 activations)", "Dequant overlapped on a second stream",
                                                "GDN scan split, GEMM attention", "1024-token chunks"], t, accent=True))
    o.append(box(808, 280, 360, 150, "MTP speculative decoding", ["Draft head proposes the next token(s)",
                                                                  "One multi-token verify pass", "GDN state replayed for accepted tokens",
                                                                  "Lossless: same output distribution"], t, accent=True))
    o.append(arrow(585, 218, 585, 280, a))
    # serve row
    o.append(box(32, 512, 520, 96, "Text and image side (vendored llama.cpp, CPU)", ["Tokenizer, chat templates, sampler settings", "Image encoder (mmproj): its rows go to our prefill"], t))
    o.append(box(600, 512, 568, 96, "g9-server: OpenAI-compatible HTTP",
                 ["Tool calls, thinking, streaming", "Prefix reuse + recurrent-state checkpoints between turns"], t))
    o.append(arrow(884, 430, 884, 512, a) + arrow(552, 560, 600, 560, a))
    return svg(W, H, "".join(o), "Ruby architecture")


def write(path, s):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(s)


if __name__ == "__main__":
    for name, t in THEMES.items():
        write(os.path.join(HERE, f"banner-{name}.svg"), banner(t))
        write(os.path.join(DOCS, f"architecture-{name}.svg"), architecture(t))
    # social-preview.svg / .png are drawn separately now (the README pictures in assets/look)
    print("ok")
