#!/usr/bin/env python3
"""Ruby 2.0 / 2.1 README cards: assets/v2-{hero,vision,gpus}-{light,dark}.svg, assets/v21-slots-{light,dark}.svg and
assets/v211-{hero,agents,gpus}-{light,dark}.svg and assets/v213-{hero,gpus}-{light,dark}.svg.
Every number comes from N below; fill it from the release bench (scratch/relbench/rel.out) and the two-card run
(scratch/tsplit/SUMMARY) before committing. python3 v2-cards.py OUTDIR"""
import os, sys

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
N = {
    # hero: Qwen4-35B-A3B UD-Q4_K_XL, one MI50, release bench (server, 256 tokens, best MTP depth per task)
    "edit": 232, "edit_x": 232.2 / 67.0, "chat": 167, "chat_x": 166.8 / 67.4, "pp512": 1807, "pp512_x": 1806.9 / 960.36,
    "llama_edit": 67.0, "llama_chat": 67.4, "llama_pp": 960,   # release bench 2026-12-09 (bench/results.csv), llama.cpp 15dd330
    # two cards: Qwen4 UD-Q4_K_XL, layer split vs one card, same session (scratch/tsplit/SUMMARY, 2026-12-09)
    "pp4k_one": 1574, "pp4k_split": 2320, "c8_one": 276, "c8_split": 423,
    # single chat, no slots: Qwen4 layer split vs one card (MTP 1, same run); Qwen3.8-27B UD-IQ3_XXS tensor split vs one card (MTP 1)
    # 2.1 slots card: the 2.1.0 release image on one MI50 at 190 W (scratch/r210: image checks and smoke test, 2026-12-11)
    "s1_q4": 150, "s4_q4": 285, "s8_q4": 340, "s1_ink": 79, "s4_ink": 156, "res_cold": 13.4, "res_back": 0.9,
    "q4_dec_one": 151.6, "q4_dec_split": 144.2, "q38_dec_one": 55.7, "q38_dec_ts": 74.7,
    # 2.1.1 cards: the 2.1.0 and 2.1.1 release images, Qwen4 UD-Q4_K_XL, MI50 32 GB at 190 W (2026-12-13, averages)
    "ag_short": (21.1, 103.6), "ag_90k": (21.4, 85.2), "ag_pause": (12.2, 0.1), "ag_q": (96, 0.5), "ag_turn": (2.5, 3.1),
    "rs_pp": (1607, 1958), "rs_chat": (158, 175), "rs_edit": (298, 367), "cards8": 563,
    # 2.1.1 headline: the one-chat figures of the release image; llama.cpp (15dd330) as recorded: server 2026-12-09, pp512 2026-12-05
    "h211": (("Editing, MTP", 296, 67.0), ("Code, MTP", 216, 67.6), ("Chat, MTP", 157, 67.4), ("Prefill, 512 tokens", 1786, 1150)),
    # 2.1.3 cards: the 2.1.3 release image (ghcr 2.1.3), Qwen4 UD-Q4_K_XL, MI50 32 GB at 190 W, cool cards (<= 45 C), 2026-12-17,
    # medians (scratch/r213/readme/SUMMARY.txt); llama.cpp 15dd330 as recorded (server 2026-12-09, pp512 2026-12-05, 190 W)
    "h213": (("Editing, MTP", 304, 67.0), ("Code, MTP", 219, 67.6), ("Chat, MTP", 159, 67.4), ("Prefill, 512 tokens", 1813, 1150)),
    "rs213_pp": (1717, 2073), "rs213_chat": (159, 189), "rs213_edit": (305, 390), "cards8_213": 567,
}
THEMES = {
    "light": dict(bg="#FCFCFB", ink="#0B0B0B", ink2="#52514E", muted="#898781", line="#E1E0D9", ruby="#D4143F",
                  tile="#F4F3EF", good="#1A7F4B", goodbg="#E3F2EA", chip="#FBE7EC",
                  f1="#E8604C", f2="#3FA66B", f3="#4C7BE8", f4="#E8C24C"),
    "dark": dict(bg="#14161A", ink="#F0EFEC", ink2="#C3C2B7", muted="#898781", line="#2C2C2A", ruby="#F0446F",
                 tile="#1C1F24", good="#3FB97A", goodbg="#173A28", chip="#3A1820",
                 f1="#E8604C", f2="#3FA66B", f3="#4C7BE8", f4="#E8C24C"),
}
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
W = 960


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def head(t, h, title, tag):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {h}" width="{W}" height="{h}" font-family="{FONT}">',
            f'<title>{esc(title)}</title>',
            f'<rect x="0.5" y="0.5" width="{W - 1}" height="{h - 1}" rx="8" fill="{t["bg"]}" stroke="{t["line"]}"/>',
            f'<rect x="0" y="0" width="6" height="{h}" rx="3" fill="{t["ruby"]}"/>',
            f'<text x="28" y="38" font-size="12" font-weight="600" letter-spacing="1.2" fill="{t["ruby"]}">{esc(tag)}</text>']


def tile(t, x, y, w, label, val, unit, badge, foot):
    o = [f'<rect x="{x}" y="{y}" width="{w}" height="118" rx="6" fill="{t["tile"]}"/>',
         f'<text x="{x + 18}" y="{y + 28}" font-size="13" font-weight="600" fill="{t["ink2"]}">{esc(label)}</text>',
         f'<text x="{x + 18}" y="{y + 72}" fill="{t["ink"]}"><tspan font-size="40" font-weight="700">{esc(val)}</tspan>'
         f'<tspan font-size="15" font-weight="600" fill="{t["ink2"]}" dx="6">{esc(unit)}</tspan></text>']
    if badge:
        bx = x + w - 88
        o += [f'<rect x="{bx}" y="{y + 42}" width="70" height="30" rx="15" fill="{t["goodbg"]}"/>',
              f'<text x="{bx + 35}" y="{y + 62}" font-size="16" font-weight="700" text-anchor="middle" fill="{t["good"]}">{esc(badge)}</text>']
    o.append(f'<text x="{x + 18}" y="{y + 100}" font-size="12" fill="{t["muted"]}">{esc(foot)}</text>')
    return o


def hero(t):
    h = 232
    title = (f"Ruby 2.0: Qwen4-35B-A3B on one MI50, {N['edit']} tok/s editing and {N['chat']} tok/s chat with MTP, "
             f"{N['pp512']} tok/s prefill.")
    o = head(t, h, title, "NEW IN RUBY 2.0")
    o += [f'<text x="28" y="70" font-size="28" font-weight="700" fill="{t["ink"]}">Qwen4-35B-A3B past {N["edit"] // 10 * 10 if N["edit"] >= 200 else N["edit"]} tok/s on one MI50</text>',
          f'<text x="932" y="38" font-size="13" text-anchor="end" fill="{t["ink2"]}">UD-Q4_K_XL · MTP head file · same session as llama.cpp</text>']
    tw, gap = 292, 14
    o += tile(t, 28, 92, tw, "Editing, MTP", N["edit"], "tok/s", f'{N["edit_x"]:.1f}×', f'llama.cpp {N["llama_edit"]:.1f} tok/s')
    o += tile(t, 28 + tw + gap, 92, tw, "Chat, MTP", N["chat"], "tok/s", f'{N["chat_x"]:.1f}×', f'llama.cpp {N["llama_chat"]:.1f} tok/s')
    o += tile(t, 28 + 2 * (tw + gap), 92, tw, "Prefill, 512 tokens", N["pp512"], "tok/s", f'{N["pp512_x"]:.1f}×', f'llama.cpp {N["llama_pp"]} tok/s')
    o.append("</svg>")
    return "\n".join(o)


def vision(t):
    h = 222
    o = head(t, h, "Ruby 2.0 sees images and video: Qwen4 and Qwen3.8, image_url and video_url, an opt-in GPU vision encoder",
             "NEW IN RUBY 2.0")
    o.append(f'<text x="28" y="70" font-size="28" font-weight="700" fill="{t["ink"]}">Images and video</text>')
    lines = ["Send image_url or video_url in a chat: Qwen4-35B-A3B and Qwen3.8-27B",
             "Video frames sampled by fps and a frame budget, with timing kept in order",
             "The vision encoder can run on the GPU (G9_VISION_GPU=1)",
             "Works through the OpenAI, Ollama and Anthropic APIs"]
    for i, s in enumerate(lines):
        y = 106 + i * 26
        o += [f'<circle cx="34" cy="{y - 5}" r="3" fill="{t["ruby"]}"/>',
              f'<text x="46" y="{y}" font-size="14" fill="{t["ink2"]}">{esc(s)}</text>']
    # a film strip of four frames (red, green, blue, yellow backgrounds, a square moving right) and a still image
    fx, fy, fw, fh = 560, 58, 84, 62
    o.append(f'<rect x="{fx - 10}" y="{fy - 16}" width="{4 * (fw + 8) + 12}" height="{fh + 32}" rx="6" fill="{t["ink"]}" opacity="0.9"/>')
    for k in range(4 * 6):
        hx = fx - 4 + k * ((4 * (fw + 8)) / 24)
        o += [f'<rect x="{hx:.1f}" y="{fy - 11}" width="6" height="6" rx="1" fill="{t["bg"]}"/>',
              f'<rect x="{hx:.1f}" y="{fy + fh + 5}" width="6" height="6" rx="1" fill="{t["bg"]}"/>']
    for i, c in enumerate((t["f1"], t["f2"], t["f3"], t["f4"])):
        x = fx + i * (fw + 8)
        o += [f'<rect x="{x}" y="{fy}" width="{fw}" height="{fh}" rx="3" fill="{c}"/>',
              f'<rect x="{x + 8 + i * 16}" y="{fy + 21}" width="20" height="20" rx="2" fill="#FFFFFF"/>']
    ix, iy = 640, 150
    o += [f'<rect x="{ix}" y="{iy}" width="120" height="58" rx="6" fill="{t["tile"]}" stroke="{t["line"]}"/>',
          f'<circle cx="{ix + 30}" cy="{iy + 20}" r="8" fill="{t["f4"]}"/>',
          f'<path d="M{ix + 10} {iy + 50} l28 -22 l18 14 l22 -18 l32 26 z" fill="{t["f3"]}" opacity="0.85"/>',
          f'<text x="{ix + 136}" y="{iy + 26}" font-size="13" font-weight="600" fill="{t["ink2"]}">image_url</text>',
          f'<text x="{ix + 136}" y="{iy + 46}" font-size="13" font-weight="600" fill="{t["ink2"]}">video_url</text>']
    o.append("</svg>")
    return "\n".join(o)


def gpus(t):
    h = 250
    o = head(t, h, f"Ruby 2.0 on two GPUs: layer split, prefill {N['pp4k_one']} to {N['pp4k_split']} tok/s, "
                   f"eight chats {N['c8_one']} to {N['c8_split']} tok/s, two 16 GB cards supported", "NEW IN RUBY 2.0")
    o += [f'<text x="28" y="70" font-size="28" font-weight="700" fill="{t["ink"]}">Two GPUs, one model</text>',
          f'<text x="932" y="38" font-size="13" text-anchor="end" fill="{t["ink2"]}">two MI50 32 GB · one card vs two, same session</text>']
    # two cards with their layers
    for j, (x, lab, lay, n) in enumerate(((28, "MI50 · card 1", "layers 0–21", 22), (210, "MI50 · card 0", "layers 22–39 + head", 18))):
        o += [f'<rect x="{x}" y="92" width="164" height="118" rx="6" fill="{t["tile"]}" stroke="{t["line"]}"/>',
              f'<text x="{x + 14}" y="116" font-size="13" font-weight="600" fill="{t["ink2"]}">{lab}</text>']
        for k in range(n):
            bx = x + 14 + (k % 11) * 12.6
            by = 130 + (k // 11) * 22
            o.append(f'<rect x="{bx:.1f}" y="{by}" width="9.5" height="16" rx="2" fill="{t["ruby"]}" opacity="{0.55 + 0.45 * (j == 1 and k >= n - 1)}"/>')
        o.append(f'<text x="{x + 14}" y="196" font-size="12" fill="{t["muted"]}">{lay}</text>')
    o += [f'<path d="M193 151 h12" stroke="{t["ink2"]}" stroke-width="2"/>',
          f'<path d="M200 146 l6 5 l-6 5" fill="none" stroke="{t["ink2"]}" stroke-width="2"/>']
    tw = 172
    x0 = 388
    o += tile(t, x0, 92, tw, "Prefill 4K", N["pp4k_split"], "tok/s", "", f'one card {N["pp4k_one"]}')
    o += [f'<text x="{x0 + tw - 16}" y="{92 + 28}" font-size="13" font-weight="700" text-anchor="end" fill="{t["good"]}">{N["pp4k_split"] / N["pp4k_one"]:.1f}×</text>']
    o += tile(t, x0 + tw + 10, 92, tw, "One chat, Qwen4", f'{N["q4_dec_split"]:.0f}', "tok/s", "", f'one card {N["q4_dec_one"]:.0f}')
    o += tile(t, x0 + 2 * (tw + 10), 92, tw, "One chat, 27B", f'{N["q38_dec_ts"]:.0f}', "tok/s", "", f'one card {N["q38_dec_one"]:.0f}')
    o += [f'<text x="{x0 + 3 * tw + 20 - 16}" y="{92 + 28}" font-size="13" font-weight="700" text-anchor="end" fill="{t["good"]}">{N["q38_dec_ts"] / N["q38_dec_one"]:.2f}×</text>']
    o.append(f'<text x="28" y="234" font-size="13" fill="{t["ink2"]}">Qwen4: layer split (G9_SPLIT=1,0), replies identical to one card, works on two 16 GB cards · 27B: tensor split (G9_TSPLIT=0,1), opt-in</text>')
    o.append("</svg>")
    return "\n".join(o)


def slots(t):
    h = 250
    o = head(t, h, f"Ruby 2.1: several chats at once. Qwen4-35B-A3B {N['s4_q4']} tok/s with 4 slots and {N['s8_q4']} with 8, "
                   f"Inkling 2 Mini {N['s4_ink']} with 4, replies identical to one chat; back to a chat in {N['res_back']} s", "NEW IN RUBY 2.1")
    o += [f'<text x="28" y="70" font-size="28" font-weight="700" fill="{t["ink"]}">Several chats at once, every reply exact</text>',
          f'<text x="932" y="38" font-size="13" text-anchor="end" fill="{t["ink2"]}">one MI50 32 GB · release image · tok/s in total</text>']
    tw, gap = 214, 12
    x = 28
    o += tile(t, x, 92, tw, "Qwen4, 4 chats", N["s4_q4"], "tok/s", "", f'one chat {N["s1_q4"]} tok/s')
    o.append(f'<text x="{x + tw - 16}" y="120" font-size="14" font-weight="700" text-anchor="end" fill="{t["good"]}">{N["s4_q4"] / N["s1_q4"]:.1f}×</text>')
    o += tile(t, x + (tw + gap), 92, tw, "Qwen4, 8 chats", N["s8_q4"], "tok/s", "", f'one chat {N["s1_q4"]} tok/s')
    o.append(f'<text x="{x + (tw + gap) + tw - 16}" y="120" font-size="14" font-weight="700" text-anchor="end" fill="{t["good"]}">{N["s8_q4"] / N["s1_q4"]:.1f}×</text>')
    o += tile(t, x + 2 * (tw + gap), 92, tw, "Inkling, 4 chats", N["s4_ink"], "tok/s", "", f'one chat {N["s1_ink"]} tok/s')
    o.append(f'<text x="{x + 2 * (tw + gap) + tw - 16}" y="120" font-size="14" font-weight="700" text-anchor="end" fill="{t["good"]}">{N["s4_ink"] / N["s1_ink"]:.1f}×</text>')
    o += tile(t, x + 3 * (tw + gap), 92, tw, "Back to a chat", N["res_back"], "s", "", f'was {N["res_cold"]} s (12K tokens)')
    o.append(f'<text x="28" y="234" font-size="13" fill="{t["ink2"]}">Same text as one chat at a time, also with a seed and MTP on or off · going back to a chat: --chat-resume (opt-in, Qwen)</text>')
    o.append("</svg>")
    return "\n".join(o)


def mark(t, x, y, s):
    return f'<text x="{x}" y="{y}" font-size="14" font-weight="700" text-anchor="end" fill="{t["good"]}">{esc(s)}</text>'


def hero211(t):
    h, tw, gap, x = 250, 214, 12, 28
    o = head(t, h, "Ruby 2.1.1: Qwen4-35B-A3B on one MI50, " + ", ".join(f"{a} {b} tok/s" for a, b, _ in N["h211"]), "RUBY 2.1.1")
    o += [f'<text x="28" y="70" font-size="28" font-weight="700" fill="{t["ink"]}">Qwen4-35B-A3B at up to {N["h211"][0][1]} tok/s on one MI50</text>',
          f'<text x="932" y="38" font-size="13" text-anchor="end" fill="{t["ink2"]}">UD-Q4_K_XL · MI50 32 GB · against llama.cpp</text>']
    for i, (lab, v, f) in enumerate(N["h211"]):
        o += tile(t, x + i * (tw + gap), 92, tw, lab, v, "tok/s", "", f"llama.cpp {f:g} tok/s")
        o.append(mark(t, x + i * (tw + gap) + tw - 16, 120, f"{v / f:.1f}×"))
    o += [f'<text x="28" y="234" font-size="13" fill="{t["ink2"]}">The more a reply repeats text from the chat, the faster MTP writes it: edits gain most</text>', "</svg>"]
    return "\n".join(o)


def agents(t):
    h, tw, gap, x = 250, 214, 12, 28
    (s0, s1), (l0, l1), (p0, p1), (q0, q1), (a0, a1) = (N[k] for k in ("ag_short", "ag_90k", "ag_pause", "ag_q", "ag_turn"))
    o = head(t, h, f"Ruby 2.1.1: a long reply with an agent working beside it. Short chats {s0:.0f} to {s1:.0f} tok/s, a 90K-token chat {l0:.0f} to {l1:.0f} tok/s, "
                   f"its longest pause {p0} to {p1} s, a short question during a 100K-token prompt {q0} to {q1} s", "NEW IN RUBY 2.1.1")
    o += [f'<text x="28" y="70" font-size="28" font-weight="700" fill="{t["ink"]}">The main chat keeps writing while an agent works</text>',
          f'<text x="932" y="38" font-size="13" text-anchor="end" fill="{t["ink2"]}">Qwen4-35B-A3B · one MI50 32 GB · release images</text>']
    for i, (lab, v, unit, foot, m) in enumerate((
            ("Long reply, short chats", f"{s1:.0f}", "tok/s", f"2.1.0: {s0:.0f} tok/s", f"{s1 / s0:.1f}×"),
            ("Long reply, 90K chat", f"{l1:.0f}", "tok/s", f"2.1.0: {l0:.0f} tok/s", f"{l1 / l0:.1f}×"),
            ("Longest pause, 90K chat", p1, "s", f"2.1.0: {p0} s", ""),
            ("Question during a 100K read", q1, "s", f"2.1.0: {q0} s", ""))):
        o += tile(t, x + i * (tw + gap), 92, tw, lab, v, unit, "", foot)
        if m:
            o.append(mark(t, x + i * (tw + gap) + tw - 16, 192, m))
    o += [f'<text x="28" y="234" font-size="13" fill="{t["ink2"]}">The trade-off: the agent\'s own turns take longer ({a0} to {a1} s with short chats), '
          f'because the long reply no longer stops for them</text>', "</svg>"]
    return "\n".join(o)


def gpus211(t):
    h, tw, gap, x = 250, 214, 12, 28
    o = head(t, h, f"Ruby 2.1.1 on two GPUs: one Qwen4 chat on both cards reads {N['rs_pp'][0]} to {N['rs_pp'][1]} tok/s, writes chat {N['rs_chat'][0]} to "
                   f"{N['rs_chat'][1]} and edits {N['rs_edit'][0]} to {N['rs_edit'][1]} tok/s; a copy on each card writes {N['cards8']} tok/s with 8 chats", "NEW IN RUBY 2.1.1")
    o += [f'<text x="28" y="70" font-size="28" font-weight="700" fill="{t["ink"]}">One chat, faster on two cards</text>',
          f'<text x="932" y="38" font-size="13" text-anchor="end" fill="{t["ink2"]}">Qwen4-35B-A3B · two MI50 32 GB · release image</text>']
    for i, (lab, k) in enumerate((("Reading an 8K prompt", "rs_pp"), ("Chat", "rs_chat"), ("Edits", "rs_edit"))):
        a, b = N[k]
        o += tile(t, x + i * (tw + gap), 92, tw, lab, b, "tok/s", "", f"one card {a} tok/s")
        o.append(mark(t, x + i * (tw + gap) + tw - 16, 192, f"+{100 * (b / a - 1):.0f} %"))
    o += tile(t, x + 3 * (tw + gap), 92, tw, "8 chats, a copy on each", N["cards8"], "tok/s", "", "in total")
    o += [f'<text x="28" y="234" font-size="13" fill="{t["ink2"]}">One chat on both cards: G9_RSPLIT=0,1 · a copy on each card: G9_CARDS=0,1 · both optional, off by default, '
          f'same replies as on one card</text>', "</svg>"]
    return "\n".join(o)


def hero213(t):
    h, tw, gap, x = 250, 214, 12, 28
    o = head(t, h, "Ruby 2.1.3: Qwen4-35B-A3B on one MI50, " + ", ".join(f"{a} {b} tok/s" for a, b, _ in N["h213"]), "RUBY 2.1.3")
    o += [f'<text x="28" y="70" font-size="28" font-weight="700" fill="{t["ink"]}">Qwen4-35B-A3B at up to {N["h213"][0][1]} tok/s on one MI50</text>',
          f'<text x="932" y="38" font-size="13" text-anchor="end" fill="{t["ink2"]}">UD-Q4_K_XL · MI50 32 GB · 190 W · against llama.cpp</text>']
    for i, (lab, v, f) in enumerate(N["h213"]):
        o += tile(t, x + i * (tw + gap), 92, tw, lab, v, "tok/s", "", f"llama.cpp {f:g} tok/s")
        o.append(mark(t, x + i * (tw + gap) + tw - 16, 120, f"{v / f:.1f}×"))
    o += [f'<text x="28" y="234" font-size="13" fill="{t["ink2"]}">The more a reply repeats text from the chat, the faster MTP writes it: edits gain most</text>', "</svg>"]
    return "\n".join(o)


def gpus213(t):
    h, tw, gap, x = 250, 214, 12, 28
    o = head(t, h, f"Ruby 2.1.3 on two GPUs: one Qwen4 chat on both cards reads {N['rs213_pp'][0]} to {N['rs213_pp'][1]} tok/s, writes chat {N['rs213_chat'][0]} to "
                   f"{N['rs213_chat'][1]} and edits {N['rs213_edit'][0]} to {N['rs213_edit'][1]} tok/s; a copy on each card writes {N['cards8_213']} tok/s with 8 chats", "RUBY 2.1.3")
    o += [f'<text x="28" y="70" font-size="28" font-weight="700" fill="{t["ink"]}">One chat, faster on two cards</text>',
          f'<text x="932" y="38" font-size="13" text-anchor="end" fill="{t["ink2"]}">Qwen4-35B-A3B · two MI50 32 GB · release image</text>']
    for i, (lab, k) in enumerate((("Reading an 8K prompt", "rs213_pp"), ("Chat", "rs213_chat"), ("Edits", "rs213_edit"))):
        a, b = N[k]
        o += tile(t, x + i * (tw + gap), 92, tw, lab, b, "tok/s", "", f"one card {a} tok/s")
        o.append(mark(t, x + i * (tw + gap) + tw - 16, 192, f"+{100 * (b / a - 1):.0f} %"))
    o += tile(t, x + 3 * (tw + gap), 92, tw, "8 chats, a copy on each", N["cards8_213"], "tok/s", "", "in total")
    o += [f'<text x="28" y="234" font-size="13" fill="{t["ink2"]}">One chat on both cards: G9_RSPLIT=0,1 · a copy on each card: G9_CARDS=0,1 · both optional, off by default, '
          f'same replies as on one card</text>', "</svg>"]
    return "\n".join(o)


os.makedirs(OUT, exist_ok=True)
for name, t in THEMES.items():
    for card, fn in (("hero", hero), ("vision", vision), ("gpus", gpus)):
        with open(os.path.join(OUT, f"v2-{card}-{name}.svg"), "w", encoding="utf-8", newline="\n") as f:
            f.write(fn(t))
    with open(os.path.join(OUT, f"v21-slots-{name}.svg"), "w", encoding="utf-8", newline="\n") as f:
        f.write(slots(t))
    for card, fn in (("hero", hero211), ("agents", agents), ("gpus", gpus211)):
        with open(os.path.join(OUT, f"v211-{card}-{name}.svg"), "w", encoding="utf-8", newline="\n") as f:
            f.write(fn(t))
    for card, fn in (("hero", hero213), ("gpus", gpus213)):
        with open(os.path.join(OUT, f"v213-{card}-{name}.svg"), "w", encoding="utf-8", newline="\n") as f:
            f.write(fn(t))
print("wrote", OUT)
