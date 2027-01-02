#!/usr/bin/env python3
"""Writes every speed and quality table from one file, models/speeds.json. No dependencies, no GPU.

  python3 scripts/readme.py            write the tables and the chart
  python3 scripts/readme.py --check    change nothing; exit 1 if a page isn't what speeds.json gives (tests/readme_test.py)
  python3 scripts/readme.py --stale    the figures that are older than the version at the top of CHANGELOG.md

It writes: README.md (between its `<!-- speeds: ... -->` marks), the same in models/README.md and docs/faq.md, the "speed" of
models/manifest.json (`ruby catalog`), and assets/look/versus.svg with its narrow form. Everything outside the marks is yours.
How to add a figure or a model: docs/updating-the-readme.md"""
import json
import os
import re
import sys
from html import escape

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
WIDE = ' <img width="1000" height="0">'   # GitHub: columns as wide as the page
SUP = "¹²³⁴⁵⁶⁷⁸⁹"


def path(p):
    return os.path.join(ROOT, p)


def text(p):
    with open(path(p), encoding="utf-8", newline="") as f:
        return f.read()


# ---- figures
def num(v):
    """As the README prints a speed: 2,207, 257, 92.4"""
    return f"{v:,.0f}" if v >= 100 else f"{v:.1f}"


def times(f):
    t = f.get("times") or (f["ruby"] / f["llama"] if f.get("llama") else None)
    return f"{t:.1f}×" if t else ""


def main_file(m):
    return next((f for f in m.get("files", ()) if f.get("main")), None)


def headline(m):
    """The writing figure a model is shown with: with its drafter, unless the entry says otherwise"""
    f = main_file(m)
    return f["draft"] if isinstance(f["draft"], dict) and m.get("headline") != "write" else f["write"]


def version():
    return re.search(r"^## (\d+\.\d+\.\d+)", text("CHANGELOG.md"), re.M).group(1)


def older(v, than):
    key = lambda s: tuple(int(n) for n in s.split(".")) if s[0].isdigit() else (0,)
    return key(v) < key(than)


# ---- tables
def logo(m, root=""):
    who, src = m["logo"]
    return f'<img src="{src if "://" in src else root + src}" alt="{who}" width="20" height="20" align="absmiddle">'


def details(data):
    out = []
    for m in data["models"]:
        f = main_file(m)
        w = headline(m) if f else None
        say = [f"<b>{m['name']}</b>"] + ([f"{num(w['ruby'])} tok/s", f"{times(w)} llama.cpp"] if f else []) + [m["takes"]] + (["experimental"] if m.get("experimental") else [])
        head = f'{logo(m)}&nbsp;{" · ".join(say)}'
        out += ["<details>", f"<summary>{head}</summary>", ""]
        notes = []
        if f:
            cols = ["Quant", "Size", "Decode", f'Decode with {m.get("drafter", "MTP")}', "Prefill (512)" if "prompt" not in m else f'Prefill ({m["prompt"]})', "Quality (KLD)"]
            rows = []
            for q in m["files"]:
                row = [q["quant"], q["size"]]
                for k in ("write", "draft", "read"):
                    c = q[k]
                    if isinstance(c, str):
                        row.append(c)
                        continue
                    note = " ".join(n for n in ((f'Ruby {c["with"]}' + (f', measured by {c["by"]}' if "by" in c else "") + "." if c.get("with", "dev") != "dev" else ""), c.get("note", "")) if n)
                    if note and note not in notes:
                        notes.append(note)
                    cell = num(c["ruby"]) + (f" ({times(c)})" if times(c) else "")
                    row.append((f"**{cell}**" if q.get("main") else cell) + (f" {SUP[notes.index(note)]}" if note else ""))
                row.append(q["kld"])
                if q.get("main"):
                    row[0] = f"**{row[0]}**"
                rows.append(row)
            said = f'Ruby {m["ruby"]}, {data["setup"]}' + (f', measured by {m["by"]}' if "by" in m else "") + "."
            said = " ".join([said] + [f"{SUP[i]} {n}" for i, n in enumerate(notes)] + [m["text"]])
        else:
            cols, rows, said = m["table"][0], m["table"][1:], m["text"]
        out += ["| " + " | ".join(c + WIDE for c in cols) + " |", "|---|" + "--:|" * (len(cols) - 1)]
        out += ["| " + " | ".join(r) + " |" for r in rows] + ["", said, ""]
        if "thanks" in m:
            out += [m["thanks"], ""]
        out += ["</details>", ""]
    return out[:-1]


def models_page(data):
    out = ["| Model | Decode, Ruby vs llama.cpp | Ruby |", "|---|--:|--:|"]
    for m in data["models"]:
        f = main_file(m)
        if not f:
            continue
        w, d = f["write"], f["draft"]
        s = f'{num(w["ruby"])}' + (f' vs {num(w["llama"])}' if "llama" in w else "") + f" tok/s ({times(w)})"
        if isinstance(d, dict):
            s += f'; {num(d["ruby"])} with {m["drafter"]} ({times(d)})'
        n = len(m["files"])
        page = os.path.relpath(path(m["page"]), path("models"))
        out.append(f'| [{m["name"]}]({page}) ({f["quant"]}{f"; {n} files in the README" if n > 1 else ""}) | {s} | {w.get("with", m["ruby"])} |')
    return out


def faq(data):
    out = ["| Model | Against | Ruby | Other engine | Ruby version |", "|---|---|--:|--:|--:|"]
    for m in data["models"]:
        f = main_file(m)
        if not f or "llama" not in f["write"]:
            continue
        name = f'{m["name"]} {f["quant"]}'
        one = f', measured by {f["write"]["by"]}' if "by" in f["write"] else ""
        by = f', measured by {m["by"]}' if "by" in m else ""
        d = f["draft"]
        row = num(f["write"]["ruby"]) + " tok/s" + (f' ({num(d["ruby"])} with {m["drafter"]})' if isinstance(d, dict) else "")
        out.append(f'| {name} | upstream llama.cpp, decode{by}{one} | {row} | {num(f["write"]["llama"])} tok/s | {f["write"].get("with", m["ruby"])} |')
        r = f["read"]
        if "llama" in r:
            out.append(f'| {name} | upstream llama.cpp, prefill {m.get("prompt", "512")}{by} | {num(r["ruby"])} tok/s | {num(r["llama"])} tok/s | {r.get("with", m["ruby"])} |')
        out += [f"| {name} | {a}{by} | {b} | {c} | {m['ruby'] if 'older' not in a else '–'} |" for a, b, c in m.get("faq", ())]
    return out


def put(page, name, lines):
    """The page with what stands between its two marks replaced"""
    a, b = f"<!-- speeds: {name}, from models/speeds.json by scripts/readme.py -->", f"<!-- speeds: end of {name} -->"
    if page.count(a) != 1 or page.count(b) != 1:
        sys.exit(f"readme.py: the marks of '{name}' are missing or there twice")
    i, j = page.index(a) + len(a), page.index(b)
    return page[:i] + "\n" + "\n".join(lines) + "\n" + page[j:]


def manifest(data, page):
    """`ruby catalog` shows a speed a file: the same figures, for the models `ruby pull` has ("pull" is the name there)"""
    for m in data["models"]:
        if "pull" not in m:
            continue
        i = page.index(f'    "{m["pull"]}": {{\n')
        j = page.index("\n    }", i)
        part = page[i:j]
        for key in re.findall(r'"([^"]+)": \{"speed": ', part):
            for q in m["files"]:
                if ("-" + q["quant"].replace(" ", "-")).endswith("-" + key):
                    d = q["draft"]
                    s = num(q["write"]["ruby"]) + " tok/s" + (f', {num(d["ruby"])} with {m["drafter"]}' if isinstance(d, dict) else "")
                    part = re.sub(f'("{re.escape(key)}": {{"speed": )"[^"]*"', lambda x: f'{x.group(1)}"{s}"', part)
        page = page[:i] + part + page[j:]
    return page


# ---- the chart
HOT = "#FFB84D"   # the bar of the optional engine, engines/hotrod
FONT = "Inter,-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"


def chart(data, narrow):
    """Ruby and llama.cpp, a row a model: writing on the left, reading on the right (below it in the narrow form)"""
    rows = {"Writing": [], "Reading a prompt": []}
    for m in data["models"]:
        f = main_file(m)
        if not f or not m.get("chart"):
            continue
        w = headline(m)
        rows["Writing"].append((m["name"] + (f', with {m["drafter"]}' if w is f["draft"] else ""), w, f.get("hotrod"), 90 if "hotrod" in f else 70))
        rows["Reading a prompt"].append((f'{m["name"]}, {m.get("prompt", "512")} tokens', f["read"], None, 90 if "hotrod" in f else 70))
    tall = sum(x[3] for x in rows["Writing"])
    W, colw = (440, 384) if narrow else (880, 392)
    top = 142 if narrow else 128
    block = 30 + tall
    H = top + block * (2 if narrow else 1) + (34 if narrow else 0) + 14
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" font-family="{FONT}">',
         "<title>Ruby against llama.cpp on one MI50, tokens per second</title>",
         '<defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#14171E"/><stop offset="1" stop-color="#0A0B0F"/></linearGradient>'
         '<linearGradient id="bar"><stop offset="0" stop-color="#8E1531"/><stop offset=".65" stop-color="#D81E4A"/><stop offset="1" stop-color="#FF5A80"/></linearGradient>'
         '<radialGradient id="glow"><stop offset="0" stop-color="#D0143F" stop-opacity=".42"/><stop offset="1" stop-color="#D0143F" stop-opacity="0"/></radialGradient>'
         f'<clipPath id="card"><rect width="{W}" height="{H}" rx="12"/></clipPath></defs>',
         f'<g clip-path="url(#card)"><rect width="{W}" height="{H}" fill="url(#bg)"/><circle cx="{W - 60}" cy="-60" r="{W // 2}" fill="url(#glow)"/></g>',
         f'<rect x=".5" y=".5" width="{W - 1}" height="{H - 1}" rx="11.5" fill="none" stroke="#fff" stroke-opacity=".1"/>']

    def t(x, y, size, fill, weight, what, anchor="start"):
        s.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-weight="{weight}" text-anchor="{anchor}">{escape(what)}</text>')

    left = 28 if narrow else 32
    t(left, 48, 24, "#fff", 700, "Ruby and llama.cpp")
    t(left, 73, 14.5, "#A9AFBC", 400, f'Tokens per second on {data["setup"]}')
    lx, ly = (left, 100) if narrow else (W - 296, 46)
    for dx, col, what in ((0, HOT, "Hotrod*"), (100, "#F0335C", "Ruby"), (172, "#6B7383", "llama.cpp")):
        s.append(f'<rect x="{lx + dx}" y="{ly - 11}" width="12" height="12" rx="3" fill="{col}"/>')
        t(lx + dx + 20, ly, 14.5, "#E6E8EE", 500, what)
    for k, (title, items) in enumerate(rows.items()):
        x, y = (left, top + k * (block + 34)) if narrow else (left + k * (colw + 32), top)
        t(x, y, 16, "#fff", 700, title)
        y += 16
        most, room = max((h or f)["ruby"] for _, f, h, _ in items), colw - 142
        for name, f, hot, step in items:
            row = y
            s.append(f'<path d="M{x} {y + .5}H{x + colw}" stroke="#fff" stroke-opacity=".1"/>')
            t(x, y + 23, 13.5, "#C3C8D3", 500, name)
            if hot:
                r = max(3, room * hot["ruby"] / most)
                s.append(f'<rect x="{x}" y="{y + 31}" width="{r:.1f}" height="17" rx="3" fill="{HOT}"/>')
                t(round(x + r + 9, 1), y + 45, 15, "#fff", 700, num(hot["ruby"]))
                y += 20
            r = max(3, room * f["ruby"] / most)
            s.append(f'<rect x="{x}" y="{y + 31}" width="{r:.1f}" height="17" rx="3" fill="url(#bar)"/>')
            t(round(x + r + 9, 1), y + 45, 15, "#fff", 700, num(f["ruby"]))
            if "llama" in f:
                b = max(3, room * f["llama"] / most)
                s.append(f'<rect x="{x}" y="{y + 50}" width="{b:.1f}" height="10" rx="2.5" fill="#6B7383"/>')
                t(round(x + b + 9, 1), y + 60, 12, "#98A0AF", 500, num(f["llama"]))
            t(x + colw, y + 51, 23, "#fff", 700, times(f), "end")
            if hot:
                t(x + colw, y + 25, 23, HOT, 700, times(hot), "end")
            y = row + step
    return "\n".join(s + ["</svg>", ""])


def picture(data):
    say = []
    for k, title in (("w", "Writing"), ("r", "Reading a prompt")):
        part = []
        for m in data["models"]:
            f = main_file(m)
            if f and m.get("chart"):
                c = headline(m) if k == "w" else f["read"]
                part.append(f'{m["name"]}{" with " + m["drafter"] if c is f["draft"] else ""} {num(c["ruby"])}' + (f' against {num(c["llama"])}' if "llama" in c else ""))
        say.append(f'{title}: {", ".join(part)}.')
    hot = [(m["name"], main_file(m)["hotrod"]) for m in data["models"] if m.get("chart") and "hotrod" in main_file(m)]
    if hot:
        say.insert(1, "With the Hotrod engine: " + ", ".join(f'{n} {num(h["ruby"])}' for n, h in hot) + ".")
    used = sorted({v for m in data["models"] if main_file(m) and m.get("chart") for v in (headline(m).get("with", m["ruby"]), main_file(m)["read"].get("with", m["ruby"]))}, reverse=True)
    by = [f'{m["name"]} was measured by {m["by"]}.' for m in data["models"] if "by" in m and m.get("chart")]
    by += [f'{m["name"]}\'s writing speed was measured by {headline(m)["by"]}.' for m in data["models"] if m.get("chart") and "by" in headline(m)]
    return ["<p>", "<picture>", '  <source media="(max-width: 600px)" srcset="assets/look/versus-narrow.svg">',
            f'  <img alt="Ruby against llama.cpp on one MI50, tokens per second. {" ".join(say)}" src="assets/look/versus.svg" width="100%">', "</picture>", "</p>", "",
            f'Ruby {", ".join(used)} and upstream llama.cpp, one chat on the same MI50 32 GB and the same files, at 150 W. llama.cpp ran without MTP or a drafter. {" ".join(by)}',
            *(["\\* [Hotrod](engines/hotrod/README.md) is an optional engine. Its figures are from longer replies (700 to 1,800 tokens), where Ruby's own engine wrote "
               + " and ".join(f'{h["own"]} on {n}' for n, h in hot) + "."] if hot else []),
            "[How the numbers were measured](docs/faq.md#how-were-the-numbers-measured)"]


def pages(data):
    readme, models, ask = text("README.md"), text("models/README.md"), text("docs/faq.md")
    return {
        "README.md": put(put(readme, "chart", picture(data)), "files", details(data)),
        "models/README.md": put(models, "models", models_page(data)),
        "docs/faq.md": put(ask, "engines", faq(data)),
        "models/manifest.json": manifest(data, text("models/manifest.json")),
        "assets/look/versus.svg": chart(data, False),
        "assets/look/versus-narrow.svg": chart(data, True),
    }


def stale(data):
    now, n = version(), 0
    for m in data["models"]:
        for f in m.get("files", ()):
            for k, what in (("write", "writing"), ("draft", "writing with " + m.get("drafter", "")), ("read", "reading")):
                v = f[k].get("with", m["ruby"]) if isinstance(f[k], dict) else now
                if older(v, now):
                    n += 1
                    print(f'{v:>6}  {m["name"]} {f["quant"]}: {what} {num(f[k]["ruby"])}')
    print(f"{n} figures are older than {now}")


def main():
    data = json.loads(text("models/speeds.json"))
    if "--stale" in sys.argv[1:]:
        return stale(data)
    off = [p for p, want in pages(data).items() if (text(p) if os.path.exists(path(p)) else "") != want]
    if "--check" in sys.argv[1:]:
        if off:
            sys.exit("not what models/speeds.json gives: " + ", ".join(off) + "\nrun python3 scripts/readme.py")
        return print("the tables and the chart are what models/speeds.json gives")
    for p, want in pages(data).items():
        if p in off:
            with open(path(p), "w", encoding="utf-8", newline="") as f:
                f.write(want)
            print("wrote", p)
    print("nothing to change" if not off else f"{len(off)} files written")


if __name__ == "__main__":
    main()
