#!/usr/bin/env python3
"""Where the time of a picture goes, by model and by picture size.

  scripts/vision-bench.py NAME=MODEL.gguf,MMPROJ.gguf[,ROWS] [NAME=...] [--images DIR|FILE...] [--runs 5] [--ops] [--bench BIN]

Runs g9-vision-bench (the encoder alone, one picture at a time) twice: with G9_VISION_PROF=1 for the parts, whose times
are true ones, and with --ops a second time with G9_VISION_PROF=2 for the operations. The card is waited for around every
operation there, so their sum is above the encoder's time: read them as shares. ROWS: rows saved by g9-vision-bench
--save-rows from the CPU encoder for the same pictures in the same order; adds the relative error.

Without --images the pictures are made here: plain shapes at the size of tests/gemma4_images.py (448 x 448) and at
256 x 256, 800 x 600, 1280 x 853 and 1920 x 1080."""
import argparse, collections, glob, os, re, statistics, struct, subprocess, sys, tempfile, zlib

SIZES = [(256, 256), (448, 448), (800, 600), (1280, 853), (1920, 1080)]


def png(w, h):
    """a white page with coloured blocks, as tests/gemma4_images.py draws them"""
    rows = []
    for y in range(h):
        row = bytearray(b"\xff\xff\xff" * w)
        for i, c in enumerate(((220, 30, 30), (30, 60, 210), (30, 160, 60))):
            x0, x1 = w * (1 + 5 * i) // 16, w * (5 + 5 * i) // 16
            if h * (2 + i) // 8 <= y < h * (5 + i) // 8:
                row[3 * x0:3 * x1] = bytes(c) * (x1 - x0)
        rows.append(b"\0" + bytes(row))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(b"".join(rows))) + chunk(b"IEND", b""))


def size(path):
    with open(path, "rb") as f:
        b = f.read(24)
    return "%d x %d" % struct.unpack(">II", b[16:24]) if b[:4] == b"\x89PNG" else "?"


def bench(args, model, mmproj, rows, pictures, level):
    env = dict(os.environ, G9_VISION_PROF=str(level))
    env.setdefault("G9_VISION_GPU", "1")
    cmd = [args.bench, model, mmproj, "--runs", str(args.runs)] + (["--rows", rows] if rows else []) + pictures
    r = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace")
    if r.returncode:
        sys.exit("%s failed (%d):\n%s" % (args.bench, r.returncode, r.stderr[-2000:]))
    return r.stdout, r.stderr


def parse(err, kind):
    """-> [{name: [ms of run 1, 2, ...]}] a picture; run 0 makes the buffers and is left out when there are others"""
    out, cur, run = [], None, 0
    for line in err.splitlines():
        m = re.match(r"G9_VISION_PROF picture run=(\d+) ", line)
        if m:
            run = int(m.group(1))
            if run == 0:
                out.append([])
            cur = collections.OrderedDict()
            out[-1].append(cur)
            continue
        m = re.match(r"G9_VISION_PROF %s ms=([\d.]+)(?: n=(\d+))? (.*)" % kind, line)
        if m and cur is not None:
            ms, n = cur.get(m.group(3), (0.0, 0))
            cur[m.group(3)] = (ms + float(m.group(1)), n + int(m.group(2) or 1))
    res = []
    for runs in out:
        use = runs[1:] or runs
        names = list(collections.OrderedDict((k, 0) for r in use for k in r))
        res.append({k: (statistics.median(r.get(k, (0.0, 0))[0] for r in use), use[-1].get(k, (0, 0))[1]) for k in names})
    return res


def table(head, rows):
    w = [max(len(str(r[i])) for r in [head] + rows) for i in range(len(head))]
    for k, r in enumerate([head] + rows):
        print("| " + " | ".join(str(c).ljust(w[i]) if i == 0 else str(c).rjust(w[i]) for i, c in enumerate(r)) + " |")
        if k == 0:
            print("|" + "|".join("-" * (x + 1) + ("-" if i == 0 else ":") for i, x in enumerate(w)) + "|")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+")
    ap.add_argument("--images", nargs="+")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--ops", action="store_true")
    ap.add_argument("--top", type=int, default=14, help="operations printed")
    ap.add_argument("--bench", default="build/bin/g9-vision-bench")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        pictures = []
        for p in args.images or []:
            pictures += sorted(glob.glob(os.path.join(p, "*.png"))) if os.path.isdir(p) else [p]
        if not pictures:
            for w, h in SIZES:
                pictures.append(os.path.join(tmp, "%dx%d.png" % (w, h)))
                with open(pictures[-1], "wb") as f:
                    f.write(png(w, h))
        for spec in args.models:
            name, _, files = spec.partition("=")
            files = files.split(",")
            if len(files) < 2:
                sys.exit("expected NAME=MODEL.gguf,MMPROJ.gguf[,ROWS]: " + spec)
            rows = files[2] if len(files) > 2 else None
            out, err = bench(args, files[0], files[1], rows, pictures, 1)
            pics = re.findall(r"^picture (.*?): (\d+) rows, (\S+), first ([\d.]+) ms, median ([\d.]+) ms, encoder ([\d.]+) ms \(([\d.]+) to ([\d.]+)\)"
                              r".*?(?:relative error ([\d.]+).*)?$", out, re.M)
            parts = parse(err, "part")
            if len(pics) != len(pictures) or len(parts) != len(pictures):
                sys.exit("unexpected output:\n" + out + err[-2000:])
            for n in re.findall(r"^note .*$", out, re.M):
                print(n)
            cols = [k for k in collections.OrderedDict((k, 0) for p in parts for k in p)]
            print("\n### %s, %s encoder, ms (median of %d runs after the first)\n" % (name, pics[0][2], max(1, args.runs - 1)))
            table(["picture", "size", "rows", "first", "total", "encoder", "its range"] + cols + (["error"] if rows else []),
                  [[p[0], size(f), p[1], p[3], p[4], p[5], "%s-%s" % (p[6], p[7])] + ["%.1f" % q[c][0] if c in q else "-" for c in cols] + ([p[8]] if rows else [])
                   for p, f, q in zip(pics, pictures, parts)])
            if not args.ops:
                continue
            _, err = bench(args, files[0], files[1], None, pictures, 2)
            for f, q in zip(pictures, parse(err, "op")):
                tot = sum(ms for ms, _ in q.values()) or 1.0
                top = sorted(q.items(), key=lambda x: -x[1][0])
                print("\n#### %s, %s: %d launches, %.1f ms with a wait around each\n" %
                      (name, os.path.basename(f), sum(n for _, n in q.values()), tot))
                rest = top[args.top:]
                table(["operation", "launches", "ms", "share"],
                      [[k, n, "%.2f" % ms, "%.1f %%" % (100 * ms / tot)] for k, (ms, n) in top[:args.top]] +
                      ([["the %d others" % len(rest), sum(n for _, (_, n) in rest), "%.2f" % sum(ms for _, (ms, _) in rest),
                         "%.1f %%" % (100 * sum(ms for _, (ms, _) in rest) / tot)]] if rest else []))


if __name__ == "__main__":
    main()
