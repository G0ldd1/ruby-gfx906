#!/usr/bin/env python3
"""The README's figures come from models/speeds.json, and the docs' links lead somewhere. CPU only, no network.

  python3 tests/readme_test.py"""
import json
import os
import re
import subprocess
import sys
import unittest

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def read(p):
    with open(os.path.join(ROOT, p), encoding="utf-8") as f:
        return f.read()


def docs():
    for folder, dirs, names in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in (".git", "third_party") and not d.startswith("build")]
        for n in names:
            if n.endswith(".md"):
                yield os.path.relpath(os.path.join(folder, n), ROOT)


def anchors(page):
    """The ids GitHub gives a page's headings, and the ones it sets itself"""
    seen, out = {}, set(re.findall(r'(?:id|name)="([^"]+)"', page))
    for h in re.findall(r"^#{1,6} (.*)$", re.sub(r"```.*?```", "", page, flags=re.S), re.M):
        h = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", re.sub(r"<[^>]+>", "", h)).replace("`", "").strip().lower()
        h = re.sub(r"[^\w\- ]", "", h).replace(" ", "-")
        out.add(h if h not in seen else f"{h}-{seen[h]}")
        seen[h] = seen.get(h, 0) + 1
    return out


class Readme(unittest.TestCase):
    def test_pages_are_what_the_figures_give(self):
        r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "readme.py"), "--check"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_figures(self):
        for m in json.loads(read("models/speeds.json"))["models"]:
            self.assertTrue(os.path.exists(os.path.join(ROOT, m["page"])), m["page"])
            if "files" not in m:
                continue
            self.assertEqual(sum(bool(f.get("main")) for f in m["files"]), 1, m["name"] + ": one main file")
            for f in m["files"]:
                for k in ("write", "draft", "read"):
                    if isinstance(f[k], dict):
                        self.assertGreater(f[k]["ruby"], 0, (m["name"], f["quant"], k))
                        self.assertFalse("llama" in f[k] and "times" in f[k], (m["name"], f["quant"], k, "llama or times, not both"))

    def test_links(self):
        known, bad = {}, []
        for p in docs():
            s = re.sub(r"```.*?```", "", read(p), flags=re.S)
            for link in re.findall(r"\]\(([^)\s]+)\)", s) + re.findall(r'(?:href|src|srcset)="([^"]+)"', s):
                if re.match(r"(https?:|mailto:)", link):
                    continue
                to, _, a = link.partition("#")
                at = os.path.normpath(os.path.join(os.path.dirname(p), to)) if to else p
                if not os.path.exists(os.path.join(ROOT, at)):
                    bad.append(f"{p}: {link}")
                elif a and at.endswith(".md"):
                    known.setdefault(at, None)
                    known[at] = known[at] or anchors(read(at))
                    if a.lower() not in known[at]:
                        bad.append(f"{p}: {link} (no such heading)")
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main()
