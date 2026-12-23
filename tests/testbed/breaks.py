#!/usr/bin/env python3
"""tests/testbed/breaks.py: can the suite fail? It is run on servers with one fault each: old bugs brought back by their off
switches, and faults written into a copy of the source (built in build-testbed/breaks, never in the tree). Every fault must
fail a check it is meant for. Needs build-testbed (build.sh). -k TEXT: some of them; --switches: those without a build."""
import argparse, concurrent.futures, os, re, shlex, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
B = ROOT / "build-testbed"

SWITCHES = [   # name, setting, a check that must notice
    ("a whole request goes on after its client left", "G9_WHOLE_PROBE=0", "chat.leave"),
    ("a call cut by the token limit is given as a call", "G9_CUT_CALL=0", "anthropic.limit-in-call"),
    ("a prompt over the context is run cut instead of refused", "G9_CTX_400=0", "ollama.too-long"),
    ("no grammar on tool calls", "G9_TOOL_GRAMMAR=0", "chat.tool-choice"),
    ("one call a reply unless asked for more", "G9_PARALLEL_DEFAULT=0", "responses.two-calls"),
]
SOURCE = [     # name, file, text there, what it becomes, a check that must notice
    ("a whole reply holds what another one left behind", "g9-server.cpp", "    StreamGuard guard;\n    guard.consumed_end = p.consumed;\n    guard.step(r.o.text",
     "    static StreamGuard guard;\n    guard.consumed_end = p.consumed;\n    guard.step(r.o.text", "sessions.crowd"),
    ("the fifth piece of a stream is lost", "g9-server.cpp", """    guard.consumed_end = p.consumed;
    return gen_counted(eng, p.toks, p.g, [&](const std::string & text, bool final) {
        for (auto & d : guard.step(text, final, p.parse)) if""", """    guard.consumed_end = p.consumed; int n = 0;
    return gen_counted(eng, p.toks, p.g, [&](const std::string & text, bool final) {
        for (auto & d : guard.step(text, final, p.parse)) if (++n != 5) if""", "chat.plain"),
    ("any x-api-key opens the server", "g9-server.cpp", 'same(rq.get_header_value("x-api-key"), api_key)', '!rq.get_header_value("x-api-key").empty()', "chat.no-key"),
    ("ids come round again", "g9-server.cpp", "(unsigned long long) ++n);\n    return b;", "(unsigned long long) (++n % 4));\n    return b;", "sessions.crowd"),
    ("a client that left during the prompt is not noticed", "g9-stream.h", "if (!probe()) { ok = false; if (dead) dead->store(true); break; }", "if (!probe()) {}", "responses.leave"),
]


def build(todo):
    """the test server's own compile and link lines, with the faulty copy in place of tools/"""
    lines = subprocess.run(["ninja", "-C", str(B), "-t", "commands", "g9-testbed"], check=True, capture_output=True, text=True).stdout.splitlines()
    cc = next(l for l in lines if "fake_server.cpp.o -c" in l)
    ld = lines[-1]
    obj = re.search(r"-o (\S+fake_server\.cpp\.o)", cc).group(1)
    jobs = []
    for i, (name, file, old, new, _) in todo:
        d = B / "breaks" / str(i)
        (d / "tools").mkdir(parents=True, exist_ok=True)
        if not (d / "src").is_symlink():
            (d / "src").symlink_to(ROOT / "src")
        for f in (ROOT / "tools").iterdir():
            t = d / "tools" / f.name
            if f.name != file and not t.exists():
                t.symlink_to(f)
        text = (ROOT / "tools" / file).read_bytes().decode().replace("\r\n", "\n")
        assert text.count(old) == 1, f"{name}: {file} holds its text {text.count(old)} times: bring breaks.py up to date"
        t = d / "tools" / file
        if t.is_symlink():
            t.unlink()
        t.write_text(text.replace(old, new))
        c = cc.replace(f"{ROOT}/tools", f"{d}/tools").replace(obj, f"{d}/server.o").replace(" -c ", f" '-DTB_SERVER=\"{d}/tools/g9-server.cpp\"' -c ", 1)
        c = re.sub(r"-MF \S+", f"-MF {d}/server.d", c)
        jobs.append(f"({c} && {ld.replace(obj, f'{d}/server.o').replace('-o g9-testbed', f'-o {d}/g9-testbed')}) > {d}/build.log 2>&1 & p+=($!)")
    q = Path(os.environ.get("BUILDQ", Path.home() / "LLMs/gfx906-tooling/buildq/buildq"))
    run = [str(q), "-n", "api81-breaks", "-p", "10", "--"] if q.is_file() else []
    script = f"cd {shlex.quote(str(B))}; p=()\n" + "\n".join(jobs) + '\nr=0; for x in "${p[@]}"; do wait $x || r=1; done; exit $r'
    if subprocess.run(run + ["nice", "-n", "10", "bash", "-c", script]).returncode:
        for i, _ in todo:
            sys.stderr.write((B / "breaks" / str(i) / "build.log").read_text()[-1500:])
        raise SystemExit("a faulty copy did not build")


def suite(args):
    p = subprocess.run([sys.executable, str(HERE / "suite.py"), "--no-modules", "--jobs", "4", *args], capture_output=True, text=True, timeout=300)
    return re.findall(r"^FAIL +(\S+)", p.stdout, re.M), p.stdout.strip().splitlines()[-1:] or [p.stderr[-300:]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-k", default=""); ap.add_argument("--switches", action="store_true"); ap.add_argument("--jobs", type=int, default=5)
    a = ap.parse_args()
    t0 = time.time()
    runs = [(n, ["--env", s], c) for n, s, c in SWITCHES if a.k in n]
    todo = [] if a.switches else [(i, m) for i, m in enumerate(SOURCE) if a.k in m[0]]
    if todo:
        build(todo)
        print(f"built {len(todo)} faulty servers in {time.time() - t0:.0f} s", flush=True)
    runs += [(m[0], ["--bin", str(B / "breaks" / str(i) / "g9-testbed")], m[4]) for i, m in todo]
    bad = 0
    with concurrent.futures.ThreadPoolExecutor(a.jobs) as ex:
        for (name, _, must), (failed, last) in zip(runs, ex.map(lambda r: suite(r[1]), runs)):
            ok = must in failed
            bad += not ok
            print(f"{'CAUGHT' if ok else 'MISSED'} {name}: " + (f"{len(failed)} checks fail: {' '.join(failed[:8])}{' ...' if len(failed) > 8 else ''}" if failed else "nothing failed: " + last[0]), flush=True)
    print(f"{'FAILED' if bad or not runs else 'OK'}: {len(runs) - bad} of {len(runs)} faults caught in {time.time() - t0:.0f} s")
    return 1 if bad or not runs else 0


if __name__ == "__main__":
    sys.exit(main())
