#!/usr/bin/env python3
"""tests/testbed/plug.py: the plug-in point for engines (src/engine/engine.h) on the CPU, with a made-up engine (fake_plug.h).
  plug.py [-k TEXT] [--bin PATH] [--model GGUF]
The made-up engine's reply depends on every token its state holds, so a reply that is the same as a fresh one means that slots, prefix
reuse, saved states, drafts and cancellation gave it the right tokens. Behind it, the scripted engine stands for Ruby's own.
The native-loop checks and an-engine-that-offers-more-drafts cover an engine that generates by itself (G9_ENGINE_LOOP=1).
It proves nothing about a card, about speed, or about a real engine: --engine-check and tests/engine_match.py are for that."""
import argparse, concurrent.futures, json, os, re, subprocess, sys, tempfile, time, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import Server, call, free_port

OWN = "This is the test engine's plain reply, always the same."   # the scripted engine: Ruby's own took the request
CHECKS, A = [], None
QWEN_ONLY = {"thinking-closes-in-time", "plugin-start-options"}   # the other families have their own below
WORDS = "the river runs past an old mill where nobody has worked for a very long time and still its wheel turns in the rain".split()


def check(f): CHECKS.append((f.__name__.replace("_", "-"), f)); return f
def eq(got, want, what=""): assert got == want, f"{what}: got {str(got)[:300]!r}, want {str(want)[:300]!r}"
def words(n, k=0): return " ".join(WORDS[(i * (k + 3) + i // 7 + k) % len(WORDS)] for i in range(n))


def serve(toy=None, *args, slots=1, ctx=8192, env=None):
    e = dict(env or {}, **({"G9_TOY": toy} if toy is not None else {}))
    for k in range(5):   # many servers start at once here: another one can take the free port first
        try: return Server(binary=A.bin, model=A.model, slots=slots, ctx=ctx, env=e, args=args)
        except SystemExit as x:
            if "cannot listen on" not in str(x) or k == 4: raise


def ask(s, text, n=60, headers=None, status=200, **kw):
    b = dict({"model": "m", "messages": text if isinstance(text, list) else [{"role": "user", "content": text}], "max_tokens": n, "temperature": 0,
              "chat_template_kwargs": {"enable_thinking": False}}, **kw)
    return s.post("/v1/chat/completions", b, status=status, headers=headers)


def said(j): c = j["choices"][0]; return c["message"].get("content") or "", c["message"].get("reasoning_content") or "", c["finish_reason"], j["usage"]["completion_tokens"]
def reused(j): return j["timings"]["cache_n"]


KINDS = {"greedy": {}, "seeded": {"temperature": 0.9, "seed": 5, "top_k": 30}, "whole rows": {"temperature": 0.8, "seed": 6, "top_k": 0, "top_p": 0.9},
         "penalties": {"temperature": 0.7, "seed": 7, "repeat_penalty": 1.2, "presence_penalty": 0.5}, "logprobs": {"logprobs": True, "top_logprobs": 3}}


LOOP = {"G9_ENGINE_LOOP": "1"}
CHAT = "/v1/chat/completions"


def native_server(mtp=4, toy="keep", enabled=True, env=None):
    options = dict(env or {})
    if enabled:
        options.update(LOOP)
    return serve(toy, "--engine", "toy", "--mtp", str(mtp), env=options)


def native_stats(log):
    # Toy diagnostics prove entry and the tested batch shape. The server must
    # separately confirm successful dispatch.
    starts = re.findall(r"^toy: native-start max_new=(\d+) drafts=(\d+)$", log, re.M)
    ends = re.findall(r"^toy: native-end (.+)$", log, re.M)
    assert "native loop completed" in log, log[-1500:]
    eq((len(starts), len(ends)), (1, 1), log[-1500:])
    stats = dict(field.split("=") for field in ends[0].split())
    stats = {k: v if k == "end" else int(v) for k, v in stats.items()}
    stats["max_new"], stats["drafts"] = map(int, starts[0])
    assert 0 <= stats["peak"] <= min(stats["drafts"], max(0, stats["max_new"] - 1)), stats
    assert 0 <= stats["accepted"] <= min(stats["proposed"], stats["committed"]), stats
    return stats


def same_reply(got, want, label):
    eq(said(got), said(want), label)
    eq(got["usage"], want["usage"], label + " usage")


def native_pair(s, p, q, n=40, **kw):
    want = ask(p, q, n, **kw)
    mark = len(s.log())
    got = ask(s, q, n, **kw)
    stats = native_stats(s.log()[mark:])
    same_reply(got, want, "native vs ordinary")
    mtp = got["timings"].get("draft", {}).get("mtp")
    if stats["cycles"]:
        eq(mtp, {"cycles": stats["cycles"], "drafted": stats["proposed"], "accepted": stats["accepted"]},
           "native MTP HTTP counters")
    else:
        eq(mtp, None, "no native drafts")
    return got, want, stats


def long_reply_prompt(s, n):
    # Find a visible stop ending on token three, inside the first verified batch.
    for k in range(16):
        q = words(440, k)
        reply = said(ask(s, q, n))
        if reply[2:] != ("length", n):
            continue
        stop = said(ask(s, q, 3))[0].strip()
        if stop in reply[0] and stop not in said(ask(s, q, 2))[0]:
            return q, stop
    raise AssertionError(f"no toy prompt with a visible {n}-token reply and a third-token stop")


def check_prefix(s, reply, committed):
    slot, = s.get("/slots")
    eq(slot["is_processing"], False)
    eq(slot["n_prompt_tokens_cache"], reply["usage"]["prompt_tokens"] + committed, "cached prefix")


@check
def tests_do_not_share_a_port():
    """eight tests at once, 300 ports each: every port is one test's"""
    code = "import sys; from harness import free_port; print(*[free_port() for _ in range(300)], flush=True); sys.stdin.read()"
    ps = [subprocess.Popen([sys.executable, "-B", "-c", code], cwd=Path(__file__).resolve().parent, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) for _ in range(8)]
    ports = [x for p in ps for x in p.stdout.readline().split()]
    for p in ps: p.communicate()
    eq(len(ports), 2400)
    eq(len(set(ports)), 2400)


@check
def native_loop_exact_mtp_and_stops():
    with native_server(0, enabled=False) as plain, native_server(0) as zero, native_server() as four:
        q, stop = long_reply_prompt(plain, 40)
        for s, depth in ((zero, 0), (four, 4)):
            got, _, stats = native_pair(s, plain, q)
            check_prefix(s, got, 39)
            eq((stats["max_new"], stats["drafts"], stats["peak"]), (40, depth, depth))
            eq(stats["committed"], 39, "the terminal false is not committed")
            if depth == 0:
                eq([stats[k] for k in ("cycles", "proposed", "accepted", "rejected")], [0] * 4)
            else:
                assert stats["cycles"] > 0 and stats["accepted"] > 0 and stats["rejected"] > 0, stats
                assert stats["accepted"] < stats["proposed"], stats
        for n in (1, 2, 3):
            got, _, stats = native_pair(four, plain, q, n)
            eq(said(got)[2:], ("length", n))
            eq((stats["max_new"], stats["peak"], stats["committed"]), (n, n - 1, n - 1))

        got, _, stats = native_pair(four, plain, q, stop=[stop])
        eq(said(got)[2:], ("stop", 3))
        eq((stats["committed"], stats["accepted"], stats["unoffered"], stats["end"]), (2, 1, 1, "push-false"))
        check_prefix(four, got, 2)
        native_pair(four, plain, q, 7)


@check
def native_loop_fallbacks():
    q = words(45)
    schema = {"type": "object", "properties": {"mill": {"enum": ["old", "new"]}}, "required": ["mill"], "additionalProperties": False}
    fmt = {"type": "json_schema", "json_schema": {"name": "mill", "strict": True, "schema": schema}}
    think_room = {"G9_THINK_ROOM": "1"}
    with native_server(env=think_room) as s, native_server(enabled=False, env=think_room) as p:
        native_pair(s, p, q, 8)
        for label, n, kw in (
            ("sampling", 8, KINDS["seeded"]),
            ("greedy penalties", 8, {"repeat_penalty": 1.3, "presence_penalty": 0.5}),
            ("logprobs", 8, KINDS["logprobs"]),
            ("greedy JSON grammar", 100, {"response_format": fmt}),
            ("thinking budget", 40, {"chat_template_kwargs": {"enable_thinking": True}, "reasoning_budget_tokens": 5}),
        ):
            if label == "thinking budget" and family() == "inkling": continue   # it has none
            mark = len(s.log())
            got, want = (ask(x, q, n, **kw) for x in (s, p))
            same_reply(got, want, label)
            assert "toy: native-start" not in s.log()[mark:], label
            eq(got["choices"][0].get("logprobs"), want["choices"][0].get("logprobs"), label)
            if label == "greedy JSON grammar":
                obj = json.loads(said(got)[0])
                assert set(obj) == {"mill"} and obj["mill"] in ("old", "new"), obj
        # Select an ordinary run whose last token was a matching draft. In
        # opt-in fallback the same terminal token must stay out of the cache.
        for k in range(16):
            prompt = words(45, k)
            want = ask(p, prompt, 2, logprobs=True)
            if said(want)[2:] == ("length", 2) and want["timings"]["draft"]["mtp"]["accepted"] == 1:
                break
        else:
            raise AssertionError("no matching terminal draft")
        mark = len(s.log())
        got = ask(s, prompt, 2, logprobs=True)
        same_reply(got, want, "terminal draft in fallback")
        assert "toy: native-start" not in s.log()[mark:]
        eq(got["timings"]["draft"]["mtp"]["accepted"], 0)
        check_prefix(s, got, 1)

        body = {"model": "m", "prompt": "def add(a, b):\n", "suffix": "\nprint(add(1, 2))", "max_tokens": 8, "temperature": 0}
        mark = len(s.log())
        got, want = (x.raw("POST", "/v1/completions", body) for x in (s, p))
        eq(got[0], want[0], "FIM status")
        if want[0] == 400:
            eq(json.loads(got[2])["error"]["code"], "unsupported_fim")
        else:
            eq(got[0], 200)
            j, k = (json.loads(r[2]) for r in (got, want))
            eq((j["choices"], j["usage"]), (k["choices"], k["usage"]), "FIM fallback")
        assert "toy: native-start" not in s.log()[mark:], "FIM hit the native loop"

        q = words(45, 30)   # nothing of it was read before: every server reads it in the same passes
        for name, args, opts in (
            ("off", ("--engine", "toy"), {}),
            ("auto", (), {"env": LOOP}),
            ("environment-selected", (), {"env": dict(LOOP, G9_ENGINE="toy")}),
            ("multiple slots", ("--engine", "toy"), {"env": LOOP, "slots": 2}),
        ):
            with serve("keep", *args, "--mtp", "4", **opts) as f:
                same_reply(ask(f, q, 8), ask(p, q, 8), name)
                log = f.log()
                assert "engine toy on card" in log and "toy: native-start" not in log, (name, log[-1000:])
                eq("G9_ENGINE_LOOP=1 is not used" in log, name != "off", name + ": the log says so")
        with native_server(toy="keep,no-loop") as f:
            same_reply(ask(f, q, 8), ask(p, q, 8), "an engine without a loop")
            assert "no generation loop of its own" in f.log() and "native loop completed" not in f.log(), f.log()[-1000:]
        native_pair(s, p, q, 8)


@check
def an_engine_that_offers_more_drafts():
    """--mtp N holds in the ordinary loop and in the engine's own, whatever info() offers"""
    with native_server(0, enabled=False) as p:
        q, _ = long_reply_prompt(p, 40)
        want = ask(p, q, 40)
        for enabled in (False, True):
            for mtp in (0, 2, "auto"):
                cap = 6 if mtp == "auto" else mtp
                with native_server(mtp, toy="keep,more-drafts", enabled=enabled) as s:
                    label = f"--mtp {mtp}, own loop {enabled}"
                    assert f"up to {cap} drafts a step" in s.log(), (label, s.log()[-800:])
                    eq(s.get("/slots")[0]["speculative"], cap > 0, label)
                    got = ask(s, q, 40)
                    same_reply(got, want, label)
                    m = got["timings"].get("draft", {}).get("mtp")
                    if cap == 0:
                        eq(m, None, label)
                    else:
                        assert m["cycles"] > 0 and m["cycles"] < m["drafted"] <= m["cycles"] * cap, (label, m)
                    if enabled:
                        stats = native_stats(s.log())
                        eq((stats["drafts"], stats["peak"]), (cap, cap), label)
        with native_server(2, toy="keep,more-drafts,native-overdraft") as s:   # its own loop ignores the limit: found, not hidden
            failed = ask(s, q, 40, status=500)
            assert "inconsistent counts" in failed["error"]["message"], failed
            got = ask(s, q, 8, logprobs=True)   # the slot is clean again, and the ordinary loop keeps to the limit
            eq(said(got), said(ask(p, q, 8, logprobs=True)), "after the refused loop")


@check
def native_loop_reuse_and_failed_calls():
    sysm = {"role": "system", "content": words(500, 2)}
    first = [sysm, {"role": "user", "content": words(300, 3)}]
    edited = [sysm, {"role": "user", "content": words(170, 3) + " the repaired mill " + words(130, 4)}]
    shared = [sysm, {"role": "user", "content": words(300, 5)}]
    session = {"X-Ruby-Session": "a" * 64}
    with native_server() as s, native_server(enabled=False) as p:
        for q, min_reuse in ((first, 0), (first, 650), (edited, 550), (shared, 350)):
            got, want, _ = native_pair(s, p, q, 12, headers=session)
            eq(reused(got), reused(want), "same cache coverage")
            for reply in (got, want):
                eq(reply["usage"]["prompt_tokens_details"]["cached_tokens"], reused(reply), "scoped cache usage")
            assert reused(got) >= min_reuse, (min_reuse, reused(got))
        with native_server(toy="keep,native-decline") as f:
            same_reply(ask(f, first, 12), ask(p, first, 12), "decline before mutation")
            assert "toy: native-decline committed=0" in f.log() and "toy: native-end" not in f.log(), f.log()
            native_pair(f, p, first, 12)
            native_pair(f, p, edited, 12)


@check
def native_loop_saved_state_and_sessions():
    q = words(700, 1)
    with native_server(toy="saves") as s, native_server(toy="saves", enabled=False) as p:
        for session, warm in (("a", False), ("a", True), ("b", False), ("b", True), (None, False)):
            headers = {"X-Ruby-Session": session * 64} if session else None
            got, _, _ = native_pair(s, p, q, 8, headers=headers)
            n = got["usage"]["prompt_tokens"]
            assert n > 512, n
            eq(reused(got), n - 1 if warm else 0, f"session {session} warm={warm}")
            if session:
                eq(got["usage"]["prompt_tokens_details"]["cached_tokens"], reused(got))


@check
def native_loop_invalid_calls():
    faults = {"native-late-decline": "declined after starting", "native-bad-result": "inconsistent counts",
              "native-bad-token": "outside the vocabulary", "native-overrun": "pushed after stop",
              "native-throw": "threw after emission", "native-bad-accepted": "inconsistent counts"}
    with native_server(enabled=False) as p:
        q, stop = long_reply_prompt(p, 12)
        for fault, error in faults.items():
            with native_server(toy="keep," + fault) as s:
                failed = ask(s, q, 12, status=500, stop=[stop])
                assert error in failed["error"]["message"], (fault, failed)
                log = s.log()
                assert f"toy: {fault} " in log and "native loop completed" not in log, log[-1500:]
                if fault == "native-bad-accepted":
                    # Reporting 3 accepted violates only the committed bound (2 of 4).
                    assert "native-bad-accepted committed=2 proposed=4" in log, log[-1500:]
                got, _, _ = native_pair(s, p, q, 12)
                eq(reused(got), 0, f"reset after {fault}")


@check
def native_loop_stream_and_disconnect():
    with native_server(toy="keep,native-slow") as s, native_server(enabled=False) as p:
        q, _ = long_reply_prompt(p, 80)
        body = {"model": "m", "messages": [{"role": "user", "content": q}], "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False}, "max_tokens": 16, "stream": True}
        mark = len(s.log())
        frames = s.stream(CHAT, body)
        native_stats(s.log()[mark:])
        eq(frames[-1][1], "[DONE]")
        chunks = [x for _, x in frames if isinstance(x, dict) and x.get("choices")]
        want = ask(p, q, 16)
        text, reasoning = ("".join(c["choices"][0]["delta"].get(field) or "" for c in chunks)
                           for field in ("content", "reasoning_content"))
        eq((text, reasoning, chunks[-1]["choices"][0]["finish_reason"]), said(want)[:3], "streamed reply")
        eq(chunks[-1]["usage"], want["usage"], "streamed usage")

        mark = len(s.log())
        with s.open(CHAT, dict(body, max_tokens=80)) as h:
            for _, chunk in h.frames():
                if isinstance(chunk, dict) and chunk.get("choices") and chunk["choices"][0]["delta"].get("content"):
                    h.drop()
                    break
            else:
                raise AssertionError("stream ended before sending any text")
        deadline = time.monotonic() + 5
        while "toy: native-end" not in s.log()[mark:] or any(x["is_processing"] for x in s.get("/slots")):
            assert time.monotonic() < deadline, s.log()[-1500:]
            time.sleep(0.01)
        log = s.log()[mark:]
        end = next(line for line in log.splitlines() if line.startswith("toy: native-end "))
        assert re.search(r"end=(cancelled|push-false)$", end), end
        assert int(re.search(r"committed=(\d+)", end)[1]) < 79, end
        assert "native loop completed" not in log and "(cancelled)" in log, log[-1500:]
        got, _, _ = native_pair(s, p, q, 16)
        eq(reused(got), 0, "reset after disconnect")


@check
def native_loop_engine_check():
    env = {k: v for k, v in os.environ.items() if not k.startswith(("G9_", "RUBY_"))}
    def probe(args, fault=""):
        argv = [A.bin, A.model, "--control-port", str(free_port()), "--engine-check", "--ctx", "4096", "--mtp", "4", *args]
        return subprocess.run(argv, env=dict(env, G9_TOY="keep" + fault, **LOOP),
                              capture_output=True, text=True, timeout=60)

    for args in (["--slots", "1"], ["--engine", "toy", "--slots", "2"]):
        p = probe(args)
        eq(p.returncode, 2, p.stderr[-1000:])
        assert "requires --engine NAME and --slots 1" in p.stderr and "toy: native-start" not in p.stderr, p.stderr
    p = probe(["--engine", "toy", "--slots", "1"], ",no-loop")
    eq(p.returncode, 1, p.stdout[-1000:])
    assert re.search(r"^FAIL native generation rollback: the engine has no NativeLoop", p.stdout, re.M), p.stdout
    p = probe(["--engine", "toy", "--slots", "1"], ",more-drafts,native-overdraft")
    eq(p.returncode, 1, p.stdout[-1000:])
    assert re.search(r"^FAIL native generation rollback: inconsistent counts", p.stdout, re.M), p.stdout
    for fault in ("", ",break=native-state"):
        p = probe(["--engine", "toy", "--slots", "1"], fault)
        eq(p.returncode, int(bool(fault)), p.stdout[-1500:] + p.stderr[-1500:])
        assert "toy: native-end" in p.stderr, p.stderr[-1500:]
        if fault:
            assert re.search(r"^FAIL native generation rollback: next logits differ", p.stdout, re.M), p.stdout
        else:
            assert "native generation rollback" in p.stdout and "PASSED" in p.stdout, p.stdout


@check
def drafts_never_change_a_reply():
    for toy in ("saves", "keep"):
        with serve(toy, "--mtp", "0") as a, serve(toy, "--mtp", "auto") as b, serve(toy + ",plain") as c:
            for n in (20, 700):
                for name, kw in KINDS.items():
                    j, k, m = (ask(s, words(n), **kw) for s in (a, b, c))
                    eq(said(k), said(j), f"{toy}, {n} words, {name}: drafts"); eq(said(m), said(j), f"{toy}, {n} words, {name}: no top()")
                    eq(k["choices"][0].get("logprobs"), j["choices"][0].get("logprobs"), "logprobs")
                    assert said(j)[0].strip(), "an empty reply"
            assert " of 0 drafts kept" in a.log() and "engine toy on card 0" in b.log()
            kept = [int(l.split("tok/s, ")[1].split()[0]) for l in b.log().splitlines() if "drafts kept" in l]
            assert sum(kept) > 50, "drafts were hardly ever kept"


@check
def reuse_is_a_fresh_read():
    long, sysm = words(900), {"role": "system", "content": words(500, 2)}
    edit = long[:len(long) // 2] + " and then it stopped " + words(200, 5)
    first = [sysm, {"role": "user", "content": words(300, 3)}]
    other = [sysm, {"role": "user", "content": words(300, 4)}]
    for toy in ("saves", "keep"):
        with serve(toy, "--mtp", "auto") as f:
            fresh = {}
            for name, t in (("long", long), ("edit", edit), ("first", first), ("other", other)):
                ask(f, words(40, len(name)) + name)   # something else in the slot: nothing shared but the template's start
                j = ask(f, t); fresh[name] = said(j)
        with serve(toy, "--mtp", "auto") as s:
            eq(said(ask(s, long)), fresh["long"], "long")
            j = ask(s, long); eq(said(j), fresh["long"], f"{toy}: again")
            eq(j["usage"]["prompt_tokens"] - reused(j), 1 if toy == "saves" else j["usage"]["prompt_tokens"] - reused(j), "tokens read again")
            j = ask(s, edit); eq(said(j), fresh["edit"], f"{toy}: edited")
            assert toy == "saves" or reused(j) > 300, reused(j)
            eq(said(ask(s, first)), fresh["first"], f"{toy}: first")
            j = ask(s, other); eq(said(j), fresh["other"], f"{toy}: the same system prompt")
            assert toy == "saves" or reused(j) >= 384, reused(j)
            turn = [*other, {"role": "assistant", "content": fresh["other"][0]}, {"role": "user", "content": "And then?"}]
            j = ask(s, turn); assert reused(j) >= 700, f"the next turn kept {reused(j)}"


@check
def many_chats_at_once():
    asks = [(words(30 + 90 * k, k), dict(list(KINDS.values())[k % 4])) for k in range(12)]
    with serve("saves", "--mtp", "auto") as s:
        want = [said(ask(s, "%d. " % k + t, 90, **kw)) for k, (t, kw) in enumerate(asks)]
    for toy, slots in (("saves", 3), ("saves,batch", 4), ("saves,batch", 7)):
        with serve(toy, "--mtp", "auto", slots=slots) as s, concurrent.futures.ThreadPoolExecutor(12) as ex:
            got = list(ex.map(lambda x: said(ask(s, "%d. " % x[0] + x[1][0], 90, **x[1][1])), enumerate(asks)))
            for k in range(12): eq(got[k], want[k], f"{toy}, {slots} slots, chat {k}")
            st = s.get("/slots"); eq((len(st), [x["is_processing"] for x in st]), (slots, [False] * slots), "slots")


@check
def stops_and_limits():
    with serve("saves", "--mtp", "auto") as s, serve("saves", "--mtp", "0") as p:
        k = next(k for k in range(20) if len(said(ask(p, words(50, k), 80))[0]) > 200)
        q = words(50, k)
        t = said(ask(p, q, 80))[0]
        for stop in (t[20:26], t[-30:-18]):
            j = ask(s, q, 80, stop=[stop]); eq(said(j)[0], t[:t.index(stop)], "stop string"); eq(said(j)[2], "stop")
        for n in (1, 2, 3, 7, 20): eq(said(ask(s, q, n)), said(ask(p, q, n)), f"max_tokens {n}"); eq(ask(s, q, n)["usage"]["completion_tokens"], n)
        f = s.stream("/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": q}], "max_tokens": 80, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
        eq("".join(x["choices"][0]["delta"].get("content") or "" for _, x in f if isinstance(x, dict) and x.get("choices")), t, "streamed")
    with serve("saves", "--mtp", "auto", ctx=600) as s:
        n = 480 - max(0, ask(s, words(400), 1)["usage"]["prompt_tokens"] - 480)   # some templates put more around it
        ends = [ask(s, words(n, k), 5000) for k in range(8)]   # some replies end by themselves before the context does
        full = [j["usage"]["total_tokens"] for j in ends if said(j)[2] == "length"]; assert full and all(580 <= n <= 600 for n in full), full
        st, _, d = s.raw("POST", "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": words(900)}]}); assert st >= 400, st
        eq(said(ask(s, "Hello"))[3] > 0, True)


@check
def thinking_closes_in_time():
    kw = {"chat_template_kwargs": {"enable_thinking": True}}
    with serve("saves", "--mtp", "auto", env={"G9_THINK_ROOM": "1"}) as s, serve("saves", "--mtp", "0", env={"G9_THINK_ROOM": "1"}) as p:
        closed = 0
        for k in range(12):   # some end their thinking by themselves first
            a, b = (said(ask(x, words(60, k), 400, reasoning_budget_tokens=25 + k, reasoning_budget_message="Enough of that.", **kw)) for x in (s, p))
            eq(a, b, f"budget {25 + k}")
            closed += "Enough of that." in a[1]
        assert closed >= 4 and "thinking closed at" in s.log(), closed


@check
def grammar_holds():
    schema = {"type": "object", "properties": {"mill": {"enum": ["old", "new"]}, "wheel": {"type": "boolean"}}, "required": ["mill", "wheel"], "additionalProperties": False}
    f = {"type": "json_schema", "json_schema": {"name": "x", "strict": True, "schema": schema}}
    with serve("saves", "--mtp", "auto") as s, serve("saves", "--mtp", "0") as p:
        for k, kw in enumerate((KINDS["greedy"], KINDS["seeded"], KINDS["whole rows"])):
            a, b = (said(ask(x, words(40, k), 200, response_format=f, **kw)) for x in (s, p))
            eq(a, b, "drafts"); o = json.loads(a[0]); assert set(o) == {"mill", "wheel"} and o["mill"] in ("old", "new"), o


@check
def clients_that_leave():
    with serve("saves,batch", "--mtp", "auto", slots=2) as s:
        want = said(ask(s, words(400, 1)))
        for wait in (0.0, 0.05, 0.3):
            hs = [s.open("/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": words(3000, k + 5)}], "max_tokens": 4000, "stream": True}) for k in range(5)]
            time.sleep(wait)
            for h in hs: h.drop()
        t0 = time.time()
        while any(x["is_processing"] for x in s.get("/slots")): assert time.time() - t0 < 20, "a slot went on without its client"; time.sleep(0.02)
        eq(said(ask(s, words(400, 1))), want, "after them")
        assert "ruby_prefill_tokens_total 0" in s.raw("GET", "/metrics")[2].decode()


@check
def a_failed_step_ends_one_request():
    with serve("saves,break=throw", "--mtp", "0") as s, serve("saves", "--mtp", "0") as p:
        for k in range(40):   # the 40th step fails: replies that end by themselves before it are whole
            st, _, d = s.raw("POST", "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": words(30, k)}], "max_tokens": 300, "temperature": 0})
            if st != 200: break
            r = json.loads(d); assert r["choices"][0]["finish_reason"] == "stop" and r["usage"]["completion_tokens"] <= 40, d
        assert st >= 500 and b"fell over" in d, (st, d)
        eq(said(ask(s, words(700))), said(ask(p, words(700))), "the next request")


@check
def a_dead_engine_does_not_take_the_server():
    """a step and the reset after it both fail while other slots write: every request still running ends with an error, the server stays"""
    with serve("saves,break=dead", "--mtp", "0", slots=3) as s:
        b = lambda k: {"model": "m", "messages": [{"role": "user", "content": words(30, k)}], "max_tokens": 600, "temperature": 0}
        with concurrent.futures.ThreadPoolExecutor(3) as ex: got = list(ex.map(lambda k: s.raw("POST", CHAT, b(k)), range(3)))
        # the card dies at the 40th step: a short reply that started first can be whole by then, everything else must end with the error
        early = lambda st, d: st == 200 and json.loads(d)["choices"][0]["finish_reason"] == "stop" and json.loads(d)["usage"]["completion_tokens"] <= 40
        assert any(st >= 500 for st, _, d in got) and all(early(st, d) or (st >= 500 and b"card" in d) for st, _, d in got), [(st, d[-400:]) for st, _, d in got]
        st, _, d = s.raw("POST", CHAT, b(4)); assert st >= 500 and b"restart the server" in d, (st, d)
        assert s.p.poll() is None and s.raw("GET", "/v1/models")[0] == 200, "the server is gone"


@check
def sessions_stay_apart():
    t = words(700, 1)
    with serve("saves", "--mtp", "auto") as s:
        a = ask(s, t, headers={"X-Ruby-Session": "a" * 64}); b = ask(s, t, headers={"X-Ruby-Session": "b" * 64}); c = ask(s, t)
        eq((reused(a), reused(b), reused(c)), (0, 0, 0), "another session's chat"); eq(said(b), said(a)); eq(said(c), said(a))
        d = ask(s, t); assert reused(d) > 600, reused(d)


@check
def ruby_runs_when_no_engine_does():
    sysfs = tempfile.TemporaryDirectory()
    n = Path(sysfs.name) / "class/kfd/kfd/topology/nodes"
    for k, (simd, ver) in enumerate(((0, 0), (240, 90008), (240, 90006))):
        (n / str(k)).mkdir(parents=True); (n / str(k) / "properties").write_text(f"simd_count {simd}\ngfx_target_version {ver}\nlocation_id {k * 256}\ndomain 0\n")
    cards = {"G9_TOY_SYS": sysfs.name}
    cases = {   # name: (G9_TOY, arguments, environment, what the log says)
        "no engine": (None, (), {}, None), "off": ("saves", ("--engine", "off"), {}, None), "off by G9_ENGINE": ("saves", (), {"G9_ENGINE": "off"}, None),
        "another file": ("nofit", (), {}, "not the one it was written for"), "load fails": ("noload", (), {}, "out of memory on the card"),
        "wrong vocabulary": ("vocab", (), {}, "its vocabulary is"), "unknown name": ("saves", ("--engine", "nobody"), {}, "no engine of that name"),
        "older interface": ("saves", ("--engine", "toy-old"), {}, "version 2 of the plug-in point"), "chat resume": ("saves", ("--chat-resume", "100"), {}, "not with --chat-resume"),
        "KV in host memory": ("saves", (), {"G9_KV_HOST": "1"}, "not with G9_KV_HOST"), "another card": ("saves", (), cards, "needs a gfx906 card"),
        "only by name": ("saves,byname", (), {}, None)}
    if family() in ("nemochonk", "cascade3", "gemma4"): del cases["chat resume"], cases["KV in host memory"]   # the server drops the first and refuses the second for these, whichever engine runs
    def one(x):
        name, (toy, args, env, log) = x
        with serve(toy, *args, env=env) as s:
            eq(said(ask(s, "Hello"))[0], OWN, name)
            assert log is None or (log in s.log() and "Ruby's own engine runs" in s.log()), f"{name}: {s.log()[-600:]}"
            assert log is not None or "own engine runs" not in s.log(), name
    with concurrent.futures.ThreadPoolExecutor(5) as ex: list(ex.map(one, cases.items()))
    for args, env in ((("--cards", "1"), cards), (("--engine", "toy"), {})):
        with serve("saves,byname", "--engine", "toy", *args, env=env) as s: assert said(ask(s, "Hello"))[0] != OWN and "engine toy on card" in s.log()
    with serve("saves", env=dict(cards, HIP_VISIBLE_DEVICES="1")) as s: assert "engine toy on card 0 (gfx906, 0000:02:00.0)" in s.log(), s.log()[-500:]


@check
def plugin_start_options():
    # A real, shape-compatible LoRA reaches the engine choice after adapter_stack_budget.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from kit_test import gguf, write_gguf
    m = gguf.Model(A.model)
    target = next(t for t in m.tensors if t.name.startswith("blk.") and t.name.endswith(".attn_output.weight"))
    k, n = target.ne[:2]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("G9_", "RUBY_"))}
    with tempfile.TemporaryDirectory() as d:
        node = Path(d) / "class/kfd/kfd/topology/nodes/0"
        node.mkdir(parents=True)
        (node / "properties").write_text("simd_count 240\ngfx_target_version 90006\nlocation_id 0\ndomain 0\n")
        env.update(G9_TOY_SYS=d, ROCR_VISIBLE_DEVICES="0", HIP_VISIBLE_DEVICES="0")
        adapter = write_gguf(str(Path(d) / "test.gguf"),
                             {"general.architecture": m.arch, "general.type": "adapter", "adapter.type": "lora"},
                             [(target.name + ".lora_a", "F32", (k, 2)), (target.name + ".lora_b", "F32", (2, n))])

        def probe(args, reason=None, **options):
            toy = "saves" if reason else "saves,require-q8"
            p = subprocess.run([A.bin, A.model, "--control-port", str(free_port()), "--slots", "2", "--ctx", "4096", "--engine-check", *args],
                               env=dict(env, G9_TOY=toy, **options), capture_output=True, text=True, timeout=60)
            eq(p.returncode, 2 if reason else 0, str((args, options)) + p.stderr[-500:])
            if reason: assert "not with " + reason in p.stderr, p.stderr

        probe([], "--kv tq4", G9_KV="tq4")
        probe(["--lora", adapter], "--lora")
        probe(["--engine", "toy", "--lora-scaled", adapter, "0.5"], "--lora")
        probe([], "--lora", G9_LORA=f"{adapter},{adapter}:0.25")
        probe([], G9_KV="q8_0")
        probe(["--kv", "q8_0"], G9_KV="tq4")


# How each family writes: thinking, an answer behind it, a call of get_weather(city), and the end of a reply where its text needs one.
def family():
    if "family" not in SEEN:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
        from ruby_kit import gguf
        a = gguf.Model(A.model).arch
        SEEN["family"] = next((f for k, f in (("glimmer", "glimmer"), ("inkling", "inkling"), ("nemotron", "cascade3"), ("flint", "flint"), ("chonk", "nemochonk"), ("mistral", "nemochonk"), ("gemma4", "gemma4")) if k in a), "qwen")
    return SEEN["family"]
SEEN = {}
XML = "<tool_call>\n<function=get_weather>\n<parameter=city>\nBergen\n</parameter>\n</function>\n</tool_call>"
FORMS = {   # think(text), answer(text), call
    "qwen": (lambda t: t + "\n</think>\n\n", lambda t: t, XML),
    "cascade3": (lambda t: t + "\n</think>\n", lambda t: t, XML),
    "nemochonk": (lambda t: "[THINK]" + t + "[/THINK]", lambda t: t, '[TOOL_CALLS]get_weather[ARGS]{"city": "Bergen"}'),
    "gemma4": (lambda t: "<|channel>thought\n" + t + "\n<channel|>", lambda t: t, "<|tool_call>call:get_weather{city:<|\"|>Bergen<|\"|>}<tool_call|>"),
    "flint": (lambda t: "<think>" + t + "</think>", lambda t: t, "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Bergen</arg_value></tool_call>"),
    "inkling": (lambda t: "<|content_thinking|>" + t + "<|end_message|><|message_model|>", lambda t: "<|content_text|>" + t + "<|end_message|>",
                'get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Bergen"}}<|end_message|>'),
    "glimmer": (lambda t: " to=self<|message|>" + t + "<|eom|><|start|>assistant", lambda t: " to=user<|message|>" + t + "<|eot|>",
                ' to=get_weather<|message|><atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="city">Bergen</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>')}
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "The weather in a city", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
THINK = {"chat_template_kwargs": {"enable_thinking": True}}


def writes(text, **kw):
    """the reply the server makes of what the engine writes: the same with drafts, without, and from the engine's own loop"""
    env = dict(kw.pop("env", None) or {}, G9_TOY_SAY=text)
    got = []
    for toy, args, more in (("saves", ("--mtp", "0"), {}), ("saves", ("--mtp", "4"), {}), ("plain", ("--mtp", "0"), {}), ("saves", ("--mtp", "4", "--slots", "2"), {})):
        with serve(toy, *args, env=dict(env, **more)) as s:
            c = ask(s, "What is the weather?", 400, **dict(THINK, **kw))["choices"][0]
            assert "engine toy on card" in s.log(), s.log()[-600:]
            m = c["message"]
            got.append(((m.get("reasoning_content") or "").strip(), (m.get("content") or "").strip(),
                        [(t["function"]["name"], json.loads(t["function"]["arguments"])) for t in m.get("tool_calls") or []], c["finish_reason"]))
    for g in got[1:]: eq(g, got[0], "drafts, no top(), two slots")
    return got[0]


@check
def the_family_format_thinking_and_answer():
    think, answer, _ = FORMS[family()]
    eq(writes(think("I look at the mill.") + answer("The wheel turns.")), ("I look at the mill.", "The wheel turns.", [], "stop"))


@check
def the_family_format_tool_call():
    think, _, call_ = FORMS[family()]
    eq(writes(think("I look it up.") + call_, tools=TOOLS), ("I look it up.", "", [("get_weather", {"city": "Bergen"})], "tool_calls"))


@check
def the_family_format_required_tool():
    think, _, call_ = FORMS[family()]
    if family() == "inkling": call_ = '<|content_text|>{"name":"get_weather","args":{"city":"Bergen"}}<|end_message|>'   # it opens a text block: the server turns it into a call
    first = think("I look it up.") if family() in ("inkling", "glimmer") else ""   # the others' grammar starts with the call
    eq(writes(first + call_, tools=TOOLS, tool_choice="required")[2], [("get_weather", {"city": "Bergen"})])


@check
def the_family_format_stop_string():
    think, answer, _ = FORMS[family()]
    r = writes(think("I look at it.") + answer("The wheel turns slowly."), stop=["turns"])
    eq(r, ("I look at it.", "The wheel", [], "stop"))
    if family() == "inkling":   # not in its thinking
        eq(writes(think("It turns.") + answer("The wheel turns slowly."), stop=["turns"])[:2], ("It turns.", "The wheel"))


@check
def the_family_format_thinking_budget():
    if family() == "inkling": return   # Ruby gives Inkling an effort, no budget
    think, answer, _ = FORMS[family()]
    long = think(words(300)).split("</think>")[0].split("[/THINK]")[0].split("<channel|>")[0].split("<|eom|>")[0]
    r = writes(long + "|||The wheel turns." + ("<|eot|>" if family() == "glimmer" else ""), env={"G9_THINK_ROOM": "1"}, reasoning_budget_tokens=30, reasoning_budget_message="Enough of that.")
    assert r[0].startswith(words(300)[:20]) and r[0].endswith("Enough of that.") and len(r[0].split()) < 45, r
    eq(r[1:], ("The wheel turns.", [], "stop"))


@check
def the_family_takes_its_start_options():
    if family() == "qwen": return   # plugin-start-options
    env = {k: v for k, v in os.environ.items() if not k.startswith(("G9_", "RUBY_"))}
    for args, why in ((["--kv", "tq4"], "--kv tq4"), ([], None), (["--slots", "3"], None), (["--kv", "q8_0"], None)):
        toy = "saves,require-q8" if "q8_0" in args else "saves"
        p = subprocess.run([A.bin, A.model, "--control-port", str(free_port()), "--ctx", "4096", "--engine-check", *args], env=dict(env, G9_TOY=toy), capture_output=True, text=True, timeout=60)
        if why: assert p.returncode != 0 and (why in p.stderr or "tq4" in p.stderr), p.stderr[-400:]
        else: eq(p.returncode, 0, str(args) + p.stderr[-400:] + p.stdout[-300:])


@check
def the_checks_find_every_fault():
    env = {k: v for k, v in os.environ.items() if not k.startswith(("G9_", "RUBY_"))}
    p = subprocess.run([A.bin, A.model, "--control-port", str(free_port()), "--kv", "tq4", "--engine-check"],
                       env=dict(env, G9_TOY="saves"), capture_output=True, text=True, timeout=60)
    if family() == "glimmer": assert p.returncode == 1 and "no tq4 cache" in p.stderr, p.stderr   # refused before any engine is asked
    else:
        eq(p.returncode, 2, p.stderr[-400:])
        assert "not with --kv tq4" in p.stderr, p.stderr
    want = {"saves": None, "keep": None, "saves,batch": None, "plain": None, "break=draft": "right drafts", "break=commit": "wrong drafts", "break=save": "save and load",
            "break=slot": "other slots", "break=top": "top()", "keep,break=back": "going back", "break=throw": "the same again"}
    def one(x):
        toy, fault = x
        env = {k: v for k, v in os.environ.items() if not k.startswith(("G9_", "RUBY_"))}
        p = subprocess.run([A.bin, A.model, "--control-port", str(free_port()), "--slots", "2", "--ctx", "4096", "--engine-check"], env=dict(env, G9_TOY=toy), capture_output=True, text=True, timeout=60)
        eq(p.returncode, 1 if fault else 0, toy + p.stdout[-400:])
        assert fault is None or "FAIL " + fault in p.stdout, p.stdout
    with concurrent.futures.ThreadPoolExecutor(6) as ex: list(ex.map(one, want.items()))


@check
def the_match_test_tells_engines_apart():
    tool = Path(__file__).resolve().parents[1] / "engine_match.py"
    with tempfile.TemporaryDirectory() as d:
        def rec(x):
            with serve(x[1], "--mtp", x[2], ctx=16384) as s: subprocess.run([sys.executable, "-B", tool, "record", f"http://127.0.0.1:{s.port}", f"{d}/{x[0]}", "--key", s.key], check=True, capture_output=True)
        with concurrent.futures.ThreadPoolExecutor(3) as ex: list(ex.map(rec, (("a", "saves", "0"), ("b", "saves", "auto"), ("c", "keep", "auto"))))
        cmp = lambda x, y: subprocess.run([sys.executable, "-B", tool, "compare", f"{d}/{x}", f"{d}/{y}"], capture_output=True, text=True)
        r = cmp("a", "b"); eq(r.returncode, 0, r.stdout); assert "PASSED" in r.stdout
        r = cmp("a", "c"); eq(r.returncode, 1, r.stdout); assert "KLD" in r.stdout and "FAIL" in r.stdout   # its long prompts are read in other passes


def main():
    global A
    ap = argparse.ArgumentParser(); ap.add_argument("-k", default=""); ap.add_argument("--bin"); ap.add_argument("--model")
    A = ap.parse_args()
    from harness import MODELS, ROOT
    A.bin = A.bin or str(ROOT / "build-testbed/g9-testbed"); A.model = A.model or next((m for m in MODELS if m and Path(m).is_file()), None)
    t0 = time.time()
    def run(c):
        t = time.time()
        try: c[1](); err = ""
        except BaseException: err = traceback.format_exc(limit=-3)
        print(f"{'FAIL' if err else 'PASS'}  {c[0]} ({time.time() - t:.1f} s){': ' + err.strip() if err else ''}", flush=True)
        return bool(err)
    todo = [c for c in CHECKS if A.k in c[0] and (family() == "qwen" or c[0] not in QWEN_ONLY)]
    with concurrent.futures.ThreadPoolExecutor(4) as ex: bad = sum(ex.map(run, todo))
    print(f"{'FAILED' if bad else 'OK'}: {len(todo) - bad} passed, {bad} failed of {len(todo)} in {time.time() - t0:.1f} s")
    return 1 if bad or not todo else 0


if __name__ == "__main__": sys.exit(main())
