#!/usr/bin/env python3
"""tests/testbed/clients.py cli|python: real clients against the CPU test server. Run it through clients.sh, which gives it
a container without a network. A client's own tools really run (in /tmp of the container); only the model is scripted."""
import json, os, re, shutil, signal, subprocess, sys, time, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import ROOT, Server, call

HOME = Path(os.environ.get("HOME", "/tmp/home"))
KEEP = {k: os.environ[k] for k in ("PATH", "HOME") if k in os.environ}
PI = Path("/opt/node/lib/node_modules/@earendil-works/pi-coding-agent")
RES, ONLY = {"PASS": 0, "FAIL": 0, "SKIP": 0}, ""
TRICKY = 'line 1\n  "two" \\ {x} caf\u00e9 \U0001F600 <b>&amp;</b>\n\tend'


def run(name, f, *a):
    if ONLY and ONLY not in name:
        return
    t = time.time()
    try:
        d = f(*a) or ""
        kind, note = ("SKIP", d[5:]) if d.startswith("SKIP ") else ("PASS", d)
    except Exception:
        kind, note = "FAIL", traceback.format_exc(limit=-3)
    RES[kind] += 1
    print(f"{kind:5} {name} ({time.time() - t:.2f} s)" + (f": {note.strip()}" if note else ""), flush=True)


def eq(a, b, what=""):
    assert a == b, f"{what}: got {a!r}, want {b!r}"


# ======================================================================================= command-line agents
class Claude:
    """Claude Code over /v1/messages"""
    name, tools = "claude", {"write": ("Write", "file_path", "content"), "run": "Bash"}

    def version(self):
        return subprocess.run(["/opt/claude", "--version"], env=self.env(None), capture_output=True, text=True, timeout=30).stdout.strip()

    def here(self):
        return Path("/opt/claude").is_file()

    def env(self, s):
        e = dict(KEEP, CLAUDE_CONFIG_DIR=str(HOME / "claude"), CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1", DISABLE_AUTOUPDATER="1", CLAUDE_CODE_MAX_RETRIES="0")
        if s:
            e.update(ANTHROPIC_BASE_URL=f"http://127.0.0.1:{s.port}", ANTHROPIC_AUTH_TOKEN=s.key, ANTHROPIC_DEFAULT_HAIKU_MODEL="ruby-testbed")
        return e

    def argv(self, prompt, more=False):
        return ["/opt/claude", "-p", prompt, "--model", "ruby-testbed", "--allowedTools", "Write,Bash,Read"] + (["--continue"] if more else [])


class Pi:
    """pi over one of the APIs it speaks"""
    tools = {"write": ("write", "path", "content"), "run": "bash"}

    def __init__(self, api, path, thinking=True):
        self.api, self.path, self.name, self.thinking = api, path, "pi-" + api, thinking

    def here(self):
        return PI.is_dir()

    def version(self):
        return "pi " + json.loads((PI / "package.json").read_text())["version"]

    def env(self, s):
        d = HOME / self.name
        d.mkdir(parents=True, exist_ok=True)
        m = {"id": "ruby-testbed", "name": "ruby", "reasoning": self.thinking, "contextWindow": s.ctx, "maxTokens": 2000}
        (d / "models.json").write_text(json.dumps({"providers": {"ruby": {"baseUrl": f"http://127.0.0.1:{s.port}{self.path}", "api": self.api, "apiKey": s.key, "models": [m]}}}))
        return dict(KEEP, PI_CODING_AGENT_DIR=str(d), PI_OFFLINE="1", PI_TELEMETRY="0", PI_SKIP_VERSION_CHECK="1")

    def argv(self, prompt, more=False):
        return ["pi", "-p", "--model", "ruby/ruby-testbed", "--thinking", "low" if self.thinking else "off", "-na"] + (["-c"] if more else []) + [prompt]


def go(cl, s, cwd, prompt, more=False, timeout=60):
    return subprocess.run(cl.argv(prompt, more), cwd=cwd, env=cl.env(s), stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)


def fresh(cl, what):
    d = Path("/tmp/work") / cl.name / what
    d.mkdir(parents=True)
    return d


def mine(s, k):   # the agent's own turns: requests with its tools (title and summary requests have none)
    return [r for r in s.engine.log(k) if r["grammar"]]


def agent_loop(cl, s):
    """writes a file, runs a command on it, answers: three requests, the results in the prompts, then a resumed session"""
    d, k = fresh(cl, "loop"), "KEY-LOOP-" + cl.name
    s.engine.reset()
    w, arg_path, arg_text = cl.tools["write"]
    p = str(d / "notes" / "a b.txt")
    s.engine.say(k, "I will write it.\n" + call(w, **{arg_path: p, arg_text: TRICKY}), think="First the file.", tools=True)
    s.engine.say(k, call(cl.tools["run"], command="wc -c < 'notes/a b.txt'; echo MARK-$((40+2))", **({"description": "Count"} if cl.name == "claude" else {})), think="Then count.", tools=True)
    s.engine.say(k, "All done: caf\u00e9 \U0001F600.", think="Finish.", tools=True)
    r = go(cl, s, d, f"Please write the file and count it. {k}")
    eq(r.returncode, 0, "exit code, " + (r.stderr or r.stdout)[-600:])
    eq(r.stdout.strip(), "All done: caf\u00e9 \U0001F600.", "the answer printed")
    eq(Path(p).read_text(), TRICKY, "the file written")
    rs = mine(s, k)
    eq(len(rs), 3, "requests")
    assert all(x["grammar_ok"] and x["grammar_end_ok"] for x in rs), [x["grammar_refused"] for x in rs]
    assert "MARK-42" in rs[2]["prompt"] and str(len(TRICKY.encode())) in rs[2]["prompt"], "the command's output is not in the third prompt"
    eq(len({x["slot"] for x in rs}), 1, "slots used by one chat")
    reused = [x["n_reused"] / x["n_prompt"] for x in rs]
    assert min(reused[1:]) > 0.8, f"part of each prompt that is the last one again: {reused}"
    s.engine.say(k, "I wrote a b.txt.", tools=True)
    r = go(cl, s, d, "What did you write?", more=True)
    eq((r.returncode, r.stdout.strip()), (0, "I wrote a b.txt."), "resumed session " + r.stderr[-400:])
    last = mine(s, k)[-1]["prompt"]
    assert last.index("MARK-42") < last.index("All done") < last.index("What did you write?"), "history of the resumed session"
    return f"{cl.version()}, {rs[0]['n_prompt']} tokens in the first prompt, {reused[2]:.0%} of the third reused"


def agent_two_calls(cl, s):
    d, k = fresh(cl, "two"), "KEY-TWO-" + cl.name
    s.engine.reset()
    w, a, b = cl.tools["write"]
    s.engine.say(k, "\n".join(call(w, **{a: str(d / n), b: n * 3}) for n in ("one", "two")), tools=True)
    s.engine.say(k, "Both.", tools=True)
    r = go(cl, s, d, f"Write two files. {k}")
    eq((r.returncode, r.stdout.strip()), (0, "Both."), (r.stderr or r.stdout)[-400:])
    eq([(d / n).read_text() for n in ("one", "two")], ["oneoneone", "twotwotwo"])
    eq(len(mine(s, k)), 2, "requests")


def agent_killed(cl, s):
    """the user kills the client in the middle of a reply: the engine is told and the slot is free"""
    d, k = fresh(cl, "kill"), "KEY-KILL-" + cl.name
    s.engine.reset()
    s.engine.say(k, "word " * 50, think="hm", hold_after=20, tools=True)
    p = subprocess.Popen(cl.argv(f"Talk. {k}"), cwd=d, env=cl.env(s), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        t0 = time.time()
        while not any(r["state"] == "held" for r in mine(s, k)):
            assert time.time() - t0 < 30 and p.poll() is None, "no request arrived"
            time.sleep(0.02)
    finally:
        os.killpg(p.pid, signal.SIGKILL); p.wait()
    t0 = time.time()
    while any(r["state"] not in ("cancelled", "done") for r in s.engine.log()):
        assert time.time() - t0 < 4, "still running after the client was killed"
        time.sleep(0.02)
    eq([x for x in s.get("/slots") if x["is_processing"]], [], "busy slots")
    return f"noticed after {time.time() - t0:.1f} s"


def agent_broken_call(cl, s):
    """the model breaks off inside a write: no file, and the client says so or asks again"""
    d, k = fresh(cl, "broken"), "KEY-BROKEN-" + cl.name
    s.engine.reset()
    w, a, b = cl.tools["write"]
    s.engine.say(k, call(w, **{a: str(d / "half.txt"), b: "half of the text"})[:-45], tools=True)
    s.engine.say(k, "Recovered.", times=20, tools=True)
    r = go(cl, s, d, f"Write a file. {k}", timeout=90)
    assert not (d / "half.txt").exists(), "a cut-off write was carried out"
    n = len(mine(s, k))
    assert "Recovered." in r.stdout or r.returncode != 0, (r.returncode, r.stdout[-300:], r.stderr[-300:])
    return ("asked again and went on" if "Recovered." in r.stdout else f"stopped with an error (exit {r.returncode})") + f", {n} requests"


# ======================================================================================= JavaScript SDKs
def js(script, s, **env):
    r = subprocess.run(["node", str(script), str(s.port)], env=dict(KEEP, G9_TEST_OPENAI=str(PI / "node_modules/openai/index.mjs"),
                       G9_TEST_ANTHROPIC=str(PI / "node_modules/@anthropic-ai/sdk/index.mjs"), G9_TEST_GENAI=str(PI / "node_modules/@google/genai/dist/node/index.mjs"), **env),
                       capture_output=True, text=True, timeout=60)
    lines = [l for l in r.stdout.splitlines() if l.startswith(("PASS", "FAIL"))]
    assert r.returncode == 0 and lines and not any(l.startswith("FAIL") for l in lines), (r.stdout + r.stderr)[-1500:]
    return f"{len(lines)} checks"


FRANCE, PARIS = "What is the capital of France?", "What is the weather in Paris right now?"


def js_chat(s):
    s.engine.reset()
    s.engine.say("Write the single line hello", call("write_file", file_path="/tmp/h.txt", content="hello"))
    s.engine.say("exactly these three lines", call("write_file", file_path="/tmp/t.xml", content="<a>\n</parameter>\n</a>"))
    return js(ROOT / "tests/sdk.mjs", s)


def js_other(s, name):
    if not (ROOT / f"tests/{name}.mjs").is_file():
        return f"SKIP no tests/{name}.mjs here"
    s.engine.reset()
    s.engine.say(FRANCE, "Paris", times=2)
    s.engine.say(PARIS, call("get_weather", city="Paris"))
    s.engine.say(PARIS, "It is 18 degrees and cloudy.")
    return js(ROOT / f"tests/{name}.mjs", s)


def js_gemini(s):
    if s.raw("GET", "/v1beta/models")[0] == 404:
        return "SKIP this server has no Gemini routes"
    s.engine.reset()
    s.engine.say(FRANCE, "Paris", think="Easy.", times=2)
    s.engine.say(PARIS, call("get_weather", city="Paris"))
    s.engine.say(PARIS, "It is 18 degrees and cloudy.")
    return js(ROOT / "tests/testbed/sdk-gemini.mjs", s)


# ======================================================================================= Python SDKs
WEATHER = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}


def py_chat(s):
    import openai
    s.engine.reset()
    c = openai.OpenAI(base_url=f"http://127.0.0.1:{s.port}/v1", api_key=s.key, max_retries=0, timeout=30)
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": WEATHER}}]
    s.engine.say(FRANCE, "Paris \u4f60", think="Easy.", times=2)
    ask = dict(model="m", messages=[{"role": "user", "content": FRANCE}])
    a = c.chat.completions.create(**ask)
    parts = list(c.chat.completions.create(stream=True, stream_options={"include_usage": True}, **ask))
    eq(a.choices[0].message.content, "Paris \u4f60"); eq(a.choices[0].message.reasoning_content, "Easy.")
    eq("".join(p.choices[0].delta.content or "" for p in parts if p.choices), "Paris \u4f60")
    eq([p.usage.completion_tokens for p in parts if p.usage][-1], a.usage.completion_tokens)
    s.engine.say(PARIS, call("get_weather", city="Paris") + "\n" + call("get_weather", city="Rome")); s.engine.say(PARIS, "18 and 25.")
    msgs = [{"role": "user", "content": PARIS}]
    with c.chat.completions.stream(model="m", messages=msgs, tools=tools) as st:   # the SDK's own accumulation
        m = st.get_final_completion().choices[0]
    eq((m.finish_reason, [json.loads(t.function.arguments)["city"] for t in m.message.tool_calls]), ("tool_calls", ["Paris", "Rome"]))
    msgs += [m.message.model_dump(exclude_none=True)] + [{"role": "tool", "tool_call_id": t.id, "content": str(n)} for t, n in zip(m.message.tool_calls, (18, 25))]
    eq(c.chat.completions.create(model="m", messages=msgs, tools=tools).choices[0].message.content, "18 and 25.")
    s.engine.say("BREAK", "one two three", fail="scripted failure", fail_after=2, times=2)
    for stream in (False, True):
        try:
            r = c.chat.completions.create(model="m", stream=stream, messages=[{"role": "user", "content": "BREAK"}])
            list(r)
            raise AssertionError("an engine failure did not raise")
        except openai.APIError as e:
            assert "scripted failure" in str(e), e
    try:
        c.with_options(api_key="wrong").models.list(); raise AssertionError("a wrong key was taken")
    except openai.AuthenticationError:
        pass
    s.engine.say("LEAVE", "word " * 200, delay_ms=20)
    with c.chat.completions.create(model="m", stream=True, messages=[{"role": "user", "content": "LEAVE"}]) as st:
        for i, _ in enumerate(st):
            if i > 5:
                break
    assert s.engine.wait("LEAVE", "cancelled", timeout=3)["n_gen"] < 200
    return "openai " + openai.__version__


def py_responses(s):
    import openai
    s.engine.reset()
    c = openai.OpenAI(base_url=f"http://127.0.0.1:{s.port}/v1", api_key=s.key, max_retries=0, timeout=30)
    tools = [{"type": "function", "name": "get_weather", "parameters": WEATHER, "strict": False}, {"type": "custom", "name": "apply_patch"}]
    s.engine.say(FRANCE, "Paris", think="Easy.", times=2)
    a = c.responses.create(model="m", input=FRANCE)
    with c.responses.stream(model="m", input=FRANCE) as st:
        for _ in st:
            pass
        b = st.get_final_response()
    eq((a.output_text, b.output_text, a.usage.output_tokens), ("Paris", "Paris", b.usage.output_tokens))
    patch = "*** Begin Patch\n*** Add File: a.txt\n+hi\n*** End Patch"
    s.engine.say(PARIS, call("get_weather", city="Paris")); s.engine.say(PARIS, call("apply_patch", input=patch)); s.engine.say(PARIS, "Done.")
    items, seen = [{"role": "user", "content": PARIS}], []
    for _ in range(3):
        with c.responses.stream(model="m", input=items, tools=tools) as st:
            for _e in st:
                pass
            r = st.get_final_response()
        items += [o.model_dump(exclude_none=True) for o in r.output]
        for o in r.output:
            if o.type.endswith("_call"):
                seen.append(json.loads(o.arguments) if o.type == "function_call" else o.input)
                items.append({"type": o.type + "_output", "call_id": o.call_id, "output": "OK"})
    eq((seen, r.output_text), ([{"city": "Paris"}, patch], "Done."))
    return "openai " + openai.__version__


def py_anthropic(s):
    import anthropic
    s.engine.reset()
    c = anthropic.Anthropic(base_url=f"http://127.0.0.1:{s.port}", api_key=s.key, max_retries=0, timeout=30)
    tools = [{"name": "get_weather", "input_schema": WEATHER}]
    ask = dict(model="m", max_tokens=2000, thinking={"type": "enabled", "budget_tokens": 1024})
    s.engine.say(FRANCE, "Paris", think="Easy.", times=2)
    q = [{"role": "user", "content": FRANCE}]
    a = c.messages.create(messages=q, **ask)
    with c.messages.stream(messages=q, **ask) as st:
        text = "".join(st.text_stream); b = st.get_final_message()
    eq(([x.type for x in a.content], text), (["thinking", "text"], "Paris"))
    eq([x.model_dump(exclude={"signature", "parsed_output"}) for x in a.content], [x.model_dump(exclude={"signature", "parsed_output"}) for x in b.content]); eq(a.usage.output_tokens, b.usage.output_tokens)
    s.engine.say(PARIS, call("get_weather", city="Paris") + "\n" + call("get_weather", city="Rome"), think="Look."); s.engine.say(PARIS, "18 and 25.")
    q = [{"role": "user", "content": PARIS}]
    with c.messages.stream(messages=q, tools=tools, **ask) as st:
        m = st.get_final_message()
    uses = [x for x in m.content if x.type == "tool_use"]
    eq((m.stop_reason, [u.input for u in uses]), ("tool_use", [{"city": "Paris"}, {"city": "Rome"}]))
    q += [{"role": "assistant", "content": m.content}, {"role": "user", "content": [{"type": "tool_result", "tool_use_id": u.id, "content": n} for u, n in zip(uses, ("18", "25"))]}]
    eq([x.text for x in c.messages.create(messages=q, tools=tools, **ask).content if x.type == "text"], ["18 and 25."])
    assert c.messages.count_tokens(model="m", messages=q, tools=tools).input_tokens > 0
    s.engine.say("BREAK", "one two three", fail="scripted failure", fail_after=2, times=2)
    try:
        c.messages.create(messages=[{"role": "user", "content": "BREAK"}], **ask); raise AssertionError("no error")
    except anthropic.APIStatusError as e:
        assert "scripted failure" in str(e), e
    try:
        with c.messages.stream(messages=[{"role": "user", "content": "BREAK"}], **ask) as st:
            st.get_final_message()
        raise AssertionError("no error in the stream")
    except anthropic.APIError as e:
        assert "scripted failure" in str(e), e
    return "anthropic " + anthropic.__version__


def main():
    global ONLY
    part = sys.argv[1]
    if "-k" in sys.argv:
        ONLY = sys.argv[sys.argv.index("-k") + 1]
    HOME.mkdir(parents=True, exist_ok=True)
    binary, t0 = None, time.time()
    if h := os.environ.get("TESTBED_HOST_LIBS"):
        binary = Path("/tmp/g9-testbed")
        binary.write_text(f'#!/bin/sh\nexec {h}/lib64/ld-linux-x86-64.so.2 --library-path {h}/lib/x86_64-linux-gnu {ROOT}/build-testbed/g9-testbed "$@"\n')
        binary.chmod(0o755)
    with Server(binary=binary, ctx=65536) as s:   # Claude Code's own prompt is about 20 000 tokens
        if part == "cli":
            for cl in (Claude(), Pi("openai-completions", "/v1"), Pi("openai-responses", "/v1"), Pi("anthropic-messages", ""), Pi("google-generative-ai", "/v1beta", thinking=False)):   # the Gemini routes refuse includeThoughts
                if not cl.here():
                    run(cl.name, lambda: "SKIP not on this machine"); continue
                if cl.name == "pi-google-generative-ai" and s.raw("GET", "/v1beta/models")[0] == 404:
                    run(cl.name, lambda: "SKIP this server has no Gemini routes"); continue
                for f in (agent_loop, agent_two_calls, agent_killed, agent_broken_call):
                    run(f"{cl.name}.{f.__name__[6:].replace('_', '-')}", f, cl, s)
        else:
            for f in (py_chat, py_responses, py_anthropic):
                run("python-sdk." + f.__name__[3:], f, s)
        eq(s.p.poll(), None, "server exit code")
    if part == "cli" and PI.is_dir():
        with Server(key=False) as s:   # tests/sdk*.mjs send no key
            run("js-sdk.chat", js_chat, s)
            for n in ("sdk-responses", "sdk-anthropic"):
                run("js-sdk." + n[4:], js_other, s, n)
            run("js-sdk.gemini", js_gemini, s)
    print(f"{'FAILED' if RES['FAIL'] else 'OK'}: {part}: {RES['PASS']} passed, {RES['FAIL']} failed, {RES['SKIP']} skipped in {time.time() - t0:.1f} s")
    return 1 if RES["FAIL"] or not RES["PASS"] else 0


if __name__ == "__main__":
    sys.exit(main())
