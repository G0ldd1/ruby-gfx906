"""The real Codex CLI against the CPU test server; run through clients.sh codex. Each group is one server and one way to
connect; a check starts `codex exec` with a CODEX_HOME of its own, and a recording proxy shows what Codex really sent."""
import json, os, signal, socket, struct, subprocess, threading, time
from pathlib import Path
from harness import ROOT, SWITCHES, Server, call

CODEX = Path("/clients/npm/codex/vendor/x86_64-unknown-linux-musl/bin/codex")
HOME = Path(os.environ.get("HOME", "/h"))
PATCH = "*** Begin Patch\n*** Add File: notes/a.txt\n+one \"two\" \\ caf\u00e9\n+</b>\n*** End Patch"


class Recorder:
    """a proxy on loopback that keeps what the client sends: .requests() is a list of (kind, headers, JSON body)"""

    def __init__(self, port):
        self.to, self.conns = port, []
        self.s = socket.create_server(("127.0.0.1", 0)); self.port = self.s.getsockname()[1]
        threading.Thread(target=self.serve, daemon=True).start()

    def serve(self):
        while True:
            try:
                a, _ = self.s.accept()
            except OSError:
                return
            b = socket.create_connection(("127.0.0.1", self.to))
            up, down = bytearray(), bytearray()
            self.conns.append((up, down))
            for x, y, keep in ((a, b, up), (b, a, down)):
                threading.Thread(target=self.pump, args=(x, y, keep), daemon=True).start()

    @staticmethod
    def pump(x, y, keep):
        try:
            while d := x.recv(65536):
                keep += d; y.sendall(d)
        except OSError:
            pass
        for s in (x, y):   # one side gone: both are
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def requests(self):
        out = []
        for up, down in list(self.conns):
            b = bytes(up)
            while b"\r\n\r\n" in b:
                head, b = b.split(b"\r\n\r\n", 1)
                lines = head.decode("latin1").split("\r\n"); h = {k.lower(): v for k, v in (l.split(": ", 1) for l in lines[1:] if ": " in l)}
                if h.get("upgrade", "").lower() == "websocket":
                    out.append(("upgrade " + bytes(down[9:12]).decode(), h, None))
                    if down.startswith(b"HTTP/1.1 101"):
                        out += [("ws", h, m) for m in self.frames(b)]
                    break
                n = int(h.get("content-length", 0)); body, b = b[:n], b[n:]
                out.append((lines[0].rsplit(" ", 1)[0], h, json.loads(body) if body and "content-encoding" not in h else body or None))
        return out

    @staticmethod
    def frames(b):
        out, msg = [], b""
        while len(b) >= 2:
            op, n, i = b[0], b[1] & 127, 2
            if n == 126: n, i = struct.unpack(">H", b[2:4])[0], 4
            elif n == 127: n, i = struct.unpack(">Q", b[2:10])[0], 10
            mask = b[i:i + 4]; d = b[i + 4:i + 4 + n]; b = b[i + 4 + n:]
            if op & 15 in (0, 1):
                msg += bytes(c ^ mask[j % 4] for j, c in enumerate(d))
                if op & 128:
                    out.append(json.loads(msg)); msg = b""
        return out


class Run:
    def __init__(self, p):
        self.code, self.err = p.returncode, p.stderr or ""
        self.events = [json.loads(l) for l in (p.stdout or "").splitlines() if l.startswith("{")]
        items = [e["item"] for e in self.events if e["type"] == "item.completed"]
        self.said = [i["text"] for i in items if i["type"] == "agent_message"]
        self.commands = [i for i in items if i["type"] == "command_execution"]
        self.items = items
        self.usage = next((e["usage"] for e in self.events if e["type"] == "turn.completed"), None)
        self.failed = next((e["error"]["message"] for e in self.events if e["type"] == "turn.failed"), None)

    def __repr__(self):
        return f"exit {self.code}, said {self.said}, failed {self.failed!r}, items {[(i['type'], str(i)[:160]) for i in self.items]}, stderr {self.err[-500:]}"


class Codex:
    def __init__(self, s, group, ws, key):
        self.s, self.ws, self.group = s, ws, group
        self.k = f"KEY-{group}-{key}"
        self.home = HOME / "codex" / group / key; self.home.mkdir(parents=True)
        self.dir = Path("/tmp/work/codex") / group / key; self.dir.mkdir(parents=True)
        self.rec, self.rec_key = Recorder(s.port), key; s.__dict__.setdefault("recorders", {})[key] = self.rec

    def config(self, limit=60000, idle=20000, key="RUBY_API_KEY", catalog=True, retries=2):
        cat = ""
        if catalog:   # Codex's own entry of a model with the freeform patch tool, under our name: what a Ruby user would add for apply_patch
            f = HOME / "codex/catalog.json"
            if not f.exists():
                b = json.loads(subprocess.run([str(CODEX), "debug", "models", "--bundled"], env=self.env(), capture_output=True, text=True, timeout=30).stdout)
                m = next(x for x in b["models"] if x["slug"] == "gpt-5.5")
                m.update(slug=self.model, display_name="Ruby", context_window=65536, max_context_window=65536, supports_parallel_tool_calls=True)
                f.write_text(json.dumps({"models": [m]}))
            cat = f'model_catalog_json = "{f}"\n'
        (self.home / "config.toml").write_text(f'''model = "{self.model}"
model_provider = "ruby"
model_context_window = 65536
model_auto_compact_token_limit = {limit}
web_search = "disabled"
{cat}[analytics]
enabled = false
[model_providers.ruby]
name = "Ruby"
base_url = "http://127.0.0.1:{self.rec.port}/v1"
wire_api = "responses"
requires_openai_auth = false
supports_websockets = {str(self.ws).lower()}
env_key = "{key}"
stream_max_retries = {retries}
request_max_retries = 0
stream_idle_timeout_ms = {idle}
''')

    model = "ruby-testbed"

    def env(self):
        return {"PATH": "/usr/bin", "HOME": str(HOME), "CODEX_HOME": str(self.home), "RUBY_API_KEY": self.s.key, "WRONG_KEY": "nope"}

    def argv(self, prompt, resume=False, extra=()):
        a = [str(CODEX), "exec", "--skip-git-repo-check", "--json", *extra]
        if not any("sandbox" in x for x in extra):
            a.append("--dangerously-bypass-approvals-and-sandbox")
        return a + (["resume", "--last", prompt] if resume else [prompt])

    def go(self, prompt, resume=False, extra=(), timeout=40):
        long = len(prompt) > 100000   # over what an argument may hold: by standard input
        return Run(subprocess.run(self.argv("-" if long else prompt, resume, extra), cwd=self.dir, env=self.env(), input=prompt if long else "", capture_output=True, text=True, timeout=timeout))

    def start(self, prompt):
        return subprocess.Popen(self.argv(prompt), cwd=self.dir, env=self.env(), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)

    def say(self, text, **kw):
        return self.s.engine.say(self.k, text, **kw)

    def log(self):
        return self.s.engine.log(self.k)

    def turns(self):   # the bodies sent for a reply
        return [b for k, _, b in self.rec.requests() if isinstance(b, dict) and (k == "ws" or k.startswith("POST /v1/responses"))]


def eq(a, b, what=""):
    assert a == b, f"{what}: got {a!r}, want {b!r}"


def sh(cmd):
    return call("exec_command", cmd=cmd)


# ---- the checks: f(c), c a Codex with a home, folder and key of its own
def plain(c):
    c.config(); c.say("Hello caf\u00e9 \U0001F600.", think="hm")
    r = c.go("Say hello. " + c.k)
    eq((r.code, r.said), (0, ["Hello caf\u00e9 \U0001F600."]), repr(r))
    e = c.log()
    eq(len(e), 1, "requests"); eq((r.usage["input_tokens"], r.usage["output_tokens"]), (e[0]["n_prompt"], e[0]["n_gen"]), "usage")
    kinds = [k for k, _, _ in c.rec.requests()]
    assert any(k == "ws" for k in kinds) == (c.ws and c.group != "ws-refused"), kinds
    return f"{e[0]['n_prompt']} tokens in the first prompt"


def without_a_catalog(c):
    """a user who only sets the provider: Codex offers no apply_patch tool then, but takes the command in the shell"""
    c.config(catalog=False); c.say(sh("apply_patch <<'EOF'\n" + PATCH + "\nEOF")); c.say("Patched.")
    r = c.go("Patch. " + c.k)
    eq((r.code, r.said), (0, ["Patched."]), repr(r)); eq((c.dir / "notes/a.txt").read_text(), 'one "two" \\ caf\u00e9\n</b>\n')
    eq([t["name"] for t in c.turns()[0]["tools"] if t["type"] == "custom"], [], "tools with free input")


def documented_profile(c):
    """docs/ruby.config.toml and the command beside it in docs/clients.md, with our port; and a tool call with it.
    Codex's own sandbox cannot start in this container, so the call runs without it"""
    t = (ROOT / "docs/ruby.config.toml").read_text(); assert "127.0.0.1:8080" in t, t
    if "[analytics]" not in t:   # without it Codex waits 10 s at the end of a run for a cloud it cannot reach here
        t += "\n[analytics]\nenabled = false\n"
    (c.home / "ruby.config.toml").write_text(t.replace("127.0.0.1:8080", f"127.0.0.1:{c.rec.port}"))
    c.say("RUBY_OK"); c.say(sh("echo MARK-$((40+2))")); c.say("Ran it.")
    for prompt, want, box in ((f"Do not use tools. Reply with exactly RUBY_OK. {c.k}", "RUBY_OK", "read-only"), (f"Run it. {c.k}", "Ran it.", "danger-full-access")):
        r = c.go(prompt, extra=("--profile", "ruby", "--ephemeral", "--sandbox", box))
        eq((r.code, r.said), (0, [want]), repr(r))
    assert all(x["grammar_ok"] for x in c.log()) and "MARK-42\n" in c.log()[-1]["prompt"]; b = c.turns()[-1]
    return f"{c.log()[0]['n_prompt']} tokens in the first prompt; tools {[t.get('name', t['type']) for t in b['tools']]}"


def loop(c):
    """a command, its result, a patch, an answer; then the session resumed in a new process"""
    c.config()
    c.say("Looking.\n" + sh("echo MARK-$((40+2)); echo x >> ran.txt"), think="First look.")
    c.say(call("apply_patch", input=PATCH), think="Now edit.")
    c.say("All done.", think="Finish.")
    r = c.go("Do the work. " + c.k)
    eq((r.code, r.said), (0, ["Looking.", "All done."]), repr(r))
    eq((c.dir / "notes/a.txt").read_text(), 'one "two" \\ caf\u00e9\n</b>\n'); eq((c.dir / "ran.txt").read_text(), "x\n", "runs of the command")
    e = c.log()
    eq(len(e), 3, "requests"); assert all(x["grammar_ok"] and x["grammar_end_ok"] for x in e), [x["grammar_refused"] for x in e]
    p = e[2]["prompt"]; at = [p.index(x) for x in ("MARK-42\n", "*** Begin Patch\n*** Add File: notes/a.txt")]
    eq(at, sorted(at)); reused = [x["n_reused"] / x["n_prompt"] for x in e[1:]]
    assert min(reused) > 0.9, f"reused {reused}"
    c.say("I wrote a file.")
    r = c.go("What did you do?", resume=True)
    eq((r.code, r.said), (0, ["I wrote a file."]), repr(r))
    p = c.log()[-1]["prompt"]; assert p.index("MARK-42\n") < p.index("All done.") < p.index("What did you do?")
    return f"{reused[1]:.0%} of the third prompt reused"


def parallel_calls(c):
    c.config()
    c.say("\n".join(sh(f"echo {n} >> {n}.txt; echo OUT-{n}") for n in ("one", "two", "three")))
    c.say("Three.")
    r = c.go("Run three. " + c.k)
    eq((r.code, r.said), (0, ["Three."]), repr(r))
    eq([(c.dir / f"{n}.txt").read_text() for n in ("one", "two", "three")], ["one\n", "two\n", "three\n"], "each ran once")
    p = c.log()[1]["prompt"]; at = [p.rindex("OUT-" + n) for n in ("one", "two", "three")]; eq(at, sorted(at), "results in order")


def stopped(c, sig, script, state):
    c.config(); c.say("word " * 60, think="hm", **script)
    p = c.start("Talk. " + c.k)
    try:
        c.s.engine.wait(c.k, state, timeout=20); p.send_signal(sig)
        t = time.time(); c.s.engine.wait(c.k, "cancelled", timeout=4); t = time.time() - t
        p.wait(10)
    finally:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGKILL); p.wait()
    c.say("Back.")
    r = c.go("Go on.", resume=True) if sig == signal.SIGINT else c.go("Again. " + c.k)
    eq(r.said[-1:], ["Back."], repr(r))
    return f"noticed after {t:.1f} s"


def ctrl_c_in_the_text(c):
    return stopped(c, signal.SIGINT, {"hold_after": 20}, "held")


def ctrl_c_in_the_prompt(c):
    return stopped(c, signal.SIGINT, {"hold_prefill": True}, "prefill-held")


def killed(c):
    return stopped(c, signal.SIGKILL, {"hold_after": 20}, "held")


def runs(c):
    f = c.dir / "ran.txt"
    return len(f.read_text().splitlines()) if f.exists() else 0


def broken_second_call(c):
    """B-1: one whole call, then one that breaks off. The whole one may run once, never again"""
    c.config(); c.say(sh("echo x >> ran.txt") + "\n" + sh("echo never >> never.txt")[:-40], times=1); c.say("Went on.", times=5)
    r = c.go("Work. " + c.k)
    assert not (c.dir / "never.txt").exists(); n = runs(c)
    assert n <= 1, f"the command ran {n} times: {r!r}"
    eq(r.said[-1:], ["Went on."], repr(r))
    return f"the whole call ran {n} time(s), {len(c.log())} requests"


def broken_every_time(c):
    """the same reply on every try: how often does the whole call run?"""
    c.config(); c.say(sh("echo x >> ran.txt") + "\n" + sh("echo never >> never.txt")[:-40], times=3); c.say("Went on.", times=5)
    r = c.go("Work. " + c.k); n, q = runs(c), len(c.log())
    assert not (c.dir / "never.txt").exists()
    results = c.log()[-1]["prompt"].count("Process exited with code 0")
    assert n == results, f"it ran {n} times, the model was shown {results} results: {r!r}"
    return f"ran {n} times over {q} requests, each with its result shown to the model"


def failure_after_a_call(c):
    """B-1: the engine fails while it writes a second call, long after the first one was whole and sent"""
    c.config(); c.say(sh("echo x >> ran.txt") + "\n" + sh("echo " + "word " * 200), fail="scripted failure", fail_after=120, delay_ms=5, times=1); c.say("Went on.", times=5)
    r = c.go("Work. " + c.k); n = runs(c)
    e = c.log()[0]; eq((e["text"].count("</tool_call>"), e["state"]), (1, "error"), "the fixture")
    assert n <= 1, f"the command ran {n} times: {r!r}"
    eq(r.said[-1:], ["Went on."], repr(r))
    shown = c.log()[-1]["prompt"].count("Process exited with code 0"); eq(shown, n, "results shown to the model against runs of the command")
    return f"the call ran {n} time(s), {len(c.log())} requests"


def failure_then_recovery(c):
    c.config(); c.say("one two three four", fail="scripted failure", fail_after=2, times=1); c.say("Recovered.")
    r = c.go("Talk. " + c.k)
    eq((r.code, r.said[-1:]), (0, ["Recovered."]), repr(r)); eq(len(c.log()), 2, "requests")


def patch_with_a_blank_line(c):
    """X-2: Codex's own tool takes a patch with a blank line after its end"""
    c.config(); c.say(call("apply_patch", input=PATCH + "\n\n"), times=1); c.say("Patched.", times=5)
    r = c.go("Patch. " + c.k)
    eq(r.said[-1:], ["Patched."], repr(r)); eq(len(c.log()), 2, "requests"); assert (c.dir / "notes/a.txt").exists()


def patch_that_does_not_apply(c):
    c.config(); c.say(call("apply_patch", input="*** Begin Patch\n*** Update File: nope.txt\n@@\n-a\n+b\n*** End Patch")); c.say("Sorry.")
    r = c.go("Patch. " + c.k)
    eq((r.code, r.said[-1:]), (0, ["Sorry."]), repr(r)); eq(len(c.log()), 2, "requests")
    assert "nope.txt" in c.log()[1]["prompt"].split("*** End Patch")[-1], "the tool's error is not in the prompt"


def developer_message_later(c):
    """X-1: the sandbox mode changes between two turns, so Codex adds a developer message to the thread; and a third turn"""
    c.config(); c.say("One."); c.say("Two."); c.say("Three.")
    a = c.go("First. " + c.k, extra=("--sandbox", "read-only")); b = c.go("Second.", resume=True); d = c.go("Third.", resume=True)
    eq((a.said, b.said, d.said), (["One."], ["Two."], ["Three."]), f"{a!r} {b!r} {d!r}")
    roles = [i.get("role") for i in c.turns()[-1]["input"]]
    late = "developer" in roles[roles.index("assistant"):]
    p = c.log()[-1]["prompt"]; eq([p.count(x) for x in ("First. ", "Second.", "Third.")], [1, 1, 1])
    assert late or c.ws, f"no late developer message was sent: {roles}"
    return "a developer message came after the first reply" if late else "roles " + " ".join(map(str, roles))


def codex_compacts(c):
    """Codex's own compaction: near its limit it asks for a summary and goes on from that"""
    c.config(limit=14000)
    c.say(sh("for i in $(seq 1 1500); do echo line $i of the long file; done")); c.say("SUMMARY-OF-WORK."); 
    r = c.s.engine.say("SUMMARY-OF-WORK", "Finished.", times=5)
    r = c.go("Read it. " + c.k, timeout=60)
    e = c.log() + [x for x in c.s.engine.log("SUMMARY-OF-WORK") if c.k not in x["prompt"]]
    eq((r.code, r.said[-1:]), (0, ["Finished."]), repr(r)); last = max(e, key=lambda x: x["id"])
    assert "SUMMARY-OF-WORK" in last["prompt"] and "line 700 of" not in last["prompt"], f"not compacted: {[x['n_prompt'] for x in e]}"
    paths = {k for k, _, _ in c.rec.requests()}
    return f"prompts {[x['n_prompt'] for x in sorted(e, key=lambda x: x['id'])]}, server compaction {'used' if any('compact' in p for p in paths) else 'not asked for'}"


def codex_context_management(c):
    """Codex's own switch for compaction by the server (under development in 0.180)"""
    c.config(limit=14000)
    c.say(sh("for i in $(seq 1 1500); do echo line $i of the long file; done")); c.say("Finished.", times=5); c.s.engine.say("Finished.", "Finished.", times=5)
    r = c.go("Read it. " + c.k, extra=("--enable", "context_management"), timeout=60)
    eq((r.code, r.said[-1:]), (0, ["Finished."]), repr(r))
    asked = [b.get("context_management") for b in c.turns() if b.get("context_management")]
    return f"it sent {asked[0]}" if asked else f"no request asked for it; paths {sorted({k for k, _, _ in c.rec.requests()})}"


def silent_prompt(c):
    """W-1: a prompt read for longer than Codex's idle limit; the server's keep-alives must hold the line"""
    c.config(idle=2000); c.say("Finally.", prefill_ms=5000)
    r = c.go("Wait. " + c.k)
    eq((r.code, r.said), (0, ["Finally."]), repr(r)); eq(len(c.log()), 1, "requests: Codex gave up and asked again")


def answer_schema(c):
    c.config(); f = c.dir / "s.json"
    f.write_text(json.dumps({"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"], "additionalProperties": False}))
    c.say('{"n": 4}')
    r = c.go("Answer. " + c.k, extra=("--output-schema", str(f)))
    eq((r.code, r.said), (0, ['{"n": 4}']), repr(r)); assert c.log()[0]["grammar_ok"] and c.log()[0]["grammar_end_ok"], c.log()[0]["grammar_refused"]


def wrong_key(c):
    c.config(key="WRONG_KEY")
    r = c.go("Hello. " + c.k)
    assert r.code != 0 and "401" in (r.failed or ""), repr(r); eq(c.log(), [])


def context_too_long(c):
    """the server refuses a prompt over its context: Codex must stop with that error, not try again for ever"""
    c.config(limit=10**9); c.say("never")
    r = c.go("Long. " + c.k + " word" * 70000)
    eq(c.log(), []); assert r.code != 0 and "context" in (r.failed or "").lower(), repr(r)
    return (r.failed or "")[:120]


def two_at_once(c):
    c.config(); d = Codex(c.s, c.group, c.ws, c.k.split("-")[-1] + "-other"); d.config()
    for x, n in ((c, "ALICE"), (d, "BOB")):
        x.s.engine.say(x.k + ".", sh(f"echo {n}-OUT"), delay_ms=3); x.s.engine.say(x.k + ".", f"{n} is done.", delay_ms=3)
    out = {}
    ts = [threading.Thread(target=lambda x=x, n=n: out.__setitem__(n, x.go("Work. " + x.k + "."))) for x, n in ((c, "ALICE"), (d, "BOB"))]
    [t.start() for t in ts]; [t.join() for t in ts]
    eq((out["ALICE"].said, out["BOB"].said), (["ALICE is done."], ["BOB is done."]), repr(out))
    for x, own, other in ((c, "ALICE", "BOB"), (d, "BOB", "ALICE")):
        p = x.s.engine.log(x.k + ".")[-1]["prompt"]; assert own + "-OUT\n" in p and other not in p, "the other session is in the prompt"


def what_codex_asks_for(c):
    """the fields of its requests, for the notes"""
    c.config(); c.say(sh("true")); c.say("Done.")
    r = c.go("Go. " + c.k); eq((r.code, r.said), (0, ["Done."]), repr(r))
    b = c.turns()[-1]
    return json.dumps({k: (v if k in ("store", "parallel_tool_calls", "previous_response_id", "include", "reasoning", "tool_choice", "generate", "type", "stream") else type(v).__name__) for k, v in b.items()}) + \
        f"; tools {[(t['type'], t.get('name')) for t in b.get('tools', [])]}; {len(b['input'])} input items in the last turn"


def over_the_socket(s):
    """which checks really used the WebSocket, and which were turned to HTTP"""
    kinds = {k: [x[0] for x in rec.requests()] for k, rec in s.recorders.items()}
    http = [k for k, v in kinds.items() if any(x.startswith("POST") for x in v) and k not in ("wrong-key", "broken-every-time")]   # refused; Codex itself turns to HTTP after its retries
    assert not http, f"went over HTTP: { {k: kinds[k] for k in http} }"
    return f"{len(kinds)} sessions, {sum(v.count('ws') for v in kinds.values())} messages"


def six_sockets(c):
    """the server takes four at once: the others go on over HTTP, and everybody gets an answer"""
    cs = [Codex(c.s, c.group, c.ws, f"six-{i}") for i in range(6)]; out = {}
    for x in cs:
        x.config(); x.s.engine.say(x.k, "Mine is " + x.k, delay_ms=120)
    ts = [threading.Thread(target=lambda x=x: out.__setitem__(x.k, x.go("Hi. " + x.k).said)) for x in cs]
    [t.start() for t in ts]; [t.join() for t in ts]
    eq(out, {x.k: ["Mine is " + x.k] for x in cs}); kinds = [k for x in cs for k, _, _ in x.rec.requests()]
    for x in cs:
        del x.s.recorders[x.rec_key]
    assert "ws" in kinds, kinds
    return f"{kinds.count('upgrade 101')} sockets, {kinds.count('upgrade 426')} refused, {sum(k.startswith('POST') for k in kinds)} over HTTP"


CORE = [plain, loop, parallel_calls, ctrl_c_in_the_text, ctrl_c_in_the_prompt, killed, broken_second_call, broken_every_time, failure_after_a_call, failure_then_recovery,
        patch_with_a_blank_line, patch_that_does_not_apply, developer_message_later, codex_compacts, codex_context_management, silent_prompt, answer_schema, two_at_once, what_codex_asks_for]
GROUPS = [     # name, the server's switches, WebSocket in Codex, checks
    ("http", {}, False, CORE + [without_a_catalog, documented_profile, wrong_key, context_too_long]),
    ("http-all-features", SWITCHES, False, CORE),
    ("ws-all-features", SWITCHES, True, CORE + [wrong_key, context_too_long]),
    ("ws-refused", {}, True, [plain, loop, failure_after_a_call, silent_prompt]),   # the server has it off: Codex must go on over HTTP
]


def main(run, model=None):
    """run(name, f, *args) reports a check"""
    from concurrent.futures import ThreadPoolExecutor
    late = Path("/m4/Qwen3.5-4B-IQ4_XS.gguf")   # a template that refuses a system message after the first
    groups = [(n, e, w, c, None) for n, e, w, c in GROUPS]
    if late.is_file():
        groups.append(("http-late-system-refused", {}, False, [loop, developer_message_later], str(late)))
    for group, env, ws, checks, gguf in groups:
        with Server(ctx=65536, env=env, model=gguf) as s, ThreadPoolExecutor(2 if ws and env else 6) as ex:   # a server takes four sockets
            one = lambda f: run(f"codex.{group}.{f.__name__.replace('_', '-')}", lambda: f(Codex(s, group, ws, f.__name__.replace("_", "-"))))
            alone = [f for f in checks if f is loop]   # it measures reuse: another chat with the same start may take its slot
            list(map(one, alone)); list(ex.map(one, [f for f in checks if f not in alone]))
            if ws and env:
                run(f"codex.{group}.over-the-socket", lambda: over_the_socket(s))
                run(f"codex.{group}.six-sockets", lambda: six_sockets(Codex(s, group, ws, "six")))
            run(f"codex.{group}.server-alive", lambda: eq((s.p.poll(), [r["state"] for r in s.engine.log() if r["state"] not in ("done", "cancelled", "error")]), (None, [])))
