"""The CPU test server for tests: start it, script the engine, talk to it in each API. Standard library only."""
import http.client, json, os, re, secrets, signal, socket, subprocess, sys, tempfile, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = [os.environ.get("TESTBED_MODEL", ""),   # only the header is read: vocabulary, chat template, sizes
          "/mnt/models/qwen4/models/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf",
          str(Path.home() / "LLMs/dust9b/Qwen3.5-4B-IQ4_XS.gguf")]


# the opt-in features of the API branches; a server without one of them ignores its switch
SWITCHES = {"G9_RESPONSES_STATE": "1", "G9_RESPONSES_COMPACT": "1", "G9_RESPONSES_WS": "1", "G9_STRICT_TOOLS": "1", "G9_TOOL_BATCH": "1"}


PORTS = []   # held until this process ends


def free_port():
    """a port no other test takes: a server can share a port that is in use, so a test could talk to another test's server"""
    while True:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        hold = socket.socket(socket.AF_UNIX)
        try:
            hold.bind(f"\0ruby-testbed-port-{port}")
        except OSError:
            hold.close()
            continue
        PORTS.append(hold)
        return port


class Server:
    """one g9-testbed process on loopback, with an API key; .engine scripts it"""

    def __init__(self, binary=None, model=None, slots=8, ctx=16384, env=None, args=(), key=True, log=None):
        self.binary = str(binary or os.environ.get("TESTBED_BIN") or ROOT / "build-testbed/g9-testbed")
        self.model = model or next((m for m in MODELS if m and Path(m).is_file()), None)
        if not self.model:
            raise SystemExit("no model file: set TESTBED_MODEL to a GGUF (only its header is read)")
        self.key = secrets.token_hex(24) if key else ""
        self.port, self.cport = free_port(), free_port()
        self.dir = tempfile.TemporaryDirectory(prefix="g9-testbed-")
        self.log_path = Path(log or Path(self.dir.name) / "server.log")
        argv = [self.binary, self.model, "--control-port", str(self.cport), "--host", "127.0.0.1", "--port", str(self.port),
                "--slots", str(slots), "--ctx", str(ctx), "--mtp", "0", "--alias", "ruby-testbed", *args]
        if key:
            kf = Path(self.dir.name) / "key"
            kf.write_text(self.key)
            kf.chmod(0o600)
            argv += ["--api-key-file", str(kf)]
        # nothing from the caller's G9_ settings; pings every second so that a keep-alive can be seen
        e = {k: v for k, v in os.environ.items() if not k.startswith(("G9_", "RUBY_"))}
        e.update({"G9_SSE_PING": "1"}, **(env or {}))
        self.slots, self.ctx = slots, ctx
        self.logf = open(self.log_path, "wb")
        t0 = time.time()
        self.p = subprocess.Popen(argv, env=e, stdout=self.logf, stderr=subprocess.STDOUT, start_new_session=True)
        while True:
            if self.p.poll() is not None:
                raise SystemExit(f"the test server stopped at start (code {self.p.returncode}):\n" + self.log()[-3000:])
            try:
                if self.raw("GET", "/health")[0] == 200:
                    break
            except OSError:
                pass
            if time.time() - t0 > 60:
                self.stop()
                raise SystemExit("the test server did not answer within 60 s:\n" + self.log()[-3000:])
            time.sleep(0.02)
        self.start_s = time.time() - t0
        self.engine = Engine(self.cport)

    def log(self):
        return self.log_path.read_text("utf-8", "replace")

    def stop(self):
        if self.p.poll() is None:
            self.p.send_signal(signal.SIGTERM)
            try:
                self.p.wait(5)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()
        self.logf.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.stop()

    # ---- HTTP
    def headers(self, extra=None):
        h = {"Content-Type": "application/json"}
        if self.key:
            h["Authorization"] = "Bearer " + self.key
        h.update(extra or {})
        return {k: v for k, v in h.items() if v is not None}

    def raw(self, method, path, body=None, headers=None, timeout=30):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            c.request(method, path, body if body is None or isinstance(body, (bytes, str)) else json.dumps(body), self.headers(headers))
            r = c.getresponse()
            return r.status, r.getheader("Content-Type", ""), r.read()
        finally:
            c.close()

    def post(self, path, body, status=200, headers=None):
        st, _, d = self.raw("POST", path, body, headers)
        assert st == status, f"{path}: HTTP {st}, expected {status}: {d[:300]!r}"
        return json.loads(d)

    def get(self, path, status=200, headers=None):
        st, _, d = self.raw("GET", path, None, headers)
        assert st == status, f"{path}: HTTP {st}, expected {status}: {d[:300]!r}"
        return json.loads(d)

    def open(self, path, body, headers=None, timeout=30):
        """a streamed request left open: .frames() reads it, .drop() leaves it"""
        return Stream(self, path, body, headers, timeout)

    def stream(self, path, body, headers=None):
        with self.open(path, dict(body, stream=True), headers) as s:
            return list(s.frames())


class Stream:
    def __init__(self, srv, path, body, headers, timeout):
        self.c = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=timeout)
        self.c.connect()
        self.sock = self.c.sock
        self.c.request("POST", path, json.dumps(body), srv.headers(headers))
        self.r = None

    def start(self):
        if self.r is None:
            self.r = self.c.getresponse()
        return self.r

    def frames(self):
        """(event name or None, object) for SSE, "[DONE]" and "ping" as strings; plain objects for NDJSON"""
        r = self.start()
        kind = r.getheader("Content-Type", "")
        assert r.status == 200, f"HTTP {r.status}: {r.read()[:300]!r}"
        ev = None
        for line in r:
            line = line.rstrip(b"\r\n")
            if "ndjson" in kind:
                if line:
                    yield None, json.loads(line)
            elif line.startswith(b"event: "):
                ev = line[7:].decode()
            elif line.startswith(b"data: "):
                d = line[6:]
                yield ev, "[DONE]" if d == b"[DONE]" else json.loads(d)
                ev = None
            elif line.startswith(b":"):
                yield None, "ping"
            else:
                assert not line, f"not an SSE line: {line!r}"

    def drop(self):
        """leave as a killed client does: the socket goes, whatever is unread"""
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()
        self.c.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.c.close()


class Engine:
    """the control port: what the scripted engine says, and what it was asked"""

    def __init__(self, port):
        self.port = port

    def _call(self, method, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            c.request(method, path, None if body is None else json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            d = r.read()
            if r.status != 200:
                raise AssertionError(f"control {path}: {d!r}")
            return json.loads(d)
        finally:
            c.close()

    def say(self, match, text="", **kw):
        return self._call("POST", "/script", dict(kw, match=match, text=text))["id"]

    def release(self, sid):
        self._call("POST", "/release", {"id": sid})

    def reset(self):
        self._call("POST", "/reset", {})

    def log(self, key=None):
        return [r for r in self._call("GET", "/log") if key is None or key in r["prompt"]]

    def wait(self, key, *states, n=1, timeout=5.0):
        """the n-th request whose prompt holds key, once it is in one of these states"""
        t0 = time.time()
        while True:
            rs = self.log(key)
            if len(rs) >= n and (not states or rs[n - 1]["state"] in states):
                return rs[n - 1]
            if time.time() - t0 > timeout:
                raise AssertionError(f"request {n} for {key!r} did not reach {'/'.join(states)} in {timeout} s: {[r['state'] for r in rs]}")
            time.sleep(0.005)


# ---- what the model would write (Qwen 3.5 / 3.8 / 4)
def call(name, **args):
    body = "".join(f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v)}\n</parameter>\n" for k, v in args.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


MARKUP = re.compile(r"</?think>|</?tool_call>|</?function|</?parameter|<\|im_")
