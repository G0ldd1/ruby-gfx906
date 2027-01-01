"""CPU only: a GET or HEAD with a body must get one answer. The router doesn't read that body; if the connection stayed open, its bytes
would be taken for the next request (HTTP request smuggling)."""
import os
from pathlib import Path
import socket
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ruby
from ruby_router import Handler, Router, Server

HIDDEN = b"GET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n"
FRAMES = {"length": b"Content-Length: %d\r\n\r\n%s" % (len(HIDDEN), HIDDEN),
          "chunked": b"Transfer-Encoding: chunked\r\n\r\n%x\r\n%s\r\n0\r\n\r\n" % (len(HIDDEN), HIDDEN),
          "short chunked": b"Transfer-Encoding: chunked\r\n\r\n" + HIDDEN}
PATHS = ("/health", "/v1/models", "/ruby/status", "/v1beta/models", "/no/such/path")


class RouterGetBody(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        models = {"m": {"file": "m.gguf", "ctx": 1024, "vram": {"weights_gb": 1, "buffers_gb": 0, "kv_kib": 0}}}
        router = Router({"models": models}, directory, [{"index": 0, "label": "card", "vram": 16 * ruby.GB}], "x", directory)
        router.get = lambda *_, **__: None
        handler = type("H", (Handler,), {"router": router, "log_message": lambda *_: None})
        self.server = Server(("127.0.0.1", 0), handler)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def answers(self, data):
        with socket.create_connection(self.server.server_address, 5) as s:
            s.sendall(data)
            s.settimeout(0.7)
            got = b""
            try:
                while part := s.recv(65536):
                    got += part
            except (TimeoutError, ConnectionResetError):
                pass
        return got.count(b"HTTP/1.1 ")

    def test_body_is_never_a_second_request(self):
        for method in (b"GET", b"HEAD"):
            for path in PATHS:
                for name, frame in FRAMES.items():
                    with self.subTest(method=method, path=path, frame=name):
                        self.assertEqual(self.answers(b"%s %s HTTP/1.1\r\nHost: x\r\n%s" % (method, path.encode(), frame)), 1)

    def test_requests_without_a_body_share_a_connection(self):
        for head in (b"", b"Content-Length: 0\r\n"):
            one = b"GET /health HTTP/1.1\r\nHost: x\r\n" + head + b"\r\n"
            self.assertEqual(self.answers(one * 3), 3)


if __name__ == "__main__":
    unittest.main()
