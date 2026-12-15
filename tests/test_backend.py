import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from conftest import FakeTransport, ScriptedGenerate, ndjson

from llmlens.backend import (BackendError, BackendUnreachable, ModelNotFound, OllamaClient,
                             normalize_host)


def client(t: FakeTransport) -> OllamaClient:
    return OllamaClient("http://x:1", timeout_s=60, transport=t, clock=t.clock)


def test_normalize_host():
    assert normalize_host(None) == "http://127.0.0.1:11434"
    assert normalize_host("0.0.0.0") == "http://127.0.0.1:11434"
    assert normalize_host("127.0.0.1:9999") == "http://127.0.0.1:9999"
    assert normalize_host("http://box.local") == "http://box.local:11434"


def test_generate_measures_ttft_and_collects_stats():
    t = FakeTransport()
    t.generate_handler = lambda body: ScriptedGenerate(
        chunks=["a", "b", "c"], ttft_s=0.25, per_token_s=0.1,
        final={"prompt_eval_count": 300, "prompt_eval_duration": 150_000_000,
               "eval_count": 3, "eval_duration": 200_000_000, "load_duration": 5_000_000,
               "total_duration": 400_000_000, "prompt_eval_cached_count": 7})
    seen = []
    r = client(t).generate("m", "p", {"num_ctx": 512}, on_first_token=lambda: seen.append(1))
    assert r.ttft_ms == pytest.approx(250.0)
    assert r.last_token_t - r.first_token_t == pytest.approx(0.2)
    assert r.response_text == "abc" and r.n_chunks == 3
    assert r.prompt_eval_count == 300 and r.eval_count == 3
    assert r.prompt_eval_cached_count == 7 and r.done_reason == "length"
    assert seen == [1]
    body = t.requests[-1][2]
    assert body["stream"] is True and body["options"] == {"num_ctx": 512}


def test_empty_response_chunks_do_not_count_as_first_token():
    t = FakeTransport()
    t.generate_handler = lambda body: ScriptedGenerate(raw_lines=ndjson(
        {"response": "", "done": False}, {"response": "x", "done": False},
        {"response": "", "done": True, "eval_count": 1}))
    r = client(t).generate("m", "p", {})
    assert r.n_chunks == 1 and r.ttft_ms == 0.0


@pytest.mark.parametrize("lines, msg", [
    (ndjson({"error": "CUDA out of memory"}), "CUDA out of memory"),
    ([b"{not json\n"], "malformed"),
    (ndjson({"response": "a", "done": False}), "before the final"),
    ([b"[1, 2]\n"], "unexpected"),
])
def test_stream_errors_raise_backend_error(lines, msg):
    t = FakeTransport()
    t.generate_handler = lambda body: ScriptedGenerate(raw_lines=lines)
    with pytest.raises(BackendError, match=msg):
        client(t).generate("m", "p", {})


def test_missing_stats_become_none():
    t = FakeTransport()
    t.generate_handler = lambda body: ScriptedGenerate(raw_lines=ndjson({"done": True}))
    r = client(t).generate("m", "p", {})
    assert r.ttft_ms is None and r.eval_count is None and r.prompt_eval_cached_count == 0


def test_show_404_is_model_not_found_and_ps_parsing():
    t = FakeTransport()
    with pytest.raises(ModelNotFound):
        client(t).show("nope")
    t.json_routes[("GET", "/api/ps")] = (200, {"models": [
        {"name": "qwen:latest", "size": 100, "size_vram": 80, "context_length": 4096},
        {"name": "other", "size": 5},
    ]})
    c = client(t)
    ps = c.ps()
    assert ps[0].size_vram == 80 and ps[0].context_length == 4096
    assert ps[1].size_vram is None and ps[1].context_length is None
    assert c.find_loaded("qwen").size == 100          # ':latest' added
    assert c.find_loaded("missing") is None


def test_unreachable_propagates():
    t = FakeTransport()
    t.unreachable = True
    with pytest.raises(BackendUnreachable):
        client(t).version()


# ---- the real http.client transport, against a local throwaway server ----

class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        body = json.dumps({"version": "9.9.9"}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if req.get("model") == "missing":
            body = b'{"error":"model \\"missing\\" not found"}'
            self.send_response(404)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        for line in ndjson({"response": "hi", "done": False},
                           {"response": "", "done": True, "eval_count": 1}):
            self.wfile.write(line)


@pytest.fixture
def server():
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def test_http_transport_end_to_end(server):
    c = OllamaClient(server, timeout_s=5)
    assert c.version() == "9.9.9"
    assert c.generate("m", "p", {}).response_text == "hi"
    with pytest.raises(ModelNotFound, match="not found"):
        c.generate("missing", "p", {})


def test_http_transport_connection_refused():
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    srv.server_close()                    # nothing listens on this port now
    with pytest.raises(BackendUnreachable):
        OllamaClient(f"http://127.0.0.1:{port}", timeout_s=2).version()
