"""The built-in web UI and its /api/status feed, without a GPU.

What has to hold:

* GET / serves the single-page UI as HTML (not JSON), GET /api/status serves
  one JSON document with the KV / memory / prefix-cache fields the dashboard
  reads;
* the prefix-cache numbers in /metrics come from the backend's DONE frame
  (abi >= 4: reused + computed rows), and absent fields from an older backend
  stay out instead of turning into zeros;
* /api/status must not block behind a generation: while the backend lock is
  held, stats returns the last snapshot marked stale (or null if none yet);
* a disconnected streaming client does not leak an in-flight backend round:
  the server issues STOP and drains to DONE so the next request is clean.

Run: python llm/server/tests/test_web_ui.py
"""
import base64
import http.client
import io
import json
import os
import socket
import sys
import threading
import time
from http.server import ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, os.pardir))
import anthropic_server as m  # noqa: E402

fails = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + ("" if cond else "  " + str(detail)))
    if not cond:
        fails.append(name)


class FakeProc:
    def poll(self):
        return None


class FakeBackend:
    """Enough of Backend for the handler: stats + a streaming generate."""

    mem_gb = 12.0
    resident = True
    abi = 4

    def __init__(self, max_kv=4096, prefix=(900, 100), slow=False):
        self.max_kv = max_kv
        self.prefix = prefix
        self.slow = slow
        self.proc = FakeProc()
        self.busy = False
        self.stop_calls = []
        self.lock = threading.Lock()
        self._snap = {
            "max_kv": max_kv, "kv_rows": 1234, "kv_row_bytes": 229376,
            "kv_total_bytes": max_kv * 229376, "kv_used_bytes": 1234 * 229376,
            "kv_kind": "float16", "kv_layers": 28, "nkv": 8, "hd": 128,
            "ring": False, "linear_state": False, "linear_pairs": 0,
            "artifact_bytes": 3472350096, "page_calls": 0, "page_bytes": 0,
            "paged_bands": 0, "paged_arena_bytes": 0, "has_budget": True,
            "device_heap_bytes": 24 * 2**30, "device_budget_bytes": 16 * 2**30,
            "device_usage_bytes": 8 * 2**30, "kv_file_rows": 100,
            "last_reused": 900, "last_computed": 100, "vocab": 151936,
            "device_name": "Fake GPU",
        }

    def count(self, msgs, rid="0"):
        return sum(len(t) for _, t in msgs) // 4 + 8

    def stats(self, rid="stats"):
        if not self.lock.acquire(blocking=False):
            return {**self._snap, "stale": True}
        try:
            return {**self._snap, "stale": False}
        finally:
            self.lock.release()

    def generate(self, msgs, max_new, rid="0", sample=None):
        yield ("tokens_in", 12)
        yield ("delta", "<think>let me think</think>")
        yield ("delta", "Hello")
        yield ("delta", " world")
        extra = None if self.prefix is None else {
            "prefix_reused": self.prefix[0], "prefix_computed": self.prefix[1]}
        yield ("done", "stop", 3, extra)

    def stop(self, rid="0"):
        self.stop_calls.append(rid)

    def evict(self):
        pass


def serve(llm, **attrs):
    class H(m.Handler):
        pass
    H.backend, H.metrics, H.manager = llm, m.Metrics(), None
    H.log_message = lambda self, *a: None
    for k, v in attrs.items():
        setattr(H, k, v)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def get(srv, path):
    c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=10)
    c.request("GET", path)
    r = c.getresponse()
    return r.status, r.getheader("Content-Type"), r.read().decode()


def post(srv, path, body, timeout=10):
    c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=timeout)
    c.request("POST", path, json.dumps(body), {"content-type": "application/json"})
    r = c.getresponse()
    return r.status, r.read().decode()


REQ = {"model": "x", "max_tokens": 64,
       "messages": [{"role": "user", "content": "hi"}]}


def test_page_and_status():
    llm = FakeBackend()
    srv = serve(llm, default_model="vkop-test", max_output=512, sampling={},
                image_model=None, video=None)
    code, ctype, html = get(srv, "/")
    check("GET / is html", code == 200 and "text/html" in (ctype or "")
          and "<html" in html.lower(), (code, ctype))
    check("page talks to /v1/messages and /api/status",
          "/v1/messages" in html and "/api/status" in html)
    check("page has a chat composer and dashboard charts",
          'id="prompt"' in html and 'id="messages"' in html
          and 'id="chart-ttft"' in html and 'id="tiles"' in html)
    check("page renders assistant replies as markdown",
          "renderMarkdown" in html and "mdInline" in html
          and "code-block" in html and "mdParseList" in html)

    code, ctype, body = get(srv, "/api/status?limit=5")
    st = json.loads(body)
    check("GET /api/status is json", code == 200 and "json" in (ctype or ""))
    check("status carries backend stats", st["backend"]["stats"]["kv_rows"] == 1234
          and st["backend"]["stats"]["max_kv"] == 4096, st["backend"])
    check("status carries model limits", st["model"]["id"] == "vkop-test"
          and st["model"]["max_kv"] == 4096, st["model"])
    check("status has the metrics block", "all" in st["metrics"], sorted(st))
    check("status lists the LLM in models",
          st["models"]["llm"]["id"] == "vkop-test", st["models"])
    check("status has memory system block",
          st["memory"]["system"]["total_bytes"] > 0, st["memory"])

    # HEAD works for both UI paths.
    for path in ("/", "/api/status"):
        c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=10)
        c.request("HEAD", path)
        r = c.getresponse()
        r.read()
        check("HEAD " + path + " -> 200", r.status == 200, r.status)
    srv.shutdown()


def test_prefix_metrics_recorded_and_aggregated():
    llm = FakeBackend(prefix=(900, 100))
    srv = serve(llm, default_model="vkop-test", max_output=512, sampling={})
    code, _ = post(srv, "/v1/messages", REQ)
    check("reply ok", code == 200)
    # Second round: a full hit.
    llm.prefix = (1000, 0)
    post(srv, "/v1/messages", REQ)
    st = json.loads(get(srv, "/api/status")[2])
    allm = st["metrics"]["all"]
    check("rows recorded reused/computed",
          allm["prefix_reused"] == 1900 and allm["prefix_computed"] == 100, allm)
    check("hits count rounds with reused > 0", allm["prefix_hits"] == 2, allm)
    check("weighted hit rate = reused / (reused + computed)",
          abs(allm["prefix_hit_rate"] - 0.95) < 1e-9, allm["prefix_hit_rate"])
    row = st["metrics"]["requests"][0]
    check("per-request row exposes prefix fields",
          row["prefix_reused"] == 1000 and row["prefix_computed"] == 0
          and row["prefix_hit_rate"] == 1.0, row)
    srv.shutdown()


def test_old_backend_has_no_prefix_fields():
    llm = FakeBackend(prefix=None)
    srv = serve(llm, default_model="vkop-test", max_output=512, sampling={})
    post(srv, "/v1/messages", REQ)
    st = json.loads(get(srv, "/api/status")[2])
    row = st["metrics"]["requests"][0]
    check("old backend row omits prefix fields", "prefix_reused" not in row, row)
    check("aggregate says 0 reported",
          st["metrics"]["all"]["prefix_reported"] == 0
          and st["metrics"]["all"]["prefix_hit_rate"] is None,
          st["metrics"]["all"])
    srv.shutdown()


def test_stats_never_blocks_behind_a_generation():
    """A dashboard poll while a round holds the backend lock returns the last
    snapshot flagged stale, or null when none was ever taken."""
    be = m.Backend.__new__(m.Backend)
    be.abi = 4
    be._lock = threading.Lock()
    be._stats_cache = None
    be.proc = FakeProc()
    with be._lock:
        check("no snapshot while locked -> None", be.stats() is None)
    be._stats_cache = {"max_kv": 4096, "kv_rows": 10}
    with be._lock:
        got = be.stats()
    check("locked -> cached snapshot flagged stale",
          got is not None and got["stale"] is True
          and got["kv_rows"] == 10, got)
    be.abi = 3
    check("abi < 4 has no STATS command", be.stats() is None)


def test_disconnect_drains_the_round():
    """A streamed client that hangs up mid-reply: the server asks the backend
    to stop and keeps consuming until DONE, so the next request is clean."""
    class SlowBackend(FakeBackend):
        def __init__(self, **k):
            super().__init__(**k)
            self.rounds = 0

        def generate(self, msgs, max_new, rid="0", sample=None):
            self.rounds += 1
            yield ("tokens_in", 12)
            for i in range(100):
                if rid in self.stop_calls:
                    break
                yield ("delta", "tok%d " % i)
                time.sleep(0.005)
            yield ("done", "stop", 3,
                   {"prefix_reused": 1, "prefix_computed": 1})

    llm = SlowBackend()
    srv = serve(llm, default_model="vkop-test", max_output=512, sampling={})
    s = socket.create_connection(("127.0.0.1", srv.server_address[1]))
    raw = json.dumps(dict(REQ, stream=True)).encode()
    s.sendall(b"POST /v1/messages HTTP/1.1\r\nHost: x\r\n"
              b"Content-Type: application/json\r\n"
              b"Content-Length: %d\r\n\r\n%s" % (len(raw), raw))
    time.sleep(0.15)
    s.close()
    time.sleep(0.4)
    code, body = post(srv, "/v1/messages", REQ)
    check("next request still succeeds", code == 200 and "tok" in body,
          (code, body[:120]))
    check("disconnected round issued a STOP",
          len(llm.stop_calls) >= 1, llm.stop_calls)
    check("both rounds ran", llm.rounds == 2, llm.rounds)
    srv.shutdown()


def test_done_frame_parsing():
    """Backend.generate accepts both the abi-3 DONE (3 fields) and abi-4."""
    class PipeBackend(FakeBackend):
        pass

    def run(done_line):
        be = PipeBackend()
        be.abi = 4
        be.lock = threading.Lock()
        be._lock = threading.Lock()
        be._evicted = False
        be.proc = FakeProc()
        be.env = None
        lines = ["TOKENS_IN 0 5", "DELTA 0 " + base64.b64encode(b"hi").decode(),
                 done_line]
        buf = io.StringIO("\n".join(lines) + "\n")
        be._send = lambda line: None
        be._write_msgs = lambda send, msgs: None
        be._ensure_alive = lambda: None
        be._recv = lambda: buf.readline().rstrip("\n")
        return list(m.Backend.generate(be, [("user", "x")], 4))

    frames = run("DONE 0 stop 3 900 100")
    check("abi-4 DONE carries reused/computed",
          frames[-1][0] == "done" and frames[-1][3] == {
              "prefix_reused": 900, "prefix_computed": 100}, frames[-1])
    frames = run("DONE 0 length 3")
    check("abi-3 DONE has extra None",
          frames[-1][0] == "done" and frames[-1][1] == "length"
          and len(frames[-1]) == 4 and frames[-1][3] is None, frames[-1])


for fn in (test_page_and_status, test_prefix_metrics_recorded_and_aggregated,
           test_old_backend_has_no_prefix_fields,
           test_stats_never_blocks_behind_a_generation,
           test_disconnect_drains_the_round, test_done_frame_parsing):
    fn()

print(f"\n{len(fails)} failure(s)")
sys.exit(1 if fails else 0)
