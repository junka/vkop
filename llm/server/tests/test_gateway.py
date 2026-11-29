"""The gateway's HTTP layer end to end, with a fake llm_serve and no GPU.

Covers what the service layer decides on its own:

* the exact tokenizer COUNT is skipped when a byte upper bound already fits
  the window (it is a full tokenizer pass per request otherwise), and still
  runs when the bound does not fit;
* a streamed request queued behind another model's GPU work gets its event
  stream opened and SSE keepalive comments, then the normal reply; a client
  that leaves while queued drops out of the queue;
* /v1/models reports the live limits; server-side sampling defaults apply only
  to parameters the client left out.

Run: python llm/server/tests/test_gateway.py
"""
import http.client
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
from model_manager import ModelManager  # noqa: E402
import video_backend as vb  # noqa: E402

fails = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + ("" if cond else "  " + str(detail)))
    if not cond:
        fails.append(name)


class FakeLLM:
    mem_gb = 1.0
    resident = True

    def __init__(self, max_kv):
        self.max_kv = max_kv
        self.counts = 0
        self.samples = []

    def count(self, msgs, rid="0"):
        self.counts += 1
        return sum(len(t) for _, t in msgs) // 4 + 8

    def generate(self, msgs, max_new, rid="0", sample=None):
        self.samples.append(sample)
        yield ("tokens_in", 12)
        for piece in ("Hello", " world"):
            yield ("delta", piece)
        yield ("done", "stop", 2)

    def stop(self, rid="0"):
        pass

    def evict(self):
        pass


def serve(llm, manager=None, **attrs):
    class H(m.Handler):
        pass
    H.backend, H.metrics, H.manager = llm, m.Metrics(), manager
    H.log_message = lambda self, *a: None
    for k, v in attrs.items():
        setattr(H, k, v)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def post(srv, path, body, timeout=10):
    c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=timeout)
    c.request("POST", path, json.dumps(body), {"content-type": "application/json"})
    r = c.getresponse()
    return r.status, r.read().decode()


def get(srv, path):
    c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=10)
    c.request("GET", path)
    r = c.getresponse()
    return r.status, json.loads(r.read())


REQ = {"model": "x", "max_tokens": 64,
       "messages": [{"role": "user", "content": "What is the capital of France?"}]}


def test_count_skipped_when_bound_fits():
    llm = FakeLLM(max_kv=4096)
    srv = serve(llm)
    code, body = post(srv, "/v1/messages", REQ)
    check("reply ok", code == 200 and json.loads(body)["content"][0]["text"] == "Hello world",
          (code, body))
    check("no COUNT when the byte bound fits the window", llm.counts == 0, llm.counts)
    # A prompt whose byte bound overflows a small window: COUNT must decide.
    llm2 = FakeLLM(max_kv=600)
    srv2 = serve(llm2)
    big = dict(REQ, messages=[{"role": "user", "content": "word " * 100}])
    code, _ = post(srv2, "/v1/messages", big)
    check("COUNT runs when the bound does not fit", code == 200 and llm2.counts >= 1,
          (code, llm2.counts))
    srv.shutdown()
    srv2.shutdown()


def test_upper_bound_is_an_upper_bound():
    # Measured with the real Qwen tokenizer (llm_serve COUNT, 2026-11-29):
    # README text at 2838 / 19058 / 70333 bytes -> 906 / 6429 / 23620 tokens.
    for nbytes, tokens in ((2838, 906), (19058, 6429), (70333, 23620)):
        msgs = [("system", "a" * nbytes), ("user", "hi")]
        check(f"bound >= measured count at {nbytes} B",
              m.token_upper_bound(msgs) >= tokens + 2)
    check("CJK counts bytes, not characters",
          m.token_upper_bound([("user", "中文")]) >= 6)


def test_stream_keepalive_while_queued():
    llm = FakeLLM(max_kv=4096)
    other = FakeLLM(max_kv=0)
    mm = ModelManager(100, log=lambda s: None)
    mm.add("llm", llm)
    mm.add("video", other)
    srv = serve(llm, mm)
    release, holding = threading.Event(), threading.Event()

    def hold():
        with mm.use("video", priority=-1):
            holding.set()
            release.wait()
    t = threading.Thread(target=hold)
    t.start()
    holding.wait()
    # Shrink the tick so the test does not wait 5 s.
    orig = mm.use
    mm.use = lambda name, **k: orig(name, **{**k, "tick": 0.05})
    out = {}

    def client():
        out["r"] = post(srv, "/v1/messages", dict(REQ, stream=True))
    c = threading.Thread(target=client)
    c.start()
    time.sleep(0.3)
    release.set()
    c.join(10)
    t.join(5)
    code, body = out.get("r", (None, ""))
    check("stream reply 200", code == 200, code)
    check("keepalive comments name what it waited behind",
          ": queued" in body and "behind video" in body, body[:200])
    check("then the full event sequence",
          body.index(": queued") < body.index("message_start")
          < body.index("ello world") < body.index("message_stop"), body[-300:])

    # A client that leaves while queued drops out of the queue.
    holding.clear()
    release.clear()
    t = threading.Thread(target=hold)
    t.start()
    holding.wait()
    s = socket.create_connection(("127.0.0.1", srv.server_address[1]))
    raw = json.dumps(dict(REQ, stream=True)).encode()
    s.sendall(b"POST /v1/messages HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
              b"Content-Length: %d\r\n\r\n%s" % (len(raw), raw))
    time.sleep(0.15)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b"\x01\x00\x00\x00\x00\x00\x00\x00")
    s.close()   # RST: the next keepalive write fails
    gone = False
    for _ in range(100):
        if mm.status()["llm"]["waiting"] == 0:
            gone = True
            break
        time.sleep(0.02)
    check("a client gone while queued leaves the queue", gone, mm.status())
    n_before = len(llm.samples)
    release.set()
    t.join(5)
    time.sleep(0.1)
    check("and is never generated for", len(llm.samples) == n_before)
    srv.shutdown()


def test_models_and_sampling_defaults():
    llm = FakeLLM(max_kv=57344)
    srv = serve(llm, None, default_model="vkop-test", max_output=512,
                sampling={"temperature": 0.6, "top_k": None, "top_p": 0.95})
    code, body = get(srv, "/v1/models")
    d = body["data"][0]
    check("/v1/models lists the LLM with live limits",
          code == 200 and d["id"] == "vkop-test" and d["vkop"]["context_window"] == 57344
          and d["vkop"]["max_output_tokens"] == 512 and "tools" in d["capabilities"], body)
    code, one = get(srv, "/v1/models/vkop-test")
    check("/v1/models/{id}", code == 200 and one["id"] == "vkop-test", one)
    code, _ = get(srv, "/v1/models/nope")
    check("/v1/models/{unknown} -> 404", code == 404)
    post(srv, "/v1/messages", REQ)
    post(srv, "/v1/messages", dict(REQ, temperature=0, top_k=5))
    check("server defaults fill what the client left out",
          llm.samples[0] == (0.6, -1, 0.95), llm.samples[0])
    check("a client value always wins (temperature 0 = greedy)",
          llm.samples[1] == (0.0, 5, 0.95), llm.samples[1])
    srv.shutdown()


def test_video_limits_configurable():
    P = vb.parse_request
    q = P({"prompt": "x"}, "v", 4, default_size="768x448", default_seconds=1.0)
    check("default size / length from config", (q["width"], q["height"], q["frames"])
          == (768, 448, 39), q)
    try:
        P({"prompt": "x", "frames": 100}, "v", 4, max_frames=73)
        check("max_frames enforced", False)
    except vb.BadVideoRequest as e:
        check("max_frames enforced", "73" in str(e), e)
    try:
        P({"prompt": "x", "steps": 9}, "v", 4, max_steps=8)
        check("max_steps enforced", False)
    except vb.BadVideoRequest:
        check("max_steps enforced", True)


for fn in (test_count_skipped_when_bound_fits, test_upper_bound_is_an_upper_bound,
           test_stream_keepalive_while_queued, test_models_and_sampling_defaults,
           test_video_limits_configurable):
    fn()
print(f"\n{len(fails)} failure(s)")
sys.exit(1 if fails else 0)
