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
        self.max_news = []

    def count(self, msgs, rid="0"):
        self.counts += 1
        return sum(len(t) for _, t in msgs) // 4 + 8

    def generate(self, msgs, max_new, rid="0", sample=None):
        self.samples.append(sample)
        self.max_news.append(max_new)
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


def test_trim_does_not_double_count_max_tokens():
    """trim_to_window compares `prompt + max_tokens <= budget`, so the budget
    is the whole KV window. Sizing it as `max_kv - max_tokens` subtracted the
    output reserve twice and dropped the oldest round a full max_tokens early.
    """
    llm = FakeLLM(max_kv=4096)
    srv = serve(llm, max_output=1024)
    h = m.Handler.__new__(m.Handler)
    h.backend = llm
    h.max_output = 1024
    # ~2400 tokens by the character heuristic beside 1024 output tokens: fits
    # the 4096 window (2400 + 1024 <= 4096) but not the old double-subtracted
    # budget (2400 + 1024 > 4096 - 1024).
    req = {"messages": [
        {"role": "user", "content": "word " * 1440},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "again"},
    ]}
    out, max_tokens, trimmed = h._prepare(req, 1024)
    check("full window budget keeps the old rounds when they fit",
          not trimmed and len(out) == 3, (trimmed, len(out)))
    srv.shutdown()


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


def test_compact_output_cap():
    # A normal request asking for 32000 is still clamped to --max-output.
    llm = FakeLLM(max_kv=57344)
    srv = serve(llm, max_output=512)
    post(srv, "/v1/messages", dict(REQ, max_tokens=32000))
    check("normal request clamped to max_output",
          llm.max_news[-1] == 512, llm.max_news)
    # A compact request is not clamped, but bounded by the room the prompt
    # leaves: max_kv - prompt_tokens - 1.
    compact = dict(REQ, max_tokens=32000, messages=[
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": [
            {"type": "text",
             "text": "CRITICAL: Respond with TEXT ONLY. Do NOT call any tools. "
                     "Produce a detailed summary of the conversation."}]},
    ])
    llm2 = FakeLLM(max_kv=2048)
    srv2 = serve(llm2, max_output=512)
    post(srv2, "/v1/messages", compact)
    prompt = sum(len(t) for _, t in
                 m.to_backend_messages(compact)) // 4 + 8
    check("compact request exceeds max_output",
          llm2.max_news[-1] > 512, llm2.max_news)
    check("compact request bounded by max_kv - prompt - 1",
          llm2.max_news[-1] == 2048 - prompt - 1,
          (llm2.max_news, prompt))
    check("compact detection works for block-list content",
          m._is_compact_request(compact))
    check("normal request is not compact", not m._is_compact_request(REQ))
    # Prompt + 1024 > max_kv but prompt alone fits: keep every turn and shrink
    # the output cap instead of trimming the history being summarized.
    big = dict(compact, messages=[
        {"role": "user", "content": "a" * 4000},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "detailed summary of the conversation"},
    ])
    llm3 = FakeLLM(max_kv=2000)
    srv3 = serve(llm3, max_output=512)
    h = m.Handler.__new__(m.Handler)
    h.backend, h.max_output = llm3, 512
    out, max_tokens, trimmed = h._prepare(big, 32000)
    big_prompt = sum(len(t) for _, t in m.to_backend_messages(big)) // 4 + 8
    check("large compact prompt keeps all turns",
          not trimmed and len(out) == 3, (trimmed, len(out)))
    check("large compact prompt gets a positive bounded cap",
          0 < max_tokens < 1024 and max_tokens == 2000 - big_prompt - 1,
          (max_tokens, big_prompt))
    check("the large compact prompt would not fit a full 1024 reserve",
          big_prompt + 1024 > 2000, big_prompt)
    # Sanity: a normal request over budget still trims old rounds.
    over = {"messages": [
        {"role": "user", "content": "word " * 1000},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "again"},
    ]}
    llm4 = FakeLLM(max_kv=600)
    srv4 = serve(llm4, max_output=512)
    h2 = m.Handler.__new__(m.Handler)
    h2.backend, h2.max_output = llm4, 512
    out4, mt4, trimmed4 = h2._prepare(over, 512)
    check("normal request over budget still trims",
          trimmed4 and len(out4) < 3 and mt4 == 512, (trimmed4, len(out4), mt4))
    for s in (srv, srv2, srv3, srv4):
        s.shutdown()


def test_cc_compat():
    """Claude Code compatibility points: HEAD /api/hello, the engine's
    context_overflow wording (reactive compact matches "prompt is too long"),
    and the Anthropic-shaped model fields."""
    llm = FakeLLM(max_kv=4096)
    srv = serve(llm, max_output=512)
    c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=10)
    c.request("HEAD", "/api/hello")
    r = c.getresponse()
    r.read()
    check("HEAD /api/hello -> 200", r.status == 200, r.status)
    code, body = get(srv, "/v1/models")
    d = body["data"][0]
    check("models carry Anthropic-shaped limits",
          d.get("max_input_tokens") == 4096 and d.get("max_tokens") == 512, d)
    h = m.Handler.__new__(m.Handler)
    msg = h._overflow_message(RuntimeError(
        "context_overflow: prompt is 60009 tokens, which fills the 57344-row "
        "KV window; raise --max-kv or shorten the conversation"))
    check("context_overflow maps to CC's prompt-too-long wording",
          msg == "prompt is too long: 60009 tokens > 57344 maximum", msg)
    check("unrelated errors pass through unchanged",
          h._overflow_message(RuntimeError("other failure")) == "other failure")

    class OverflowLLM(FakeLLM):
        def generate(self, msgs, max_new, rid="0", sample=None):
            raise RuntimeError("context_overflow: prompt is 5000 tokens, "
                               "which fills the 4096-row KV window")
    llm2 = OverflowLLM(max_kv=4096)
    srv2 = serve(llm2, max_output=512)
    code, body = post(srv2, "/v1/messages", REQ)
    err = json.loads(body).get("error", {})
    check("overflow error body says prompt is too long",
          code == 500 and "prompt is too long" in err.get("message", ""), body)
    srv.shutdown()
    srv2.shutdown()


for fn in (test_count_skipped_when_bound_fits, test_upper_bound_is_an_upper_bound,
           test_trim_does_not_double_count_max_tokens,
           test_stream_keepalive_while_queued, test_models_and_sampling_defaults,
           test_compact_output_cap, test_cc_compat,
           test_video_limits_configurable):
    fn()
print(f"\n{len(fails)} failure(s)")
sys.exit(1 if fails else 0)
