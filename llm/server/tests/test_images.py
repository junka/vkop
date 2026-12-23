"""Image inputs without a GPU: parsing, protocol framing, and the web UI's
parts plumbing.

What has to hold:

* an Anthropic image block becomes ("image", mime, bytes) only when the
  backend declared a vision path; without one it stays a text note (the
  old behaviour);
* a text-only request keeps the old [(role, text)] shape every existing
  backend/test relies on;
* the GENM/COUNTM framing writes one line per part in content order: "T" +
  base64 text or "I" + base64 mime + base64 bytes, so the chat template sees
  the same order the client sent;
* an invalid source (url, bad base64, oversize) is a 400 before any GPU work;
* the web UI has an image picker, paste/drop handlers, and sends
  image blocks in the Anthropic shape.

Run: python llm/server/tests/test_images.py
"""
import base64
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, os.pardir))
import anthropic_server as m  # noqa: E402

fails = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + ("" if cond else "  " + str(detail)))
    if not cond:
        fails.append(name)


PNG = bytes.fromhex("89504e470d0a1a0a") + b"\x00" * 8


def img_block(data=PNG, mime="image/png"):
    return {"type": "image",
            "source": {"type": "base64", "media_type": mime,
                       "data": base64.b64encode(data).decode()}}


def req(content, extra=None):
    r = {"model": "vkop-test", "max_tokens": 64,
         "messages": [{"role": "user", "content": content}]}
    if extra:
        r.update(extra)
    return r


def test_text_only_shape_unchanged():
    msgs = m.to_backend_messages(req("hello"), allow_images=True)
    check("text-only request stays (role, text) pairs",
          msgs == [("user", "hello")], msgs)
    check("allow_images=False keeps old image note",
          m.to_backend_messages(req([img_block(), {"type": "text", "text": "hi"}]))
          == [("user", "[image omitted: this backend has no vision tower]hi")],
          m.to_backend_messages(req([img_block(), {"type": "text", "text": "hi"}])))


def test_image_parts_in_order():
    reqd = req([img_block(), {"type": "text", "text": "describe"}])
    msgs = m.to_backend_messages(reqd, allow_images=True)
    check("image turn becomes a parts dict", len(msgs) == 1
          and isinstance(msgs[0], dict) and msgs[0]["role"] == "user", msgs)
    parts = msgs[0]["parts"]
    check("parts keep content order", parts[0][0] == "image"
          and parts[1] == ("text", "describe"), parts)
    check("image part carries mime and bytes",
          parts[0][1] == "image/png" and parts[0][2] == PNG, parts[0][:2])

    # text before image
    reqd = req([{"type": "text", "text": "look"}, img_block()])
    parts = m.to_backend_messages(reqd, allow_images=True)[0]["parts"]
    check("text-first order preserved", parts[0] == ("text", "look")
          and parts[1][0] == "image", parts)


def test_image_errors():
    for label, content, needle in [
        ("url source refused",
         [{"type": "image", "source": {"type": "url", "url": "http://x/y.png"}}],
         "url"),
        ("bad base64 refused",
         [{"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                       "data": "not base64 !!"}}], "base64"),
        ("empty image refused",
         [{"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                       "data": ""}}], "empty"),
        ("oversize refused",
         [img_block(b"\x00" * (m.MAX_IMAGE_BYTES + 1))], "limit"),
        ("too many images refused",
         [img_block() for _ in range(m.MAX_IMAGES_PER_REQUEST + 1)], "limit"),
    ]:
        try:
            m.to_backend_messages(req(content), allow_images=True)
            check(label, False)
        except ValueError as e:
            check(label, needle in str(e), e)


def test_request_roundtrip_through_handler():
    """A realistic request: streamed image question -> parts in body; and the
    count_tokens route counts the same parts."""
    posted = []

    class FakeBackend:
        mem_gb, resident, abi, images = 1.0, True, 5, True
        max_kv = 4096

        def count(self, msgs, rid="0"):
            posted.append(("count", msgs))
            return 100

        def generate(self, msgs, max_new, rid="0", sample=None):
            posted.append(("gen", msgs))
            yield ("tokens_in", 100)
            yield ("delta", "red")
            yield ("done", "stop", 1, None)

        def stop(self, rid="0"):
            pass

        def evict(self):
            pass

    import http.client
    import threading
    from http.server import ThreadingHTTPServer

    class H(m.Handler):
        pass
    H.backend, H.metrics, H.manager = FakeBackend(), m.Metrics(), None
    H.log_message = lambda self, *a: None
    H.default_model = "vkop-test"
    H.max_output = 512
    H.sampling = {}
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=10)
    body = json.dumps(req([img_block(), {"type": "text", "text": "color?"}]))
    c.request("POST", "/v1/messages", body, {"content-type": "application/json"})
    r = c.getresponse()
    out = json.loads(r.read())
    check("image message accepted", r.status == 200
          and out["content"][0]["text"] == "red", (r.status, out))
    gen_msgs = [x for k, x in posted if k == "gen"]
    check("writer got image parts", gen_msgs and
          gen_msgs[0][0]["parts"][0][0] == "image", gen_msgs)

    c2 = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=10)
    c2.request("POST", "/v1/messages/count_tokens", body,
               {"content-type": "application/json"})
    r2 = c2.getresponse()
    out2 = json.loads(r2.read())
    check("count_tokens accepts images", r2.status == 200
          and out2["input_tokens"] == 100, (r2.status, out2))

    # bad image -> 400 before generation
    bad = json.dumps(req([{"type": "image", "source": {"type": "url",
                                                       "url": "http://x"}}]))
    c3 = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=10)
    c3.request("POST", "/v1/messages", bad, {"content-type": "application/json"})
    r3 = c3.getresponse()
    out3 = json.loads(r3.read())
    check("bad image source -> 400", r3.status == 400
          and "url" in out3["error"]["message"], (r3.status, out3))
    srv.shutdown()


def test_genm_framing():
    """_write_msgs writes the GENM part framing: role, part count, then T/I
    records with base64 payloads, in order."""
    be = m.Backend.__new__(m.Backend)
    lines = []
    be._send = lambda line: lines.append(line)
    msgs = [{"role": "user", "parts": [("image", "image/png", PNG),
                                       ("text", "hi")]}]
    be._write_msgs(be._send, msgs)
    check("GENM framing lines", len(lines) == 7 and lines[0] == "user"
          and lines[1] == "2" and lines[2] == "I"
          and lines[3] == base64.b64encode(b"image/png").decode()
          and lines[4] == base64.b64encode(PNG).decode()
          and lines[5] == "T" and lines[6] == base64.b64encode(b"hi").decode(),
          lines)
    check("_uses_parts sees an image part", m.Backend._uses_parts(msgs) is True)
    check("plain pairs are not parts", m.Backend._uses_parts([("user", "x")]) is False)


def test_web_ui_image_controls():
    path = os.path.join(HERE, os.pardir, "web_ui.html")
    html = open(path, encoding="utf-8").read()
    check("file picker exists", 'id="image-file"' in html and 'type="file"' in html)
    check("paste and drop handlers exist", 'addEventListener("paste"' in html
          and 'addEventListener("drop"' in html)
    check("request body uses Anthropic image blocks",
          'type: "image"' in html and '"base64"' in html
          and 'media_type' in html)
    check("header shows vision state", 'hdr-img-pill' in html and 'supports_images' in html)
    # static/js syntax was checked separately; here just make sure the helper
    # functions are defined.
    check("attachment helpers defined", "function fileToAttachment" in html
          and "function addFiles" in html and "function renderAttachments" in html)


def test_anchor_messages():
    """Text-only path through the same dict-aware helpers."""
    msgs = m.to_backend_messages(req("hello"))
    check("text bound still counts text", m.token_upper_bound(msgs) >= 128)
    check("trim on pairs still works", m.trim_to_window(msgs, 16, 4096) == (msgs, False))


for fn in (test_text_only_shape_unchanged, test_image_parts_in_order,
           test_image_errors, test_request_roundtrip_through_handler,
           test_genm_framing, test_web_ui_image_controls, test_anchor_messages):
    fn()

print(f"\n{len(fails)} failure(s)")
sys.exit(1 if fails else 0)
