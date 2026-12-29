#!/usr/bin/env python3
"""Anthropic Messages API server backed by vkop's llm_serve.

Claude Code points at this with ANTHROPIC_BASE_URL; the request travels
  HTTP (this file)  ->  line protocol  ->  llm_serve (vkop on Vulkan)
and only the HTTP/JSON/SSE half lives here.

What this layer owns
-------------------
* the Anthropic request/response schema and SSE event framing,
* flattening Anthropic content blocks into the ChatML text the model was
  trained to see (tool_use -> <tool_call>, tool_result -> <tool_response>,
  tool definitions -> the Qwen "# Tools" preamble),
* parsing <tool_call> out of the generated stream back into tool_use blocks
  with stop_reason="tool_use".

What llm_serve owns
-------------------
Running the graph. It takes role/text pairs, renders them through the
tokenizer's chat template, and streams token deltas back.

Limits that are deliberate
--------------------------
* Greedy by default. temperature/top_k/top_p are forwarded when the client
  sends them; llm_serve samples from the GPU's top-64 logits and reads the
  full row only on the steps the candidates cannot settle exactly
  (Sampler::pick_topk in llm/exporter/driver/llm_common.hpp).
* Images are accepted when a visual tower graph is configured (--visual,
  default llm/exporter/visual.vkopbin): image blocks are decoded, smart-resized
  and run through the visual tower by llm_serve (GENM/COUNTM). Without a tower
  an image block is reported as text so the model knows one was dropped.
* One request at a time: there is one GPU context and one KV cache.
"""
import argparse
import base64
import collections
import contextlib
import itertools
import json
import os
import re
import secrets
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

if os.name == "nt":
    import msvcrt

HERE = os.path.dirname(os.path.abspath(__file__))
_STARTED_AT = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
ROOT = os.path.dirname(os.path.dirname(HERE))

TOOL_OPEN = "<tool_call>"
TOOL_CLOSE = "</tool_call>"

# Qwen3.5 writes its reasoning between these two markers. The model emits the
# opener itself (the generation prompt only ends at the assistant turn header),
# so the reply text is exactly OPEN + reasoning + CLOSE + answer. That
# reasoning is meant for the client's thinking area, not its text: emitted as
# a text block it reads as the assistant talking to itself before answering.
# Spelled from character codes because an editor/harness may eat tag-shaped
# literals.
_LT, _GT = chr(60), chr(62)
THINK_OPEN = _LT + "think" + _GT
THINK_CLOSE = _LT + "/think" + _GT

# Web UI's 思考强度: fixed 5 levels, appended to the system prompt as a
# reasoning-depth directive. The 30B instruct model has no native thinking
# toggle (its chat template ignores enable_thinking and it does not emit
# <think> blocks itself), so the level steers how much the model writes.
THINK_LEVELS = (
    "直接给出最终答案，不要展开推理。",
    "简要思考后作答，只写出关键步骤。",
    "先分析问题，再分步骤作答。",
    "请仔细思考并分步推理，给出完整清晰的推理过程和答案。",
    "请非常深入地思考，从多个角度反复验证，写出详尽的推理过程和最终答案。",
)


def _think_directive(req):
    """thinking_level (0..4) -> a system-prompt directive, or '' when absent."""
    v = req.get("thinking_level")
    if v is None:
        return ""
    try:
        level = int(v)
    except (TypeError, ValueError):
        return ""
    level = max(0, min(level, len(THINK_LEVELS) - 1))
    return THINK_LEVELS[level]

# Client telemetry lines that ride inside the system prompt. Claude Code sends
# its build identity as the FIRST system block:
#
#   x-anthropic-billing-header: cc_version=2.1.325.a12; cc_entrypoint=sdk-cli;
#
# which tokenizes to about 22 tokens -- and then the whole 11k-token agent
# prompt follows it. The KV prefix cache is keyed on the rendered id stream, so
# a build change rewrites token 22 and every row after it stops matching: the
# client waits a full cold prefill (~45 s here) for a 5-character difference
# that the model is not supposed to answer from.
#
# Rewriting the value to a fixed placeholder keeps the strings and their
# position identical while removing the variation, so a build bump no longer
# invalidates the prefix. Only the VALUE changes -- the line still occupies the
# same slot, so a prompt whose telemetry differs is bit-identical to the cached
# one. This is a deliberate, narrow exception to "send the client's bytes
# verbatim": it must stay limited to lines that carry no instruction.
_TELEMETRY_LINE = re.compile(
    r"^(x-anthropic-[a-z-]+:)\s*(.*)$", re.IGNORECASE)
# The fields inside such a line that identify the client build rather than say
# anything to the model.
_TELEMETRY_VOLATILE = re.compile(
    r"\b(cc_version|cc_entrypoint)=([^;\s]*)", re.IGNORECASE)


def _stabilise_telemetry(text):
    """Replace the varying values in client telemetry lines with a placeholder.

    Returns (text, changed). A line is only touched when it both starts with
    x-anthropic- (so it is client metadata, not prose that happens to mention
    a version) and carries one of the known volatile keys.
    """
    if not text or "x-anthropic-" not in text.lower():
        return text, False
    changed = False
    out = []
    for line in text.splitlines(keepends=True):
        stripped = line.rstrip("\r\n")
        ending = line[len(stripped):]
        if _TELEMETRY_LINE.match(stripped) and _TELEMETRY_VOLATILE.search(stripped):
            new = _TELEMETRY_VOLATILE.sub(lambda m: m.group(1) + "=<v>", stripped)
            if new != stripped:
                changed = True
            out.append(new + ending)
        else:
            out.append(line)
    return ("".join(out), changed)

# VKOP_SERVE_DUMP_DIR writes every request body verbatim. A client's real
# prompt is the only trustworthy input for reproducing a tool-loop failure:
# a hand-built approximation of it decodes differently.
DUMP_DIR = os.environ.get("VKOP_SERVE_DUMP_DIR", "")
_dump_seq = itertools.count(1)


def _dump_request(path, raw):
    if not DUMP_DIR:
        return
    name = "%03d_%s.json" % (next(_dump_seq),
                             path.strip("/").replace("/", "_") or "root")
    try:
        os.makedirs(DUMP_DIR, exist_ok=True)
        with open(os.path.join(DUMP_DIR, name), "wb") as f:
            f.write(raw)
    except OSError as e:
        sys.stderr.write(f"[serve] request dump failed: {e}\n")


# --------------------------------------------------------------------------
# Backend: one llm_serve process, one request at a time.
# --------------------------------------------------------------------------
class Backend:
    # Resident-memory estimate for model_manager.ModelManager (weights + KV +
    # scratch at peak). build_backend sets it from --llm-mem-gb.
    mem_gb = 12.0

    def __init__(self, argv, env=None, max_kv=8192):
        self.max_kv = max_kv
        self.argv = argv
        self.env = env
        self.abi = 1
        self.images = False     # READY declared a working vision path (abi >= 5)
        self._evicted = False
        self._lock = threading.Lock()
        # Last STATS snapshot (abi >= 4), served stale while a round holds the
        # lock so a dashboard poll never queues behind a generation.
        self._stats_cache = None
        self._spawn()

    def _spawn(self):
        r_in, w_in = os.pipe()
        r_out, w_out = os.pipe()
        child_env = dict(os.environ)
        if self.env:
            child_env.update(self.env)
        if os.name == "nt":
            # pass_fds is POSIX-only. Hand over the HANDLE values instead and
            # let llm_serve wrap them with _open_osfhandle; close_fds=False is
            # what makes Windows inherit the handles marked below at all.
            os.set_inheritable(r_in, True)
            os.set_inheritable(w_out, True)
            rpc = ["--rpc-in", str(msvcrt.get_osfhandle(r_in)),
                   "--rpc-out", str(msvcrt.get_osfhandle(w_out))]
            extra = {"close_fds": False}
        else:
            rpc = ["--rpc-in", str(r_in), "--rpc-out", str(w_out)]
            extra = {"pass_fds": (r_in, w_out)}
        self.proc = subprocess.Popen(
            self.argv + rpc,
            env=child_env,
            stdout=sys.stderr,
            stderr=sys.stderr,
            **extra,
        )
        os.close(r_in)
        os.close(w_out)
        self._w = os.fdopen(w_in, "wb", buffering=0)
        self._r = os.fdopen(r_out, "rb")

    def _ensure_alive(self):
        """Relaunch a backend that exited on its own.

        llm_serve quits when the driver kills the GPU mid-request
        (VK_ERROR_DEVICE_LOST): that VkDevice cannot be reused, so a dead
        child is the honest outcome -- but the server must not stay dead.
        Called under the lock, so exactly one request pays the reload.
        """
        if self.proc.poll() is None:
            return
        code = self.proc.returncode
        for stream in (self._w, self._r):
            try:
                stream.close()
            except OSError:
                pass
        if self._evicted:
            print("[serve] reloading the evicted backend", file=sys.stderr)
        else:
            print(f"[serve] backend exited with {code}; relaunching and "
                  "reloading the model", file=sys.stderr)
        self._evicted = False
        self._spawn()
        self.wait_ready()

    def _send(self, line):
        self._w.write((line + "\n").encode())

    def _recv(self):
        raw = self._r.readline()
        if not raw:
            raise RuntimeError("llm_serve closed the pipe")
        return raw.decode("utf-8", "replace").rstrip("\n")

    def wait_ready(self, timeout=180.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llm_serve exited with {self.proc.returncode}")
            line = self._recv()
            kind, _, rest = line.partition(" ")
            if kind == "READY":
                # READY <abi> [<max_kv>]: the window the backend really holds
                # (after --max-kv auto / clamping to the model's context).
                fields = rest.split()
                self.abi = int(fields[0]) if fields else 1
                if len(fields) > 1 and int(fields[1]) > 0:
                    self.max_kv = int(fields[1])
                # READY 5 <window> <images>: the third field says the backend
                # has a ready vision path (visual artifact + tokenizer
                # placeholders + multimodal graph inputs).
                self.images = len(fields) > 2 and fields[2] == "1"
                # Seed the dashboard's stats cache: while the first round is
                # generating, /api/status can then show the pre-round state
                # instead of nothing.
                if self.abi >= 4:
                    try:
                        self.stats()
                    except Exception:
                        pass
                return
            if kind == "FATAL":
                raise RuntimeError(base64.b64decode(rest).decode("utf-8", "replace"))
        raise RuntimeError("llm_serve did not become ready")

    @staticmethod
    def _write_msgs(send, messages):
        for m in messages:
            if isinstance(m, tuple):
                # Legacy (role, text) pair: used by tests and the image/video
                # wrappers that drive Backend directly.
                send(m[0])
                send(base64.b64encode(m[1].encode()).decode())
                continue
            # ServerMessage-shaped dict: {"role": ..., "parts": [...]} where a
            # part is ("text", str) or ("image", mime, bytes).
            send(m["role"])
            send(str(len(m["parts"])))
            for part in m["parts"]:
                if part[0] == "text":
                    send("T")
                    send(base64.b64encode(part[1].encode()).decode())
                else:
                    send("I")
                    send(base64.b64encode(part[1].encode()).decode())
                    send(base64.b64encode(part[2]).decode())

    @staticmethod
    def _uses_parts(messages):
        for m in messages:
            if isinstance(m, dict) and any(p[0] == "image" for p in m["parts"]):
                return True
        return False

    def count(self, messages, rid="0"):
        with self._lock:
            self._ensure_alive()
            parts = self._uses_parts(messages)
            cmd = "COUNTM" if parts else "COUNT"
            self._send(f"{cmd} {rid} {len(messages)}")
            self._write_msgs(self._send, messages)
            while True:
                line = self._recv()
                kind, _, rest = line.partition(" ")
                if kind == "COUNTED":
                    # COUNTED <id> <n>
                    return int(rest.split()[-1])
                if kind == "ERROR":
                    raise RuntimeError(_decode_err(rest))

    def generate(self, messages, max_new, rid="0", sample=None):
        """Yield ('tokens_in', n), ('delta', text), ('done', reason, n_out)."""
        with self._lock:
            self._ensure_alive()
            parts = self._uses_parts(messages)
            head = f"{'GENM' if parts else 'GEN'} {rid} {max_new} {len(messages)}"
            if sample is not None:
                head += " %g %d %g" % sample
            self._send(head)
            self._write_msgs(self._send, messages)
            while True:
                line = self._recv()
                kind, _, rest = line.partition(" ")
                if kind == "DELTA":
                    _, b64 = rest.split(" ", 1)
                    yield ("delta", base64.b64decode(b64).decode("utf-8", "replace"))
                elif kind == "TOKENS_IN":
                    yield ("tokens_in", int(rest.split()[-1]))
                elif kind == "DONE":
                    parts = rest.split()
                    extra = None
                    if len(parts) >= 5:
                        # abi >= 4: DONE <id> <reason> <n_out> <reused> <computed>
                        try:
                            extra = {"prefix_reused": int(parts[3]),
                                     "prefix_computed": int(parts[4])}
                        except ValueError:
                            extra = None
                    yield ("done", parts[1], int(parts[2]), extra)
                    return
                elif kind == "ERROR":
                    raise RuntimeError(_decode_err(rest))

    def stats(self, rid="stats"):
        """The backend's memory / KV / prefix snapshot (STATS, abi >= 4).

        Deliberately non-blocking: a dashboard polls this every couple of
        seconds while a generation may hold `_lock` for minutes. When the lock
        is busy the last snapshot comes back with "stale": True instead of
        queueing behind the round. Never relaunches a dead backend -- polling
        a dashboard must not load a model.
        """
        if getattr(self, "abi", 0) < 4:
            return None
        if not self._lock.acquire(blocking=False):
            if self._stats_cache is None:
                return None
            return {**self._stats_cache, "stale": True}
        try:
            if self.proc.poll() is not None:
                return None
            self._send(f"STATS {rid}")
            while True:
                line = self._recv()
                kind, _, rest = line.partition(" ")
                if kind == "STATS":
                    _, _, payload = rest.partition(" ")
                    data = json.loads(base64.b64decode(payload).decode("utf-8"))
                    self._stats_cache = data
                    return {**data, "stale": False}
                if kind == "ERROR":
                    return None
        except (OSError, ValueError, RuntimeError):
            return None
        finally:
            self._lock.release()

    def stop(self, rid="0"):
        """End the round in flight.

        Deliberately takes no lock: the caller is the thread already inside
        generate(), suspended at a yield. The backend reads this between decode
        steps, so the reply stops within one token instead of running to the
        output cap. An abi-2 backend has no STOP: it would read the line as its
        next command and desynchronise, so there the round just runs to its cap.
        """
        if self.abi >= 3:
            self._send(f"STOP {rid}")

    def close(self):
        try:
            self._send("BYE")
        except OSError:
            pass
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()

    # -- ModelManager worker interface -------------------------------------
    @property
    def resident(self):
        return self.proc.poll() is None

    @property
    def busy(self):
        return self._lock.locked()

    def evict(self):
        """Give the memory back: llm_serve cannot drop its weights and keep
        running, so it exits (BYE also writes the --kv-cache prefix file) and
        the next request relaunches it through _ensure_alive."""
        with self._lock:
            if self.proc.poll() is None:
                self._evicted = True
                self.close()


def _decode_err(rest):
    parts = rest.split(" ", 1)
    payload = parts[1] if len(parts) > 1 else parts[0]
    try:
        return base64.b64decode(payload).decode("utf-8", "replace")
    except Exception:
        return payload


# --------------------------------------------------------------------------
# Anthropic request -> ChatML role/text pairs (or parts when images are sent)
# --------------------------------------------------------------------------
# Image block size limits: the decoded bytes come from the request and the
# whole request is read into memory, so refuse a payload that would only waste
# it before ever reaching the tokenizer/vision path.
MAX_IMAGE_BYTES = 32 * 1024 * 1024
MAX_IMAGES_PER_REQUEST = 8


def _image_part(block):
    """An Anthropic image block -> ("image", mime, bytes), or raise ValueError.

    Accepts the three shapes a client uses: `source.type == "base64"` (the
    normal one), `"url"` (not fetched here -- no outbound network in this
    server) and `"file"` (flag as unsupported)."""
    src = block.get("source")
    if not isinstance(src, dict):
        raise ValueError("image block has no source")
    kind = src.get("type")
    if kind == "base64":
        data_b64 = src.get("data") or ""
        try:
            data = base64.b64decode(data_b64)
        except Exception as e:
            raise ValueError(f"image base64 is invalid: {e}")
    elif kind == "url":
        raise ValueError("image source type url is not supported; send base64")
    else:
        raise ValueError(f"image source type {kind!r} is not supported")
    mime = src.get("media_type") or src.get("mime_type") or "image/png"
    if not data:
        raise ValueError("image is empty")
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError(
            f"image is {len(data)} bytes, over the {MAX_IMAGE_BYTES} limit")
    return ("image", str(mime), data)


def _content_parts(content, allow_images):
    """Flatten Anthropic `content` into ordered parts.

    Each part is ("text", str) or ("image", mime, bytes). A content string is
    one text part. Tool result blocks become text (their inner text only;
    images inside tool results are not forwarded). When allow_images is false
    an image block turns into the same explanatory text the old backend gave.
    """
    if content is None:
        return []
    if isinstance(content, str):
        return [("text", content)] if content else []
    parts = []
    text_run = []

    def flush_text():
        if text_run:
            parts.append(("text", "".join(text_run)))
            text_run.clear()

    for block in content:
        if not isinstance(block, dict):
            continue
        t = block.get("type")
        if t == "text":
            text_run.append(block.get("text", ""))
        elif t == "image":
            if allow_images:
                flush_text()
                parts.append(_image_part(block))
            else:
                text_run.append("[image omitted: this backend has no vision "
                                "tower]")
        elif t == "tool_result":
            text_run.append(_tool_result_text(block))
    flush_text()
    return parts


def _text_of(content):
    """Flatten Anthropic `content` (string or block list) to plain text."""
    return "".join(p[1] for p in _content_parts(content, allow_images=False))


# Claude Code's /compact is client-initiated: a normal /v1/messages whose last
# user turn asks for a summary of the whole conversation. Only that turn is
# inspected, and only for these exact instruction phrases, so an ordinary
# request whose history quotes them is not mistaken for a compact.
_COMPACT_MARKERS = (
    "detailed summary of the conversation",
    "CRITICAL: Respond with TEXT ONLY",
)


def _is_compact_request(req):
    """True when the request is Claude Code's /compact summarisation."""
    for msg in reversed(req.get("messages") or []):
        if isinstance(msg, dict) and msg.get("role") == "user":
            text = _text_of(msg.get("content"))
            return any(p in text for p in _COMPACT_MARKERS)
    return False


def _tool_result_text(block):
    inner = block.get("content")
    if inner is None:
        body = ""
    elif isinstance(inner, str):
        body = inner
    else:
        body = "".join(b.get("text", "") for b in inner
                       if isinstance(b, dict) and b.get("type") == "text")
    return f"<tool_response>\n{body}\n</tool_response>"


def _assistant_text(message):
    """Render an assistant turn the way the Qwen template would: the thinking
    block (with the markers the client never saw as text), then the text
    blocks concatenated, then one <tool_call> per tool_use, newline-separated
    exactly as the ChatML template does.

    This string is the key llm_serve compares against its previous round to
    decide whether the token ids it already holds are a prefix of the new
    prompt -- every byte counts, so the thinking markers come back too."""
    content = message.get("content")
    head = ""
    text = ""
    tool_calls = []
    if isinstance(content, str):
        text = content
    else:
        for block in content or []:
            if not isinstance(block, dict):
                continue
            kind = block.get("type")
            if kind == "text":
                text += block.get("text", "")
            elif kind == "thinking":
                # The opener belongs to this block's signature: it is either
                # the marker the model wrote or, for an empty reasoning span,
                # still part of the text it produced.
                o, c = _think_markers(block.get("signature") or "")
                head += o + block.get("thinking", "") + c
            elif kind == "tool_use":
                tool_calls.append(block)
    body = head + text
    parts = [body] if body else []
    for i, tc in enumerate(tool_calls):
        if (i == 0 and body) or i > 0:
            parts.append("\n")
        args = tc.get("input", {})
        if not isinstance(args, str):
            args = json.dumps(args, ensure_ascii=False)
        parts.append(f'{TOOL_OPEN}\n{{"name": "{tc.get("name", "")}", '
                     f'"arguments": {args}}}\n{TOOL_CLOSE}')
    return "".join(parts)


def _tools_preamble(tools):
    """Qwen3-VL's chat template turns `tools` into this system preamble. The
    schemas are re-shaped to the OpenAI function form the model was trained on
    (Anthropic sends {name, description, input_schema})."""
    if not tools:
        return ""
    rendered = []
    for t in tools:
        rendered.append({
            "type": "function",
            "function": {
                "name": t.get("name", ""),
                "description": t.get("description", ""),
                "parameters": t.get("input_schema", {"type": "object"}),
            },
        })
    body = "\n".join(json.dumps(r, ensure_ascii=False) for r in rendered)
    return (
        "# Tools\n\nYou may call one or more functions to assist with the user "
        "query.\n\nYou are provided with function signatures within "
        "<tools></tools> XML tags:\n<tools>\n"
        + body
        + "\n</tools>\n\nFor each function call, return a json object with "
        "function name and arguments within <tool_call></tool_call> XML tags:\n"
        "<tool_call>\n{\"name\": <function-name>, \"arguments\": "
        "<args-json-object>}\n</tool_call>"
    )


def _sampling(req, defaults=None):
    """Anthropic sampling params -> the GEN line's three trailing fields.

    -1 means "not set", so the backend default (greedy) stands. A parameter
    the client sends wins; one it leaves out falls back to the server's
    configured default (--temperature / --top-k / --top-p, e.g. the sampling
    a thinking model needs so its <think> block does not loop), and only
    then to -1. An absent temperature must not silently enable sampling.
    """
    defaults = defaults or {}

    def num(key, cast):
        v = req.get(key)
        if v is None:
            v = defaults.get(key)
        if v is None:
            return -1
        try:
            return cast(v)
        except (TypeError, ValueError):
            return -1
    return (num("temperature", float), num("top_k", int), num("top_p", float))


def to_backend_messages(req, allow_images=False):
    """Anthropic request -> backend messages with the tool markup folded in.

    Text-only requests return [(role, text)] pairs (what every backend and test
    has always seen). With allow_images=True a message that carries an image
    becomes {"role": ..., "parts": [...]} in content order, where a part is
    ("text", str) or ("image", mime, bytes) -- the GENM/COUNTM framing. Parts
    preserve the client's order (text before image, image before text, ...)
    because the chat template renders them in that order.

    Consecutive tool_result blocks become one user turn, matching the template
    (it opens <|im_start|>user for the first of a run and closes it after the
    last)."""
    msgs_in = req.get("messages", [])
    # Claude Code's SDK sends most of its instructions as a `system` message
    # *inside* messages, after the user turn. ChatML has one system turn at the
    # top, so it has to be hoisted: left in place it renders as a second user
    # turn and the environment/slash-command wall lands between the question
    # and the answer. The tool preamble stays last, where the template puts it.
    hoisted = [_text_of(m.get("content")) for m in msgs_in
               if m.get("role") == "system"]
    parts = [_text_of(req.get("system"))] + hoisted
    parts.append(_tools_preamble(req.get("tools")))
    parts.append(_think_directive(req))
    # Client build telemetry rides in the system text and changes on every
    # Claude Code upgrade; left as-is it invalidates the KV prefix ~22 tokens
    # in and costs a full cold prefill. See _stabilise_telemetry.
    parts = [p for p in parts if p]
    for i, p in enumerate(parts):
        parts[i], _ = _stabilise_telemetry(p)
    system = "\n\n".join(parts)

    out = []
    if system:
        out.append(("system", system))

    pending_tool_results = []
    images_seen = [0]

    def flush_tool_results():
        if pending_tool_results:
            out.append(("user", "\n".join(pending_tool_results)))
            pending_tool_results.clear()

    def emit(role, parts):
        """Append a turn: plain pair when text-only, parts dict when imaged."""
        if allow_images and any(p[0] == "image" for p in parts):
            out.append({"role": role, "parts": parts})
        else:
            out.append((role, "".join(p[1] for p in parts if p[0] == "text")))

    for msg in msgs_in:
        role = msg.get("role")
        if role == "system":
            continue
        if role == "tool":
            # Not an Anthropic role; tolerate OpenAI-shaped histories.
            content = msg.get("content")
            pending_tool_results.append(
                f"<tool_response>\n{_text_of(content)}\n</tool_response>")
            continue
        if role == "assistant":
            flush_tool_results()
            out.append(("assistant", _assistant_text(msg)))
            continue
        # user (and anything unrecognised)
        content = msg.get("content")
        if isinstance(content, list) and content and all(
                isinstance(b, dict) and b.get("type") == "tool_result"
                for b in content):
            for block in content:
                pending_tool_results.append(_tool_result_text(block))
            continue
        # A user turn mixing tool results and ordinary content: flush the tool
        # results first so a later image does not get folded into them.
        has_image = isinstance(content, list) and any(
            isinstance(b, dict) and b.get("type") == "image" for b in content)
        if has_image and pending_tool_results:
            flush_tool_results()
        parts = _content_parts(content, allow_images)
        if allow_images:
            images_seen[0] += sum(1 for p in parts if p[0] == "image")
        emit("user", parts)
    flush_tool_results()
    if images_seen[0] > MAX_IMAGES_PER_REQUEST:
        raise ValueError(
            f"request carries {images_seen[0]} images, over the "
            f"{MAX_IMAGES_PER_REQUEST} limit")
    return out


# Every byte-level BPE token covers at least one UTF-8 byte (a special token's
# text is longer than the one id it becomes), so a turn can never tokenize to
# more ids than it has bytes. The chat template adds a bounded frame per turn
# (<|im_start|>role\n ... <|im_end|>\n) and a few fixed ids (the generation
# prompt, an empty <think></think>, or a default system line some templates
# insert). The margins below are several times what any shipped template adds.
_TEMPLATE_IDS_PER_TURN = 16
_TEMPLATE_IDS_FIXED = 128
# The bound cannot see how many vision tokens an image expands to (that needs
# the image dimensions), so a history with images always pays the exact COUNT.
# Here the image's own tokens are estimated conservatively from the byte size
# only to keep the helper total.

def _msg_text(m):
    """Text of a backend message (pair or parts dict), for size estimates."""
    if isinstance(m, dict):
        return "".join(p[1] for p in m["parts"] if p[0] == "text")
    return m[1]


def _msg_role(m):
    return m["role"] if isinstance(m, dict) else m[0]


def _msg_has_image(m):
    return isinstance(m, dict) and any(p[0] == "image" for p in m["parts"])


def token_upper_bound(msgs):
    """An upper bound on the prompt's token count, without the tokenizer.

    When even this fits the window, the exact COUNT round trip (a full
    tokenizer pass over the whole history: ~40 ms for Claude Code's 12k-token
    prompt, measured) cannot change the answer, so _prepare skips it. On a
    window much bigger than the prompt -- the usual case under --max-kv auto --
    that is every request.
    """
    return _TEMPLATE_IDS_FIXED + sum(
        len(_msg_text(m).encode("utf-8")) + len(_msg_role(m))
        + _TEMPLATE_IDS_PER_TURN
        for m in msgs)


def trim_to_window(msgs, max_tokens, budget, count=None):
    """Drop the oldest conversation rounds until the whole thing fits.

    The system message (which carries the tool preamble) is never dropped; a
    `user` turn and the `assistant` turn after it are dropped as a pair, the
    same rule llm_chat uses, so the history always starts on a user turn.

    `count` is the backend's exact tokenizer count. With it the result is
    exact; without it a character heuristic (~3 chars/token) is the only
    estimate available, and the backend's own clamp catches the rest. Fewer
    turns never count more tokens, so the cut is a binary search over the drop
    sequence: O(log rounds) tokenizer passes instead of one per dropped round.

    Returns (msgs, trimmed).
    """
    if budget <= 0 or len(msgs) <= 2:
        return msgs, False
    head = [msgs[0]] if msgs and _msg_role(msgs[0]) == "system" else []
    body = msgs[1:] if head else msgs

    def fits(b):
        if count is not None:
            return count(head + b) + max_tokens <= budget
        return sum(len(_msg_text(m)) for m in b) // 3 + max_tokens <= budget

    # Every history a drop-one-round-at-a-time loop could stop at, in order.
    cuts, i = [0], 0
    while len(body) - i > 1:
        if _msg_role(body[i]) == "user" and _msg_role(body[i + 1]) == "assistant":
            i += 2
        else:
            i += 1
        cuts.append(i)
    if len(cuts) == 1 or fits(body):
        return msgs, False
    lo, hi = 0, len(cuts) - 1   # cuts[lo] does not fit; take cuts[hi] if none do
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if fits(body[cuts[mid]:]):
            hi = mid
        else:
            lo = mid
    return head + body[cuts[hi]:], True


# --------------------------------------------------------------------------
# Model output -> Anthropic content blocks
# --------------------------------------------------------------------------
def _think_signature(open_marker, close_marker):
    """Opaque signature for a thinking block, carrying the exact markers.

    Anthropic's signature is a client-opaque blob the client echoes back with
    the block. This backend has no real one to hand out, so it stores what the
    next request's assistant turn must be rendered back into: llm_serve splices
    the previous round's token ids back into the prompt when the turn text is
    byte-identical, and dropping the markers would break that on every round
    (a full 15k-token re-prefill). The client never looks inside.
    """
    raw = json.dumps({"o": open_marker, "c": close_marker},
                     separators=(",", ":"))
    return base64.b64encode(raw.encode()).decode()


def _think_markers(signature):
    """(open, close) markers recorded in a thinking block, with a default for
    clients that dropped the block or rewrote its signature."""
    try:
        obj = json.loads(base64.b64decode(signature.encode()).decode())
        o, c = obj.get("o"), obj.get("c")
        if isinstance(o, str) and isinstance(c, str):
            return o, c
    except Exception:
        pass
    return THINK_OPEN, THINK_CLOSE


def _split_thinking(text):
    """Pull a leading thinking block off `text`.

    Returns (blocks, rest): `blocks` holds the thinking block (possibly empty
    reasoning, as when the model opens and closes at once) and `rest` is the
    answer. A reply that does not start with the opener is not thinking -- the
    markers then stay in the text, because this backend cannot invent a block
    the model did not write.
    """
    if text.startswith(THINK_OPEN):
        rest = text[len(THINK_OPEN):]
        j = rest.find(THINK_CLOSE)
        if j < 0:
            inner = rest
            rest = ""
            close = ""
        else:
            inner = rest[:j]
            rest = rest[j + len(THINK_CLOSE):]
            close = THINK_CLOSE
        return [{"type": "thinking", "thinking": inner,
                 "signature": _think_signature(THINK_OPEN, close)}], rest
    return [], text


def _tool_block(inner):
    name, args = _parse_tool_call(inner)
    return {
        "type": "tool_use",
        "id": "toolu_" + secrets.token_hex(12),
        "name": name,
        "input": args,
    }


def parse_output(text):
    """Split generated text into thinking / text / tool_use blocks.

    A call is delimited by its balanced JSON object or by the closing marker,
    whichever comes first: the model sometimes skips the marker and rambles on,
    and requiring it would turn a usable call into one unusable raw blob.
    """
    blocks, text = _split_thinking(text)
    rest = text
    while True:
        i = rest.find(TOOL_OPEN)
        if i < 0:
            if rest:
                blocks.append({"type": "text", "text": rest})
            break
        if i > 0:
            blocks.append({"type": "text", "text": rest[:i]})
        body = rest[i + len(TOOL_OPEN):]
        end = _json_end(body)
        j = body.find(TOOL_CLOSE)
        over = True
        if end is not None and (j < 0 or end <= j):
            inner = body[:end]
            tail = body[end:]
            if _after_json(tail) == "close":
                rest = tail.lstrip()[len(TOOL_CLOSE):]
                over = False
            else:
                rest = ""
        elif j >= 0:
            inner = body[:j]
            rest = body[j + len(TOOL_CLOSE):]
            over = False
        else:
            inner = body
            rest = ""
        blocks.append(_tool_block(inner))
        if over:
            break
    return blocks


def _loads_dict(text):
    if not text:
        return None
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _scan_json(text):
    """Walk the first JSON value in `text` with string/escape state.

    Returns (end, closers, in_string): `end` is the index just past a balanced
    value or None if it never closes, `closers` the delimiters still missing,
    `in_string` whether the text ends inside a string literal. Braces inside a
    string never count -- a tool argument is routinely a path or a regex.
    """
    stack = []
    in_str = esc = False
    for k, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            if stack and stack[-1] == ch:
                stack.pop()
                if not stack:
                    return k + 1, [], False
    return None, stack, in_str


def _json_end(text):
    """Index just past the first balanced JSON object in `text`, else None."""
    return _scan_json(text)[0]


def _after_json(tail):
    """What follows a balanced tool-call object: 'close', 'wait' or 'other'.

    'close' means the closing marker is there and the call is well formed.
    'wait' means only whitespace so far, or a prefix of either marker -- more
    tokens are needed to tell. 'other' means the model skipped its closing
    marker: whatever it generates next is degeneration, not reply content.
    """
    s = tail.lstrip()
    if s.startswith(TOOL_CLOSE):
        return "close"
    if s.startswith(TOOL_OPEN):
        return "other"
    if not s or any(m.startswith(s) for m in (TOOL_CLOSE, TOOL_OPEN)):
        return "wait"
    return "other"


def _close_json(text):
    """Append the closing delimiters a structurally truncated JSON value lacks.

    Qwen3-VL drops the final brace on some tool calls deterministically, and the
    raw fallback below then hands the client an argument object no tool schema
    accepts -- which the client retries forever. A value cut mid-string is left
    alone: closing it would invent content the model never wrote.
    """
    _, stack, in_str = _scan_json(text)
    if in_str or not stack:
        return None
    return text + "".join(reversed(stack))


def _parse_tool_call(inner):
    inner = inner.strip()
    obj = _loads_dict(inner)
    if obj is None:
        obj = _loads_dict(_close_json(inner))
    if obj is not None:
        name = obj.get("name", "")
        args = obj.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {"raw": args}
        if not isinstance(args, dict):
            args = {"value": args}
        return name, args
    # Tolerate the tool name sitting outside the JSON, e.g. when the model
    # emits `{"name": "Bash", "arguments": {...}}` badly or a bare function
    # call. Recover the name if we can, and keep the rest as a raw argument so
    # the client sees a tool_use rather than silent text.
    m = re.search(r'"name"\s*:\s*"([^"]+)"', inner)
    name = m.group(1) if m else ""
    return name, {"raw": inner}


# --------------------------------------------------------------------------
# A streaming parser that emits SSE events as the model generates.
# --------------------------------------------------------------------------
class StreamWriter:
    """Consumes token deltas and writes Anthropic SSE events.

    Holds back the tail of the text buffer so a `<tool_call>` split across
    tokens is never emitted as text first, and honours stop sequences the same
    way. `blocks` accumulates the same content as Anthropic blocks, which is
    what the non-streaming path returns -- one parser, so the two paths cannot
    disagree about where a tool call ends.
    """

    def __init__(self, wfile, model, max_tokens, stop_sequences, write,
                 on_over=None):
        self.wfile = wfile
        self.model = model
        self.max_tokens = max_tokens
        self.stop_sequences = [s for s in (stop_sequences or []) if s]
        self.holdback = max([len(TOOL_OPEN) - 1] +
                            [max(0, len(s) - 1) for s in self.stop_sequences])
        self.buf = ""
        # "decide" until the first bytes say whether the reply opens with
        #  thinking; then "think" until the closing marker; then "answer".
        self.phase = "decide"
        self.think_open = False
        self.in_tool = False
        self.after_tool = False
        self.text_buf = ""
        self.index = 0
        self.text_open = False
        self.stopped = False
        self.stop_reason = None
        self.stop_sequence = None
        self.text_emitted = 0
        self.saw_tool = False
        self.blocks = []
        self._write = write
        self._on_over = on_over

    # -- SSE ---------------------------------------------------------------
    def event(self, name, payload):
        data = json.dumps(payload, ensure_ascii=False)
        self._write(f"event: {name}\ndata: {data}\n\n".encode())

    def message_start(self, input_tokens, msg_id):
        self.event("message_start", {
            "type": "message_start",
            "message": {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": self.model,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": input_tokens, "output_tokens": 0},
            },
        })

    # -- content blocks ----------------------------------------------------
    def _open_thinking(self):
        if not self.think_open:
            self.think_open = True
            self.blocks.append({"type": "thinking", "thinking": "",
                                "signature": ""})
            self.event("content_block_start", {
                "type": "content_block_start",
                "index": self.index,
                "content_block": {"type": "thinking", "thinking": ""},
            })

    def _close_thinking(self, close_marker=""):
        if not self.think_open:
            return
        self.think_open = False
        sig = _think_signature(THINK_OPEN, close_marker)
        self.blocks[-1]["signature"] = sig
        # Anthropic ends a thinking block with its signature; the client keeps
        # it and hands it back, which is where _assistant_text() gets the
        # markers it must reproduce for the next round's prompt splice.
        self.event("content_block_delta", {
            "type": "content_block_delta",
            "index": self.index,
            "delta": {"type": "signature_delta", "signature": sig},
        })
        self.event("content_block_stop",
                   {"type": "content_block_stop", "index": self.index})
        self.index += 1

    def _emit_thinking(self, chunk):
        if not chunk or self.stopped:
            return
        self._open_thinking()
        self.blocks[-1]["thinking"] += chunk
        self.event("content_block_delta", {
            "type": "content_block_delta",
            "index": self.index,
            "delta": {"type": "thinking_delta", "thinking": chunk},
        })

    def _open_text(self):
        if not self.text_open:
            self.text_open = True
            self.event("content_block_start", {
                "type": "content_block_start",
                "index": self.index,
                "content_block": {"type": "text", "text": ""},
            })

    def _close_text(self):
        if self.text_open:
            self.event("content_block_stop",
                       {"type": "content_block_stop", "index": self.index})
            self.index += 1
            self.text_open = False

    def _emit_text(self, chunk):
        if not chunk or self.stopped:
            return
        self._open_text()
        self.text_emitted += len(chunk)
        if self.blocks and self.blocks[-1]["type"] == "text":
            self.blocks[-1]["text"] += chunk
        else:
            self.blocks.append({"type": "text", "text": chunk})
        self.event("content_block_delta", {
            "type": "content_block_delta",
            "index": self.index,
            "delta": {"type": "text_delta", "text": chunk},
        })

    def _emit_tool(self, inner):
        block = _tool_block(inner)
        self._close_text()
        idx = self.index
        self.blocks.append(block)
        self.event("content_block_start", {
            "type": "content_block_start",
            "index": idx,
            "content_block": {
                "type": "tool_use",
                "id": block["id"],
                "name": block["name"],
                "input": {},
            },
        })
        self.event("content_block_delta", {
            "type": "content_block_delta",
            "index": idx,
            "delta": {"type": "input_json_delta",
                      "partial_json": json.dumps(block["input"],
                                                 ensure_ascii=False)},
        })
        self.event("content_block_stop",
                   {"type": "content_block_stop", "index": idx})
        self.index += 1
        self.saw_tool = True

    # -- feeding -----------------------------------------------------------
    def feed(self, delta):
        if self.stopped:
            return
        self.buf += delta
        if self.after_tool:
            self._resolve_after_tool()
        else:
            self._pump()

    def _find_stop(self):
        """(index, sequence) of the earliest stop sequence in `buf`, or
        (-1, None)."""
        k, hit = -1, None
        for s in self.stop_sequences:
            p = self.buf.find(s)
            if p >= 0 and (k < 0 or p < k):
                k, hit = p, s
        return k, hit

    def _pump(self):
        while not self.stopped:
            if self.phase == "decide":
                # The opener is the first thing the model writes, so at most
                # one short delta is held while the buffer is still a prefix of
                # it. A reply that never matches goes straight to the answer
                # path and its text is emitted unchanged.
                if (len(self.buf) < len(THINK_OPEN)
                        and THINK_OPEN.startswith(self.buf)):
                    return
                if self.buf.startswith(THINK_OPEN):
                    self.buf = self.buf[len(THINK_OPEN):]
                    self.phase = "think"
                    self._open_thinking()
                    continue
                self.phase = "answer"
                continue
            if self.phase == "think":
                k, hit = self._find_stop()
                if k >= 0:
                    self._emit_thinking(self.buf[:k])
                    self.buf = ""
                    self.stopped = True
                    self.stop_reason = "stop_sequence"
                    self.stop_sequence = hit
                    return
                j = self.buf.find(THINK_CLOSE)
                if j >= 0:
                    self._emit_thinking(self.buf[:j])
                    self.buf = self.buf[j + len(THINK_CLOSE):]
                    self._close_thinking(THINK_CLOSE)
                    self.phase = "answer"
                    continue
                # Hold the tail back for a closing marker split across tokens.
                keep = len(THINK_CLOSE) - 1
                if len(self.buf) > keep:
                    self._emit_thinking(self.buf[:len(self.buf) - keep])
                    self.buf = self.buf[len(self.buf) - keep:]
                return
            if not self.in_tool:
                i = self.buf.find(TOOL_OPEN)
                if i < 0:
                    # Nothing to open yet: emit everything that cannot start a
                    # marker or a stop sequence. The sequence has to be searched
                    # for in the whole buffer -- cutting a fixed tail off and
                    # then looking only at the emitted part splits a sequence
                    # across the boundary, and neither half ever matches again.
                    k, hit = self._find_stop()
                    if k >= 0:
                        self._emit_text(self.buf[:k])
                        self.stopped = True
                        self.stop_reason = "stop_sequence"
                        self.stop_sequence = hit
                        self.buf = ""
                        return
                    keep = self.holdback
                    if len(self.buf) > keep:
                        self._emit_text(self.buf[:len(self.buf) - keep])
                        self.buf = self.buf[len(self.buf) - keep:]
                    return
                self._emit_safe(self.buf[:i])
                self._close_text()
                self.buf = self.buf[i + len(TOOL_OPEN):]
                self.in_tool = True
            # Inside a call the only delimiters are its own balanced JSON and
            # the closing marker. Searching for another opening marker here
            # would emit this call's JSON as prose when the model skips the
            # closer and starts a second one.
            end = _json_end(self.buf)
            j = self.buf.find(TOOL_CLOSE)
            if end is not None and (j < 0 or end <= j):
                inner, self.buf = self.buf[:end], self.buf[end:]
                self.in_tool = False
                self.after_tool = True
                self._emit_tool(inner)
                self._resolve_after_tool()
                return
            if j >= 0:
                inner, self.buf = self.buf[:j], self.buf[j + len(TOOL_CLOSE):]
                self.in_tool = False
                self._emit_tool(inner)
                continue
            return

    def _resolve_after_tool(self):
        verdict = _after_json(self.buf)
        if verdict == "wait":
            return
        self.after_tool = False
        if verdict == "close":
            self.buf = self.buf.lstrip()[len(TOOL_CLOSE):]
            self._pump()
        else:
            self._end_reply()

    def _end_reply(self):
        """A tool call finished without its closing marker. The reply is over:
        tell the backend to stop instead of paying for the degeneration that
        follows, which runs to the output cap at hundreds of ms per token."""
        self.stopped = True
        self.stop_reason = "tool_use"
        self.buf = ""
        if self._on_over is not None:
            self._on_over()

    def _emit_safe(self, chunk):
        """Emit text, honouring stop sequences inside it."""
        if not chunk or self.stopped:
            return
        for s in self.stop_sequences:
            k = chunk.find(s)
            if k >= 0:
                self._emit_text(chunk[:k])
                self.stopped = True
                self.stop_reason = "stop_sequence"
                self.stop_sequence = s
                return
        self._emit_text(chunk)

    def finish(self, reason, output_tokens):
        # A tool call cut off by the output cap is not usable. _parse_tool_call
        # would close its JSON and hand the client an argument blob like
        # {"raw": "{\"name\": \"Bash\", \"comm..."} -- the client then reports
        # "Invalid tool parameters", feeds that back, and the model regenerates
        # into the same cap: a loop that never terminates on its own. Report
        # max_tokens instead, which tells the client why and lets it retry the
        # turn with more room (or not at all).
        truncated_in_call = self.in_tool and reason == "length"
        if not self.stopped:
            tail = self.buf
            self.buf = ""
            if self.phase == "think":
                # The cap (or a client STOP) cut the reasoning off before the
                # closing marker. What was generated is still reasoning, so it
                # stays in the thinking block; the signature records that no
                # close marker was written.
                self._emit_thinking(tail)
            elif self.phase == "decide":
                # A reply shorter than the opener itself is not thinking.
                self._emit_safe(tail)
            elif self.in_tool:
                if not truncated_in_call:
                    # Generation ended inside a tool call for some other
                    # reason (client STOP, a stop token): the call is still
                    # complete enough to be worth delivering.
                    self._emit_tool(tail)
            elif not self.after_tool:
                self._emit_safe(tail)
        self._close_thinking()
        self._close_text()
        if self.stop_reason is None:
            if truncated_in_call:
                self.stop_reason = "max_tokens"
            elif getattr(self, "saw_tool", False):
                self.stop_reason = "tool_use"
            elif reason == "length":
                self.stop_reason = "max_tokens"
            else:
                self.stop_reason = "end_turn"
        self.event("message_delta", {
            "type": "message_delta",
            "delta": {"stop_reason": self.stop_reason,
                      "stop_sequence": self.stop_sequence},
            "usage": {"output_tokens": output_tokens},
        })
        self.event("message_stop", {"type": "message_stop"})
        return self.stop_reason


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
class Metrics:
    """Per-request latency and token accounting, queryable over HTTP.

    The [req] log line already carries these numbers, but a log is not a
    query surface: from a terminal you cannot ask "what was the median TTFT
    over the last 20 requests" without parsing it, and a client cannot see it
    at all. This keeps the same measurements in memory, in a bounded deque so
    a long-lived server cannot grow without limit.

    Two rates, and the distinction matters for a serving comparison:

    * TTFT -- request arrival to the first token. Contains the whole prefill,
      so it is the number that moves when the prompt gets longer or the KV
      prefix fails to hit.
    * TPOT -- time per output token, over the tokens AFTER the first one.
      The first token is prefill's product; including it would make TPOT a
      function of prompt length, which is exactly what TTFT already reports.
      This is the decode rate people mean when they compare hardware.

    Threading: requests are serialised by the backend lock, but the deque is
    touched from the handler thread and read from another, so it gets a lock
    of its own. Cheap -- a few appends per request.
    """

    def __init__(self, capacity=256):
        self._lock = threading.Lock()
        self._rows = collections.deque(maxlen=capacity)
        self._started = time.time()
        self._total = 0

    def record(self, msg_id, stream, t0, t_first, input_tokens, out_tokens,
               stop_reason, trimmed, error=None, t_end=None, t_last=None,
               prefix_reused=None, prefix_computed=None):
        """t_end is for tests: production passes None and the clock is read
        here, so callers cannot accidentally measure the wrong span.

        prefix_* are the backend's DONE fields (abi >= 4): how many prompt
        rows came out of the KV prefix cache this round and how many had to be
        prefilled. None means an older backend that does not report them.
        """
        t_end = time.time() if t_end is None else t_end
        wall = t_end - t0
        ttft = (t_first - t0) if t_first is not None else None
        n_out = out_tokens or 0
        # Tokens after the first: what TPOT averages over.
        n_dec = max(0, n_out - 1)
        dec_s = 0.0
        if ttft is not None and n_dec > 0:
            # Decode span runs from the first delta to the LAST one, not to
            # `wall`: the tail after the last token (finish event, socket
            # teardown, a client that hung up) is not decode, and including it
            # made a multi-minute reply report 0.0 ms/tok whenever that tail
            # happened to be short. See _log_req for the same change.
            end = t_last if t_last is not None else t_end
            dec_s = max(0.0, end - t_first)
        row = {
            "id": msg_id,
            "at": t_end,
            "stream": bool(stream),
            "input_tokens": input_tokens,
            "output_tokens": n_out,
            "wall_s": round(wall, 4),
            "ttft_s": None if ttft is None else round(ttft, 4),
            "tpot_s": round(dec_s / n_dec, 4) if n_dec > 0 else None,
            "decode_tokens": n_dec,
            # Unrounded, so the aggregate rate below is not built from
            # already-rounded per-request values.
            "_decode_s": dec_s,
            "stop_reason": stop_reason,
            "trimmed": bool(trimmed),
        }
        if prefix_reused is not None or prefix_computed is not None:
            reused = int(prefix_reused or 0)
            computed = int(prefix_computed or 0)
            total = reused + computed
            row["prefix_reused"] = reused
            row["prefix_computed"] = computed
            row["prefix_hit_rate"] = (
                round(reused / total, 4) if total > 0 else None)
        if error is not None:
            row["error"] = error
        with self._lock:
            self._rows.append(row)
            self._total += 1
        return row

    @staticmethod
    def _percentile(sorted_vals, q):
        """Nearest-rank percentile on an already-sorted list. q in [0, 100].

        Nearest-rank rather than interpolated: with a handful of samples a
        server operator wants an actual observed value, not a synthetic point
        between two of them, and it never reports a number better than the
        best or worse than the worst that really happened.
        """
        if not sorted_vals:
            return None
        k = max(0, min(len(sorted_vals) - 1,
                       int(round((q / 100.0) * (len(sorted_vals) - 1)))))
        return sorted_vals[k]

    def _summary(self, rows):
        def stats(key):
            vals = sorted(r[key] for r in rows if r[key] is not None)
            if not vals:
                return {"n": 0, "min": None, "p50": None, "p90": None,
                        "max": None, "mean": None}
            return {"n": len(vals),
                    "min": round(vals[0], 4),
                    "p50": round(self._percentile(vals, 50), 4),
                    "p90": round(self._percentile(vals, 90), 4),
                    "max": round(vals[-1], 4),
                    "mean": round(sum(vals) / len(vals), 4)}

        ok = [r for r in rows if "error" not in r]
        out = {
            "requests": len(rows),
            "errors": len(rows) - len(ok),
            "input_tokens": sum(r["input_tokens"] for r in rows),
            "output_tokens": sum(r["output_tokens"] for r in rows),
            "ttft_s": stats("ttft_s"),
            "tpot_s": stats("tpot_s"),
            "wall_s": stats("wall_s"),
        }
        # Decode tokens/second is what people quote against other engines.
        # Derived from summed tokens over summed decode time, so a long reply
        # counts more than a one-token one (per-request TPOTs would not).
        dec_tokens = sum(r["decode_tokens"] for r in ok)
        dec_s = sum(r["_decode_s"] for r in ok)
        out["decode_tokens"] = dec_tokens
        out["decode_tokens_per_s"] = (
            round(dec_tokens / dec_s, 2) if dec_s > 0 else None)
        # KV prefix cache effectiveness: rows reused vs rows prefilled. A
        # request is a "hit" when it reused at least one row above zero. Only
        # rounds whose backend reported the fields (abi >= 4) count.
        pr = [r for r in rows if "prefix_reused" in r]
        reused = sum(r["prefix_reused"] for r in pr)
        computed = sum(r["prefix_computed"] for r in pr)
        out["prefix_reused"] = reused
        out["prefix_computed"] = computed
        out["prefix_hits"] = sum(1 for r in pr if r["prefix_reused"] > 0)
        out["prefix_reported"] = len(pr)
        out["prefix_hit_rate"] = (
            round(reused / (reused + computed), 4)
            if reused + computed > 0 else None)
        return out

    def snapshot(self, limit=20):
        with self._lock:
            rows = list(self._rows)
            total = self._total
        recent = rows[-limit:] if limit and limit > 0 else rows
        # _decode_s is an aggregate input, not part of the public row shape.
        public_recent = [{k: v for k, v in r.items() if not k.startswith("_")}
                         for r in reversed(recent)]
        return {
            "uptime_s": round(time.time() - self._started, 1),
            "completed_since_start": total,
            "window": len(rows),
            "all": self._summary(rows),
            "recent": self._summary(recent),
            "recent_n": len(recent),
            "requests": public_recent,
        }


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "vkop-anthropic/1"

    backend: Backend = None
    _sse_open = False
    metrics: Metrics = None
    # Set when the gateway fronts more than the LLM (see main()).
    manager = None          # model_manager.ModelManager
    llm_model = "llm"       # the LLM's name in the manager
    image_model = None      # the image backend's name, or None
    image_name = None       # its public model id
    image_steps = 40
    video = None            # video_backend.VideoService, or None
    default_model = "vkop-qwen3-vl-2b"
    max_output = 1024
    sampling = {}           # server defaults for temperature / top_k / top_p
    image_limits = {}       # image_backend.parse_request limits
    mem_budget_gb = None    # dashboard: gateway memory budget
    llm_mem_gb = None       # dashboard: LLM's resident estimate
    started_at = _STARTED_AT  # dashboard: process start (UTC ISO)

    def log_message(self, fmt, *args):
        sys.stderr.write("[http] %s\n" % (fmt % args))

    # -- model catalogue ---------------------------------------------------
    def models(self):
        """What each served model can do and its limits, for /v1/models.

        The numbers are the live ones (the KV window is what llm_serve
        reported in READY, not the preset's request), so a client can size
        itself from here instead of from the README: context_window is the
        value for CLAUDE_CODE_MAX_CONTEXT_TOKENS.
        """
        status = self.manager.status() if self.manager is not None else {}

        def entry(mid, name, caps, limits):
            st = status.get(name, {})
            out = {"id": mid, "type": "model", "object": "model",
                   "display_name": mid, "created_at": _STARTED_AT,
                   "capabilities": caps,
                   "vkop": {**limits,
                            **{k: st[k] for k in ("resident", "busy", "waiting")
                               if k in st}}}
            # Anthropic Models API names, for clients that read the standard
            # shape (max_input_tokens = context window, max_tokens = output).
            if "context_window" in limits:
                out["max_input_tokens"] = limits["context_window"]
                out["max_tokens"] = limits.get("max_output_tokens", 0)
            return out

        sp = {k: v for k, v in self.sampling.items() if v is not None}
        caps = ["messages", "streaming", "tools", "count_tokens"]
        if getattr(self.backend, "images", False):
            caps.append("images")
        out = [entry(self.default_model, self.llm_model, caps,
                     {"context_window": self.backend.max_kv,
                      "max_output_tokens": self.max_output,
                      "sampling_defaults": sp or "greedy",
                      "thinking_levels": ["off", "low", "medium", "high", "max"],
                      **({"max_images": MAX_IMAGES_PER_REQUEST,
                          "image_max_bytes": MAX_IMAGE_BYTES}
                         if getattr(self.backend, "images", False) else {})})]
        if self.image_model:
            be = self.manager.workers[self.image_model]
            lim = self.image_limits
            out.append(entry(self.image_name, self.image_model,
                             ["images.generations", "streaming", "enhance"],
                             {"sizes": [f"{be.width}x{be.height}"],
                              "max_prompt_tokens": be.max_prompt_tokens,
                              "default_steps": self.image_steps,
                              "max_steps": lim.get("max_steps", 200),
                              "max_n": lim.get("max_n", 16),
                              "response_formats": ["b64_json"]}))
        if self.video is not None:
            v = self.video
            out.append(entry(v.model_name, v.name, ["videos", "async"],
                             {"max_prompt_tokens": v.backend.max_prompt_tokens,
                              "default_steps": v.backend.default_steps,
                              **v.limits}))
        return out

    # -- helpers -----------------------------------------------------------
    def _json(self, code, payload):
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    # -- SSE ---------------------------------------------------------------
    # BaseHTTPRequestHandler speaks HTTP/1.1 here, and an event stream has no
    # Content-Length, so the reply must be chunked. Without it the client keeps
    # the connection open waiting for a body that never ends -- the stream
    # arrives but the request never completes.
    def _sse_start(self):
        # Idempotent: a request that waited for the GPU has opened its stream
        # already (see _keepalive). _sse_close resets it for the next request
        # on the same keep-alive connection.
        if self._sse_open:
            return
        self._sse_open = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

    def _sse_write(self, data: bytes):
        # One chunk, one send: wfile is unbuffered, so three writes were three
        # syscalls (and three TCP segments) per token.
        self.wfile.write(b"%X\r\n%s\r\n" % (len(data), data))

    def _sse_close(self):
        self._sse_open = False
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def _keepalive(self, stream):
        """on_wait for ModelManager.use: while a request queues behind another
        model's work (a video job holds the GPU for minutes), a streamed reply
        opens its event stream and sends an SSE comment every tick. Every SSE
        parser ignores comment lines, so the client sees a live connection
        instead of minutes of silence -- and a client that has gone away is
        noticed here (the write fails) and leaves the queue, rather than being
        served to nobody when its turn comes."""
        if not stream:
            return None

        def tick(waited, holder):
            self._sse_start()
            self._sse_write(b": queued %.0fs behind %s\n\n"
                            % (waited, (holder or "?").encode()))
        return tick

    def _llm_slot(self, on_wait=None):
        if self.manager is None:
            return contextlib.nullcontext(self.backend)
        return self.manager.use(self.llm_model, on_wait=on_wait)

    def _error(self, code, err_type, message):
        self._json(code, {"type": "error",
                          "error": {"type": err_type, "message": message}})

    @staticmethod
    def _overflow_message(e):
        """Engine `context_overflow: ...` -> the shape Claude Code recognises.

        CC's reactive compact watches the error text for "prompt is too long"
        (optionally followed by `\\d+ tokens > \\d+`); an unrecognised message
        just fails the turn.  Re-word it so CC can compact and retry.
        """
        msg = str(e)
        if not msg.startswith("context_overflow"):
            return msg
        # "context_overflow: prompt is 60009 tokens, which fills the 57344-row KV window; ..."
        import re as _re
        mm = _re.search(r"prompt is (\d+) tokens.*?(\d+)-row KV window", msg)
        if mm:
            return f"prompt is too long: {mm.group(1)} tokens > {mm.group(2)} maximum"
        return "prompt is too long"

    def _read_json(self):
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        _dump_request(self._path_only(), raw)
        return json.loads(raw.decode("utf-8"))

    # -- routes ------------------------------------------------------------
    # Claude Code appends query parameters (e.g. ?beta=true) to the path, and
    # probes /api/hello with HEAD before the first request. Both are routing
    # concerns, so normalise them here rather than in each handler.
    def _path_only(self):
        return self.path.split("?", 1)[0].rstrip("/") or "/"

    def do_HEAD(self):
        code = 200 if self._path_only() in (
            "/health", "/healthz", "/", "/ui", "/web", "/api/status",
            "/api/hello") else 404
        self.send_response(code)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        path = self._path_only()
        if path in ("/health", "/healthz"):
            self._json(200, {"status": "ok"})
        elif path in ("/", "/ui", "/web") or path == "/api/status":
            import web_ui
            query = self.path.split("?", 1)[1] if "?" in self.path else ""
            if web_ui.handle_get(self, path, query):
                return
            self._error(404, "not_found_error", self.path)
        elif path in ("/metrics", "/v1/metrics"):
            # GET /metrics?limit=N -- N most recent requests in "recent" and
            # in the per-request list; "all" always covers the whole window.
            # ?limit=0 makes "recent" the whole window too.
            limit = 20
            qs = self.path.split("?", 1)
            if len(qs) == 2:
                for part in qs[1].split("&"):
                    k, _, v = part.partition("=")
                    if k == "limit":
                        try:
                            limit = int(v)
                        except ValueError:
                            self._error(400, "invalid_request_error",
                                        f"limit must be an integer, got {v!r}")
                            return
            if self.metrics is None:
                self._error(503, "api_error", "metrics not initialised")
                return
            snap = self.metrics.snapshot(limit)
            if self.manager is not None:
                snap["models"] = self.manager.status()
            self._json(200, snap)
        elif path == "/v1/models":
            data = self.models()
            self._json(200, {"data": data, "has_more": False,
                             "first_id": data[0]["id"], "last_id": data[-1]["id"]})
        elif path.startswith("/v1/models/"):
            want = path[len("/v1/models/"):]
            hit = [m for m in self.models() if m["id"] == want]
            if hit:
                self._json(200, hit[0])
            else:
                self._error(404, "not_found_error", f"no model {want!r}")
        elif path == "/api/hello":
            # Not an Anthropic endpoint; probe traffic just needs "reachable".
            self._json(200, {"ok": True})
        elif path.startswith("/v1/videos"):
            import video_backend
            if not video_backend.handle_get(self, path):
                self._error(404, "not_found_error", self.path)
        else:
            self._error(404, "not_found_error", self.path)

    def do_DELETE(self):
        path = self._path_only()
        if path.startswith("/v1/videos/"):
            import video_backend
            if video_backend.handle_delete(self, path):
                return
        self._error(404, "not_found_error", self.path)

    def do_POST(self):
        self._sse_open = False
        try:
            req = self._read_json()
        except (ValueError, UnicodeDecodeError) as e:
            self._error(400, "invalid_request_error", f"bad JSON body: {e}")
            return

        path = self._path_only()
        if path == "/v1/images/generations":
            import image_backend
            image_backend.handle_generation(self, req)
        elif path == "/v1/videos":
            import video_backend
            video_backend.handle_create(self, req)
        elif path == "/v1/messages":
            self._messages(req)
        elif path == "/v1/messages/count_tokens":
            # The LLM holds the GPU (and its memory) for the whole request; an
            # image model that does not fit beside it is unloaded first.
            with self._llm_slot():
                self._count_tokens(req)
        else:
            self._error(404, "not_found_error", self.path)

    def _prepare(self, req, max_tokens):
        """Request -> backend message list that fits the KV window.

        Returns (msgs, max_tokens, trimmed). The backend clamps max_tokens to
        the room it has, but a prompt that fills the window on its own has to
        be shortened here: unlike llm_chat there is no ring window, so the
        whole conversation has to fit at once.
        """
        allow_images = bool(getattr(self.backend, "images", False))
        msgs = to_backend_messages(req, allow_images=allow_images)
        has_images = any(_msg_has_image(m) for m in msgs)
        if _is_compact_request(req):
            return self._prepare_compact(msgs, has_images, max_tokens)
        # A client's max_tokens is a ceiling, not a target. Claude Code asks
        # for 32000 and treats a truncated reply as an error ("exceeded the
        # 32000 output token maximum"), so the safe shape is: honour a small
        # request exactly, but never let the window decide the answer -- cap at
        # --max-output, which is what this hardware can actually finish.
        if max_tokens > self.max_output:
            max_tokens = self.max_output
        # trim_to_window itself compares `prompt + max_tokens <= budget`, so
        # the budget is the whole KV window (--max-kv), not window - max_tokens
        # (which double-counted the output reserve and dropped a round early).
        budget = self.backend.max_kv
        trimmed = False
        if budget > 0:
            # The heuristic pass first: cheap, and it removes the obviously
            # oversized cases. Then an exact tokenizer count decides whether
            # anything is still over -- CJK, code, and special markers run
            # closer to 1.3 bytes/token, so 3 chars/token under-estimates
            # badly and would let an over-long prompt through.
            msgs, trimmed = trim_to_window(msgs, max_tokens, budget)
            # The byte upper bound cannot see how many vision tokens an image
            # expands to (that needs its dimensions), so an image history
            # always goes through the exact COUNT.
            if not has_images and token_upper_bound(msgs) + max_tokens <= budget:
                return msgs, max_tokens, trimmed
            try:
                if self.backend.count(msgs) + max_tokens > budget:
                    msgs, trimmed2 = trim_to_window(
                        msgs, max_tokens, budget,
                        count=lambda m: self.backend.count(m))
                    trimmed = trimmed or trimmed2
            except Exception as e:
                sys.stderr.write(f"[serve] exact recount failed ({e}); "
                                 "using the character estimate\n")
        return msgs, max_tokens, trimmed

    def _prepare_compact(self, msgs, has_images, max_tokens):
        """/compact: keep the whole history and let the output reserve give way.

        The request asks for a summary of the entire conversation, so trimming
        the oldest turns here would discard exactly what is being summarized.
        The summary can legitimately exceed --max-output, so max_tokens is
        honoured up to the room the prompt leaves: the engine needs
        max_kv - 1 - prompt > 0 rows of headroom (llm_engine.hpp generate()).
        Only when the prompt alone fills the window are old turns dropped.
        """
        budget = self.backend.max_kv
        if budget <= 0:
            return msgs, max_tokens, False
        # The byte upper bound cannot see how many vision tokens an image
        # expands to, so an image history always goes through COUNT.
        if not has_images and token_upper_bound(msgs) + max_tokens < budget:
            sys.stderr.write(
                f"[serve] compact request: output cap raised to {max_tokens}\n")
            return msgs, max_tokens, False
        try:
            prompt = self.backend.count(msgs)
        except Exception as e:
            sys.stderr.write(f"[serve] compact prompt count failed ({e}); "
                             "using the character estimate\n")
            prompt = None
        if prompt is not None and budget - prompt - 1 > 0:
            max_tokens = min(max_tokens, budget - prompt - 1)
            sys.stderr.write(
                f"[serve] compact request: output cap raised to {max_tokens}\n")
            return msgs, max_tokens, False
        # The prompt alone fills the window (or its size is unknown): keep a
        # small generation reserve and trim the oldest rounds as a last resort.
        max_tokens = max(1, min(max_tokens, 256))
        msgs, trimmed = trim_to_window(msgs, max_tokens, budget)
        try:
            if self.backend.count(msgs) + max_tokens > budget:
                msgs, trimmed2 = trim_to_window(
                    msgs, max_tokens, budget,
                    count=lambda m: self.backend.count(m))
                trimmed = trimmed or trimmed2
        except Exception as e:
            sys.stderr.write(f"[serve] compact recount failed ({e}); "
                             "using the character estimate\n")
        sys.stderr.write("[serve] compact prompt fills the KV window; "
                         "history trimmed\n")
        return msgs, max_tokens, trimmed

    def _count_tokens(self, req):
        try:
            allow_images = bool(getattr(self.backend, "images", False))
            msgs = to_backend_messages(req, allow_images=allow_images)
            n = self.backend.count(msgs)
        except Exception as e:
            self._error(400, "invalid_request_error", str(e))
            return
        self._json(200, {"input_tokens": n})

    def _log_req(self, msg_id, stream, t0, t_first, input_tokens, out_tokens,
                 stop_reason, trimmed, error=None, t_last=None,
                 prefix_reused=None, prefix_computed=None):
        """One line per request: the numbers a client actually feels.

        The backend's own log answers a different question and cannot answer
        this one: its "prefill ... ms" is the LAST chunk's Run(), so a
        multi-chunk prompt is under-reported there (see llm_serve.cpp), and it
        never sees the HTTP round trip or the token counts together. Wall time
        and time-to-first-token only exist at this layer.

        `tpot` is the DECODE span divided by the tokens after the first, and
        the span is measured between the first and the LAST delta rather than
        as `wall - ttft`. The latter folds the response's tail (finish event,
        socket teardown, a client that hung up) into the same bucket, and on a
        round where that tail is short it reads as 0.0 ms/tok for a reply that
        took minutes -- which is worse than no number, because it looks like a
        decode that cost nothing.
        """
        wall = time.time() - t0
        ttft = (t_first - t0) if t_first is not None else 0.0
        n_out = out_tokens or 0
        # The first token is prefill's product, not a decode step, so the
        # per-token rate is over the tokens after it. With 0 or 1 out there is
        # no decode span to average and the field is left out.
        dec = ""
        n_dec = n_out - 1
        if n_dec > 0 and t_first is not None and t_last is not None:
            span = max(0.0, t_last - t_first)
            dec = f" tpot={1000.0 * span / n_dec:.1f}ms/tok"
        elif n_dec > 0:
            # No delta timestamps (a caller that predates t_last): fall back to
            # the old bound rather than dropping the field.
            span = max(1e-6, wall - ttft)
            dec = f" tpot={1000.0 * span / n_dec:.1f}ms/tok"
        pre = ""
        if prefix_reused is not None or prefix_computed is not None:
            pre = f" reuse={int(prefix_reused or 0)}/{int(prefix_computed or 0)}"
        tag = "req" if error is None else "req!"
        sys.stderr.write(
            f"[{tag}] {msg_id} {'stream' if stream else 'sync'} "
            f"in={input_tokens} out={n_out} wall={wall:.3f}s "
            f"ttft={ttft:.3f}s{dec}{pre} stop={stop_reason or 'error'}"
            f" trim={'yes' if trimmed else 'no'}"
            + (f" error={error}" if error is not None else "")
            + "\n")
        sys.stderr.flush()
        # Same measurements, kept for GET /metrics. Recorded even on failure
        # so an error appears in the counters rather than vanishing from them.
        if self.metrics is not None:
            self.metrics.record(msg_id, stream, t0, t_first, input_tokens,
                                out_tokens, stop_reason, trimmed, error,
                                t_last=t_last, prefix_reused=prefix_reused,
                                prefix_computed=prefix_computed)

    def _messages(self, req):
        stream = bool(req.get("stream"))
        msg_id = "msg_" + uuid.uuid4().hex[:24]
        t0 = time.time()
        entered = False
        try:
            # The LLM holds the GPU (and its memory) for the whole request; an
            # image model that does not fit beside it is unloaded first.
            with self._llm_slot(self._keepalive(stream)):
                entered = True
                self._messages_locked(req, stream, msg_id, t0)
        except OSError:
            if entered:
                raise
            # The keepalive write failed: the client left while queued.
            self._log_req(msg_id, stream, t0, None, 0, 0, None, False,
                          error="client disconnected while queued")

    def _messages_locked(self, req, stream, msg_id, t0):
        model = req.get("model") or self.default_model
        max_tokens = int(req.get("max_tokens") or self.max_output)
        stop_sequences = req.get("stop_sequences") or []
        try:
            msgs, max_tokens, trimmed = self._prepare(req, max_tokens)
        except Exception as e:
            self._log_req(msg_id, stream, t0, None, 0, 0, None, False,
                          error=str(e))
            if self._sse_open:
                # The stream opened while queued: the 400 can only be an event.
                self._sse_write(b"event: error\ndata: %s\n\n" % json.dumps(
                    {"type": "error", "error": {
                        "type": "invalid_request_error",
                        "message": str(e)}}).encode())
                self._sse_close()
            else:
                self._error(400, "invalid_request_error", str(e))
            return
        if trimmed:
            sys.stderr.write("[serve] history trimmed to fit the KV window\n")

        if not stream:
            self._messages_sync(req, msgs, model, max_tokens, stop_sequences,
                                msg_id, t0, trimmed)
            return

        self._sse_start()

        writer = StreamWriter(self.wfile, model, max_tokens, stop_sequences,
                              self._sse_write,
                              on_over=lambda: self.backend.stop(msg_id))
        out_tokens = 0
        input_tokens = 0
        t_first = None
        # Last delta's arrival. TTFT is prefill's product and `wall` also
        # carries the tail of the response, so neither alone measures decode:
        # tpot is (t_last - t_first) / (out - 1). Leaving it as (wall - ttft)
        # reported 0.0 ms/tok whenever the client hung up right after the last
        # token -- the whole decode span then collapses into a rounding error
        # even though the round took minutes.
        t_last = None
        started = False
        done_reason = "stop"
        err = None
        done_extra = None
        gen = None
        try:
            gen = self.backend.generate(msgs, max_tokens, rid=msg_id,
                                        sample=_sampling(req, self.sampling))
            for frame in gen:
                if frame[0] == "tokens_in":
                    # message_start carries the prompt's token count, so it
                    # waits for the backend's first frame (the count) instead
                    # of announcing a zero.
                    input_tokens = frame[1]
                    writer.message_start(input_tokens, msg_id)
                    started = True
                elif frame[0] == "delta":
                    now = time.time()
                    if t_first is None:
                        t_first = now
                    t_last = now
                    if not started:
                        writer.message_start(0, msg_id)
                        started = True
                    writer.feed(frame[1])
                elif frame[0] == "done":
                    done_reason, out_tokens = frame[1], frame[2]
                    done_extra = frame[3] if len(frame) > 3 else None
            if not started:
                writer.message_start(0, msg_id)
            writer.finish(done_reason, out_tokens)
        except (BrokenPipeError, ConnectionResetError):
            err = "client disconnected"
            # The backend round is still running and holds its lock: ask it to
            # stop at the next decode step and DRAIN the remaining frames to
            # DONE, so the next request does not read this round's leftovers.
            try:
                self.backend.stop(msg_id)
                done_reason, out_tokens, done_extra = self._drain(gen, done_reason,
                                                                  out_tokens)
            except Exception:
                pass
            return
        except Exception as e:
            err = str(e)
            try:
                writer.event("error", {"type": "error",
                                       "error": {"type": "api_error",
                                                 "message": self._overflow_message(e)}})
            except OSError:
                pass
        finally:
            pre_r = done_extra.get("prefix_reused") if done_extra else None
            pre_c = done_extra.get("prefix_computed") if done_extra else None
            self._log_req(msg_id, stream, t0, t_first, input_tokens,
                          out_tokens, writer.stop_reason, trimmed, err,
                          t_last=t_last, prefix_reused=pre_r,
                          prefix_computed=pre_c)
            try:
                self._sse_close()
            except OSError:
                pass

    @staticmethod
    def _drain(gen, done_reason, out_tokens):
        """Consume a generation to DONE without a client, returning its tail."""
        if gen is None:
            return done_reason, out_tokens, None
        extra = None
        try:
            for frame in gen:
                if frame[0] == "done":
                    done_reason, out_tokens = frame[1], frame[2]
                    extra = frame[3] if len(frame) > 3 else None
        except Exception:
            pass
        return done_reason, out_tokens, extra

    def _messages_sync(self, req, msgs, model, max_tokens, stop_sequences,
                       msg_id, t0, trimmed):
        # The streaming writer with the SSE sink discarded: one parser decides
        # where a tool call ends, so a reply cannot be a usable tool_use over
        # SSE and an unusable raw blob here.
        writer = StreamWriter(None, model, max_tokens, stop_sequences,
                              lambda data: None,
                              on_over=lambda: self.backend.stop(msg_id))
        reason = "stop"
        out_tokens = 0
        input_tokens = 0
        t_first = None
        t_last = None
        done_extra = None
        try:
            for frame in self.backend.generate(msgs, max_tokens, rid=msg_id,
                                               sample=_sampling(req, self.sampling)):
                if frame[0] == "tokens_in":
                    input_tokens = frame[1]
                elif frame[0] == "delta":
                    now = time.time()
                    if t_first is None:
                        t_first = now
                    t_last = now
                    writer.feed(frame[1])
                elif frame[0] == "done":
                    reason, out_tokens = frame[1], frame[2]
                    done_extra = frame[3] if len(frame) > 3 else None
        except Exception as e:
            self._log_req(msg_id, False, t0, t_first, input_tokens, out_tokens,
                          None, trimmed, error=str(e), t_last=t_last)
            self._error(500, "api_error", self._overflow_message(e))
            return

        writer.finish(reason, out_tokens)
        pre_r = done_extra.get("prefix_reused") if done_extra else None
        pre_c = done_extra.get("prefix_computed") if done_extra else None
        self._log_req(msg_id, False, t0, t_first, input_tokens, out_tokens,
                      writer.stop_reason, trimmed, t_last=t_last,
                      prefix_reused=pre_r, prefix_computed=pre_c)
        self._json(200, {
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": writer.blocks,
            "stop_reason": writer.stop_reason,
            "stop_sequence": writer.stop_sequence,
            "usage": {"input_tokens": input_tokens,
                      "output_tokens": out_tokens},
        })


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def build_backend(args):
    # The model path is part of the KV cache fingerprint, so normalise it here:
    # a relative --model would make the file record (and later demand) a path
    # that only resolves from whatever cwd the server happened to start in.
    model = os.path.abspath(os.path.expanduser(args.model))
    argv = [args.bin, model, args.embed, args.tokenizer,
            "--max-kv", str(args.max_kv), "--kv-kind", args.kv_kind,
            "--prefill-chunk", str(args.prefill_chunk)]
    if args.context_length > 0:
        argv += ["--context-length", str(args.context_length)]
    if args.kv_budget_mb > 0:
        argv += ["--kv-budget-mb", repr(args.kv_budget_mb)]
    if args.kv_cache:
        # One path, both directions. Expand it here: the backend is exec'd
        # without a shell, so a ~/... the user typed would stay literal.
        cache = os.path.abspath(os.path.expanduser(args.kv_cache))
        argv += ["--kv-warm", cache, "--kv-dump", cache]
    if args.repetition_penalty != 1.0:
        argv += ["--repetition-penalty", repr(args.repetition_penalty)]
    if args.seed != 0:
        argv += ["--seed", str(args.seed)]
    visual = getattr(args, "visual", "") or ""
    if visual:
        visual = os.path.abspath(os.path.expanduser(visual))
        if os.path.exists(visual):
            argv += ["--visual", visual]
        else:
            sys.stderr.write(f"[serve] visual tower missing: {visual} "
                             "(image input disabled)\n")
    env = {}
    # The coopmat routes compute wrong values on this GPU in the current
    # build (MatMulTest/MatMulGroupedBatchBuffer fail without any model, and
    # the model's answers degrade as soon as prefill is wide enough to select
    # them). Until that is fixed the server pins the known-correct routes;
    # --coop restores the default selection for benchmarking.
    if not args.coop:
        env["VKOP_NO_COOP"] = "1"
    # "auto" is resolved by the backend after it loads the model; until its
    # READY line says the real number, trim against the model's context.
    guess = args.max_kv if args.max_kv != "auto" else (args.context_length or 8192)
    be = Backend(argv, env, max_kv=int(guess))
    be.mem_gb = args.llm_mem_gb
    return be


def build_image_backend(args):
    import image_backend
    argv = [args.image_bin, args.image_prefill, args.image_decode,
            "--text-encoder", args.image_text_encoder,
            "--embeds", args.image_embeds,
            "--tokenizer", args.image_tokenizer,
            "--vae", args.image_vae,
            "--steps", str(args.image_steps),
            "--keep", args.image_keep]
    return image_backend.ImageBackend(argv, mem_gb=args.image_mem_gb)


def build_video_backend(args):
    import video_backend
    # --video-te may list slices, so the preset loader cannot resolve it as
    # one path: expand each part here (absolute or ~ paths in a preset).
    te = ",".join(os.path.expanduser(p) for p in args.video_te.split(",") if p)
    argv = [args.video_bin, "--dit", args.video_dit, "--te", te,
            "--embed", args.video_embed, "--tokenizer", args.video_tokenizer,
            "--vae", args.video_vae, "--steps", str(args.video_steps),
            "--shift-video", repr(args.video_shift), "--keep", args.video_keep]
    if args.video_audio_vae:
        argv += ["--audio-vae", args.video_audio_vae]
    # The DiT's shapes are dynamic: without activation reuse every
    # intermediate keeps its own buffer (tens of GB at 768p). The LLM's
    # VKOP_NO_COOP pin is deliberately not passed: H3 needs the coop8 GEMMs.
    env = {"VKOP_ACTIVATION_REUSE": "1"}
    return video_backend.VideoBackend(argv, env, mem_gb=args.video_mem_gb)


def _default_budget_gb():
    """70% of physical memory: what the resident models may add up to.

    The rest is the OS, the page cache the weights stream through, and every
    other process. 36 GB -> 25 GB, which keeps Qwen-Image (~22 GB) and the LLM
    from sharing the machine -- the OOM reboot this budget exists to prevent.
    """
    try:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return 24.0
    return round(0.7 * total / 2**30, 1)


# Every option a preset may set: long name -> (does it name a file, converter).
# One table drives the parser defaults, the preset loader and the unknown-key
# check, so those three cannot drift apart. A key the table does not hold is an
# error rather than a silent no-op: a typo'd "max_kV" that the server ignores is
# the failure this whole file exists to make visible.
def _max_kv_value(v):
    """--max-kv: a row count, or "auto" (the model's context, capped by the
    device memory budget -- resolved by llm_serve after the model loads)."""
    if isinstance(v, str) and v.strip().lower() == "auto":
        return "auto"
    n = int(v)
    if n <= 0:
        raise ValueError("--max-kv must be > 0 or auto")
    return n


_PRESET_OPTIONS = {
    "host": (False, str),
    "port": (False, int),
    "bin": (True, str),
    "model": (True, str),
    "embed": (True, str),
    "tokenizer": (True, str),
    "model-name": (False, str),
    "max-kv": (False, _max_kv_value),
    "context-length": (False, int),
    "kv-budget-mb": (False, float),
    "kv-kind": (False, str),
    "prefill-chunk": (False, int),
    "kv-cache": (True, str),
    "visual": (True, str),
    "coop": (False, bool),
    "repetition-penalty": (False, float),
    "seed": (False, int),
    "max-output": (False, int),
    "temperature": (False, float),
    "top-k": (False, int),
    "top-p": (False, float),
    "llm-mem-gb": (False, float),
    "mem-budget-gb": (False, float),
    "image": (False, bool),
    "image-bin": (True, str),
    "image-prefill": (True, str),
    "image-decode": (True, str),
    "image-text-encoder": (True, str),
    "image-embeds": (True, str),
    "image-tokenizer": (True, str),
    "image-vae": (True, str),
    "image-steps": (False, int),
    "image-keep": (False, str),
    "image-mem-gb": (False, float),
    "image-model-name": (False, str),
    "image-max-n": (False, int),
    "image-max-steps": (False, int),
    "video": (False, bool),
    "video-bin": (True, str),
    "video-dit": (True, str),
    "video-te": (False, str),  # one graph or comma-separated slices (absolute or ~)
    "video-embed": (True, str),
    "video-tokenizer": (True, str),
    "video-vae": (True, str),
    "video-audio-vae": (True, str),
    "video-steps": (False, int),
    "video-shift": (False, float),
    "video-keep": (False, str),
    "video-keep-jobs": (False, int),
    "video-mem-gb": (False, float),
    "video-model-name": (False, str),
    "video-max-steps": (False, int),
    "video-max-frames": (False, int),
    "video-default-size": (False, str),
    "video-default-seconds": (False, float),
}

# The environment variable each option already honoured, so a preset that takes
# precedence over one can say which. Absent means the option has no env var
# (--coop, --model-name) and nothing can be shadowed.
_PRESET_ENV = {
    "host": "VKOP_SERVE_HOST", "port": "VKOP_SERVE_PORT",
    "bin": "VKOP_SERVE_BIN", "model": "VKOP_MODEL", "embed": "VKOP_EMBED",
    "tokenizer": "VKOP_TOKENIZER", "max-kv": "VKOP_MAX_KV",
    "context-length": "VKOP_CONTEXT_LENGTH", "kv-budget-mb": "VKOP_KV_BUDGET_MB",
    "kv-kind": "VKOP_KV_KIND", "prefill-chunk": "VKOP_SERVE_CHUNK",
    "kv-cache": "VKOP_KV_CACHE", "visual": "VKOP_VISUAL",
    "repetition-penalty": "VKOP_REPETITION_PENALTY",
    "seed": "VKOP_SEED", "max-output": "VKOP_MAX_OUTPUT",
}


def _preset_bool(value, path, name, key):
    """JSON has real booleans, so anything else here is a typo.

    `bool("false")` is True, which would turn --coop on for a config that asked
    for it off -- silently, and coopmat is the route with known numeric errors.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in (
            "true", "false", "yes", "no", "on", "off", "1", "0"):
        return value.strip().lower() in ("true", "yes", "on", "1")
    raise SystemExit(f"--config {path}: preset {name!r} key {key!r} wants a "
                     f"boolean, got {value!r}")


def load_preset(path, want=None):
    """Read one preset out of the config at `path`.

    Schema is ``{"presets": {name: {...}}, "default": name}``. A file with no
    ``presets`` key is taken as a single unnamed preset: the common case is one
    file per model setup, and making that file invent a name is friction.

    Relative paths resolve against the config's own directory, not the cwd, so
    a config that sits beside its artifacts keeps working when it is moved or
    checked out elsewhere -- which is most of the reason to have the file. (The
    rest is that the paths stop living in five exported variables.)

    Returns ``(name, {argparse_dest: value})``.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            doc = json.load(f)
    except OSError as e:
        raise SystemExit(f"--config {path}: {e}")
    except json.JSONDecodeError as e:
        raise SystemExit(f"--config {path}: not valid JSON: {e}")
    if not isinstance(doc, dict):
        raise SystemExit(f"--config {path}: top level must be an object")

    if "presets" in doc:
        presets = doc["presets"]
        if not isinstance(presets, dict) or not presets:
            raise SystemExit(f'--config {path}: "presets" must be a non-empty '
                             f"object")
        name = want or doc.get("default")
        if name is None:
            if len(presets) == 1:
                name = next(iter(presets))
            else:
                raise SystemExit(
                    f"--config {path}: {len(presets)} presets and none "
                    f"selected; pass --preset "
                    f"{{{','.join(sorted(presets))}}} or set \"default\"")
        if name not in presets:
            raise SystemExit(f"--config {path}: no preset {name!r} "
                             f"(have {', '.join(sorted(presets))})")
        raw = presets[name]
        if not isinstance(raw, dict):
            raise SystemExit(f"--config {path}: preset {name!r} must be an "
                             f"object")
    else:
        if want is not None:
            raise SystemExit(f"--config {path}: --preset {want!r} given but the "
                             f'file defines no "presets"')
        name, raw = "default", doc

    base = os.path.dirname(os.path.abspath(path))
    out: dict = {}
    for key, value in raw.items():
        if key == "_comment" or key.startswith("_comment_"):
            # JSON has no comment syntax, and the shipped example earns its keep
            # by explaining each preset in place. Exactly `_comment`/`_comment_*`
            # and nothing else: a blanket "any leading underscore" rule would
            # swallow `_max-kv`, which is a typo, and silently dropping a typo is
            # the failure the check below exists to prevent.
            continue
        norm = key.replace("_", "-")
        if norm not in _PRESET_OPTIONS:
            raise SystemExit(
                f"--config {path}: preset {name!r} has unknown key {key!r} "
                f"(known: {', '.join(sorted(_PRESET_OPTIONS))})")
        is_path, coerce = _PRESET_OPTIONS[norm]
        if coerce is bool:
            value = _preset_bool(value, path, name, key)
        elif is_path and value == "":
            # An empty path is how --kv-cache says "disabled"; it must not be
            # joined into the config's directory.
            value = ""
        elif is_path:
            if not isinstance(value, str):
                raise SystemExit(
                    f"--config {path}: preset {name!r} key {key!r} wants a "
                    f"path string, got {value!r}")
            value = os.path.normpath(
                os.path.join(base, os.path.expanduser(value)))
        else:
            try:
                value = coerce(value)
            except (TypeError, ValueError):
                raise SystemExit(
                    f"--config {path}: preset {name!r} key {key!r} wants "
                    f"{coerce.__name__}, got {value!r}")
        out[norm.replace("-", "_")] = value
    return name, out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default=os.environ.get("VKOP_SERVE_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int,
                    default=int(os.environ.get("VKOP_SERVE_PORT", "8787")))
    ap.add_argument("--bin", default=os.environ.get(
        "VKOP_SERVE_BIN", os.path.join(ROOT, "build",
                                       "llm_serve.exe" if os.name == "nt"
                                       else "llm_serve")))
    ap.add_argument("--model", default=os.environ.get(
        "VKOP_MODEL", os.path.join(ROOT, "llm", "exporter", "llm.vkopbin")))
    ap.add_argument("--embed", default=os.environ.get(
        "VKOP_EMBED", os.path.join(ROOT, "llm", "exporter",
                                   "embed_tokens.bin")))
    ap.add_argument("--tokenizer", default=os.environ.get(
        "VKOP_TOKENIZER", os.path.join(ROOT, "llm", "tokenizer",
                                       "qwen3_vl.bin")))
    ap.add_argument("--max-kv", type=_max_kv_value,
                    default=_max_kv_value(os.environ.get("VKOP_MAX_KV", "auto")),
                    help="KV window in rows (prompt + generation must fit), or "
                         "'auto' (default): the model's --context-length capped "
                         "by the device memory budget. An explicit count above "
                         "--context-length is clamped to it. Each row costs "
                         "2*nkv*hd*2 bytes per layer (fp16 cache).")
    ap.add_argument("--context-length", type=int,
                    default=int(os.environ.get("VKOP_CONTEXT_LENGTH", "0")),
                    help="The model's native context (HF config "
                         "max_position_embeddings). 0 = unknown: auto then "
                         "sizes by memory only and nothing is clamped.")
    ap.add_argument("--kv-budget-mb", type=float,
                    default=float(os.environ.get("VKOP_KV_BUDGET_MB", "0")),
                    help="Device memory the KV cache may take under "
                         "--max-kv auto. 0 = 25%% of the free device heap.")
    ap.add_argument("--visual", default=os.environ.get(
        "VKOP_VISUAL", os.path.join(ROOT, "llm", "exporter",
                                    "visual.vkopbin")),
        metavar="FILE",
        help="Qwen3-VL visual tower graph (visual.vkopbin): enables image "
             "blocks in /v1/messages and the web UI. Loaded lazily on the "
             "first image; a missing file just disables image input.")
    ap.add_argument("--kv-kind", default=os.environ.get("VKOP_KV_KIND", "auto"))
    ap.add_argument("--prefill-chunk", type=int,
                    default=int(os.environ.get("VKOP_SERVE_CHUNK", "256")),
                    help="prompt tokens per prefill dispatch. Two walls bound "
                         "it: the graph's (1, q, vocab) logits buffer (~2.5 GB "
                         "at 8192 with a 152k vocab) and, on this driver, the "
                         "work one dispatch keeps the GPU busy with -- a wide q "
                         "over a long context ends in VK_ERROR_DEVICE_LOST "
                         "measured at q=1024 above ~6k covered rows. 256 is the "
                         "value that serves Claude Code's ~11k token prompt; "
                         "larger is ~2x faster but only for shorter prompts")
    ap.add_argument("--kv-cache", default=os.environ.get("VKOP_KV_CACHE", ""),
                    metavar="FILE",
                    help="persist the KV prefix across processes in this file. "
                         "One path is both the load (--kv-warm) and the write "
                         "(--kv-dump): the first finished round dumps the "
                         "agent's stable system prompt + tool schemas, and a "
                         "later process resumes there instead of prefilling it "
                         "(~630 MB of fp8 rows read in seconds, against ~400 s "
                         "of prefill). Needs the same disk footprint free as "
                         "the model, and a restart after the artifact changes "
                         "-- the file's fingerprint then refuses it and the "
                         "server runs cold. Empty disables both.")
    ap.add_argument("--coop", action="store_true",
                    help="leave the coopmat routes enabled (default: pinned off)")
    ap.add_argument("--repetition-penalty", type=float,
                    default=float(os.environ.get("VKOP_REPETITION_PENALTY", "1.0")),
                    help="HF-style penalty on tokens this reply has already "
                         "generated (1.0 = off). Prompt tokens are never "
                         "penalised: an agent's system prompt legitimately "
                         "repeats tool names and JSON punctuation every turn. "
                         "1.05-1.1 is the usual range for breaking a "
                         "repetition loop; decoding stays deterministic")
    ap.add_argument("--seed", type=int,
                    default=int(os.environ.get("VKOP_SEED", "0")),
                    help="RNG seed for sampling, so a run is reproducible. "
                         "Ignored while decoding is greedy")
    ap.add_argument("--max-output", type=int,
                    default=int(os.environ.get("VKOP_MAX_OUTPUT", "1024")),
                    help="ceiling on generated tokens per reply (the model "
                         "runs at ~5 tok/s on this class of GPU)")
    ap.add_argument("--temperature", type=float, default=None,
                    help="default sampling temperature for requests that do "
                         "not send one (default: greedy). A client value "
                         "always wins; 0 means greedy")
    ap.add_argument("--top-k", type=int, default=None,
                    help="default top_k for requests that do not send one")
    ap.add_argument("--top-p", type=float, default=None,
                    help="default top_p for requests that do not send one")
    ap.add_argument("--model-name", default="vkop-qwen3-vl-2b")
    img_dir = os.path.join(ROOT, "image", "exporter")
    g = ap.add_argument_group(
        "image generation",
        "--image adds Qwen-Image behind POST /v1/images/generations. It shares "
        "the GPU with the LLM: requests are serialised, and a model whose "
        "memory estimate does not fit --mem-budget-gb beside the others makes "
        "the least recently used one unload (the LLM process exits and is "
        "relaunched on its next request; the image process just drops its "
        "graphs).")
    g.add_argument("--image", action="store_true",
                   default=os.environ.get("VKOP_IMAGE", "") not in ("", "0"))
    g.add_argument("--image-bin", default=os.path.join(ROOT, "build", "image_serve"))
    g.add_argument("--image-prefill",
                   default=os.path.join(img_dir, "dit_prefill_static.vkopbin"))
    g.add_argument("--image-decode",
                   default=os.path.join(img_dir, "dit_decode_static.vkopbin"))
    g.add_argument("--image-text-encoder",
                   default=os.path.join(img_dir, "text_encoder.vkopbin"))
    g.add_argument("--image-embeds",
                   default=os.path.join(img_dir, "text_encoder_embeds.bin"))
    g.add_argument("--image-tokenizer", default=os.path.join(
        ROOT, "llm", "tokenizer", "qwen3_vl.bin"))
    g.add_argument("--image-vae",
                   default=os.path.join(img_dir, "vae_decoder_512.vkopbin"))
    g.add_argument("--image-steps", type=int, default=40,
                   help="denoising steps when a request does not say")
    g.add_argument("--image-keep", choices=("decode", "none"), default="decode",
                   help="keep the denoising graph + VAE loaded between image "
                        "requests (decode) or release them after each (none)")
    g.add_argument("--image-model-name", default="vkop-qwen-image")
    g.add_argument("--image-max-n", type=int, default=16,
                   help="most images one request may ask for")
    g.add_argument("--image-max-steps", type=int, default=200,
                   help="most denoising steps one request may ask for")
    g.add_argument("--image-mem-gb", type=float, default=22.0,
                   help="resident estimate for the image model (its peak)")
    v = ap.add_argument_group(
        "video generation",
        "--video adds MiniMax-H3 FL2VA (text -> video with sound) behind the "
        "asynchronous /v1/videos routes (OpenAI Videos API shape): POST "
        "/v1/videos queues a job, GET /v1/videos/{id} polls it, GET "
        "/v1/videos/{id}/content downloads the mp4. It shares the GPU and the "
        "memory budget with the other models the same way --image does.")
    v.add_argument("--video", action="store_true",
                   default=os.environ.get("VKOP_VIDEO", "") not in ("", "0"))
    v.add_argument("--video-bin", default=os.path.join(ROOT, "build", "h3_serve"))
    v.add_argument("--video-dit", default="", help="DiT graph (e.g. the turbo 4-step int4)")
    v.add_argument("--video-te", default="",
                   help="text tower graph, or comma-separated layer slices")
    v.add_argument("--video-embed", default="", help="the tower's bf16 embedding table")
    v.add_argument("--video-tokenizer", default=os.path.join(
        ROOT, "llm", "tokenizer", "qwen3_vl.bin"))
    v.add_argument("--video-vae", default="", help="video VAE decoder graph")
    v.add_argument("--video-audio-vae", default="",
                   help="audio VAE decoder graph (empty: silent mp4)")
    v.add_argument("--video-steps", type=int, default=4,
                   help="denoising steps when a request does not say (4 for "
                        "the turbo 4-step DiT, 8 for turbo 8, 50 for the base)")
    v.add_argument("--video-shift", type=float, default=6.0,
                   help="video sigma shift of --video-dit's schedule (turbo 4: "
                        "6, otherwise 12)")
    v.add_argument("--video-keep", choices=("dit", "none"), default="dit",
                   help="keep the DiT and decoders loaded between jobs (dit) "
                        "or release them after each (none)")
    v.add_argument("--video-keep-jobs", type=int, default=32,
                   help="finished jobs (and their mp4s) the gateway remembers")
    v.add_argument("--video-model-name", default="vkop-minimax-h3")
    v.add_argument("--video-max-steps", type=int, default=100,
                   help="most denoising steps one job may ask for")
    v.add_argument("--video-max-frames", type=int, default=241,
                   help="longest clip one job may ask for, in frames at 24 fps "
                        "(snapped to 17k+5; 241 = 10 s)")
    v.add_argument("--video-default-size", default="512x288",
                   help="size when a job does not say")
    v.add_argument("--video-default-seconds", type=float, default=2.3,
                   help="length when a job gives neither seconds nor frames")
    v.add_argument("--video-mem-gb", type=float, default=18.0,
                   help="resident estimate for the video model (its peak: the "
                        "text tower, or the DiT + decoders at 768p)")
    g.add_argument("--llm-mem-gb", type=float, default=12.0,
                   help="resident estimate for the LLM (weights + KV window; the 2B model under --max-kv auto measured ~11 GB)")
    g.add_argument("--mem-budget-gb", type=float, default=_default_budget_gb(),
                   help="what resident models may add up to (default 70%% of RAM)")
    ap.add_argument("--config", metavar="FILE",
                    default=os.environ.get("VKOP_SERVE_CONFIG", ""),
                    help="JSON preset file, so a model setup stops being five "
                         "exported variables. Schema is {\"presets\": {name: "
                         "{...}}, \"default\": name}, or a bare object taken as "
                         "a single preset. Keys are the long option names with "
                         "- or _ (model, max-kv, prefill-chunk, coop, ...); "
                         "file paths in the preset resolve against the config's "
                         "own directory. An unknown key is refused, not ignored")
    ap.add_argument("--preset", metavar="NAME",
                    default=os.environ.get("VKOP_SERVE_PRESET", "") or None,
                    help="which preset in --config to use (default: the file's "
                         '"default", or the only one it defines)')
    # Resolve the config BEFORE the real parse and feed it in as argparse
    # defaults: that is what makes the precedence CLI > preset > env > built-in
    # fall out for free, without a sentinel on all fifteen options. parse_args
    # then still lets anything typed on the command line override.
    pre, _ = ap.parse_known_args()
    preset_name, preset = None, {}
    shadowed = []
    if pre.config:
        preset_name, preset = load_preset(pre.config, pre.preset)
        for key in preset:
            # `key` is the argparse dest (underscores); the tables are keyed by
            # the option spelling (dashes).
            env = _PRESET_ENV.get(key.replace("_", "-"))
            if env and os.environ.get(env):
                shadowed.append(f"{env}={os.environ[env]}")
        ap.set_defaults(**preset)
    elif pre.preset:
        # Naming a preset with no file to read it from would otherwise be a
        # silent no-op, which is the shape of mistake this file is meant to stop.
        raise SystemExit("--preset needs --config (or VKOP_SERVE_CONFIG)")
    args = ap.parse_args()

    need = [args.bin, args.model, args.embed, args.tokenizer]
    if args.image:
        need += [args.image_bin, args.image_prefill, args.image_decode,
                 args.image_text_encoder, args.image_embeds,
                 args.image_tokenizer, args.image_vae]
    if args.video:
        need += [args.video_bin, args.video_dit, args.video_embed,
                 args.video_tokenizer, args.video_vae]
        need += [os.path.expanduser(p) for p in args.video_te.split(",") if p]
        if not args.video_te:
            need.append("--video-te")
        if args.video_audio_vae:
            need.append(args.video_audio_vae)
    for path in need:
        if not os.path.exists(path):
            raise SystemExit(f"missing: {path}")
    if preset_name:
        src = f"--config {args.config}" + (f" --preset {preset_name}"
                                           if pre.preset else "")
        print(f"[serve] preset {preset_name!r} from {src}: "
              f"{len(preset)} key(s)", file=sys.stderr)
        for key in sorted(preset):
            print(f"[serve]   {key.replace('_', '-'):20s} "
                  f"{preset[key]!r}", file=sys.stderr)
        if shadowed:
            # A stale export silently losing to a preset is exactly the kind of
            # thing that costs an afternoon; say it out loud.
            print(f"[serve] preset overrode env: {', '.join(shadowed)}",
                  file=sys.stderr)

    # Spawn every backend first, then wait: image_serve and h3_serve answer
    # READY without loading a graph, so their device/tokenizer start-up
    # overlaps the LLM's weight load instead of following it.
    backend = build_backend(args)
    image = build_image_backend(args) if args.image else None
    video = build_video_backend(args) if args.video else None
    print("[serve] waiting for the model to load...", file=sys.stderr)
    backend.wait_ready()
    print(f"[serve] ready: http://{args.host}:{args.port}", file=sys.stderr)
    # Claude Code cannot learn the window of a model id it does not know and
    # assumes 1M tokens, so it never compacts and the history gets trimmed
    # here instead. This variable is how the client is told the real number.
    print(f"[serve] KV window {backend.max_kv} tokens -- start the client with "
          f"CLAUDE_CODE_MAX_CONTEXT_TOKENS={backend.max_kv}", file=sys.stderr)

    Handler.backend = backend
    Handler.metrics = Metrics()
    Handler.sampling = {"temperature": args.temperature, "top_k": args.top_k,
                        "top_p": args.top_p}
    mm = None
    if args.image or args.video:
        from model_manager import ModelManager
        mm = ModelManager(args.mem_budget_gb)
        mm.add("llm", backend)
        Handler.manager = mm
    if args.image:
        image.wait_ready()
        mm.add("image", image)
        Handler.image_model = "image"
        Handler.image_name = args.image_model_name
        Handler.image_steps = args.image_steps
        Handler.image_limits = {"max_n": args.image_max_n,
                                "max_steps": args.image_max_steps}
        print(f"[serve] image: POST http://{args.host}:{args.port}"
              f"/v1/images/generations ({image.width}x{image.height}, prompt "
              f"<= {image.max_prompt_tokens} tokens); memory budget "
              f"{args.mem_budget_gb:g} GB, llm {args.llm_mem_gb:g} GB, image "
              f"{args.image_mem_gb:g} GB", file=sys.stderr)
    if args.video:
        import video_backend
        video.wait_ready()
        mm.add("video", video)
        Handler.video = video_backend.VideoService(
            mm, "video", args.video_model_name, keep_jobs=args.video_keep_jobs,
            limits={"max_steps": args.video_max_steps,
                    "max_frames": args.video_max_frames,
                    "default_size": args.video_default_size,
                    "default_seconds": args.video_default_seconds})
        print(f"[serve] video: POST http://{args.host}:{args.port}/v1/videos "
              f"(prompt <= {video.max_prompt_tokens} tokens, {video.default_steps} "
              f"steps by default); memory budget {args.mem_budget_gb:g} GB, video "
              f"{args.video_mem_gb:g} GB", file=sys.stderr)
    Handler.default_model = args.model_name
    Handler.max_output = args.max_output
    Handler.mem_budget_gb = args.mem_budget_gb
    Handler.llm_mem_gb = args.llm_mem_gb
    print(f"[serve] metrics: http://{args.host}:{args.port}/metrics", file=sys.stderr)
    print(f"[serve] web ui: http://{args.host}:{args.port}/", file=sys.stderr)
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    httpd.daemon_threads = True
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        backend.close()
        if image is not None:
            image.close()
        if video is not None:
            video.close()


if __name__ == "__main__":
    main()
