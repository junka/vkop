"""Where a tool call ends, and when the reply is over.

The model sometimes writes a complete call and then skips the closing marker
and rambles. Requiring the marker turns a usable call into one raw blob the
client retries forever; accepting the balanced JSON object instead recovers it.
The streaming and non-streaming paths must agree, so both are checked against
the same inputs at several chunkings.

Run: python llm/server/tests/test_tool_parser.py
"""
import importlib.util
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "anthropic_server", os.path.join(HERE, os.pardir, "anthropic_server.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

OPEN, CLOSE = m.TOOL_OPEN, m.TOOL_CLOSE
CALL = '{"name":"Read","arguments":{"file_path":"D:/a.json"}}'
ARGS = {"file_path": "D:/a.json"}
RAMBLE = ('\n' + OPEN + '\n{"name":"Skill","arguments":{}}\n'
          '{"name":"ScheduleWakeup","arguments":{"delay":1}}\n' * 3)

fails = []


def check(label, ok, detail=""):
    print("%s  %s%s" % ("ok  " if ok else "FAIL", label,
                        "" if ok else "  " + detail))
    if not ok:
        fails.append(label)


def stream(text, chunks=None, stop=()):
    """Feed `text` to StreamWriter; return (blocks, stop_reason, over_calls)."""
    over = []
    w = m.StreamWriter(None, "test-model", 256, list(stop), lambda b: None,
                       on_over=lambda: over.append(1))
    for c in (chunks if chunks is not None else [text]):
        w.feed(c)
    w.finish("length", 99)
    return w.blocks, w.stop_reason, len(over)


def cuts(s, n, rng):
    pts = sorted(rng.sample(range(1, len(s)), min(n, len(s) - 1)))
    out, prev = [], 0
    for p in pts + [len(s)]:
        out.append(s[prev:p])
        prev = p
    return out


def kinds(blocks):
    return [b["type"] for b in blocks]


def args_of(blocks):
    return [b["input"] for b in blocks if b["type"] == "tool_use"]


def names_of(blocks):
    return [b["name"] for b in blocks if b["type"] == "tool_use"]


def same(a, b):
    """Block equality ignoring the random tool_use ids."""
    strip = lambda bs: [{k: v for k, v in x.items() if k != "id"} for x in bs]
    return strip(a) == strip(b)


# ---------------------------------------------------------------- verdicts --
for tail, want in [
    ("", "wait"), ("\n \t", "wait"), ("\n</tool", "wait"), ("\n<tool", "wait"),
    ("<", "wait"), ("</", "wait"), ("\n" + CLOSE, "close"),
    (CLOSE + "trailing", "close"), ("\n" + OPEN, "other"),
    ("rambling", "other"), ("<x", "other"), ("</tool_callx", "other"),
]:
    got = m._after_json(tail)
    check("_after_json %-22r -> %s" % (tail, want), got == want, "got " + got)

# ------------------------------------------------------------ parse_output --
CASES = [
    ("well formed + trailing text", "hello\n" + OPEN + "\n" + CALL + "\n" + CLOSE + "\nbye",
     ["text", "tool_use", "text"], [ARGS], ["Read"], False),
    ("balanced, marker skipped, then rambling", OPEN + "\n" + CALL + RAMBLE,
     ["tool_use"], [ARGS], ["Read"], True),
    ("balanced, marker skipped, EOF", OPEN + "\n" + CALL,
     ["tool_use"], [ARGS], ["Read"], False),
    ("balanced, marker skipped, trailing whitespace", OPEN + "\n" + CALL + "\n \n",
     ["tool_use"], [ARGS], ["Read"], False),
    ("two well formed calls", OPEN + CALL + CLOSE + "\n" + OPEN + CALL + CLOSE,
     ["tool_use", "text", "tool_use"], [ARGS, ARGS], ["Read", "Read"], False),
    ("missing final brace, marker present",
     OPEN + '{"name":"Read","arguments":{"file_path":"D:/a.json"' + CLOSE,
     ["tool_use"], [ARGS], ["Read"], False),
    ("cut mid-string, marker present",
     OPEN + '{"name":"Read","arguments":{"file_path":"D:/a' + CLOSE,
     ["tool_use"], None, ["Read"], False),
    ("brace inside a string argument",
     OPEN + '{"name":"Grep","arguments":{"pattern":"a{b}c"}}' + CLOSE,
     ["tool_use"], [{"pattern": "a{b}c"}], ["Grep"], False),
    ("escaped quote inside a string argument",
     OPEN + '{"name":"R","arguments":{"s":"a\\"b{c"}}' + CLOSE,
     ["tool_use"], [{"s": 'a"b{c'}], ["R"], False),
    ("text before an unterminated call", "sure.\n" + OPEN + CALL + RAMBLE,
     ["text", "tool_use"], [ARGS], ["Read"], True),
]

rng = random.Random(20261115)
for label, text, want_kinds, want_args, want_names, want_over in CASES:
    blocks = m.parse_output(text)
    ok = kinds(blocks) == want_kinds and names_of(blocks) == want_names
    if ok and want_args is not None:
        ok = args_of(blocks) == want_args
    check("parse_output: " + label, ok,
          "got %s %s" % (kinds(blocks), json.dumps(args_of(blocks))[:120]))

    # The streaming path must produce the same blocks at any chunking, and must
    # ask the backend to stop exactly when the closing marker was skipped.
    chunkings = [("one shot", [text]), ("char by char", list(text))]
    chunkings += [("random %d cuts" % n, cuts(text, n, rng)) for n in (2, 5, 13)]
    for cl, ch in chunkings:
        sb, reason, over = stream(text, ch)
        ok = same(sb, blocks) and over == (1 if want_over else 0)
        if want_over:
            ok = ok and reason == "tool_use"
        check("stream %-14s %s" % (cl, label), ok,
              "blocks=%s over=%d reason=%s" % (kinds(sb), over, reason))

# A well formed call must never trigger the abort, even when the marker arrives
# one character at a time -- that is the false positive that would truncate
# every normal reply.
_, reason, over = stream("x" + OPEN + CALL + CLOSE + "y", list("x" + OPEN + CALL + CLOSE + "y"))
check("no abort on a well formed call", over == 0, "over=%d" % over)

# Stop sequences still cut text, and still do not fire the tool abort.
sb, reason, over = stream("alpha STOPHERE beta", ["alpha STOP", "HERE beta"], stop=["STOPHERE"])
check("stop sequence honoured", reason == "stop_sequence" and over == 0
      and "".join(b.get("text", "") for b in sb) == "alpha ",
      "reason=%s blocks=%s" % (reason, sb))

# The real degeneration: a correct first call followed by hallucinated ones.
real = (OPEN + '\n{"name": "Read", "arguments": {"file_path": '
        '"D:/third_party/claude-config/settings.json"}}\n' + RAMBLE)
blocks = m.parse_output(real)
check("real degenerate shape recovers the first call",
      kinds(blocks) == ["tool_use"] and blocks[0]["name"] == "Read"
      and blocks[0]["input"] == {"file_path": "D:/third_party/claude-config/settings.json"},
      json.dumps(blocks)[:200])

# A call cut off by the output cap must not be delivered as a tool_use.
# _parse_tool_call closes the JSON, so the client would receive an unusable
# argument blob, report "Invalid tool parameters", and the model would
# regenerate into the same cap -- an endless loop. Report max_tokens instead.
def finish_cut(text, reason, stopped=False):
    w = m.StreamWriter(None, "test-model", 16, [], lambda b: None)
    w.feed(text)
    if stopped:
        w.stopped = True
    w.finish(reason, 16)
    return w.blocks, w.stop_reason


cut_mid = OPEN + '\n{"name": "Bash", "arguments": {"command": "ec'
bl, rs = finish_cut(cut_mid, "length")
check("truncated call reports max_tokens", rs == "max_tokens", rs)
check("truncated call emits no tool_use", kinds(bl) == [], bl)

# A call that completed before the cut is still usable: the client can run it,
# and the truncation applies to whatever followed it.
bl, rs = finish_cut(OPEN + "\n" + CALL + "\n" + CLOSE + "then more text", "length")
check("completed call survives a later cut",
      kinds(bl) == ["tool_use", "text"] and rs == "tool_use",
      "kinds=%s reason=%s" % (kinds(bl), rs))

# An unclosed call that ended for a non-length reason (client STOP) is kept:
# that is the "stop decoding once a tool call is usable" path, not a cap.
bl, rs = finish_cut(OPEN + "\n" + CALL, "stop")
check("unclosed call kept when not truncated",
      kinds(bl) == ["tool_use"] and rs == "tool_use",
      "kinds=%s reason=%s" % (kinds(bl), rs))

# --------------------------------------------------------------- thinking --
# The model writes its reasoning between THINK_OPEN and THINK_CLOSE, then the
# answer. The reasoning is a thinking block, not the assistant's spoken text;
# and the markers must come back when the client's assistant turn is rendered
# for the next request, or llm_serve stops recognising its own token prefix
# and re-prefills everything.
REASON = "The user asks for 17*23.\n17*20=340, 17*3=51, so 391.\n"
ANSWER = "\n\n17 * 23 = **391**"
THOUGHT = m.THINK_OPEN + REASON + m.THINK_CLOSE + ANSWER

blocks = m.parse_output(THOUGHT)
check("thinking parsed before the answer",
      kinds(blocks) == ["thinking", "text"]
      and blocks[0]["thinking"] == REASON
      and blocks[1]["text"] == ANSWER,
      json.dumps(blocks)[:200])

for cl, ch in ([("one shot", [THOUGHT]), ("char by char", list(THOUGHT))]
               + [("random %d cuts" % n, cuts(THOUGHT, n, rng))
                  for n in (2, 5, 13)]):
    sb, reason, over = stream(THOUGHT, ch)
    check("stream %-14s thinking" % cl, same(sb, blocks) and over == 0,
          "blocks=%s over=%d" % (kinds(sb), over))

# The assistant turn the client echoes back must re-render to the exact bytes
# the model produced: that string is the splice key.
for label, text in [("thinking + answer", THOUGHT),
                    ("no thinking", "plain answer")]:
    bs = m.parse_output(text)
    back = m._assistant_text({"role": "assistant", "content": bs})
    check("splice round-trip: " + label, back == text,
          "\n  want %r\n  got  %r" % (text, back))

# A tool call after the answer still parses, with the thinking kept in front.
CALLED = THOUGHT + "\n" + OPEN + "\n" + '{"name": "Read", "arguments": ' \
    + json.dumps(ARGS) + "}\n" + CLOSE
bs = m.parse_output(CALLED)
check("thinking + tool call keeps both",
      kinds(bs) == ["thinking", "text", "tool_use"]
      and bs[0]["thinking"] == REASON and bs[2]["name"] == "Read",
      json.dumps(bs)[:200])

# The thinking head must be a pure prefix: whatever the text/tool rendering
# produced before, it still does, one thinking block in front.
plain = [b for b in bs if b["type"] != "thinking"]
with_think = m._assistant_text({"content": bs})
without = m._assistant_text({"content": plain})
head = m.THINK_OPEN + REASON + m.THINK_CLOSE
check("thinking head is a prefix of the assistant turn",
      with_think == head + without,
      "\n  want %r\n  got  %r" % (head + without, with_think))

# A reply that never opens a thinking block is plain text, unchanged.
bs, _, _ = stream("plain answer", list("plain answer"))
check("no opener -> no thinking block", kinds(bs) == ["text"], kinds(bs))

# Cut off inside the reasoning: what was written is still a thinking block,
# and it says no closing marker was written.
def finish_cut2(text, reason):
    w = m.StreamWriter(None, "test-model", 16, [], lambda b: None)
    w.feed(text)
    w.finish(reason, 16)
    return w.blocks, w.stop_reason


bl, rs = finish_cut2(m.THINK_OPEN + "half a thought", "length")
check("unterminated thinking kept as thinking",
      kinds(bl) == ["thinking"] and bl[0]["thinking"] == "half a thought"
      and rs == "max_tokens", "blocks=%s reason=%s" % (bl, rs))
check("unterminated thinking round-trips",
      m._assistant_text({"content": bl}) == m.THINK_OPEN + "half a thought",
      m._assistant_text({"content": bl}))

# A stop sequence fires inside the reasoning like anywhere else.
sb, reason, over = stream(m.THINK_OPEN + "thinking STOP" + "HERE answer",
                          [m.THINK_OPEN[:3], m.THINK_OPEN[3:] + "thinking STOP",
                           "HERE answer"], stop=["STOPHERE"])
check("stop sequence inside thinking",
      reason == "stop_sequence" and over == 0
      and kinds(sb) == ["thinking"] and sb[0]["thinking"] == "thinking ",
      "reason=%s blocks=%s" % (reason, sb))

print("\n%d failure(s)" % len(fails))
sys.exit(1 if fails else 0)