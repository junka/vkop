package com.vkop.llm

/**
 * Port of llm/server/anthropic_server.py's StreamWriter: splits the model's
 * raw token stream into thinking / text / tool_use parts so the Android chat
 * can render each the way the web UI does, while keeping the raw text intact
 * for the next round's prompt splice.
 *
 * Holds back the tail of the buffer so a `<think>`, `</think>`,
 * `<tool_call>` or `</tool_call>` marker split across tokens is never emitted
 * as prose first. A balanced JSON object inside `<tool_call>` ends the call
 * even when the closing marker is skipped (`onOver` lets the caller stop the
 * generation early, exactly like the server's `_end_reply`).
 */
class StreamSplitter(
    private val onEvent: (Event) -> Unit,
    private val onOver: () -> Unit = {},
) {
    sealed class Event {
        data class Thinking(val text: String) : Event()
        data class Text(val text: String) : Event()
        data class ToolUse(val call: ToolCall) : Event()
    }

    data class ToolCall(val name: String, val argumentsJson: String)

    private var buf = ""
    private var phase = "decide"          // decide | think | answer
    private var thinkOpen = false
    private var inTool = false
    private var afterTool = false
    private var textOpen = false

    var stopReason: String? = null
        private set
    var sawTool = false
        private set
    var stopped = false
        private set

    // Blocks accumulated identically to the events, for persisting a turn.
    private val blocks = ArrayList<Map<String, Any>>()
    var doneBlocks: List<Map<String, Any>> = emptyList()
        private set

    fun feed(delta: String) {
        if (stopped || delta.isEmpty()) return
        buf += delta
        if (afterTool) resolveAfterTool() else pump()
    }

    fun finish(reason: String, outputTokens: Int): String {
        val truncatedInCall = inTool && reason == "length"
        if (!stopped) {
            val tail = buf
            buf = ""
            when {
                phase == "think" -> emitThinking(tail)
                phase == "decide" -> emitSafe(tail)
                inTool -> if (!truncatedInCall) emitTool(tail)
                !afterTool -> emitSafe(tail)
            }
        }
        closeThinking()
        closeText()
        if (stopReason == null) {
            stopReason = when {
                truncatedInCall -> "max_tokens"
                sawTool -> "tool_use"
                reason == "length" -> "max_tokens"
                else -> "end_turn"
            }
        }
        doneBlocks = blocks.toList()
        return stopReason!!
    }

    private fun openThinking() {
        if (!thinkOpen) {
            thinkOpen = true
            blocks.add(linkedMapOf("type" to "thinking", "thinking" to ""))
        }
    }

    private fun closeThinking() {
        thinkOpen = false
    }

    private fun emitThinking(chunk: String) {
        if (chunk.isEmpty() || stopped) return
        openThinking()
        @Suppress("UNCHECKED_CAST")
        val b = blocks.last() as LinkedHashMap<String, Any>
        b["thinking"] = (b["thinking"] as String) + chunk
        onEvent(Event.Thinking(chunk))
    }

    private fun openText() {
        if (!textOpen) {
            textOpen = true
            blocks.add(linkedMapOf("type" to "text", "text" to ""))
        }
    }

    private fun closeText() {
        textOpen = false
    }

    private fun emitText(chunk: String) {
        if (chunk.isEmpty() || stopped) return
        openText()
        @Suppress("UNCHECKED_CAST")
        val b = blocks.last() as LinkedHashMap<String, Any>
        b["text"] = (b["text"] as String) + chunk
        onEvent(Event.Text(chunk))
    }

    private fun emitTool(inner: String) {
        val call = parseToolCall(inner)
        closeText()
        blocks.add(linkedMapOf("type" to "tool_use", "name" to call.name,
            "arguments" to call.argumentsJson))
        onEvent(Event.ToolUse(call))
        sawTool = true
    }

    private fun emitSafe(chunk: String) {
        if (chunk.isEmpty() || stopped) return
        emitText(chunk)
    }

    private fun pump() {
        while (!stopped) {
            if (phase == "decide") {
                if (buf.length < THINK_OPEN.length && THINK_OPEN.startsWith(buf)) return
                if (buf.startsWith(THINK_OPEN)) {
                    buf = buf.substring(THINK_OPEN.length)
                    phase = "think"
                    openThinking()
                    continue
                }
                phase = "answer"
                continue
            }
            if (phase == "think") {
                val j = buf.indexOf(THINK_CLOSE)
                if (j >= 0) {
                    emitThinking(buf.substring(0, j))
                    buf = buf.substring(j + THINK_CLOSE.length)
                    closeThinking()
                    phase = "answer"
                    continue
                }
                val keep = THINK_CLOSE.length - 1
                if (buf.length > keep) {
                    emitThinking(buf.substring(0, buf.length - keep))
                    buf = buf.substring(buf.length - keep)
                }
                return
            }
            if (!inTool) {
                val i = buf.indexOf(TOOL_OPEN)
                if (i < 0) {
                    val keep = TOOL_OPEN.length - 1
                    if (buf.length > keep) {
                        emitText(buf.substring(0, buf.length - keep))
                        buf = buf.substring(buf.length - keep)
                    }
                    return
                }
                emitText(buf.substring(0, i))
                closeText()
                buf = buf.substring(i + TOOL_OPEN.length)
                inTool = true
            }
            val end = jsonEnd(buf)
            val j = buf.indexOf(TOOL_CLOSE)
            if (end != null && (j < 0 || end <= j)) {
                val inner = buf.substring(0, end)
                buf = buf.substring(end)
                inTool = false
                afterTool = true
                emitTool(inner)
                resolveAfterTool()
                return
            }
            if (j >= 0) {
                val inner = buf.substring(0, j)
                buf = buf.substring(j + TOOL_CLOSE.length)
                inTool = false
                emitTool(inner)
                continue
            }
            return
        }
    }

    private fun resolveAfterTool() {
        val verdict = afterJson(buf)
        if (verdict == "wait") return
        afterTool = false
        if (verdict == "close") {
            buf = buf.trimStart()
            buf = buf.substring(TOOL_CLOSE.length)
            pump()
        } else {
            endReply()
        }
    }

    private fun endReply() {
        stopped = true
        stopReason = "tool_use"
        buf = ""
        onOver()
    }

    companion object {
        const val TOOL_OPEN = "<tool_call>"
        const val TOOL_CLOSE = "</tool_call>"
        const val THINK_OPEN = "<think>"
        const val THINK_CLOSE = "</think>"

        /** Index just past the first balanced JSON object in `text`, else null. */
        fun jsonEnd(text: String): Int? = scanJson(text).end

        private data class Scan(val end: Int?, val stack: List<Char>, val inString: Boolean)

        private fun scanJson(text: String): Scan {
            val stack = ArrayList<Char>()
            var inStr = false
            var esc = false
            for ((k, ch) in text.withIndex()) {
                if (inStr) {
                    if (esc) esc = false
                    else if (ch == '\\') esc = true
                    else if (ch == '"') inStr = false
                } else if (ch == '"') {
                    inStr = true
                } else if (ch == '{' || ch == '[') {
                    stack.add(if (ch == '{') '}' else ']')
                } else if (ch == '}' || ch == ']') {
                    if (stack.isNotEmpty() && stack.last() == ch) {
                        stack.removeAt(stack.size - 1)
                        if (stack.isEmpty()) return Scan(k + 1, stack, false)
                    }
                }
            }
            return Scan(null, stack, inStr)
        }

        private fun afterJson(tail: String): String {
            val s = tail.trimStart()
            if (s.startsWith(TOOL_CLOSE)) return "close"
            if (s.startsWith(TOOL_OPEN)) return "other"
            if (s.isEmpty() || TOOL_CLOSE.startsWith(s) || TOOL_OPEN.startsWith(s)) return "wait"
            return "other"
        }

        /** Best-effort parse of `<tool_call>` inner text: `{"name","arguments"}`. */
        fun parseToolCall(inner0: String): ToolCall {
            var inner = inner0.trim()
            // The parser may hand over `{...}` plus trailing bytes; keep only
            // the first balanced JSON object.
            val end = jsonEnd(inner)
            if (end != null) inner = inner.substring(0, end)
            val nameRe = Regex("\"name\"\\s*:\\s*\"([^\"]+)\"")
            val name = nameRe.find(inner)?.groupValues?.get(1) ?: ""
            var args = inner
            val m = Regex("\"arguments\"\\s*:\\s*").find(inner)
            if (m != null) {
                val rest = inner.substring(m.range.last + 1).trimStart()
                // A balanced object/array value; otherwise a JSON string or scalar.
                if (rest.startsWith("{") || rest.startsWith("[")) {
                    val ve = jsonEnd(rest)
                    args = if (ve != null) rest.substring(0, ve) else rest
                } else {
                    args = rest
                }
            }
            return ToolCall(name, args)
        }
    }
}
