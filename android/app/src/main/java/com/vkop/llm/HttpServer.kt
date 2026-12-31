package com.vkop.llm

import android.util.Log
import org.json.JSONArray
import org.json.JSONException
import org.json.JSONObject
import java.io.BufferedReader
import java.io.IOException
import java.io.InputStreamReader
import java.io.OutputStream
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import java.nio.charset.StandardCharsets
import java.util.Locale
import java.util.concurrent.atomic.AtomicLong

/**
 * A small local HTTP server exposing an OpenAI-compatible chat API over the
 * loaded vkop engine, mirroring what llm/server/anthropic_server.py does on the
 * desktop: /v1/models, /v1/chat/completions (streaming SSE and non-streaming)
 * and /health. It binds a ServerSocket and handles one connection at a time
 * because the engine itself is single-threaded.
 */
class HttpServer(
    private val engine: LlmEngine,
    private val host: String,
    private val port: Int,
    private val maxOutputCap: Int = 1024,
) {
    private val ids = AtomicLong()

    @Volatile
    private var running = false
    private var socket: ServerSocket? = null
    private var acceptThread: Thread? = null

    @Synchronized
    @Throws(IOException::class)
    fun start() {
        if (running) return
        val addr = InetAddress.getByName(host)
        val ss = ServerSocket(port, 16, addr)
        socket = ss
        running = true
        acceptThread = Thread({ acceptLoop(ss) }, "vkop-http").also {
            it.isDaemon = true
            it.start()
        }
        Log.i(TAG, "listening on ${addr.hostAddress}:${ss.localPort}")
    }

    @Synchronized
    fun stop() {
        running = false
        try {
            socket?.close()
        } catch (_: IOException) {
        }
        acceptThread?.join(1000)
    }

    private fun acceptLoop(ss: ServerSocket) {
        while (running) {
            try {
                ss.accept().use { client ->
                    client.soTimeout = 30_000
                    handle(client)
                }
            } catch (e: IOException) {
                if (running) Log.w(TAG, "accept/handle error: ${e.message}")
            } catch (e: Exception) {
                Log.w(TAG, "handler error: ${e.message}")
            }
        }
    }

    @Throws(IOException::class)
    private fun handle(client: Socket) {
        val out = client.getOutputStream()
        val reader = BufferedReader(InputStreamReader(client.getInputStream(), StandardCharsets.UTF_8))

        val requestLine = reader.readLine()
        if (requestLine.isNullOrEmpty()) return
        val parts = requestLine.split(" ")
        if (parts.size < 2) return
        val method = parts[0]
        var path = parts[1]
        val query = path.indexOf('?')
        if (query >= 0) path = path.substring(0, query)

        var contentLength = 0
        while (true) {
            val line = reader.readLine()
            if (line.isNullOrEmpty()) break
            val colon = line.indexOf(':')
            if (colon > 0) {
                val name = line.substring(0, colon).trim().lowercase(Locale.ROOT)
                val value = line.substring(colon + 1).trim()
                if (name == "content-length") {
                    contentLength = value.toIntOrNull() ?: 0
                }
            }
        }

        if (method == "OPTIONS") {
            sendSimple(out, 204, "No Content", "text/plain", "")
            return
        }
        if (method == "GET" && (path == "/health" || path == "/v1/health")) {
            val o = JSONObject()
            try {
                o.put("status", "ok")
                o.put("device", engine.deviceName())
                o.put("max_kv", engine.maxKv())
                o.put("max_output", maxOutputCap)
                o.put("model", "vkop-local")
            } catch (_: JSONException) {
            }
            sendJson(out, 200, o)
            return
        }
        if (method == "GET" && path == "/v1/models") {
            try {
                val model = JSONObject()
                model.put("id", "vkop-local")
                model.put("object", "model")
                model.put("owned_by", "vkop")
                model.put("max_input_tokens", engine.maxKv())
                model.put("max_tokens", maxOutputCap)
                val data = JSONArray()
                data.put(model)
                val o = JSONObject()
                o.put("object", "list")
                o.put("data", data)
                sendJson(out, 200, o)
            } catch (_: JSONException) {
                sendError(out, 500, "json error")
            }
            return
        }
        if (method == "POST" && path == "/v1/chat/completions") {
            val body = StringBuilder()
            val buf = CharArray(4096)
            var remaining = contentLength
            while (remaining > 0) {
                val n = reader.read(buf, 0, minOf(buf.size, remaining))
                if (n <= 0) break
                body.append(buf, 0, n)
                remaining -= n
            }
            handleChatCompletion(out, body.toString())
            return
        }
        sendSimple(out, 404, "Not Found", "text/plain", "not found\n")
    }

    @Throws(IOException::class)
    private fun handleChatCompletion(out: OutputStream, body: String) {
        // The server's output cap (Settings max_output), mirroring the desktop
        // --max-output: a request may ask for less; a larger request is clamped.
        var maxNew = maxOutputCap
        var temperature = 0.7f
        var topK = 0
        var topP = 1.0f
        var repetitionPenalty = 1.0f
        var stream = false
        var thinkLevel: Int? = null
        val messages = ArrayList<ChatMessage>()
        try {
            val req = JSONObject(body)
            if (req.has("max_tokens")) maxNew = req.optInt("max_tokens", maxNew)
            else if (req.has("max_completion_tokens")) maxNew = req.optInt("max_completion_tokens", maxNew)
            if (req.has("temperature")) temperature = req.optDouble("temperature", temperature.toDouble()).toFloat()
            if (req.has("top_k")) topK = req.optInt("top_k", 0)
            if (req.has("top_p")) topP = req.optDouble("top_p", 1.0).toFloat()
            if (req.has("repetition_penalty")) {
                repetitionPenalty = req.optDouble("repetition_penalty", 1.0).toFloat()
            }
            if (req.has("thinking_level")) thinkLevel = req.optInt("thinking_level", 2)
            stream = req.optBoolean("stream", false)
            val arr = req.getJSONArray("messages")
            for (i in 0 until arr.length()) {
                val m = arr.getJSONObject(i)
                val role = m.optString("role", "user")
                messages.add(ChatMessage(role, contentParts(m.opt("content"))))
            }
            if (messages.isEmpty()) {
                sendError(out, 400, "messages must not be empty")
                return
            }
        } catch (e: JSONException) {
            sendError(out, 400, "invalid JSON: ${e.message}")
            return
        }
        if (maxNew <= 0) maxNew = 1
        if (maxNew > maxOutputCap) maxNew = maxOutputCap

        val id = "chatcmpl-${ids.incrementAndGet()}"
        val created = System.currentTimeMillis() / 1000
        val params = LlmEngine.Params(maxNew, temperature, topK, topP, repetitionPenalty)
        val prompt = if (thinkLevel != null) withThinkDirective(messages, thinkLevel) else messages

        if (!stream) {
            try {
                val r = engine.generate(prompt, params, null)
                val msg = JSONObject()
                msg.put("role", "assistant")
                msg.put("content", r.text)
                val choice = JSONObject()
                choice.put("index", 0)
                choice.put("message", msg)
                choice.put("finish_reason", if (r.stopReason == "length") "length" else "stop")
                val choices = JSONArray()
                choices.put(choice)
                val usage = JSONObject()
                usage.put("prompt_tokens", r.promptTokens)
                usage.put("completion_tokens", r.completionTokens)
                usage.put("total_tokens", r.promptTokens + r.completionTokens)
                val o = JSONObject()
                o.put("id", id)
                o.put("object", "chat.completion")
                o.put("created", created)
                o.put("model", "vkop-local")
                o.put("choices", choices)
                o.put("usage", usage)
                sendJson(out, 200, o)
            } catch (e: Exception) {
                sendError(out, 500, e.message ?: "generation failed")
            }
            return
        }

        // -------- streaming (SSE) --------
        val headers = "HTTP/1.1 200 OK\r\n" +
            "Content-Type: text/event-stream; charset=utf-8\r\n" +
            "Cache-Control: no-cache\r\n" +
            "Connection: close\r\n" +
            "Access-Control-Allow-Origin: *\r\n\r\n"
        out.write(headers.toByteArray(StandardCharsets.UTF_8))
        out.flush()
        val clientGone = booleanArrayOf(false)
        try {
            val r = engine.generate(prompt, params) { delta ->
                if (!clientGone[0]) {
                    try {
                        val d = JSONObject()
                        d.put("content", delta)
                        val choice = JSONObject()
                        choice.put("index", 0)
                        choice.put("delta", d)
                        choice.put("finish_reason", JSONObject.NULL)
                        val choices = JSONArray()
                        choices.put(choice)
                        val o = JSONObject()
                        o.put("id", id)
                        o.put("object", "chat.completion.chunk")
                        o.put("created", created)
                        o.put("model", "vkop-local")
                        o.put("choices", choices)
                        writeSse(out, "data: $o\n\n")
                    } catch (_: JSONException) {
                        clientGone[0] = true
                    } catch (_: IOException) {
                        clientGone[0] = true
                    }
                }
            }
            if (!clientGone[0]) {
                val choice = JSONObject()
                choice.put("index", 0)
                choice.put("delta", JSONObject())
                choice.put("finish_reason", if (r.stopReason == "length") "length" else "stop")
                val choices = JSONArray()
                choices.put(choice)
                val o = JSONObject()
                o.put("id", id)
                o.put("object", "chat.completion.chunk")
                o.put("created", created)
                o.put("model", "vkop-local")
                o.put("choices", choices)
                writeSse(out, "data: $o\n\n")
                writeSse(out, "data: [DONE]\n\n")
            }
        } catch (e: Exception) {
            if (!clientGone[0]) {
                try {
                    val err = JSONObject()
                    err.put("error", e.message ?: "generation failed")
                    writeSse(out, "data: $err\n\n")
                    writeSse(out, "data: [DONE]\n\n")
                } catch (_: Exception) {
                }
            }
        } finally {
            try {
                out.close()
            } catch (_: IOException) {
            }
        }
    }

    private fun writeSse(out: OutputStream, s: String) {
        out.write(s.toByteArray(StandardCharsets.UTF_8))
        out.flush()
    }

    private fun contentToText(content: Any?): String = when (content) {
        null, JSONObject.NULL -> ""
        is String -> content
        is JSONArray -> {
            val sb = StringBuilder()
            for (i in 0 until content.length()) {
                when (val part = content.opt(i)) {
                    is JSONObject -> if (part.optString("type", "text") == "text") {
                        sb.append(part.optString("text", ""))
                    }
                    is String -> sb.append(part)
                }
            }
            sb.toString()
        }
        else -> content.toString()
    }

    /** OpenAI content -> parts: plain string, or [{type:"text"}, {type:"image_url"}] where the url is a data: URL. */
    private fun contentParts(content: Any?): List<Part> {
        if (content is JSONArray) {
            val out = ArrayList<Part>()
            for (i in 0 until content.length()) {
                val part = content.opt(i)
                if (part is JSONObject) {
                    val type = part.optString("type", "text")
                    if (type == "text") {
                        out.add(Part.Text(part.optString("text", "")))
                    } else if (type == "image_url") {
                        val url = when (val u = part.opt("image_url")) {
                            is JSONObject -> u.optString("url", "")
                            else -> u?.toString() ?: ""
                        }
                        val img = dataUrlToPart(url, "image")
                        if (img != null) out.add(img)
                    }
                } else if (part is String) {
                    out.add(Part.Text(part))
                }
            }
            return if (out.isEmpty()) listOf(Part.Text("")) else out
        }
        return listOf(Part.Text(contentToText(content)))
    }

    private fun dataUrlToPart(url: String, name: String): Part.Image? {
        if (!url.startsWith("data:")) return null
        val comma = url.indexOf(',')
        if (comma < 0) return null
        val meta = url.substring(5, comma)
        val mime = meta.substringBefore(';').ifEmpty { "image/png" }
        val b64 = url.substring(comma + 1)
        return try {
            Part.Image(android.util.Base64.decode(b64, android.util.Base64.DEFAULT), mime, name)
        } catch (_: IllegalArgumentException) {
            null
        }
    }

    private fun sendSimple(out: OutputStream, code: Int, reason: String, contentType: String, body: String) {
        val bytes = body.toByteArray(StandardCharsets.UTF_8)
        val head = "HTTP/1.1 $code $reason\r\n" +
            "Content-Type: $contentType\r\n" +
            "Content-Length: ${bytes.size}\r\n" +
            "Connection: close\r\n" +
            "Access-Control-Allow-Origin: *\r\n\r\n"
        out.write(head.toByteArray(StandardCharsets.UTF_8))
        out.write(bytes)
        out.flush()
    }

    private fun sendJson(out: OutputStream, code: Int, obj: JSONObject) {
        sendSimple(out, code, if (code == 200) "OK" else "Error", "application/json; charset=utf-8", obj.toString())
    }

    private fun sendError(out: OutputStream, code: Int, msg: String) {
        try {
            val err = JSONObject()
            err.put("message", msg)
            val o = JSONObject()
            o.put("error", err)
            sendJson(out, code, o)
        } catch (_: JSONException) {
            sendSimple(out, code, "Error", "text/plain", "$msg\n")
        }
    }

    companion object {
        private const val TAG = "vkop-http"
    }
}
