package com.vkop.llm

import android.content.Context
import android.graphics.BitmapFactory
import android.util.Log
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import java.io.File
import java.io.ByteArrayOutputStream
import java.util.Locale
import kotlin.math.max
import java.util.concurrent.Executors
import kotlin.concurrent.thread

/** 思考强度：5 个固定档位，映射成 system prompt 末尾的一句推理深度指令。
 *  与桌面 llm/server/anthropic_server.py 的 THINK_LEVELS 保持一致。 */
object ThinkLevels {
    val labels = listOf("关闭", "低", "中", "高", "最高")
    private val directives = listOf(
        "直接给出最终答案，不要展开推理。",
        "简要思考后作答，只写出关键步骤。",
        "先分析问题，再分步骤作答。",
        "请仔细思考并分步推理，给出完整清晰的推理过程和答案。",
        "请非常深入地思考，从多个角度反复验证，写出详尽的推理过程和最终答案。",
    )
    fun label(level: Int): String = labels[level.coerceIn(0, labels.size - 1)]
    fun directive(level: Int): String = directives[level.coerceIn(0, directives.size - 1)]
}

/** Prepend the thinking directive to a message list. If the history already
 *  starts with a system turn the directive is appended to it (the chat
 *  template only renders messages[0] as the system prompt). */
fun withThinkDirective(messages: List<ChatMessage>, level: Int): List<ChatMessage> {
    val d = ThinkLevels.directive(level)
    if (messages.isNotEmpty() && messages[0].role == "system") {
        val head = messages[0]
        return listOf(ChatMessage.text("system", head.text + "\n\n" + d)) + messages.drop(1)
    }
    return listOf(ChatMessage.text("system", d)) + messages
}

/** One completed or in-flight request, shown in the dashboard table. */
data class RequestRow(
    val at: Long,
    val inputTokens: Int,
    val outputTokens: Int,
    val ttftMs: Long?,
    val tpotMs: Double?,
    val reused: Int?,
    val computed: Int?,
    val stopReason: String?,
    val error: String? = null,
)

/** Assistant message block as rendered (thinking / answer / tool call). */
sealed class AnswerBlock {
    data class Thinking(val text: String) : AnswerBlock()
    data class Answer(val text: String, val streaming: Boolean = false) : AnswerBlock()
    data class Tool(val name: String, val json: String) : AnswerBlock()
}

data class ChatItem(
    val id: Long,
    val role: String,
    val parts: List<Part>,
    val blocks: List<AnswerBlock> = emptyList(),
    val meta: String = "",
    val raw: String = "",
    val done: Boolean = true,
    val error: String? = null,
)

data class PendingImage(
    val data: ByteArray,
    val mime: String,
    val name: String,
    val bytes: Int,
    val bitmap: ImageBitmap?,
)

/**
 * Everything the UI observes: engine lifecycle, chat history, live stats and
 * request metrics. Mirrors the web UI's state model (llm/server/web_ui.html)
 * on top of the same InferenceServer.
 */
class AppState(private val app: Context) {
    private val prefs = app.getSharedPreferences("vkop_llm", Context.MODE_PRIVATE)
    private val worker = Executors.newSingleThreadExecutor()

    // ---- artifact paths & engine options (persisted) ----
    val modelsDir: File = File(app.getExternalFilesDir(null), "models").also { it.mkdirs() }
    var modelPath by mutableStateOf(prefs.getString("model", File(modelsDir, "llm.vkopbin").absolutePath)!!)
    var embedPath by mutableStateOf(prefs.getString("embed", File(modelsDir, "embed_tokens.bin").absolutePath)!!)
    var tokPath by mutableStateOf(prefs.getString("tokenizer", File(modelsDir, "qwen3_vl.bin").absolutePath)!!)
    var visualPath by mutableStateOf(prefs.getString("visual", File(modelsDir, "visual.vkopbin").absolutePath)!!)
    var useVisual by mutableStateOf(prefs.getBoolean("useVisual", false))
    var maxKvText by mutableStateOf(prefs.getString("maxKv", "4096")!!)
    var kvKind by mutableStateOf(prefs.getString("kvKind", "auto")!!)
    var prefillChunk by mutableStateOf(prefs.getInt("prefillChunk", 512))

    // ---- HTTP serve ----
    var serveHost by mutableStateOf(prefs.getString("host", "127.0.0.1")!!)
    var servePort by mutableStateOf(prefs.getString("port", "8080")!!)
    var serveRunning by mutableStateOf(false)
    var serveStatus by mutableStateOf("server: stopped")
    private var http: HttpServer? = null

    // ---- engine ----
    var engine by mutableStateOf<LlmEngine?>(null)
    @Volatile private var engineLive: LlmEngine? = null
    var loading by mutableStateOf(false)
    var engineStatus by mutableStateOf("未加载模型")
    var deviceName by mutableStateOf("")
    var maxKv by mutableStateOf(0)
    var imageSupported by mutableStateOf(false)
    var stats by mutableStateOf<LlmEngine.Stats?>(null)

    // ---- chat ----
    val messages = mutableStateListOf<ChatItem>()
    var generating by mutableStateOf(false)
    var prompt by mutableStateOf("")
    var maxTokensText by mutableStateOf(prefs.getString("maxTokens", "512")!!)
    var thinkLevel by mutableStateOf(prefs.getInt("thinkLevel", 2))
    var maxOutputCap by mutableStateOf(1024)
    val pendingImages = mutableStateListOf<PendingImage>()

    // ---- dashboard metrics ----
    val requests = mutableStateListOf<RequestRow>()
    var totalRequests by mutableStateOf(0)
    var totalErrors by mutableStateOf(0)
    var totalInput by mutableStateOf(0)
    var totalOutput by mutableStateOf(0)
    var totalReused by mutableStateOf(0)
    var totalComputed by mutableStateOf(0)
    var prefixHits by mutableStateOf(0)
    var prefixReported by mutableStateOf(0)
    var decodeTokens by mutableStateOf(0)
    var decodeSecs by mutableStateOf(0.0)
    var startedAt by mutableStateOf(System.currentTimeMillis())

    private var nextId = 1L
    private val history = ArrayList<ChatMessage>()

    fun persistence() {
        prefs.edit()
            .putString("model", modelPath).putString("embed", embedPath)
            .putString("tokenizer", tokPath).putString("visual", visualPath)
            .putBoolean("useVisual", useVisual)
            .putString("maxKv", maxKvText).putString("kvKind", kvKind)
            .putInt("prefillChunk", prefillChunk)
            .putString("maxTokens", maxTokensText).putInt("thinkLevel", thinkLevel)
            .apply()
    }

    fun loadModel() {
        if (loading) return
        persistence()
        if (!LlmEngine.artifactsPresent(modelPath, embedPath, tokPath)) {
            engineStatus = "制品缺失 — 按 README 用 adb push 到 ${modelsDir.absolutePath}"
            return
        }
        unloadEngine()
        loading = true
        engineStatus = "加载中…（首次编译 pipeline 可能需要一段时间）"
        val m = modelPath; val e = embedPath; val t = tokPath
        val v = if (useVisual) visualPath else ""
        val maxKvArg = maxKvText.trim().toIntOrNull() ?: 0
        // "auto" on Android: the native 30%-of-heap rule picks ~20k rows
        // (~2.35 GB of fp16 KV) on an 8 GB phone, which OOMs together with
        // the 1.6 GB weights + 594 MB embed table. Cap the auto budget so a
        // 4096-row window (~470 MB) is chosen unless overridden explicitly.
        val kvBudget = if (maxKvArg <= 0) 512.0 else 0.0
        val chunk = prefillChunk
        val kind = kvKind
        worker.execute {
            try {
                val eng = LlmEngine(
                    m, e, t, maxKv = maxKvArg, prefillChunk = chunk,
                    contextLength = 0, kvBudgetMb = kvBudget, kvKind = kind,
                    kvWarm = "", kvDump = "", repetitionPenalty = 1.0f,
                    seed = 0, sampleTopK = 64, visualPath = v,
                )
                val dev = eng.deviceName()
                val kv = eng.maxKv()
                val img = eng.supportsImages()
                val st = eng.stats()
                engineLive = eng
                onUi {
                    engine = eng
                    loading = false
                    deviceName = dev
                    maxKv = kv
                    imageSupported = img
                    stats = st
                    engineStatus = "已加载 — GPU: $dev，KV 窗口 $kv tokens" + if (img) "，支持图片" else ""
                    startedAt = System.currentTimeMillis()
                    pollStats()
                }
            } catch (ex: Throwable) {
                Log.e(TAG, "load failed", ex)
                onUi {
                    loading = false
                    engineStatus = "加载失败: ${ex.message}"
                }
            }
        }
    }

    fun unloadEngine() {
        stopServe()
        val eng = engine
        engineLive = null
        engine = null
        imageSupported = false
        stats = null
        if (eng != null) {
            worker.execute {
                try { eng.close() } catch (_: Exception) {}
            }
        }
    }

    /** Start a lightweight stats poll while an engine is loaded. */
    private fun pollStats() {
        val eng = engine ?: return
        thread(name = "vkop-stats", isDaemon = true) {
            while (engineLive === eng) {
                val st = eng.stats()
                if (st != null) onUi { stats = st }
                Thread.sleep(2000)
            }
        }
    }

    // ---- HTTP serve ----
    fun toggleServe() {
        if (http != null) { stopServe(); return }
        val eng = engine ?: run { serveStatus = "先加载模型"; return }
        val port = servePort.trim().toIntOrNull() ?: run { serveStatus = "端口无效"; return }
        val host = serveHost.trim()
        prefs.edit().putString("host", host).putString("port", port.toString()).apply()
        try {
            val srv = HttpServer(eng, host, port)
            srv.start()
            http = srv
            serveRunning = true
            serveStatus = "server: http://$host:$port  (/v1/chat/completions, /v1/models, /health)"
        } catch (e: Exception) {
            http = null
            serveRunning = false
            serveStatus = "server 启动失败: ${e.message}"
        }
    }

    fun stopServe() {
        http?.stop()
        http = null
        serveRunning = false
        serveStatus = "server: stopped"
    }

    // ---- chat ----
    fun addImageBytes(bytes: ByteArray, mime: String, name: String) {
        if (!imageSupported) {
            engineStatus = "当前模型/配置未启用视觉塔（在设置里开启 visual.vkopbin）"
            return
        }
        if (pendingImages.size >= MAX_IMAGES) return
        if (bytes.size > MAX_IMAGE_BYTES) return
        val bmp = try {
            BitmapFactory.decodeByteArray(bytes, 0, bytes.size)?.asImageBitmap()
        } catch (_: Exception) { null }
        pendingImages.add(PendingImage(bytes, mime, name, bytes.size, bmp))
    }

    fun removePendingImage(index: Int) {
        if (index in pendingImages.indices) pendingImages.removeAt(index)
    }

    fun clearChat() {
        if (generating) return
        messages.clear()
        pendingImages.clear()
        history.clear()
        val eng = engine
        if (eng != null) worker.execute { try { eng.reset() } catch (e: Exception) { Log.w(TAG, "reset: ${e.message}") } }
    }

    fun send() {
        val eng = engine ?: return
        if (generating) return
        val text = prompt.trim()
        val imgs = pendingImages.toList()
        if (text.isEmpty() && imgs.isEmpty()) return
        if (imgs.isNotEmpty() && !imageSupported) return

        prompt = ""
        pendingImages.clear()
        val parts = ArrayList<Part>()
        for (im in imgs) parts.add(Part.Image(im.data, im.mime, im.name))
        if (text.isNotEmpty()) parts.add(Part.Text(text))
        history.add(ChatMessage("user", parts))

        val userItem = ChatItem(nextId++, "user", parts)
        messages.add(userItem)

        val assistantId = nextId++
        messages.add(ChatItem(assistantId, "assistant", emptyList(), blocks = emptyList(),
            meta = "", done = false))

        generating = true
        val maxTokens = (maxTokensText.trim().toIntOrNull() ?: 512).coerceIn(1, max(1, maxOutputCap))
        val params = LlmEngine.Params(maxTokens, 0f, 0, 0.95f, 1.0f)
        val histSnapshot = withThinkDirective(history.toList(), thinkLevel)
        val t0 = System.nanoTime()
        var firstAt: Long? = null
        var lastAt: Long? = null
        var raw = StringBuilder()
        var blocks = ArrayList<AnswerBlock>()
        var answer = StringBuilder()
        var thinking = StringBuilder()
        var outputTokens = 0
        var reused: Int? = null
        var computed: Int? = null
        var promptTokens = 0
        var stopReason: String? = null

        fun snapshotBlocks(): List<AnswerBlock> {
            val b = ArrayList<AnswerBlock>()
            if (thinking.isNotEmpty()) b.add(AnswerBlock.Thinking(thinking.toString()))
            if (answer.isNotEmpty()) b.add(AnswerBlock.Answer(answer.toString()))
            for (tb in blocks) b.add(tb)
            return b
        }

        fun metaText(stop: String?): String {
            val metaParts = ArrayList<String>()
            if (promptTokens > 0) metaParts.add("输入 $promptTokens tok")
            if (outputTokens > 0) metaParts.add("输出 $outputTokens tok")
            val fa = firstAt
            if (fa != null) metaParts.add("TTFT ${(fa - t0) / 1_000_000} ms")
            val la = lastAt
            if (fa != null && la != null && outputTokens > 1) {
                val spanMs = (la - fa) / 1_000_000.0
                if (spanMs >= 1.0) {
                    val tpot = spanMs / (outputTokens - 1)
                    metaParts.add("TPOT ${String.format(Locale.ROOT, "%.1f", tpot)} ms/tok · " +
                        String.format(Locale.ROOT, "%.1f", 1000.0 / maxOf(tpot, 0.001)) + " tok/s")
                }
            }
            if (reused != null) metaParts.add("KV 复用 $reused / 新算 $computed")
            if (stop != null) {
                metaParts.add("结束 $stop" + if (stop == "max_tokens" || stop == "length") "（达到输出上限）" else "")
            }
            return metaParts.joinToString(" · ")
        }

        val publishPending = java.util.concurrent.atomic.AtomicBoolean(false)
        fun publish() {
            // Token deltas can arrive faster than frames; post at most one
            // snapshot per frame, reading the latest buffers when it runs.
            if (!publishPending.compareAndSet(false, true)) return
            val handler = android.os.Handler(android.os.Looper.getMainLooper())
            handler.postDelayed({
                publishPending.set(false)
                replaceMessage(assistantId) {
                    it.copy(blocks = snapshotBlocks(), meta = metaText(stopReason),
                        raw = raw.toString())
                }
            }, 16)
        }

        worker.execute {
            val splitter = StreamSplitter(
                onEvent = { ev ->
                    when (ev) {
                        is StreamSplitter.Event.Thinking -> {
                            thinking.append(ev.text)
                        }
                        is StreamSplitter.Event.Text -> {
                            answer.append(ev.text)
                        }
                        is StreamSplitter.Event.ToolUse -> {
                            blocks.add(AnswerBlock.Tool(ev.call.name, ev.call.argumentsJson))
                        }
                    }
                    val now = System.nanoTime()
                    if (firstAt == null) firstAt = now
                    lastAt = now
                    publish()
                },
                onOver = { eng.requestStop() },
            )
            try {
                val r = eng.generate(histSnapshot, params) { delta ->
                    raw.append(delta)
                    splitter.feed(delta)
                }
                promptTokens = r.promptTokens
                reused = r.reused
                computed = r.computed
                val sr = splitter.finish(r.stopReason, r.completionTokens)
                stopReason = if (sr == "tool_use") "tool_use" else r.stopReason
                val outCount = r.completionTokens
                outputTokens = outCount
                val ttftMs = firstAt?.let { (it - t0) / 1_000_000.0 }
                var tpot: Double? = null
                if (ttftMs != null && lastAt != null && outCount > 1) {
                    tpot = ((lastAt!! - firstAt!!) / 1_000_000.0) / (outCount - 1)
                }
                // Echo the reply exactly as streamed: the server's splice
                // comparison is byte-for-byte against what it streamed.
                history.add(ChatMessage("assistant", listOf(Part.Text(raw.toString()))))
                val row = RequestRow(
                    at = System.currentTimeMillis(),
                    inputTokens = r.promptTokens, outputTokens = outCount,
                    ttftMs = ttftMs?.toLong(), tpotMs = tpot,
                    reused = r.reused, computed = r.computed,
                    stopReason = stopReason,
                )
                val lastStats = eng.stats()
                onUi {
                    generating = false
                    recordRequest(row)
                    replaceMessage(assistantId) {
                        it.copy(blocks = snapshotBlocks(), meta = metaText(stopReason),
                            raw = raw.toString(), done = true)
                    }
                    stats = lastStats ?: stats
                }
                Log.i(TAG, "round in=${r.promptTokens} out=$outCount ttft=${ttftMs}ms tpot=$tpot stop=$stopReason")
            } catch (ex: Throwable) {
                Log.e(TAG, "generate failed", ex)
                val errorMsg = ex.message ?: "generation failed"
                val row = RequestRow(
                    at = System.currentTimeMillis(), inputTokens = 0, outputTokens = 0,
                    ttftMs = null, tpotMs = null, reused = null, computed = null,
                    stopReason = "error", error = errorMsg,
                )
                answer.append("\n[错误] $errorMsg")
                val lastStats = eng.stats()
                onUi {
                    generating = false
                    recordRequest(row)
                    replaceMessage(assistantId) {
                        it.copy(blocks = snapshotBlocks(), meta = metaText(null),
                            raw = raw.toString(), done = true, error = errorMsg)
                    }
                    stats = lastStats ?: stats
                }
            }
        }
    }

    private fun recordRequest(row: RequestRow) {
        requests.add(0, row)
        while (requests.size > 24) requests.removeAt(requests.size - 1)
        totalRequests++
        if (row.error != null) totalErrors++
        totalInput += row.inputTokens
        totalOutput += row.outputTokens
        if (row.reused != null) {
            totalReused += row.reused
            totalComputed += (row.computed ?: 0)
            prefixReported++
            if (row.reused > 0) prefixHits++
        }
        val nDec = maxOf(0, row.outputTokens - 1)
        if (nDec > 0 && row.tpotMs != null) {
            decodeTokens += nDec
            decodeSecs += row.tpotMs!! * nDec / 1000.0
        }
    }

    fun stop() {
        engine?.requestStop()
    }

    fun clearMetrics() {
        requests.clear()
        totalRequests = 0; totalErrors = 0; totalInput = 0; totalOutput = 0
        totalReused = 0; totalComputed = 0; prefixHits = 0; prefixReported = 0
        decodeTokens = 0; decodeSecs = 0.0
    }

    private fun replaceMessage(id: Long, transform: (ChatItem) -> ChatItem) {
        val idx = messages.indexOfFirst { it.id == id }
        if (idx >= 0) messages[idx] = transform(messages[idx])
    }

    private fun onUi(block: () -> Unit) {
        android.os.Handler(android.os.Looper.getMainLooper()).post(block)
    }

    fun close() {
        stopServe()
        val eng = engine
        engineLive = null
        engine = null
        if (eng != null) {
            worker.execute { try { eng.close() } catch (_: Exception) {} }
        }
        worker.shutdown()
    }

    companion object {
        private const val TAG = "vkop"
        const val MAX_IMAGES = 8
        const val MAX_IMAGE_BYTES = 32 * 1024 * 1024
    }
}

/** Convert a content URI stream to bytes with a size cap. */
fun Context.readImageBytes(uri: android.net.Uri): Pair<ByteArray, String>? {
    return try {
        val mime = contentResolver.getType(uri) ?: "image/png"
        val input = contentResolver.openInputStream(uri) ?: return null
        input.use {
            val bos = ByteArrayOutputStream()
            val buf = ByteArray(64 * 1024)
            var total = 0
            while (true) {
                val n = it.read(buf)
                if (n <= 0) break
                total += n
                if (total > AppState.MAX_IMAGE_BYTES) return null
                bos.write(buf, 0, n)
            }
            bos.toByteArray() to mime
        }
    } catch (_: Exception) {
        null
    }
}
