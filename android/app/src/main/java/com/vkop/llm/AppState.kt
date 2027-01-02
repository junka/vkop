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

/** Prepend the chat UI's fixed system prompt plus the thinking directive,
 *  mirroring llm/server/web_ui.html's SYSTEM_PROMPT + server-side directive. */
fun withUiPrompt(messages: List<ChatMessage>, level: Int): List<ChatMessage> {
    val sys = AppState.SYSTEM_PROMPT + "\n\n" + ThinkLevels.directive(level)
    return listOf(ChatMessage.text("system", sys)) + messages
}

private fun utf8Len(s: String): Int = s.toByteArray(Charsets.UTF_8).size

private fun hasCjk(s: String): Boolean = s.any { it in '\u4e00'..'\u9fff' }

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
    /** A sliding-window trim notice, not a model turn. */
    val notice: Boolean = false,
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
    var thinkLevel by mutableStateOf(prefs.getInt("thinkLevel", 2))
    // Mirrors the desktop web UI: max_tokens is a read-only readout of the
    // server-side output cap (--max-output), not a per-message client choice.
    // It is configured with the other engine parameters in Settings.
    var maxOutputText by mutableStateOf(prefs.getString("maxOutput", DEFAULT_MAX_OUTPUT.toString())!!)
    val maxOutputCap: Int
        get() = (maxOutputText.trim().toIntOrNull() ?: DEFAULT_MAX_OUTPUT).coerceAtLeast(1)
    /** One user message may use at most max_kv - max_output tokens; the older
     *  history is trimmed so prompt + output still fits the KV window. */
    val inputLimit: Int
        get() = if (maxKv > 0) max(0, maxKv - maxOutputCap) else 0
    var checkingInput by mutableStateOf(false)
    var composerError by mutableStateOf<String?>(null)
    val pendingImages = mutableStateListOf<PendingImage>()

    // ---- voice: speech-to-text, text-to-speech and the call loop ----
    private val speech = SpeechInput(app)
    private val tts = TtsSpeaker(app)
    private var voiceBase = ""
    var voiceListening by mutableStateOf(false)
    var voicePartial by mutableStateOf("")
    var voiceError by mutableStateOf<String?>(null)
    var callMode by mutableStateOf(false)
    var callStatus by mutableStateOf("")
    var callTranscript by mutableStateOf("")
    var callReply by mutableStateOf("")
    /** Recoverable no-speech errors restart the call's listening loop. */
    private val mainHandler = android.os.Handler(android.os.Looper.getMainLooper())

    /** One in-flight generation. The engine side runs on `worker`; UI-side
     *  state is posted back through onUi(). */
    private inner class Round(
        private val eng: LlmEngine,
        val assistantId: Long,
        val hist: List<ChatMessage>,
        val params: LlmEngine.Params,
        val t0: Long,
        val fromCall: Boolean = false,
    ) {
        private var firstAt: Long? = null
        private var lastAt: Long? = null
        private val raw = StringBuilder()
        private val blocks = ArrayList<AnswerBlock>()
        private val answer = StringBuilder()
        private val thinking = StringBuilder()
        private var outputTokens = 0
        private var reused: Int? = null
        private var computed: Int? = null
        private var promptTokens = 0
        private var stopReason: String? = null
        private val publishPending = java.util.concurrent.atomic.AtomicBoolean(false)

        private fun snapshotBlocks(): List<AnswerBlock> {
            val b = ArrayList<AnswerBlock>()
            if (thinking.isNotEmpty()) b.add(AnswerBlock.Thinking(thinking.toString()))
            if (answer.isNotEmpty()) b.add(AnswerBlock.Answer(answer.toString()))
            for (tb in blocks) b.add(tb)
            return b
        }

        private fun metaText(stop: String?): String {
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

        private fun publish() {
            // Token deltas can arrive faster than frames; post at most one
            // snapshot per frame, reading the latest buffers when it runs.
            if (!publishPending.compareAndSet(false, true)) return
            mainHandler.postDelayed({
                publishPending.set(false)
                replaceMessage(assistantId) {
                    it.copy(blocks = snapshotBlocks(), meta = metaText(stopReason),
                        raw = raw.toString())
                }
            }, 16)
        }

        fun run() {
            val splitter = StreamSplitter(
                onEvent = { ev ->
                    when (ev) {
                        is StreamSplitter.Event.Thinking -> thinking.append(ev.text)
                        is StreamSplitter.Event.Text -> answer.append(ev.text)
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
                val r = eng.generate(hist, params) { delta ->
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
                val reply = raw.toString()
                val row = RequestRow(
                    at = System.currentTimeMillis(),
                    inputTokens = r.promptTokens, outputTokens = outCount,
                    ttftMs = ttftMs?.toLong(), tpotMs = tpot,
                    reused = r.reused, computed = r.computed,
                    stopReason = stopReason,
                )
                val lastStats = eng.stats()
                val spoken = answer.toString()
                onUi {
                    history.add(ChatMessage("assistant", listOf(Part.Text(reply))))
                    generating = false
                    recordRequest(row)
                    replaceMessage(assistantId) {
                        it.copy(blocks = snapshotBlocks(), meta = metaText(stopReason),
                            raw = reply, done = true)
                    }
                    stats = lastStats ?: stats
                    if (fromCall && callMode) speakCallReply(spoken)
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
                val partial = raw.toString()
                onUi {
                    // A failed round is not echoed back into history: the
                    // engine's prefix state for it is untrusted, so the next
                    // request renders whole.
                    generating = false
                    recordRequest(row)
                    replaceMessage(assistantId) {
                        it.copy(blocks = snapshotBlocks(), meta = metaText(null),
                            raw = partial, done = true, error = errorMsg)
                    }
                    stats = lastStats ?: stats
                    if (fromCall && callMode) {
                        callStatus = "未收到回复：$errorMsg"
                    }
                }
            }
        }
    }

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
    private var inputEpoch = 0
    private val history = ArrayList<ChatMessage>()

    fun persistence() {
        prefs.edit()
            .putString("model", modelPath).putString("embed", embedPath)
            .putString("tokenizer", tokPath).putString("visual", visualPath)
            .putBoolean("useVisual", useVisual)
            .putString("maxKv", maxKvText).putString("kvKind", kvKind)
            .putInt("prefillChunk", prefillChunk)
            .putString("maxOutput", maxOutputText)
            .putInt("thinkLevel", thinkLevel)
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
        // "auto" (max_kv <= 0) is decided by the engine, not here: it keeps 25%
        // of the device's remaining VK_EXT_memory_budget for KV (or 30% of the
        // heap when the extension is missing), divides by this artifact's KV
        // row size and rounds down to 1024. Letting the engine choose means an
        // fp8 KV artifact, or the smaller int4 weight artifact, buys a larger
        // window instead of the fixed 4096 rows the old 512 MB cap implied.
        val kvBudget = 0.0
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
                // A reload invalidates any input-count probe queued for the
                // previous engine and clears the viewport that was trimmed to it.
                onUi {
                    inputEpoch++
                    checkingInput = false
                    removeNotices()
                    if (history.isNotEmpty() && kv > 0) {
                        val cap = maxOutputCap
                        val removed = dropOldHistory(max(1, kv - cap - TRIM_RESERVE))
                        if (removed > 0) {
                            removeOldBubbles(removed)
                            showTrimmedNotice(removed)
                        }
                    }
                }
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
        inputEpoch++
        checkingInput = false
        composerError = null
        endVoiceCall()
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
            val srv = HttpServer(eng, host, port, maxOutputCap)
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
            composerError = "当前未启用视觉（在设置里开启视觉塔并加载模型）"
            return
        }
        if (pendingImages.size >= MAX_IMAGES) return
        if (bytes.size > MAX_IMAGE_BYTES) return
        composerError = null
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
        inputEpoch++
        checkingInput = false
        composerError = null
        messages.clear()
        pendingImages.clear()
        history.clear()
        val eng = engine
        if (eng != null) worker.execute { try { eng.reset() } catch (e: Exception) { Log.w(TAG, "reset: ${e.message}") } }
    }

    /** Cheap upper bound on the rendered prompt's token count (1 UTF-8 byte
     *  >= 1 BPE token), same constants as llm/server/anthropic_server.py
     *  token_upper_bound(). Includes the fixed chat UI system prompt. */
    private fun historyUpperBound(msgs: List<ChatMessage>): Int {
        var n = UPPER_BOUND_FIXED + utf8Len(SYSTEM_PROMPT)
        for (m in msgs) {
            n += UPPER_BOUND_PER_TURN + utf8Len(m.text) + UPPER_BOUND_ROLE
        }
        return n
    }

    /** Drop the oldest user+assistant rounds from `history` until the upper
     *  bound fits `budget`. Returns how many messages were removed. Mirrors
     *  web_ui.html's dropOldHistory(). */
    private fun dropOldHistory(budget: Int): Int {
        if (budget <= 0) return 0
        var removed = 0
        while (history.size > 2 && historyUpperBound(history) > budget) {
            var cut = 1
            if (history[0].role == "user" && history.size > 1 &&
                history[1].role == "assistant") {
                cut = 2
            }
            repeat(cut) { history.removeAt(0) }
            removed += cut
        }
        return removed
    }

    /** Remove the oldest `count` chat bubbles (skipping notices), mirroring
     *  web_ui.html's removeOldBubbles(). */
    private fun removeOldBubbles(count: Int) {
        var removed = 0
        var i = 0
        while (i < messages.size && removed < count) {
            if (messages[i].notice) { i++; continue }
            messages.removeAt(i)
            removed++
        }
    }

    private fun removeNotices() {
        for (i in messages.indices.reversed()) {
            if (messages[i].notice) messages.removeAt(i)
        }
    }

    private fun showTrimmedNotice(removed: Int) {
        removeNotices()
        messages.add(ChatItem(
            nextId++, "assistant", emptyList(),
            blocks = listOf(AnswerBlock.Answer(
                "已超出上下文窗口，最早的 $removed 条消息已从本次请求中裁掉（仅保留最近对话）。" +
                    "点「清空对话」可重新开始。")),
            notice = true,
        ))
    }

    fun send() = sendText(prompt.trim(), pendingImages.toList(), fromCall = false)

    private fun sendText(text0: String, imgs0: List<PendingImage>, fromCall: Boolean) {
        val eng = engine ?: return
        if (generating || checkingInput) return
        composerError = null
        val text = text0.trim()
        val imgs = imgs0
        if (text.isEmpty() && imgs.isEmpty()) return
        if (imgs.isNotEmpty() && !imageSupported) return
        if (fromCall) callTranscript = text

        // Chinese turns carry the language rule at the very end, like
        // web_ui.html's ZH_REPLY_SUFFIX.
        val promptText = if (hasCjk(text)) text + ZH_REPLY_SUFFIX else text
        val modelParts = ArrayList<Part>()
        for (im in imgs) modelParts.add(Part.Image(im.data, im.mime, im.name))
        if (promptText.isNotEmpty()) modelParts.add(Part.Text(promptText))
        val displayParts = ArrayList<Part>()
        for (im in imgs) displayParts.add(Part.Image(im.data, im.mime, im.name))
        if (text.isNotEmpty()) displayParts.add(Part.Text(text))

        val kv = maxKv
        val cap = maxOutputCap
        if (kv > 0) {
            // One message may use at most max_kv - max_output tokens. A byte
            // upper bound (1 UTF-8 byte >= 1 BPE token, plus the system prompt
            // and template overhead) that fits already proves the message is
            // safe and skips the tokenizer; otherwise count exactly before
            // the composer is consumed, like web_ui.html.
            val budget = max(0, kv - cap)
            val upperBound = UPPER_BOUND_FIXED + utf8Len(SYSTEM_PROMPT) +
                UPPER_BOUND_PER_TURN + utf8Len(promptText) + UPPER_BOUND_ROLE
            if (budget <= 0 || upperBound > budget || imgs.isNotEmpty()) {
                val epoch = inputEpoch
                checkingInput = true
                val probe = listOf(
                    ChatMessage.text("system", SYSTEM_PROMPT),
                    ChatMessage("user", modelParts),
                )
                worker.execute {
                    var n: Int? = null
                    try {
                        n = eng.countTokens(probe)
                    } catch (e: Exception) {
                        Log.w(TAG, "countTokens: ${e.message}")
                    }
                    onUi {
                        if (epoch != inputEpoch) return@onUi
                        checkingInput = false
                        if (n != null && (budget <= 0 || n > budget)) {
                            composerError = "输入过长：这条消息约 $n tokens，超过单次输入上限 $budget" +
                                "（上下文 $kv − 输出上限 $cap）。请缩短消息或减少附件。"
                            return@onUi
                        }
                        if (budget <= 0 && n == null) {
                            composerError = "输入上限为 0（上下文 $kv − 输出上限 $cap）：" +
                                "请在设置里调小 max_output 或调大 max_kv。"
                            return@onUi
                        }
                        if (generating) return@onUi
                        startRound(eng, displayParts, modelParts, fromCall)
                    }
                }
                return
            }
        }
        startRound(eng, displayParts, modelParts, fromCall)
    }

    /** Commit a verified user turn (composer already checked), apply the
     *  sliding window, and start generation. Runs on the UI thread. */
    private fun startRound(
        eng: LlmEngine,
        displayParts: List<Part>,
        modelParts: List<Part>,
        fromCall: Boolean = false,
    ) {
        prompt = ""
        pendingImages.clear()
        history.add(ChatMessage("user", modelParts))

        // Sliding window: the whole request must fit max_kv - max_output. The
        // single message already passed its own check, so after dropping the
        // oldest rounds something always remains. The reserve leaves room for
        // the thinking directive and template overhead the byte bound misses.
        val cap = maxOutputCap
        if (maxKv > 0) {
            val histBudget = max(1, maxKv - cap - TRIM_RESERVE)
            val removed = dropOldHistory(histBudget)
            if (removed > 0) {
                removeOldBubbles(removed)
                showTrimmedNotice(removed)
            }
        }

        val userItem = ChatItem(nextId++, "user", displayParts)
        messages.add(userItem)

        val assistantId = nextId++
        messages.add(ChatItem(assistantId, "assistant", emptyList(), blocks = emptyList(),
            meta = "", done = false))

        generating = true
        val params = LlmEngine.Params(cap, 0f, 0, 0.95f, 1.0f)
        val histSnapshot = withUiPrompt(history.toList(), thinkLevel)
        val round = Round(eng, assistantId, histSnapshot, params, System.nanoTime(), fromCall)
        worker.execute { round.run() }
    }

    // ---- voice input / voice call ----
    val speechAvailable: Boolean
        get() = speech.available

    /** Start speech-to-text into the composer. Caller must hold RECORD_AUDIO. */
    fun startVoiceInput() {
        if (callMode || voiceListening) return
        if (!speech.available) { voiceError = "系统语音识别不可用"; return }
        voiceError = null
        voiceBase = prompt
        val started = speech.start(
            onPartial = { t ->
                voicePartial = t
                prompt = (voiceBase + t).trim()
            },
            onFinal = { t ->
                voiceListening = false
                voicePartial = ""
                if (t.isNotBlank()) prompt = (voiceBase + t).trim()
                voiceBase = ""
            },
            onError = { _, msg ->
                voiceListening = false
                voicePartial = ""
                voiceError = msg
                voiceBase = ""
            },
        )
        if (started) {
            voiceListening = true
            voicePartial = ""
        }
    }

    /** Finish listening and deliver the final recognized text. */
    fun stopVoiceInput() {
        if (voiceListening) speech.stop()
    }

    fun cancelVoiceInput() {
        speech.cancel()
        voiceListening = false
        voicePartial = ""
        voiceBase = ""
    }

    /** Enter the hands-free call loop: listen -> send -> speak -> listen. */
    fun startVoiceCall() {
        if (callMode) return
        if (engine == null) { voiceError = "先加载模型"; return }
        if (!speech.available) { voiceError = "系统语音识别不可用"; return }
        voiceError = null
        callMode = true
        callTranscript = ""
        callReply = ""
        voicePartial = ""
        // A click that arrives while the previous round is still unwinding
        // must not start listening into a busy engine: wait for it.
        // startCallListening() re-arms the timer itself while the engine is
        // busy, so this callback must not drop the retry when `generating` is
        // still true 200 ms later (it always is -- a reply takes seconds).
        if (generating) {
            callStatus = "等待当前回复结束…"
            mainHandler.postDelayed({ if (callMode) startCallListening() }, 200)
        } else {
            startCallListening()
        }
    }

    private fun startCallListening() {
        if (!callMode) return
        if (generating || engine == null) {
            // Still busy: re-arm unconditionally (this call re-checks).
            mainHandler.postDelayed({ if (callMode) startCallListening() }, 200)
            return
        }
        callStatus = "聆听中…"
        voicePartial = ""
        val started = speech.start(
            onPartial = { t ->
                if (callMode) voicePartial = t
            },
            onFinal = { t ->
                voicePartial = ""
                if (!callMode) return@start
                if (t.isBlank()) {
                    restartCallListening()
                    return@start
                }
                callTranscript = t
                callStatus = "思考中…"
                if (!generating) {
                    sendText(t, emptyList(), fromCall = true)
                    if (generating) callStatus = "思考中…" else restartCallListening()
                } else {
                    restartCallListening()
                }
            },
            onError = { code, msg ->
                voicePartial = ""
                if (!callMode) return@start
                if (code == SpeechInput.ERROR_NO_MATCH ||
                    code == SpeechInput.ERROR_SPEECH_TIMEOUT) {
                    restartCallListening()
                } else {
                    callStatus = "语音错误：$msg"
                }
            },
        )
        if (!started && callMode) callStatus = "语音识别启动失败"
    }

    private fun restartCallListening() {
        if (!callMode) return
        callStatus = "聆听中…"
        mainHandler.postDelayed({ if (callMode) startCallListening() }, 400)
    }

    private fun speakCallReply(reply: String) {
        if (!callMode) return
        callReply = reply
        val text = speakable(reply)
        if (text.isBlank()) {
            startCallListening()
            return
        }
        callStatus = "播报中…"
        tts.speak(text) {
            if (callMode) startCallListening()
        }
    }

    /** Hang up the voice call: stop listening, speech and any generation it started. */
    fun endVoiceCall() {
        if (!callMode) return
        callMode = false
        callStatus = ""
        voicePartial = ""
        speech.cancel()
        tts.stop()
        if (generating) engine?.requestStop()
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
        speech.destroy()
        tts.shutdown()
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

        /** Fixed chat UI system prompt, identical to llm/server/web_ui.html.
         *  withUiPrompt() appends the thinking directive on top of it for the
         *  chat screen; the HTTP server keeps using withThinkDirective(). */
        const val SYSTEM_PROMPT =
            "你是一个乐于助人的 AI 助手。\n" +
            "语言规则：用户用中文提问时，最终回复必须全程使用简体中文；" +
            "只允许代码、命令行、专有名词和变量名保留原文。不要在中途切换语言。"

        /** Appended to Chinese user turns, like web_ui.html's ZH_REPLY_SUFFIX. */
        const val ZH_REPLY_SUFFIX = "\n\n（请全程用简体中文回答，不要在回答过程中切换语言。）"

        /** Default output ceiling; matches the desktop server's --max-output. */
        const val DEFAULT_MAX_OUTPUT = 1024

        // Sliding-window byte upper bound: 1 UTF-8 byte >= 1 BPE token, same
        // constants as llm/server/anthropic_server.py token_upper_bound().
        const val UPPER_BOUND_FIXED = 128
        const val UPPER_BOUND_PER_TURN = 16
        const val UPPER_BOUND_ROLE = 9
        const val TRIM_RESERVE = 256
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
