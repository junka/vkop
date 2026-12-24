package com.vkop.llm

import android.util.Log
import org.json.JSONObject
import java.io.File

/** One message part: text or an encoded image (PNG/JPEG bytes). */
sealed class Part {
    data class Text(val text: String) : Part()
    class Image(val data: ByteArray, val mime: String, val name: String) : Part()
}

/** One conversation turn. [raw] is exactly what the model streamed for an
 *  assistant turn (thinking and tool-call markers included), so echoing it
 *  back keeps the KV prefix splice byte-identical across rounds. */
data class ChatMessage(
    val role: String,
    val parts: List<Part>,
) {
    val text: String get() = parts.filterIsInstance<Part.Text>().joinToString("\n") { it.text }
    val images: List<Part.Image> get() = parts.filterIsInstance<Part.Image>()

    companion object {
        fun text(role: String, body: String) = ChatMessage(role, listOf(Part.Text(body)))
    }
}

/**
 * A loaded vkop inference engine. Single-threaded per instance; callers
 * serialize access through each method's `@Synchronized` monitor (the chat UI
 * and the local HTTP server share one engine).
 */
class LlmEngine(
    modelPath: String, embedPath: String, tokenizerPath: String,
    maxKv: Int, prefillChunk: Int, contextLength: Int, kvBudgetMb: Double,
    kvKind: String, kvWarm: String, kvDump: String, repetitionPenalty: Float,
    seed: Int, sampleTopK: Int,
    visualPath: String = "",
) {
    private var handle: Long = NativeLlm.nativeCreate(
        modelPath, embedPath, tokenizerPath, visualPath,
        maxKv, prefillChunk, contextLength, kvBudgetMb, kvKind,
        kvWarm, kvDump, repetitionPenalty, seed, sampleTopK,
    )

    init {
        check(handle != 0L) { "nativeCreate failed" }
    }

    /** Generation parameters for one round. */
    data class Params(
        var maxNew: Int = 512,
        var temperature: Float = 0.0f,      // 0 = greedy
        var topK: Int = 0,                  // 0 = whole vocab (subject to top-p)
        var topP: Float = 1.0f,
        var repetitionPenalty: Float = 1.0f,
    )

    /** Result of one generate() round. */
    class Result(
        val text: String,
        val stopReason: String,
        val promptTokens: Int,
        val completionTokens: Int,
        val prefillMs: Int,
        val decodeMs: Int,
        val reused: Int,
        val computed: Int,
        val prefillWallMs: Int,
        val chunks: Int,
    )

    /** Engine stats snapshot (the keys llm_serve's STATS frame carries). */
    data class Stats(
        val maxKv: Int = 0,
        val kvRows: Int = 0,
        val kvRowBytes: Long = 0,
        val kvTotalBytes: Long = 0,
        val kvUsedBytes: Long = 0,
        val kvKind: String = "",
        val kvLayers: Int = 0,
        val vocab: Int = 0,
        val hasBudget: Boolean = false,
        val deviceHeapBytes: Long = 0,
        val deviceBudgetBytes: Long = 0,
        val deviceUsageBytes: Long = 0,
        val lastReused: Int = 0,
        val lastComputed: Int = 0,
        val deviceName: String = "",
        val visualImages: Int = 0,
        val visualTokens: Int = 0,
        val supportsImages: Boolean = false,
        val artifactBytes: Long = 0,
        val pagedBands: Int = 0,
        val pageCalls: Long = 0,
        val pageBytes: Long = 0,
        val kvFileRows: Int = 0,
        val ring: Boolean = false,
    )

    fun interface Listener {
        fun onDelta(text: String)
    }

    @Synchronized
    fun isLoaded(): Boolean = handle != 0L

    @Synchronized
    fun deviceName(): String = if (handle == 0L) "" else (NativeLlm.nativeDeviceName(handle) ?: "")

    @Synchronized
    fun maxKv(): Int = if (handle == 0L) 0 else NativeLlm.nativeMaxKv(handle)

    @Synchronized
    fun supportsImages(): Boolean = handle != 0L && NativeLlm.nativeSupportsImages(handle)

    /** Read the cached native stats JSON; cheap and non-blocking. */
    fun stats(): Stats? {
        val h = handle
        if (h == 0L) return null
        val json = NativeLlm.nativeStats(h) ?: return null
        if (json.isEmpty()) return null
        return try {
            val o = JSONObject(json)
            Stats(
                maxKv = o.optInt("max_kv"),
                kvRows = o.optInt("kv_rows"),
                kvRowBytes = o.optLong("kv_row_bytes"),
                kvTotalBytes = o.optLong("kv_total_bytes"),
                kvUsedBytes = o.optLong("kv_used_bytes"),
                kvKind = o.optString("kv_kind"),
                kvLayers = o.optInt("kv_layers"),
                vocab = o.optInt("vocab"),
                hasBudget = o.optBoolean("has_budget"),
                deviceHeapBytes = o.optLong("device_heap_bytes"),
                deviceBudgetBytes = o.optLong("device_budget_bytes"),
                deviceUsageBytes = o.optLong("device_usage_bytes"),
                lastReused = o.optInt("last_reused"),
                lastComputed = o.optInt("last_computed"),
                deviceName = o.optString("device_name"),
                visualImages = o.optInt("visual_images"),
                visualTokens = o.optInt("visual_tokens"),
                supportsImages = o.optBoolean("supports_images"),
                artifactBytes = o.optLong("artifact_bytes"),
                pagedBands = o.optInt("paged_bands"),
                pageCalls = o.optLong("page_calls"),
                pageBytes = o.optLong("page_bytes"),
                kvFileRows = o.optInt("kv_file_rows"),
                ring = o.optBoolean("ring"),
            )
        } catch (e: Exception) {
            Log.w(TAG, "stats parse: ${e.message}")
            null
        }
    }

    /** Token count of the rendered chat (without generating). */
    @Synchronized
    fun countTokens(messages: List<ChatMessage>): Int {
        check(handle != 0L) { "engine not loaded" }
        val flat = flatten(messages)
        return NativeLlm.nativeCount(
            handle, flat.roles, flat.kinds, flat.texts, flat.mimes, flat.data,
            flat.starts, flat.counts,
        )
    }

    @Synchronized
    fun reset() {
        if (handle != 0L) NativeLlm.nativeReset(handle)
    }

    fun requestStop() {
        val h = handle
        if (h != 0L) NativeLlm.nativeRequestStop(h)
    }

    /**
     * Generates a reply for the message list. [listener] may be null.
     * Streaming keeps working while the engine is busy because the native
     * callback runs on this (the calling) thread.
     */
    @Synchronized
    fun generate(messages: List<ChatMessage>, params: Params,
                 listener: Listener?): Result {
        check(handle != 0L) { "engine not loaded" }
        val streamed = StringBuilder()
        val stats = IntArray(8)
        val flat = flatten(messages)
        val cb = object : NativeLlm.StreamingCallback {
            override fun onDelta(utf8: ByteArray) {
                val piece = String(utf8, Charsets.UTF_8)
                streamed.append(piece)
                listener?.onDelta(piece)
            }

            override fun shouldStop(): Boolean = false
        }
        val reason = NativeLlm.nativeGenerate(
            handle, flat.roles, flat.kinds, flat.texts, flat.mimes, flat.data,
            flat.starts, flat.counts,
            params.maxNew, params.temperature, params.topK, params.topP,
            params.repetitionPenalty, cb, stats,
        ) ?: "stop"
        return Result(
            text = streamed.toString(),
            stopReason = reason,
            promptTokens = stats[0],
            completionTokens = stats[1],
            prefillMs = stats[2],
            decodeMs = stats[3],
            reused = stats[4],
            computed = stats[5],
            prefillWallMs = stats[6],
            chunks = stats[7],
        )
    }

    @Synchronized
    fun close() {
        if (handle != 0L) {
            NativeLlm.nativeDestroy(handle)
            handle = 0L
        }
    }

    private class Flat(
        val roles: Array<String>,
        val kinds: Array<String>,
        val texts: Array<String>,
        val mimes: Array<String>,
        val data: Array<ByteArray?>,
        val starts: IntArray,
        val counts: IntArray,
    )

    private fun flatten(messages: List<ChatMessage>): Flat {
        val roles = ArrayList<String>(messages.size)
        val kinds = ArrayList<String>()
        val texts = ArrayList<String>()
        val mimes = ArrayList<String>()
        val data = ArrayList<ByteArray?>()
        val starts = IntArray(messages.size)
        val counts = IntArray(messages.size)
        for ((i, m) in messages.withIndex()) {
            roles.add(m.role)
            starts[i] = kinds.size
            val parts = realParts(m)
            for (p in parts) {
                when (p) {
                    is Part.Text -> {
                        kinds.add("text")
                        texts.add(p.text)
                        mimes.add("")
                        data.add(null)
                    }
                    is Part.Image -> {
                        kinds.add("image")
                        texts.add("")
                        mimes.add(p.mime)
                        data.add(p.data)
                    }
                }
            }
            counts[i] = parts.size
        }
        return Flat(
            roles.toTypedArray(), kinds.toTypedArray(), texts.toTypedArray(),
            mimes.toTypedArray(),
            if (data.isEmpty()) emptyArray() else data.toTypedArray(),
            starts, counts,
        )
    }

    /** ServerMessage requires at least one part; an empty user turn becomes "". */
    private fun realParts(m: ChatMessage): List<Part> =
        if (m.parts.isEmpty()) listOf(Part.Text("")) else m.parts

    companion object {
        private const val TAG = "vkop"

        /** True when the companion artifacts exist next to each other. */
        fun artifactsPresent(model: String, embed: String, tokenizer: String): Boolean {
            val m = File(model)
            val e = File(embed)
            val t = File(tokenizer)
            val ok = m.isFile && e.isFile && t.isFile
            if (!ok) {
                Log.w(TAG, "missing artifacts: model=${m.exists()} embed=${e.exists()} tokenizer=${t.exists()}")
            }
            return ok
        }
    }
}
