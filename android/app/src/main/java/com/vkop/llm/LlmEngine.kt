package com.vkop.llm

import android.util.Log
import java.io.File
import java.nio.charset.StandardCharsets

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
) {
    private var handle: Long = NativeLlm.nativeCreate(
        modelPath, embedPath, tokenizerPath,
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

    /** Token count of the rendered chat (without generating). */
    @Synchronized
    fun countTokens(roles: Array<String>, texts: Array<String>): Int {
        check(handle != 0L) { "engine not loaded" }
        return NativeLlm.nativeCount(handle, roles, texts)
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
     * Generates a reply for the role/text message list. [listener] may be null.
     * Streaming keeps working while the engine is busy because the native
     * callback runs on this (the calling) thread.
     */
    @Synchronized
    fun generate(roles: Array<String>, texts: Array<String>, params: Params,
                 listener: Listener?): Result {
        check(handle != 0L) { "engine not loaded" }
        val streamed = StringBuilder()
        val stats = IntArray(4)
        val cb = object : NativeLlm.StreamingCallback {
            override fun onDelta(utf8: ByteArray) {
                val piece = String(utf8, StandardCharsets.UTF_8)
                streamed.append(piece)
                listener?.onDelta(piece)
            }

            override fun shouldStop(): Boolean = false
        }
        val reason = NativeLlm.nativeGenerate(
            handle, roles, texts,
            params.maxNew, params.temperature, params.topK, params.topP,
            params.repetitionPenalty, cb, stats,
        ) ?: "stop"
        return Result(streamed.toString(), reason, stats[0], stats[1], stats[2], stats[3])
    }

    @Synchronized
    fun close() {
        if (handle != 0L) {
            NativeLlm.nativeDestroy(handle)
            handle = 0L
        }
    }

    companion object {
        /** True when the companion artifacts exist next to each other. */
        fun artifactsPresent(model: String, embed: String, tokenizer: String): Boolean {
            val m = File(model)
            val e = File(embed)
            val t = File(tokenizer)
            val ok = m.isFile && e.isFile && t.isFile
            if (!ok) {
                Log.w("vkop", "missing artifacts: model=${m.exists()} embed=${e.exists()} tokenizer=${t.exists()}")
            }
            return ok
        }
    }
}
