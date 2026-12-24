package com.vkop.llm

/**
 * JNI surface for the vkop LLM engine. One native method per exported symbol in
 * `app/src/main/cpp/vkop_jni.cpp`; the two must stay in sync.
 *
 * Messages are passed in a flat part layout so images ride through the same
 * JNI call as text: message i owns parts [partStarts[i], partStarts[i] +
 * partCounts[i]). Each part has a kind ("text" | "image"), its text or mime,
 * and for image parts the encoded PNG/JPEG bytes (null otherwise).
 *
 * Kotlin `object` + `@JvmStatic` keeps the JVM class and symbol names identical
 * to the previous Java version (`Java_com_vkop_llm_NativeLlm_nativeXxx`).
 */
object NativeLlm {
    init {
        System.loadLibrary("vkop_jni")
    }

    /** A token-text callback the native side invokes between decode steps. */
    interface StreamingCallback {
        /** Exact UTF-8 bytes of the incremental text; may split a codepoint. */
        fun onDelta(utf8: ByteArray)

        /** Polled between decode steps; true ends generation early. */
        fun shouldStop(): Boolean
    }

    @JvmStatic
    external fun nativeCreate(
        model: String, embed: String, tokenizer: String, visual: String,
        maxKv: Int, prefillChunk: Int, contextLength: Int,
        kvBudgetMb: Double, kvKind: String,
        kvWarm: String, kvDump: String,
        repetitionPenalty: Float, seed: Int, sampleTopK: Int,
    ): Long

    @JvmStatic
    external fun nativeDestroy(handle: Long)

    @JvmStatic
    external fun nativeDeviceName(handle: Long): String?

    @JvmStatic
    external fun nativeMaxKv(handle: Long): Int

    /** Whether a visual tower path was configured and the model can take images. */
    @JvmStatic
    external fun nativeSupportsImages(handle: Long): Boolean

    /**
     * The engine's JSON stats snapshot (same fields as llm_serve's STATS
     * frame: KV rows/bytes, device heap budget, paging, last reused/computed,
     * vocab, device name, visual counters). Served from a cache sampled after
     * each round so it never blocks behind a generation.
     */
    @JvmStatic
    external fun nativeStats(handle: Long): String?

    @JvmStatic
    external fun nativeCount(
        handle: Long, roles: Array<String>,
        partKinds: Array<String>, partTexts: Array<String>,
        partMimes: Array<String>, partData: Array<ByteArray?>,
        partStarts: IntArray, partCounts: IntArray,
    ): Int

    /**
     * Runs one chat round. Returns the stop reason ("stop" / "length").
     * [statsOut] (optional, length >= 8) receives
     * [promptTokens, completionTokens, prefillMs, decodeMs, reused, computed,
     *  prefillWallMs, prefillChunks].
     */
    @JvmStatic
    external fun nativeGenerate(
        handle: Long, roles: Array<String>,
        partKinds: Array<String>, partTexts: Array<String>,
        partMimes: Array<String>, partData: Array<ByteArray?>,
        partStarts: IntArray, partCounts: IntArray,
        maxNew: Int, temperature: Float, topK: Int,
        topP: Float, repetitionPenalty: Float,
        callback: StreamingCallback?, statsOut: IntArray?,
    ): String?

    @JvmStatic
    external fun nativeRequestStop(handle: Long)

    @JvmStatic
    external fun nativeReset(handle: Long)
}
