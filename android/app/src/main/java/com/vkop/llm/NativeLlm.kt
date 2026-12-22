package com.vkop.llm

/**
 * JNI surface for the vkop LLM engine. One native method per exported symbol in
 * `app/src/main/cpp/vkop_jni.cpp`; the two must stay in sync.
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
        model: String, embed: String, tokenizer: String,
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

    @JvmStatic
    external fun nativeCount(handle: Long, roles: Array<String>, texts: Array<String>): Int

    /**
     * Runs one chat round. Returns the stop reason ("stop" / "length").
     * [statsOut] (optional, length >= 4) receives
     * [promptTokens, completionTokens, prefillMs, decodeMs].
     */
    @JvmStatic
    external fun nativeGenerate(
        handle: Long, roles: Array<String>, texts: Array<String>,
        maxNew: Int, temperature: Float, topK: Int,
        topP: Float, repetitionPenalty: Float,
        callback: StreamingCallback?, statsOut: IntArray?,
    ): String?

    @JvmStatic
    external fun nativeRequestStop(handle: Long)

    @JvmStatic
    external fun nativeReset(handle: Long)
}
