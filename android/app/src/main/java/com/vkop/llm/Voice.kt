package com.vkop.llm

import android.content.Context
import android.content.Intent
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.util.Log
import java.util.Locale

/**
 * Speech-to-text around the platform SpeechRecognizer, and text-to-speech
 * around Android's TextToSpeech. No model artifacts are required: these use
 * the device's built-in recognizer / TTS engine, so the voice features work
 * next to the local vkop LLM without extra weights.
 *
 * All SpeechRecognizer and TextToSpeech calls are marshalled onto the main
 * thread, which both APIs require.
 */
class SpeechInput(private val app: Context) {
    private val main = Handler(Looper.getMainLooper())
    private var recognizer: SpeechRecognizer? = null
    private var listening = false
    private var lastPartial = ""
    private var onPartial: ((String) -> Unit)? = null
    private var onFinal: ((String) -> Unit)? = null
    private var onError: ((Int, String) -> Unit)? = null

    val available: Boolean
        get() = SpeechRecognizer.isRecognitionAvailable(app)

    /**
     * Starts one recognition session. Callbacks run on the main thread.
     * [onError] receives the SpeechRecognizer error code plus a readable
     * message; ERROR_NO_MATCH / ERROR_SPEECH_TIMEOUT are recoverable.
     */
    fun start(
        onPartial: (String) -> Unit,
        onFinal: (String) -> Unit,
        onError: (Int, String) -> Unit,
    ): Boolean {
        if (!available) {
            main.post { onError(ERROR_UNAVAILABLE, "系统语音识别不可用") }
            return false
        }
        this.onPartial = onPartial
        this.onFinal = onFinal
        this.onError = onError
        onMain { startOnMain() }
        return true
    }

    private fun startOnMain() {
        val rec = recognizer ?: SpeechRecognizer.createSpeechRecognizer(app).also {
            it.setRecognitionListener(listener)
            recognizer = it
        }
        listening = true
        lastPartial = ""
        val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL,
                RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
            putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 1)
            putExtra(RecognizerIntent.EXTRA_LANGUAGE, Locale.getDefault().toLanguageTag())
        }
        try {
            rec.startListening(intent)
        } catch (e: Exception) {
            listening = false
            Log.w(TAG, "startListening: ${e.message}")
            onError?.invoke(ERROR_UNAVAILABLE, "语音识别启动失败: ${e.message}")
        }
    }

    /** Asks the recognizer for its final result (stop listening). */
    fun stop() = onMain {
        if (listening) {
            try {
                recognizer?.stopListening()
            } catch (_: Exception) {
                listening = false
            }
        }
    }

    /** Aborts without delivering a final result. */
    fun cancel() {
        onPartial = null
        onFinal = null
        onError = null
        onMain {
            listening = false
            lastPartial = ""
            try {
                recognizer?.cancel()
            } catch (_: Exception) {
            }
        }
    }

    fun destroy() {
        cancel()
        onMain {
            try {
                recognizer?.destroy()
            } catch (_: Exception) {
            }
            recognizer = null
        }
    }

    private fun onMain(block: () -> Unit) {
        if (Looper.myLooper() == Looper.getMainLooper()) block() else main.post(block)
    }

    private val listener = object : RecognitionListener {
        override fun onReadyForSpeech(params: Bundle?) {}
        override fun onBeginningOfSpeech() {}
        override fun onRmsChanged(rmsdB: Float) {}
        override fun onBufferReceived(buffer: ByteArray?) {}
        override fun onEndOfSpeech() {}
        override fun onEvent(eventType: Int, params: Bundle?) {}

        override fun onPartialResults(partialResults: Bundle?) {
            val text = partialResults
                ?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
                ?.firstOrNull()
                .orEmpty()
            if (text.isNotBlank()) {
                lastPartial = text
                onPartial?.invoke(text)
            }
        }

        override fun onResults(results: Bundle?) {
            listening = false
            val text = results
                ?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
                ?.firstOrNull()
                ?.takeIf { it.isNotBlank() }
                ?: lastPartial
            lastPartial = ""
            onFinal?.invoke(text)
        }

        override fun onError(error: Int) {
            listening = false
            onError?.invoke(error, errorText(error))
        }
    }

    companion object {
        private const val TAG = "vkop"

        // Keep the two recoverable codes available to callers without
        // importing android.speech.SpeechRecognizer everywhere.
        val ERROR_NO_MATCH = SpeechRecognizer.ERROR_NO_MATCH
        val ERROR_SPEECH_TIMEOUT = SpeechRecognizer.ERROR_SPEECH_TIMEOUT

        /** Pseudo-code for "no recognizer on this device". */
        const val ERROR_UNAVAILABLE = -1

        fun errorText(code: Int): String = when (code) {
            ERROR_UNAVAILABLE -> "系统语音识别不可用"
            SpeechRecognizer.ERROR_NO_MATCH -> "没有识别到语音"
            SpeechRecognizer.ERROR_SPEECH_TIMEOUT -> "未检测到语音"
            SpeechRecognizer.ERROR_AUDIO -> "录音错误"
            SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS -> "缺少麦克风权限"
            SpeechRecognizer.ERROR_NETWORK,
            SpeechRecognizer.ERROR_NETWORK_TIMEOUT -> "语音识别网络错误"
            SpeechRecognizer.ERROR_RECOGNIZER_BUSY -> "语音识别器正忙"
            SpeechRecognizer.ERROR_CLIENT -> "语音识别客户端错误"
            SpeechRecognizer.ERROR_SERVER -> "语音识别服务错误"
            else -> "语音识别错误 ($code)"
        }
    }
}

/** Text-to-speech wrapper used by the voice-call loop. */
class TtsSpeaker(private val app: Context) {
    private val main = Handler(Looper.getMainLooper())
    private var tts: TextToSpeech? = null
    private var ready = false
    private var failed = false
    private var pendingText: String? = null
    private var pendingDone: (() -> Unit)? = null
    private var doneCb: (() -> Unit)? = null
    private var utteranceSeq = 0
    /** The utterance [doneCb] belongs to; a callback for any other id is a
     *  flushed predecessor finishing late. */
    private var currentUtterance = ""

    /** Speaks [text], replacing any current utterance, then calls [onDone]. */
    fun speak(text: String, onDone: (() -> Unit)?) {
        if (text.isBlank()) {
            onDone?.invoke()
            return
        }
        onMain { speakOnMain(text, onDone) }
    }

    private fun speakOnMain(text: String, onDone: (() -> Unit)?) {
        if (failed) {
            onDone?.invoke()
            return
        }
        if (ready) {
            utter(text, onDone)
            return
        }
        pendingText = text
        pendingDone = onDone
        ensureInit()
    }

    private fun ensureInit() {
        if (tts != null) return
        failed = false
        tts = TextToSpeech(app) { status ->
            main.post {
                if (status != TextToSpeech.SUCCESS) {
                    failed = true
                    val t = tts
                    tts = null
                    try {
                        t?.shutdown()
                    } catch (_: Exception) {
                    }
                    val cb = pendingDone
                    pendingText = null
                    pendingDone = null
                    cb?.invoke()
                    return@post
                }
                val t = tts ?: return@post
                // Prefer Chinese speech; fall back to the system default.
                val languages = listOf(Locale.CHINA, Locale.getDefault(), Locale.US)
                for (lang in languages) {
                    val res = t.isLanguageAvailable(lang)
                    if (res >= TextToSpeech.LANG_AVAILABLE) {
                        t.language = lang
                        break
                    }
                }
                t.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
                    override fun onStart(utteranceId: String?) {}
                    // The id matters: QUEUE_FLUSH cancels the previous
                    // utterance, whose onDone/onError arrives late and would
                    // otherwise finish the NEW one early (start listening while
                    // TTS is still speaking) and swallow its real completion.
                    override fun onDone(utteranceId: String?) {
                        main.post { finishUtterance(utteranceId) }
                    }

                    @Deprecated("Deprecated in Java")
                    override fun onError(utteranceId: String?) {
                        main.post { finishUtterance(utteranceId) }
                    }

                    override fun onError(utteranceId: String?, errorCode: Int) {
                        main.post { finishUtterance(utteranceId) }
                    }
                })
                ready = true
                val text = pendingText
                val done = pendingDone
                pendingText = null
                pendingDone = null
                if (text != null) utter(text, done)
            }
        }
    }

    private fun utter(text: String, onDone: (() -> Unit)?) {
        val t = tts
        if (t == null) {
            onDone?.invoke()
            return
        }
        doneCb = onDone
        val id = "vkop-tts-${++utteranceSeq}"
        currentUtterance = id
        val res = t.speak(text, TextToSpeech.QUEUE_FLUSH, null, id)
        if (res != TextToSpeech.SUCCESS) finishUtterance(id)
    }

    /** [utteranceId] null = "the utterance we just started failed to start";
     *  a non-null id that is not the current one is a flushed predecessor's
     *  late callback and is ignored. */
    private fun finishUtterance(utteranceId: String? = null) {
        if (utteranceId != null && utteranceId != currentUtterance) return
        currentUtterance = ""
        val cb = doneCb
        doneCb = null
        cb?.invoke()
    }

    fun stop() {
        onMain {
            doneCb = null
            currentUtterance = ""
            pendingText = null
            pendingDone = null
            try {
                tts?.stop()
            } catch (_: Exception) {
            }
        }
    }

    fun shutdown() {
        onMain {
            doneCb = null
            currentUtterance = ""
            pendingText = null
            pendingDone = null
            ready = false
            try {
                tts?.stop()
                tts?.shutdown()
            } catch (_: Exception) {
            }
            tts = null
        }
    }

    private fun onMain(block: () -> Unit) {
        if (Looper.myLooper() == Looper.getMainLooper()) block() else main.post(block)
    }
}

/** Strip Markdown syntax so TTS does not read asterisks, hashes or URLs. */
fun speakable(text: String): String {
    var t = text
    t = Regex("```[\\s\\S]*?```").replace(t, "（代码块）")
    t = Regex("!?\\[([^\\]]*)\\]\\([^)]*\\)").replace(t, "$1")
    t = Regex("`([^`]*)`").replace(t, "$1")
    t = Regex("(?m)^\\s{0,3}(#{1,6}|>|[-*+]|\\d+\\.)\\s+").replace(t, "")
    t = t.replace("**", "").replace("__", "").replace("~~", "").replace("*", "")
    t = Regex("\\n{3,}").replace(t, "\n\n")
    return t.trim()
}
