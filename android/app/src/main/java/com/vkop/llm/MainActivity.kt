package com.vkop.llm

import android.app.Activity
import android.graphics.Typeface
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.text.InputType
import android.util.Log
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import java.io.File
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/**
 * Minimal chat front end for the vkop LLM engine plus a local OpenAI-style
 * HTTP inference server (HttpServer). Model artifacts are read from the app's
 * external files dir by default (adb push target); paths are editable.
 */
class MainActivity : Activity() {
    private val main = Handler(Looper.getMainLooper())
    private val worker: ExecutorService = Executors.newSingleThreadExecutor()

    private lateinit var modelPath: EditText
    private lateinit var embedPath: EditText
    private lateinit var tokPath: EditText
    private lateinit var hostEdit: EditText
    private lateinit var portEdit: EditText
    private lateinit var input: EditText
    private lateinit var status: TextView
    private lateinit var serverStatus: TextView
    private lateinit var chatView: TextView
    private lateinit var loadButton: Button
    private lateinit var sendButton: Button
    private lateinit var stopButton: Button

    private var engine: LlmEngine? = null
    private var http: HttpServer? = null
    private val history = ArrayList<Array<String>>() // {role, text}
    private val chatText = StringBuilder()
    @Volatile
    private var generating = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val prefs = getSharedPreferences(PREFS, MODE_PRIVATE)
        val dir = getExternalFilesDir(null)
        val models = File(dir, "models")
        models.mkdirs()

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(12), dp(12), dp(12), dp(12))
            fitsSystemWindows = true
        }

        status = TextView(this).apply {
            text = "vkop LLM — load model artifacts"
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
        }
        root.addView(status, matchWrap())

        modelPath = pathField(prefs, "model", File(models, "llm.vkopbin").absolutePath)
        root.addView(labeled("llm.vkopbin", modelPath))
        embedPath = pathField(prefs, "embed", File(models, "embed_tokens.bin").absolutePath)
        root.addView(labeled("embed_tokens.bin", embedPath))
        tokPath = pathField(prefs, "tokenizer", File(models, "qwen3_vl.bin").absolutePath)
        root.addView(labeled("tokenizer.bin", tokPath))

        val loadRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        loadButton = Button(this).apply {
            text = "Load model"
            setOnClickListener { loadModel() }
        }
        loadRow.addView(loadButton)
        loadRow.addView(Button(this).apply {
            text = "Reset chat"
            setOnClickListener { resetChat() }
        })
        root.addView(loadRow)

        hostEdit = smallField(prefs, "host", "127.0.0.1")
        portEdit = smallField(prefs, "port", "8080").apply {
            inputType = InputType.TYPE_CLASS_NUMBER
        }
        val serverRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        serverRow.addView(textView("HTTP serve host:"))
        serverRow.addView(hostEdit, weightWrap())
        serverRow.addView(textView("port:"))
        serverRow.addView(portEdit, weightWrap())
        val startServer = Button(this).apply {
            text = "Start serve"
            setOnClickListener { toggleServer(this) }
        }
        serverRow.addView(startServer)
        root.addView(serverRow)

        serverStatus = textView("server: stopped").apply {
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
        }
        root.addView(serverStatus)

        val scroll = ScrollView(this)
        chatView = TextView(this).apply {
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f)
            setTextIsSelectable(true)
            typeface = Typeface.MONOSPACE
        }
        scroll.addView(chatView)
        root.addView(scroll, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f))

        val inputRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        input = EditText(this).apply {
            hint = "Type a message…"
            maxLines = 4
        }
        inputRow.addView(input, weightWrap())
        sendButton = Button(this).apply {
            text = "Send"
            isEnabled = false
            setOnClickListener { sendMessage() }
        }
        inputRow.addView(sendButton)
        stopButton = Button(this).apply {
            text = "Stop"
            isEnabled = false
            setOnClickListener { engine?.requestStop() }
        }
        inputRow.addView(stopButton)
        root.addView(inputRow)

        setContentView(root)
        updateChat()
    }

    private fun toggleServer(button: Button) {
        if (http != null) {
            http?.stop()
            http = null
            button.text = "Start serve"
            serverStatus.text = "server: stopped"
            return
        }
        val eng = engine
        if (eng == null || !eng.isLoaded()) {
            toast("Load the model first")
            return
        }
        val host = hostEdit.text.toString().trim()
        val port = portEdit.text.toString().trim().toIntOrNull()
        if (port == null) {
            toast("invalid port")
            return
        }
        getSharedPreferences(PREFS, MODE_PRIVATE).edit()
            .putString("host", host).putString("port", port.toString()).apply()
        try {
            val srv = HttpServer(eng, host, port)
            srv.start()
            http = srv
            button.text = "Stop serve"
            serverStatus.text = "server: http://$host:$port  (/v1/chat/completions, /v1/models, /health)"
        } catch (e: Exception) {
            http = null
            serverStatus.text = "server failed: ${e.message}"
            toast("server failed: ${e.message}")
        }
    }

    private fun loadModel() {
        val m = modelPath.text.toString().trim()
        val e = embedPath.text.toString().trim()
        val t = tokPath.text.toString().trim()
        getSharedPreferences(PREFS, MODE_PRIVATE).edit()
            .putString("model", m).putString("embed", e).putString("tokenizer", t).apply()
        if (!LlmEngine.artifactsPresent(m, e, t)) {
            toast("Artifacts missing — see android/README.md for adb push paths")
            return
        }
        engine?.let {
            http?.stop()
            http = null
            serverStatus.text = "server: stopped"
            it.close()
        }
        engine = null
        loadButton.isEnabled = false
        status.text = "loading model… (this can take a while)"
        worker.execute {
            try {
                val eng = LlmEngine(
                    m, e, t,
                    /*maxKv=*/0, /*prefillChunk=*/512, /*contextLength=*/0,
                    /*kvBudgetMb=*/0.0,
                    /*kvKind=*/"auto", /*kvWarm=*/"", /*kvDump=*/"",
                    /*repetitionPenalty=*/1.0f, /*seed=*/0, /*sampleTopK=*/64,
                )
                val dev = eng.deviceName()
                val kv = eng.maxKv()
                main.post {
                    engine = eng
                    loadButton.isEnabled = true
                    sendButton.isEnabled = true
                    status.text = "loaded — GPU: $dev, KV window $kv tokens"
                }
            } catch (ex: Throwable) {
                Log.e(TAG, "load failed", ex)
                main.post {
                    loadButton.isEnabled = true
                    status.text = "load failed: ${ex.message}"
                    toast("load failed: ${ex.message}")
                }
            }
        }
    }

    private fun resetChat() {
        history.clear()
        chatText.setLength(0)
        updateChat()
        val eng = engine ?: return
        worker.execute {
            try {
                eng.reset()
            } catch (e: Exception) {
                Log.w(TAG, "reset: ${e.message}")
            }
        }
    }

    private fun sendMessage() {
        val eng = engine ?: return
        if (generating) return
        val text = input.text.toString().trim()
        if (text.isEmpty()) return
        input.setText("")
        history.add(arrayOf("user", text))
        chatText.append("User: ").append(text).append("\n\nAssistant: ")
        updateChat()

        generating = true
        sendButton.isEnabled = false
        stopButton.isEnabled = true
        val histSnapshot = ArrayList(history)
        val roles = Array(histSnapshot.size) { histSnapshot[it][0] }
        val texts = Array(histSnapshot.size) { histSnapshot[it][1] }
        worker.execute {
            try {
                val r = eng.generate(roles, texts,
                    LlmEngine.Params(512, 0.7f, 0, 0.95f, 1.0f)
                ) { delta ->
                    main.post {
                        chatText.append(delta)
                        updateChat()
                    }
                }
                main.post {
                    history.add(arrayOf("assistant", r.text))
                    chatText.append(String.format(Locale.ROOT,
                        "\n\n[prefill %d tok %dms, decode %d tok %dms, %s]\n\n",
                        r.promptTokens, r.prefillMs, r.completionTokens,
                        r.decodeMs, r.stopReason))
                    updateChat()
                }
            } catch (ex: Throwable) {
                Log.e(TAG, "generate failed", ex)
                main.post {
                    chatText.append("\n[error: ").append(ex.message).append("]\n\n")
                    updateChat()
                    toast("generation failed: ${ex.message}")
                }
            } finally {
                main.post {
                    generating = false
                    sendButton.isEnabled = engine != null
                    stopButton.isEnabled = false
                }
            }
        }
    }

    private fun updateChat() {
        chatView.text = chatText.toString()
    }

    override fun onDestroy() {
        http?.stop()
        http = null
        val eng = engine
        engine = null
        if (eng != null) {
            worker.execute {
                try {
                    eng.close()
                } catch (_: Exception) {
                }
            }
        }
        worker.shutdown()
        super.onDestroy()
    }

    // ---- small view helpers ----
    private fun dp(v: Int): Int =
        (v * resources.displayMetrics.density + 0.5f).toInt()

    private fun pathField(prefs: android.content.SharedPreferences, key: String, def: String): EditText =
        EditText(this).apply {
            setSingleLine(true)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            setText(prefs.getString(key, def))
        }

    private fun smallField(prefs: android.content.SharedPreferences, key: String, def: String): EditText =
        EditText(this).apply {
            setSingleLine(true)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            setText(prefs.getString(key, def))
        }

    private fun textView(s: String): TextView = TextView(this).apply {
        text = s
        setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
    }

    private fun labeled(label: String, field: View): View {
        val col = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        col.addView(textView(label))
        col.addView(field, matchWrap())
        return col
    }

    private fun matchWrap(): LinearLayout.LayoutParams =
        LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)

    private fun weightWrap(): LinearLayout.LayoutParams =
        LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)

    private fun toast(s: String) {
        Toast.makeText(this, s, Toast.LENGTH_LONG).show()
    }

    companion object {
        private const val TAG = "vkop"
        private const val PREFS = "vkop_llm"
    }
}
