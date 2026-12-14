package ai.radin.app

import android.app.Activity
import android.os.Bundle
import android.graphics.Color
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.*
import org.json.JSONArray
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL
import kotlin.concurrent.thread

class MainActivity : Activity() {
    private lateinit var messages: LinearLayout
    private lateinit var input: EditText
    private lateinit var status: TextView
    private lateinit var chatScroll: ScrollView
    private lateinit var sendButton: Button
    private var isSending = false
    private val history = JSONArray()
    private var apiBase = "https://radin-ai-api-aebt.onrender.com"
    private lateinit var serverInput: EditText

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.statusBarColor = Color.rgb(12, 18, 30)
        window.navigationBarColor = Color.rgb(12, 18, 30)
        apiBase = getSharedPreferences("radin", MODE_PRIVATE).getString("api_base", "") ?: ""
        buildUi()
        if (apiBase.isNotBlank()) checkHealth()
    }

    private fun buildUi() {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(20, 24, 20, 12)
            setBackgroundColor(Color.rgb(12, 18, 30))
        }
        val title = TextView(this).apply {
            text = "RADIN AI"
            textSize = 26f
            setTextColor(Color.WHITE)
            gravity = Gravity.CENTER_VERTICAL
        }
        serverInput = EditText(this).apply {
            hint = "Server URL (https://…)"
            setTextColor(Color.WHITE)
            setHintTextColor(Color.GRAY)
            setSingleLine(true)
            setText(apiBase)
            setBackgroundColor(Color.rgb(29, 39, 57))
        }
        val connect = Button(this).apply {
            text = "CONNECT"
            setOnClickListener {
                val candidate = serverInput.text.toString().trim().trimEnd('/')
                if (!candidate.startsWith("https://")) {
                    status.text = "Enter a secure HTTPS server URL"
                } else {
                    apiBase = candidate
                    getSharedPreferences("radin", MODE_PRIVATE).edit().putString("api_base", apiBase).apply()
                    checkHealth()
                }
            }
        }
        status = TextView(this).apply {
            text = "Connecting to RADIN server…"
            textSize = 12f
            setTextColor(Color.rgb(150, 190, 170))
            setPadding(0, 4, 0, 12)
        }
        messages = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        chatScroll = ScrollView(this).apply {
            addView(messages)
            isFillViewport = true
        }
        input = EditText(this).apply {
            hint = "Message RADIN…"
            setTextColor(Color.WHITE)
            setHintTextColor(Color.GRAY)
            setSingleLine(false)
            maxLines = 4
            setBackgroundColor(Color.rgb(29, 39, 57))
        }
        sendButton = Button(this).apply {
            text = "SEND"
            setOnClickListener { sendMessage() }
        }
        val composer = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            addView(input, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
            addView(sendButton)
        }
        root.addView(title)
        root.addView(serverInput)
        root.addView(connect)
        root.addView(status)
        root.addView(chatScroll, LinearLayout.LayoutParams(-1, 0, 1f))
        root.addView(composer)
        setContentView(root)
        addBubble("RADIN", "Welcome. Enter the HTTPS server URL and connect to begin.")
    }

    private fun addBubble(who: String, text: String) {
        val bubble = TextView(this).apply {
            this.text = "$who\n$text"
            textSize = 15f
            setTextColor(Color.WHITE)
            setPadding(14, 12, 14, 12)
            setBackgroundColor(if (who == "YOU") Color.rgb(38, 67, 94) else Color.rgb(29, 39, 57))
        }
        val params = LinearLayout.LayoutParams(-1, -2)
        params.setMargins(0, 6, 0, 6)
        messages.addView(bubble, params)
        chatScroll.post { chatScroll.fullScroll(View.FOCUS_DOWN) }
    }

    private fun checkHealth() {
        if (apiBase.isBlank()) {
            status.text = "Set your hosted server URL to connect"
            return
        }
        thread {
            try {
                val connection = URL("$apiBase/health").openConnection() as HttpURLConnection
                connection.connectTimeout = 8000
                connection.readTimeout = 8000
                val body = connection.inputStream.bufferedReader().use { it.readText() }
                val ready = JSONObject(body).optBoolean("model_loaded", false)
                runOnUiThread {
                    status.text = if (ready) "Server connected · model ready" else "Server connected · model setup required"
                }
                connection.disconnect()
            } catch (_: Exception) {
                runOnUiThread { status.text = "Server not reachable yet" }
            }
        }
    }

    private fun sendMessage() {
        if (apiBase.isBlank()) {
            status.text = "Connect to an HTTPS server before sending"
            return
        }
        if (isSending) return
        val message = input.text.toString().trim()
        if (message.isEmpty()) return
        isSending = true
        sendButton.isEnabled = false
        input.setText("")
        addBubble("YOU", message)
        addBubble("RADIN", "Thinking…")
        val placeholderIndex = messages.childCount - 1
        thread {
            try {
                val payload = JSONObject().put("message", message).put("history", history)
                    .put("max_new_tokens", 160).put("temperature", 0.7)
                val connection = (URL("$apiBase/chat").openConnection() as HttpURLConnection).apply {
                    requestMethod = "POST"
                    connectTimeout = 15000
                    readTimeout = 90000
                    doOutput = true
                    setRequestProperty("Content-Type", "application/json")
                }
                connection.outputStream.use { it.write(payload.toString().toByteArray(Charsets.UTF_8)) }
                val code = connection.responseCode
                val stream = if (code in 200..299) connection.inputStream else connection.errorStream
                val body = stream.bufferedReader().use { it.readText() }
                if (code !in 200..299) throw IllegalStateException(JSONObject(body).optString("detail", "Server error ($code)"))
                val reply = JSONObject(body).optString("reply")
                history.put(JSONObject().put("user", message).put("assistant", reply))
                while (history.length() > 12) history.remove(0)
                runOnUiThread {
                    if (placeholderIndex in 0 until messages.childCount) messages.removeViewAt(placeholderIndex)
                    addBubble("RADIN", reply.ifBlank { "(No text generated)" })
                    isSending = false
                    sendButton.isEnabled = true
                }
                connection.disconnect()
            } catch (e: Exception) {
                runOnUiThread {
                    if (placeholderIndex in 0 until messages.childCount) messages.removeViewAt(placeholderIndex)
                    addBubble("SYSTEM", e.message ?: "Connection failed")
                    isSending = false
                    sendButton.isEnabled = true
                }
            }
        }
    }
}
