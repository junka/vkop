package com.vkop.llm

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

@Composable
fun SettingsScreen(state: AppState, colors: VkopColors) {
    val scroll = rememberScrollState()
    var advanced by remember { mutableStateOf(false) }
    Column(Modifier.fillMaxSize().background(colors.surface0).verticalScroll(scroll).padding(14.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp)) {
        Text("模型与制品", fontSize = 14.sp, fontWeight = FontWeight.SemiBold, color = colors.textPrimary)
        PathField(state.modelPath, colors) { state.modelPath = it; state.persistence() }
        PathField(state.embedPath, colors) { state.embedPath = it; state.persistence() }
        PathField(state.tokPath, colors) { state.tokPath = it; state.persistence() }
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text("启用视觉塔（visual.vkopbin）", fontSize = 12.5.sp, color = colors.textSecondary,
                modifier = Modifier.weight(1f))
            Switch(checked = state.useVisual, onCheckedChange = { state.useVisual = it; state.persistence() })
        }
        if (state.useVisual) {
            PathField(state.visualPath, colors) { state.visualPath = it; state.persistence() }
        }
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Button(onClick = { state.loadModel() }, enabled = !state.loading,
                colors = ButtonDefaults.buttonColors(containerColor = colors.primary)) {
                Text(if (state.loading) "加载中…" else "加载模型")
            }
            OutlinedButton(onClick = { state.unloadEngine() }, enabled = state.engine != null) {
                Text("卸载", color = colors.textSecondary)
            }
        }
        Text(state.engineStatus, fontSize = 12.sp, color = colors.textMuted)
        Text("模型目录: ${state.modelsDir.absolutePath}", fontSize = 11.sp, color = colors.textMuted)

        Spacer(Modifier.height(6.dp))
        // Engine tuning and the local HTTP endpoint are developer/debug knobs:
        // the app's own UI talks to the engine directly, so keep them folded
        // away unless someone explicitly opens the advanced section.
        Row(Modifier.fillMaxWidth().clickable { advanced = !advanced },
            verticalAlignment = Alignment.CenterVertically) {
            Text(if (advanced) "▾ " else "▸ ", fontSize = 12.sp, color = colors.textMuted)
            Text("高级设置（调试）", fontSize = 13.sp, fontWeight = FontWeight.SemiBold,
                color = colors.textSecondary)
        }
        if (!advanced) return@Column

        Text("引擎参数", fontSize = 14.sp, fontWeight = FontWeight.SemiBold, color = colors.textPrimary)
        Row(Modifier.horizontalScroll(rememberScrollState()),
            verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            Text("max_kv", fontSize = 12.sp, color = colors.textSecondary)
            SmallField(state.maxKvText, { state.maxKvText = it; state.persistence() },
                Modifier.width(110.dp), colors, placeholder = "auto")
            Text("kv_kind", fontSize = 12.sp, color = colors.textSecondary)
            SmallField(state.kvKind, { state.kvKind = it; state.persistence() },
                Modifier.width(90.dp), colors)
            Text("prefill_chunk", fontSize = 12.sp, color = colors.textSecondary)
            SmallField(state.prefillChunk.toString(),
                { state.prefillChunk = it.toIntOrNull() ?: state.prefillChunk; state.persistence() },
                Modifier.width(80.dp), colors)
            Text("max_output", fontSize = 12.sp, color = colors.textSecondary)
            SmallField(state.maxOutputText,
                {
                    if (it.all { c -> c.isDigit() } && it.length <= 7) {
                        state.maxOutputText = it
                        state.persistence()
                    }
                },
                Modifier.width(90.dp), colors, placeholder = "1024")
        }
        Text("max_kv / kv_kind / prefill_chunk 修改后需重新加载模型生效；" +
            "max_output（同桌面 --max-output）下一轮对话生效，本地 HTTP 服务需重启，" +
            "对话页只读显示。", fontSize = 11.5.sp, color = colors.textMuted)
        if (state.maxKv > 0 && state.maxOutputCap >= state.maxKv) {
            Text("max_output ≥ 上下文窗口 ${state.maxKv}（输入上限为 0），请调小 max_output 或调大 max_kv。",
                fontSize = 11.5.sp, color = colors.critical)
        }

        Spacer(Modifier.height(6.dp))
        Text("本地 HTTP 推理服务", fontSize = 14.sp, fontWeight = FontWeight.SemiBold, color = colors.textPrimary)
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            Text("host", fontSize = 12.sp, color = colors.textSecondary)
            SmallField(state.serveHost, { state.serveHost = it },
                Modifier.weight(1f), colors)
            Text("port", fontSize = 12.sp, color = colors.textSecondary)
            SmallField(state.servePort, { state.servePort = it },
                Modifier.width(80.dp), colors)
        }
        Row(verticalAlignment = Alignment.CenterVertically) {
            Button(onClick = { state.toggleServe() }, enabled = state.engine != null,
                colors = ButtonDefaults.buttonColors(containerColor = colors.primary)) {
                Text(if (state.serveRunning) "停止服务" else "启动服务")
            }
            Text("  ${state.serveStatus}", fontSize = 12.sp, color = colors.textMuted)
        }
        Text("接口: POST /v1/chat/completions (SSE), GET /v1/models, GET /health",
            fontSize = 11.5.sp, color = colors.textMuted)
    }
}

@Composable
private fun PathField(value: String, colors: VkopColors, onChange: (String) -> Unit) {
    OutlinedTextField(
        value = value, onValueChange = onChange, singleLine = true,
        modifier = Modifier.fillMaxWidth().height(52.dp),
        textStyle = fieldTextStyle(colors),
        colors = fieldColors(colors),
    )
}

/** Compact numeric/short text input: explicit 12sp text so Material3's
 *  default 16sp body style does not outgrow the box. */
@Composable
private fun SmallField(
    value: String,
    onChange: (String) -> Unit,
    modifier: Modifier,
    colors: VkopColors,
    placeholder: String = "",
) {
    OutlinedTextField(
        value = value, onValueChange = onChange, singleLine = true,
        modifier = modifier.height(52.dp),
        textStyle = fieldTextStyle(colors),
        placeholder = if (placeholder.isEmpty()) null else {
            { Text(placeholder, fontSize = 12.sp, color = colors.textMuted) }
        },
        colors = fieldColors(colors),
    )
}

private fun fieldTextStyle(colors: VkopColors) =
    androidx.compose.ui.text.TextStyle(fontSize = 12.sp, color = colors.textPrimary)

@Composable
private fun fieldColors(colors: VkopColors) = androidx.compose.material3.OutlinedTextFieldDefaults.colors(
    focusedBorderColor = colors.primary, unfocusedBorderColor = colors.border,
    focusedContainerColor = colors.surface2, unfocusedContainerColor = colors.surface2,
    cursorColor = colors.primary,
)
