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
        // User-facing intent controls. The raw numbers (max_kv minus
        // max_output, KV bytes, memory headroom) are coupled and impossible to
        // fill in blind, so the user picks a window size and a reply cap and
        // the readout below shows what the engine actually allocated.
        Text("上下文与回复", fontSize = 14.sp, fontWeight = FontWeight.SemiBold, color = colors.textPrimary)
        PresetRow(
            label = "上下文长度",
            options = listOf("自动" to "0", "4K" to "4096", "8K" to "8192", "16K" to "16384"),
            current = state.maxKvText.trim(),
            colors = colors,
        ) { state.maxKvText = it; state.persistence() }
        PresetRow(
            label = "最大回复长度",
            options = listOf("512" to "512", "1024" to "1024", "2048" to "2048"),
            current = state.maxOutputText.trim(),
            colors = colors,
        ) { state.maxOutputText = it; state.persistence() }
        run {
            val st = state.stats
            val parts = ArrayList<String>()
            parts += if (state.maxKv > 0)
                "当前窗口 ${state.maxKv} tok · 可用输入 ${state.inputLimit} tok"
            else "尚未加载（自动在加载时按显存计算）"
            parts += "KV " + (st?.kvKind?.takeIf { it.isNotEmpty() } ?: "未知")
            val kvBytes = st?.kvTotalBytes ?: 0L
            if (kvBytes > 0) parts += "占用 " + fmtBytes(kvBytes)
            if (st != null && st.hasBudget && st.deviceBudgetBytes > st.deviceUsageBytes)
                parts += "设备余量 " + fmtBytes(st.deviceBudgetBytes - st.deviceUsageBytes)
            Text(parts.joinToString(" · "), fontSize = 11.5.sp, color = colors.textMuted)
        }
        Text("自动 = 按显存余量分配 KV（fp8 KV / int4 权重会换到更大的窗口）；" +
            "改动上下文长度需重新加载模型生效。", fontSize = 11.sp, color = colors.textMuted)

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
            // Read-only: KV precision is a property of the exported artifact
            // (--kv-kind only validates it against the artifact, it cannot
            // switch fp16 to fp8), so show what the engine actually loaded.
            Text(state.stats?.kvKind?.takeIf { it.isNotEmpty() } ?: "由制品决定",
                fontSize = 12.sp, color = colors.textMuted,
                modifier = Modifier.padding(horizontal = 4.dp))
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
        Text("max_kv / prefill_chunk 修改后需重新加载模型生效（kv_kind 由制品决定，只读）；" +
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

/** A label plus mutually exclusive preset chips. Each chip writes the raw
 *  option text the engine takes ("0" means auto), so the presets and the
 *  advanced fields edit the same state. */
@Composable
private fun PresetRow(
    label: String,
    options: List<Pair<String, String>>,
    current: String,
    colors: VkopColors,
    onPick: (String) -> Unit,
) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Text(label, fontSize = 12.5.sp, color = colors.textSecondary,
            modifier = Modifier.width(84.dp))
        Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            for ((text, value) in options) {
                val selected = current == value
                Text(
                    text, fontSize = 12.sp,
                    color = if (selected) colors.primary else colors.textSecondary,
                    modifier = Modifier
                        .clip(RoundedCornerShape(8.dp))
                        .background(if (selected) colors.surface2 else colors.surface0)
                        .border(1.dp,
                            if (selected) colors.primary else colors.border,
                            RoundedCornerShape(8.dp))
                        .clickable { onPick(value) }
                        .padding(horizontal = 10.dp, vertical = 5.dp),
                )
            }
        }
    }
}

private fun fmtBytes(b: Long): String {
    if (b <= 0) return "0"
    val mib = b / 1048576.0
    return if (mib >= 1024) String.format(java.util.Locale.US, "%.2f GiB", mib / 1024)
    else String.format(java.util.Locale.US, "%.0f MiB", mib)
}
