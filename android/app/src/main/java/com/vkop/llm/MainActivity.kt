package com.vkop.llm

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBars
import androidx.compose.foundation.layout.systemBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

/**
 * vkop LLM — full UI parity with the desktop web UI (llm/server/web_ui.html):
 * tabs for 对话 / 状态 dashboard / 设置, streaming chat with thinking, markdown,
 * tool calls, image attachments, live KV/memory/prefix metrics and the local
 * OpenAI-compatible HTTP server.
 */
class MainActivity : ComponentActivity() {
    private lateinit var state: AppState

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        state = AppState(this)
        setContent {
            val colors = VkopTheme.colors()
            VkopMaterialTheme(dark = androidx.compose.foundation.isSystemInDarkTheme()) {
                var tab by remember { mutableStateOf(0) }
                Column(Modifier.fillMaxSize().background(colors.surface0)
                    .windowInsetsPadding(WindowInsets.statusBars)) {
                    Header(state, colors)
                    Box(Modifier.weight(1f)) {
                        when (tab) {
                            0 -> ChatScreen(state, colors)
                            1 -> DashboardScreen(state, colors)
                            else -> SettingsScreen(state, colors)
                        }
                    }
                    BottomBar(tab, colors) { tab = it }
                }
            }
        }
    }

    override fun onDestroy() {
        state.close()
        super.onDestroy()
    }
}

@Composable
private fun Header(state: AppState, colors: VkopColors) {
    val resident = state.engine != null
    val dot = when {
        !resident -> colors.critical
        state.generating -> colors.warning
        else -> colors.good
    }
    Column(Modifier.fillMaxWidth().background(colors.surface1)
        .border(1.dp, colors.border).padding(horizontal = 12.dp, vertical = 8.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Text("vkop LLM", fontSize = 15.sp, fontWeight = FontWeight.SemiBold, color = colors.textPrimary)
            Box(Modifier.size(8.dp).clip(RoundedCornerShape(4.dp)).background(dot))
            Text(
                when {
                    !resident -> "未加载"
                    state.generating -> "生成中"
                    else -> "就绪"
                },
                fontSize = 12.sp, color = colors.textSecondary,
            )
            Spacer(Modifier.fillMaxWidth(0.02f))
        }
        Row(Modifier.fillMaxWidth().padding(top = 4.dp),
            horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            Pill("模型 vkop-local", colors)
            if (state.maxKv > 0) Pill("上下文 ${state.maxKv} tok", colors)
            if (state.deviceName.isNotEmpty()) Pill("设备 ${state.deviceName}", colors, 120)
            if (state.imageSupported) Pill("视觉 ${state.stats?.visualImages ?: 0} 图", colors)
        }
    }
}

@Composable
private fun Pill(text: String, colors: VkopColors, maxWidthDp: Int = 0) {
    Box(Modifier.clip(RoundedCornerShape(999.dp)).background(colors.surface2)
        .padding(horizontal = 9.dp, vertical = 2.dp)) {
        Text(text, fontSize = 11.5.sp, color = colors.textSecondary, maxLines = 1,
            overflow = TextOverflow.Ellipsis,
            modifier = if (maxWidthDp > 0) Modifier.width(maxWidthDp.dp) else Modifier)
    }
}

@Composable
private fun BottomBar(tab: Int, colors: VkopColors, onSelect: (Int) -> Unit) {
    val labels = listOf("对话", "状态", "设置")
    Row(Modifier.fillMaxWidth().background(colors.surface1).border(1.dp, colors.border)
        .systemBarsPadding(), horizontalArrangement = Arrangement.SpaceEvenly) {
        for ((i, label) in labels.withIndex()) {
            Column(Modifier.clickable { onSelect(i) }.padding(horizontal = 24.dp, vertical = 8.dp),
                horizontalAlignment = Alignment.CenterHorizontally) {
                Text(label, fontSize = 13.sp,
                    fontWeight = if (tab == i) FontWeight.SemiBold else FontWeight.Normal,
                    color = if (tab == i) colors.primary else colors.textSecondary)
                Box(Modifier.padding(top = 3.dp).size(width = 22.dp, height = 2.dp)
                    .clip(RoundedCornerShape(1.dp))
                    .background(if (tab == i) colors.primary else Color.Transparent))
            }
        }
    }
}
