package com.vkop.llm

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

private fun fmtBytes(n: Long?): String {
    if (n == null || n < 0) return "—"
    val units = listOf("B", "KB", "MB", "GB", "TB")
    var v = n.toDouble(); var i = 0
    while (v >= 1024 && i < units.size - 1) { v /= 1024; i++ }
    return when {
        i == 0 -> "%.0f %s".format(Locale.ROOT, v, units[i])
        v >= 100 -> "%.0f %s".format(Locale.ROOT, v, units[i])
        v >= 10 -> "%.1f %s".format(Locale.ROOT, v, units[i])
        else -> "%.2f %s".format(Locale.ROOT, v, units[i])
    }
}

private fun fmtPct(x: Double): String = "%.1f%%".format(Locale.ROOT, x * 100)
private fun fmtNum(n: Int): String = String.format(Locale.ROOT, "%,d", n)
private fun fmtUptime(sec: Long): String {
    val h = sec / 3600; val m = (sec % 3600) / 60; val s = sec % 60
    return when { h > 0 -> "${h}h ${m}m"; m > 0 -> "${m}m ${s}s"; else -> "${s}s" }
}
private fun fmtMs(ms: Long?): String = if (ms == null) "—" else "$ms ms"

@Composable
fun DashboardScreen(state: AppState, colors: VkopColors) {
    val scroll = rememberScrollState()
    val st = state.stats
    Column(Modifier.fillMaxSize().background(colors.surface0).verticalScroll(scroll).padding(14.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp)) {
        SectionTitle("状态", colors)
        val tiles = ArrayList<Pair<String, Triple<String, String, Float?>>>()
        if (st != null) {
            val kvPct = if (st.maxKv > 0) st.kvRows.toFloat() / st.maxKv else null
            tiles.add("KV 占用" to Triple(
                "${fmtNum(st.kvRows)} / ${fmtNum(st.maxKv)} 行",
                "${fmtBytes(st.kvUsedBytes)} / ${fmtBytes(st.kvTotalBytes)} · ${st.kvKind}",
                kvPct))
            if (st.hasBudget && st.deviceBudgetBytes > 0) {
                val pct = st.deviceUsageBytes.toFloat() / st.deviceBudgetBytes
                tiles.add("设备显存" to Triple(fmtBytes(st.deviceUsageBytes),
                    "${fmtPct(pct.toDouble())} · 预算 ${fmtBytes(st.deviceBudgetBytes)}", pct))
            } else {
                tiles.add("设备堆" to Triple(fmtBytes(st.deviceHeapBytes), st.deviceName, null))
            }
            // /proc/meminfo on Android carries real total/available RAM.
            val (sysTotal, sysAvail) = systemMemory()
            if (sysTotal > 0) {
                val usedBytes = sysTotal - sysAvail
                tiles.add("系统内存" to Triple(fmtBytes(usedBytes),
                    "共 ${fmtBytes(sysTotal)} · 可用 ${fmtBytes(sysAvail)}", usedBytes.toFloat() / sysTotal))
            }
            val hit = if (st.lastReused + st.lastComputed > 0)
                st.lastReused.toFloat() / (st.lastReused + st.lastComputed) else null
            tiles.add("KV 前缀命中率" to Triple(
                if (hit == null) "—" else fmtPct(hit.toDouble()),
                "上次 复用 ${st.lastReused} / 新算 ${st.lastComputed}", hit))
            val rate = if (state.decodeSecs > 0) state.decodeTokens / state.decodeSecs else null
            val up = (System.currentTimeMillis() - state.startedAt) / 1000
            tiles.add("解码速度" to Triple(
                if (rate == null) "—" else "%.1f tok/s".format(Locale.ROOT, rate),
                "${state.totalRequests} 次请求" + (if (state.totalErrors > 0) " · ${state.totalErrors} 失败" else "") +
                    " · 运行 ${fmtUptime(up)}", null))
            tiles.add("Token 总计" to Triple(
                "${fmtNum(state.totalInput)} / ${fmtNum(state.totalOutput)}",
                "累计输入 / 输出 · 词表 ${fmtNum(st.vocab)}", null))
        } else {
            tiles.add("等待引擎" to Triple("—", state.engineStatus, null))
        }
        for (row in tiles.chunked(2)) {
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                for ((label, triple) in row) {
                    Tile(label, triple.first, triple.second, triple.third, colors, Modifier.weight(1f))
                }
                if (row.size == 1) Box(Modifier.weight(1f))
            }
        }

        SectionTitle("模型", colors)
        ModelRow(state, colors)

        SectionTitle("首字延迟 TTFT / 解码速度 TPOT", colors)
        val rows = state.requests.reversed()
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            ChartCard("TTFT (ms)", rows.map { it.ttftMs?.toFloat() }, colors, Modifier.weight(1f))
            ChartCard("TPOT (ms/tok)", rows.map { it.tpotMs?.toFloat() }, colors, Modifier.weight(1f))
        }

        SectionTitle("最近请求", colors)
        RequestsTable(state.requests, colors)

        if (state.requests.isNotEmpty() || state.totalRequests > 0) {
            Box(Modifier.fillMaxWidth().padding(top = 4.dp), contentAlignment = Alignment.CenterEnd) {
                androidx.compose.material3.TextButton(onClick = { state.clearMetrics() }) {
                    Text("清空统计", fontSize = 12.sp, color = colors.textSecondary)
                }
            }
        }
    }
}

@Composable
private fun SectionTitle(text: String, colors: VkopColors) {
    Text(text, fontSize = 12.sp, fontWeight = FontWeight.SemiBold, color = colors.textSecondary,
        modifier = Modifier.padding(bottom = 2.dp))
}

@Composable
private fun Tile(label: String, value: String, sub: String, pct: Float?, colors: VkopColors,
                 modifier: Modifier = Modifier) {
    Column(modifier.clip(RoundedCornerShape(10.dp)).background(colors.surface2).padding(12.dp)) {
        Text(label, fontSize = 12.sp, color = colors.textSecondary)
        Text(value, fontSize = 19.sp, fontWeight = FontWeight.SemiBold, color = colors.textPrimary,
            maxLines = 1, overflow = TextOverflow.Ellipsis, modifier = Modifier.padding(top = 2.dp))
        if (sub.isNotEmpty()) {
            Text(sub, fontSize = 11.5.sp, color = colors.textMuted, maxLines = 2,
                overflow = TextOverflow.Ellipsis)
        }
        if (pct != null) {
            val p = pct.coerceIn(0f, 1f)
            val bar = when {
                p >= 0.9f -> colors.critical
                p >= 0.75f -> colors.warning
                else -> colors.primary
            }
            Box(Modifier.padding(top = 8.dp).fillMaxWidth().height(8.dp)
                .clip(RoundedCornerShape(4.dp)).background(colors.border)) {
                Box(Modifier.fillMaxWidth(p).height(8.dp).background(bar))
            }
        }
    }
}

@Composable
private fun ModelRow(state: AppState, colors: VkopColors) {
    val resident = state.engine != null
    Row(Modifier.fillMaxWidth().clip(RoundedCornerShape(8.dp)).background(colors.surface1)
        .border(1.dp, colors.border, RoundedCornerShape(8.dp)).padding(horizontal = 10.dp, vertical = 8.dp),
        verticalAlignment = Alignment.CenterVertically) {
        Box(Modifier.width(8.dp).height(8.dp).clip(RoundedCornerShape(4.dp))
            .background(if (resident) (if (state.generating) colors.warning else colors.good) else colors.critical))
        Text("vkop-local", fontSize = 13.sp, fontWeight = FontWeight.SemiBold, color = colors.textPrimary,
            modifier = Modifier.padding(start = 8.dp).weight(1f))
        Text("${state.engineStatus} · ${fmtNum(state.maxKv)} tok", fontSize = 11.5.sp,
            color = colors.textSecondary, maxLines = 1, overflow = TextOverflow.Ellipsis)
    }
}

@Composable
private fun ChartCard(title: String, values: List<Float?>, colors: VkopColors,
                      modifier: Modifier = Modifier) {
    Column(modifier.clip(RoundedCornerShape(10.dp)).background(colors.surface2)
        .padding(10.dp)) {
        Text(title, fontSize = 12.sp, fontWeight = FontWeight.SemiBold, color = colors.textSecondary)
        val vals = values.filterNotNull()
        if (vals.isEmpty()) {
            Box(Modifier.fillMaxWidth().height(70.dp), contentAlignment = Alignment.Center) {
                Text("暂无数据", fontSize = 12.sp, color = colors.textMuted)
            }
            return@Column
        }
        val maxV = niceCeil(vals.max())
        Row(Modifier.fillMaxWidth().height(90.dp).padding(top = 6.dp),
            verticalAlignment = Alignment.Bottom, horizontalArrangement = Arrangement.spacedBy(2.dp)) {
            val slots = 24
            val pad = maxOf(0, slots - values.size)
            repeat(pad) { Box(Modifier.weight(1f).height(2.dp).background(Color.Transparent)) }
            for (v in values) {
                val h = if (v == null) 0f else (v / maxV).coerceIn(0f, 1f)
                Box(Modifier.weight(1f).fillMaxWidth().height(maxOf(2f, h * 72f).dp)
                    .clip(RoundedCornerShape(topStart = 3.dp, topEnd = 3.dp)).background(colors.primary))
            }
        }
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text("较早", fontSize = 10.sp, color = colors.textMuted)
            Text("max ${maxV.toInt()} · 最新", fontSize = 10.sp, color = colors.textMuted)
        }
    }
}

/** Parse /proc/meminfo -> (total bytes, available bytes); (0, 0) if unreadable. */
private fun systemMemory(): Pair<Long, Long> {
    return try {
        var total = 0L; var avail = 0L
        java.io.File("/proc/meminfo").forEachLine { line ->
            if (line.startsWith("MemTotal:")) total = parseKb(line) * 1024
            else if (line.startsWith("MemAvailable:")) avail = parseKb(line) * 1024
        }
        total to avail
    } catch (_: Exception) { 0L to 0L }
}

private fun parseKb(line: String): Long =
    line.substringAfter(':').trim().split(Regex("\\s+")).firstOrNull()?.toLongOrNull() ?: 0L

private fun niceCeil(v: Float): Float {
    if (v <= 0f) return 1f
    val exp = kotlin.math.floor(kotlin.math.log10(v.toDouble())).toInt()
    val f = v / Math.pow(10.0, exp.toDouble())
    val step = when { f <= 1 -> 1.0; f <= 2 -> 2.0; f <= 2.5 -> 2.5; f <= 5 -> 5.0; else -> 10.0 }
    return (step * Math.pow(10.0, exp.toDouble())).toFloat()
}

@Composable
private fun RequestsTable(rows: List<RequestRow>, colors: VkopColors) {
    val fmt = remember { SimpleDateFormat("HH:mm:ss", Locale.ROOT) }
    Column(Modifier.fillMaxWidth().clip(RoundedCornerShape(10.dp)).background(colors.surface1)
        .border(1.dp, colors.border, RoundedCornerShape(10.dp)).padding(8.dp)) {
        val hs = rememberScrollState()
        Row(Modifier.horizontalScroll(hs)) {
            val headers = listOf("时间", "输入", "输出", "TTFT", "TPOT", "复用/新算", "结束")
            val widths = listOf(70, 56, 56, 64, 70, 92, 80)
            for ((i, h) in headers.withIndex()) {
                Text(h, fontSize = 12.sp, fontWeight = FontWeight.SemiBold, color = colors.textSecondary,
                    modifier = Modifier.width(widths[i].dp).padding(vertical = 4.dp))
            }
        }
        if (rows.isEmpty()) {
            Text("还没有请求", fontSize = 12.sp, color = colors.textMuted, modifier = Modifier.padding(6.dp))
            return@Column
        }
        for (r in rows) {
            Row {
                val cells = listOf(
                    fmt.format(Date(r.at)),
                    fmtNum(r.inputTokens),
                    fmtNum(r.outputTokens),
                    fmtMs(r.ttftMs),
                    r.tpotMs?.let { "%.1f".format(Locale.ROOT, it) } ?: "—",
                    if (r.reused != null) "${r.reused} / ${r.computed}" else "—",
                    r.stopReason ?: if (r.error != null) "error" else "—")
                val widths = listOf(70, 56, 56, 64, 70, 92, 80)
                for ((i, c) in cells.withIndex()) {
                    Text(c, fontSize = 12.sp, color = if (i == 6 && r.error == null) colors.textPrimary else colors.textSecondary,
                        modifier = Modifier.width(widths[i].dp).padding(vertical = 3.dp))
                }
            }
        }
    }
}
