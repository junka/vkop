package com.vkop.llm

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.TextLinkStyles
import androidx.compose.ui.text.LinkAnnotation
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.text.withLink
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

/** Renders Markdown blocks produced by [Markdown.parse] using Compose text. */
@Composable
fun MarkdownView(md: String, colors: VkopColors, modifier: Modifier = Modifier) {
    val blocks = remember(md) { Markdown.parse(md) }
    Column(modifier = modifier, verticalArrangement = Arrangement.spacedBy(6.dp)) {
        for (b in blocks) MdBlockView(b, colors)
    }
}

@Composable
private fun MdBlockView(b: MdBlock, colors: VkopColors) {
    when (b) {
        is MdBlock.Heading -> {
            val size = when (b.level) { 1 -> 22.sp; 2 -> 19.sp; 3 -> 17.sp; 4 -> 15.sp; else -> 14.sp }
            InlineText(b.text, colors, size = size, weight = FontWeight.SemiBold,
                modifier = Modifier.padding(top = 4.dp))
        }
        is MdBlock.Paragraph -> InlineText(b.text, colors)
        is MdBlock.Code -> CodeBlockView(b.lang, b.code, colors)
        is MdBlock.Quote -> {
            Row(Modifier.fillMaxWidth()) {
                Box(Modifier.padding(vertical = 2.dp).width(3.dp).height(20.dp)
                    .background(colors.border))
                Column(Modifier.padding(start = 8.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    for (q in b.blocks) MdBlockView(q, colors)
                }
            }
        }
        is MdBlock.ListBlock -> MdListView(b, colors)
        is MdBlock.Table -> MdTableView(b, colors)
        is MdBlock.Rule -> Box(Modifier.fillMaxWidth().padding(vertical = 6.dp)
            .height(1.dp).background(colors.border))
    }
}

@Composable
private fun MdListView(list: MdBlock.ListBlock, colors: VkopColors) {
    Column(verticalArrangement = Arrangement.spacedBy(3.dp)) {
        for ((i, item) in list.items.withIndex()) {
            Column {
                Row(verticalAlignment = Alignment.Top) {
                    val marker = when {
                        item.task == true -> "☑"
                        item.task == false -> "☐"
                        list.ordered -> "${i + 1}."
                        else -> "•"
                    }
                    Text(marker, color = colors.textSecondary, fontSize = 14.sp,
                        modifier = Modifier.padding(end = 6.dp))
                    InlineText(item.text, colors, modifier = Modifier.weight(1f))
                }
                for (child in item.children) {
                    Box(Modifier.padding(start = 16.dp)) { MdBlockView(child, colors) }
                }
            }
        }
    }
}

@Composable
private fun MdTableView(t: MdBlock.Table, colors: VkopColors) {
    val scroll = rememberScrollState()
    Column(Modifier.fillMaxWidth().horizontalScroll(scroll)
        .border(1.dp, colors.border, RoundedCornerShape(6.dp))) {
        Row(Modifier.background(colors.surface2)) {
            for ((i, h) in t.header.withIndex()) {
                val align = when (t.aligns.getOrElse(i) { 0 }) {
                    1 -> TextAlign.Center; 2 -> TextAlign.End; else -> TextAlign.Start
                }
                Box(Modifier.border(0.5.dp, colors.border).padding(horizontal = 8.dp, vertical = 5.dp)) {
                    Text(parseInline(h, colors, 13.sp, FontWeight.SemiBold),
                        textAlign = align, color = colors.textPrimary)
                }
            }
        }
        for (row in t.rows) {
            Row {
                for (i in t.header.indices) {
                    val cell = row.getOrElse(i) { "" }
                    val align = when (t.aligns.getOrElse(i) { 0 }) {
                        1 -> TextAlign.Center; 2 -> TextAlign.End; else -> TextAlign.Start
                    }
                    Box(Modifier.border(0.5.dp, colors.border).padding(horizontal = 8.dp, vertical = 4.dp)) {
                        Text(parseInline(cell, colors, 13.sp, null), textAlign = align,
                            color = colors.textPrimary)
                    }
                }
            }
        }
    }
}

@Composable
private fun CodeBlockView(lang: String, code: String, colors: VkopColors) {
    val clipboard = LocalClipboardManager.current
    Column(Modifier.fillMaxWidth().clip(RoundedCornerShape(8.dp))
        .background(colors.codeBg).border(1.dp, colors.border, RoundedCornerShape(8.dp))) {
        Row(Modifier.fillMaxWidth().background(colors.surface2)
            .padding(horizontal = 8.dp, vertical = 2.dp), verticalAlignment = Alignment.CenterVertically) {
            Text(lang.ifEmpty { "text" }, color = colors.textMuted, fontSize = 11.sp,
                fontFamily = FontFamily.Monospace, modifier = Modifier.weight(1f))
            TextButton(onClick = { clipboard.setText(AnnotatedString(code)) },
                contentPadding = androidx.compose.foundation.layout.PaddingValues(horizontal = 6.dp, vertical = 0.dp)) {
                Text("复制", fontSize = 11.sp, color = colors.textSecondary)
            }
        }
        val hscroll = rememberScrollState()
        SelectionContainer {
            Text(code, fontFamily = FontFamily.Monospace, fontSize = 12.5.sp,
                color = colors.textPrimary, modifier = Modifier.padding(9.dp).horizontalScroll(hscroll))
        }
    }
}

@Composable
private fun InlineText(text: String, colors: VkopColors, size: androidx.compose.ui.unit.TextUnit = 14.sp,
                       weight: FontWeight? = null, modifier: Modifier = Modifier) {
    SelectionContainer {
        Text(parseInline(text, colors, size, weight), color = colors.textPrimary, modifier = modifier)
    }
}

/** Inline formatting ported from web_ui.html mdInline: code, links, bold, italic, strike, line breaks. */
fun parseInline(src: String, c: VkopColors, size: androidx.compose.ui.unit.TextUnit,
                 weight: FontWeight?): AnnotatedString {
    val out = buildAnnotatedString {
        appendInline(this, src, c, size, weight)
    }
    return out
}

private fun appendInline(sb: AnnotatedString.Builder, src: String, c: VkopColors,
                         size: androidx.compose.ui.unit.TextUnit, weight: FontWeight?) {
    val start = sb.length
    emitInlineTokens(sb, src, c)
    val end = sb.length
    if (end > start) {
        val style = if (weight != null) SpanStyle(fontWeight = weight, fontSize = size)
        else SpanStyle(fontSize = size)
        sb.addStyle(style, start, end)
    }
}

private val inlinePattern = Regex(
    "(`+)([^`\\n][\\s\\S]*?[^`])\\1(?!`)" +            // inline code
        "|\\[([^\\]]+)\\]\\(([^)\\s]+)(?:\\s+\\\"([^\\\"]*)\\\")?\\)" + // link
        "|(https?://[^\\s<>\"')\\]]+)" +                  // bare url
        "|\\*\\*([^*]+?)\\*\\*" +                        // bold
        "|__([^_]+?)__" +
        "|~~([^~]+?)~~" +                                // strike
        "|(\\*)([^*\\n]+?)(\\*)" +                       // italic *
        "|(_)([^_\\n]+?)(_)"                             // italic _
)

private fun emitInlineTokens(sb: AnnotatedString.Builder, src: String, c: VkopColors) {
    var pos = 0
    var i = 0
    while (i < src.length) {
        val m = inlinePattern.find(src, i) ?: break
        if (m.range.first > pos) {
            sb.append(src.substring(pos, m.range.first).replace("\n", "\n"))
        }
        val g = m.groupValues
        when {
            g[1].isNotEmpty() -> {
                var body = g[2]
                if (body.length >= 2 && body.first().isWhitespace() && body.last().isWhitespace()) {
                    body = body.substring(1, body.length - 1)
                }
                sb.pushStyle(SpanStyle(fontFamily = FontFamily.Monospace, fontSize = 12.5.sp,
                    background = c.codeBg)); sb.append(body); sb.pop()
            }
            g[3].isNotEmpty() -> {
                val text = g[3]
                val url = g[4]
                val safe = url.trim()
                if (safe.startsWith("http://") || safe.startsWith("https://") ||
                    safe.startsWith("mailto:") || safe.startsWith("#") || safe.startsWith("/")) {
                    sb.pushLink(LinkAnnotation.Url(safe, TextLinkStyles(
                        style = SpanStyle(color = c.primary, textDecoration = TextDecoration.Underline))))
                    sb.append(text)
                    sb.pop()
                } else {
                    sb.append(m.value)
                }
            }
            g[6].isNotEmpty() -> {
                sb.pushStyle(SpanStyle(fontWeight = FontWeight.Bold)); sb.append(g[6]); sb.pop()
            }
            g[7].isNotEmpty() -> {
                sb.pushStyle(SpanStyle(fontWeight = FontWeight.Bold)); sb.append(g[7]); sb.pop()
            }
            g[8].isNotEmpty() -> {
                sb.pushStyle(SpanStyle(textDecoration = TextDecoration.LineThrough)); sb.append(g[8]); sb.pop()
            }
            g[10].isNotEmpty() -> {
                sb.pushStyle(SpanStyle(fontStyle = FontStyle.Italic)); sb.append(g[10]); sb.pop()
            }
            g[13].isNotEmpty() -> {
                sb.pushStyle(SpanStyle(fontStyle = FontStyle.Italic)); sb.append(g[13]); sb.pop()
            }
            else -> sb.append(m.value)
        }
        pos = m.range.last + 1
        i = pos
    }
    if (pos < src.length) sb.append(src.substring(pos))
}
