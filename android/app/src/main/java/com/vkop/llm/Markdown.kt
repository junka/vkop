package com.vkop.llm

/** Block model produced by [Markdown.parse]; rendered natively in Compose. */
sealed class MdBlock {
    data class Heading(val level: Int, val text: String) : MdBlock()
    data class Paragraph(val text: String) : MdBlock()
    data class Code(val lang: String, val code: String) : MdBlock()
    data class Quote(val blocks: List<MdBlock>) : MdBlock()
    data class ListBlock(val ordered: Boolean, val items: List<MdItem>) : MdBlock()
    data class Table(val header: List<String>, val aligns: List<Int>, val rows: List<List<String>>) : MdBlock()
    object Rule : MdBlock()
}

data class MdItem(val text: String, val children: List<MdBlock>, val task: Boolean? = null)

/**
 * Port of the web UI's self-contained Markdown renderer (llm/server/web_ui.html
 * renderMarkdown): headings, paragraphs, fenced code (with language), nested
 * ordered/unordered lists including task checkboxes, blockquotes, GFM pipe
 * tables, horizontal rules, and an outer ```markdown fence unwrapped so a small
 * model that wraps its whole reply does not produce one giant code block.
 */
object Markdown {
    fun parse(src0: String): List<MdBlock> {
        var text = src0
        val outer = Regex("^\\s*(`{3,}|~{3,})(?:markdown|md)[ \\t]*\\n([\\s\\S]*)\\n?\\1[ \\t]*\\s*$")
            .find(text)
        if (outer != null) text = outer.groupValues[2]
        val lines = text.replace("\r\n?", "\n").split("\n")
        return parseLines(lines)
    }

    private fun parseLines(lines: List<String>): List<MdBlock> {
        val out = ArrayList<MdBlock>()
        var i = 0
        while (i < lines.size) {
            val line = lines[i]
            if (line.isBlank()) { i++; continue }

            val fence = Regex("^\\s*(`{3,}|~{3,})\\s*([^\\s`]*)\\s*$").find(line)
            if (fence != null) {
                val marker = fence.groupValues[1]
                val lang = fence.groupValues[2]
                val code = ArrayList<String>()
                i++
                while (i < lines.size) {
                    val close = Regex("^\\s*(`{3,}|~{3,})\\s*$").find(lines[i])
                    if (close != null && close.groupValues[1][0] == marker[0] &&
                        close.groupValues[1].length >= marker.length) {
                        i++; break
                    }
                    code.add(lines[i]); i++
                }
                out.add(MdBlock.Code(lang, code.joinToString("\n")))
                continue
            }

            val h = Regex("^ {0,3}(#{1,6})\\s+(.*?)\\s*#*\\s*$").find(line)
            if (h != null) {
                out.add(MdBlock.Heading(h.groupValues[1].length, h.groupValues[2]))
                i++; continue
            }

            if (Regex("^ {0,3}([-*_])(\\s*\\1){2,}\\s*$").containsMatchIn(line)) {
                out.add(MdBlock.Rule); i++; continue
            }

            if (Regex("^ {0,3}>").containsMatchIn(line)) {
                val quote = ArrayList<String>()
                while (i < lines.size && Regex("^ {0,3}>").containsMatchIn(lines[i])) {
                    quote.add(lines[i].replace(Regex("^ {0,3}> ?"), "")); i++
                }
                out.add(MdBlock.Quote(parseLines(quote)))
                continue
            }

            if (line.contains('|') && i + 1 < lines.size && isTableSep(lines[i + 1])) {
                val head = splitRow(line)
                val aligns = aligns(lines[i + 1])
                i += 2
                val rows = ArrayList<List<String>>()
                while (i < lines.size && lines[i].isNotBlank() && lines[i].contains('|')) {
                    rows.add(splitRow(lines[i])); i++
                }
                out.add(MdBlock.Table(head, aligns, rows))
                continue
            }

            if (listStarter(line) != null) {
                val r = parseList(lines, i)
                out.addAll(r.first); i = r.second
                continue
            }

            val para = ArrayList<String>()
            para.add(line)
            i++
            while (i < lines.size && lines[i].isNotBlank() &&
                !matchesBlockStart(lines[i]) &&
                !(lines[i].contains('|') && i + 1 < lines.size && isTableSep(lines[i + 1]))) {
                para.add(lines[i]); i++
            }
            out.add(MdBlock.Paragraph(para.joinToString("\n")))
        }
        return out
    }

    private data class ListEntry(var indent: Int, val ordered: Boolean, var text: String)
    private class Node(val item: ListEntry, val children: ArrayList<Node> = ArrayList())

    private fun parseList(lines: List<String>, start: Int): Pair<List<MdBlock>, Int> {
        val entries = ArrayList<ListEntry>()
        var i = start
        var listIndent = -1
        var rootOrdered = false
        var afterBlank = false
        while (i < lines.size) {
            val line = lines[i]
            if (line.isBlank()) {
                var j = i + 1
                while (j < lines.size && lines[j].isBlank()) j++
                if (j < lines.size && listStarter(lines[j]) != null) {
                    i = j; afterBlank = true; continue
                }
                break
            }
            val m = listStarter(line)
            if (m != null) {
                val indent = m.groupValues[1].length
                val ordered = m.groupValues[2][0].isDigit()
                if (listIndent < 0) { listIndent = indent; rootOrdered = ordered }
                if (afterBlank && indent <= listIndent && ordered != rootOrdered) break
                afterBlank = false
                entries.add(ListEntry(indent, ordered, m.groupValues[3]))
                i++; continue
            }
            if (line.isNotEmpty() && line[0].isWhitespace() && entries.isNotEmpty()) {
                entries.last().text += "\n" + line.trim()
                i++; continue
            }
            break
        }
        val out = ArrayList<MdBlock>()
        var roots = ArrayList<Node>()
        val stack = ArrayList<Pair<Node?, Int>>()
        stack.add(null to -1)
        fun flush() {
            if (roots.isNotEmpty()) {
                out.add(MdBlock.ListBlock(roots[0].item.ordered, makeItems(roots)))
                roots = ArrayList()
            }
        }
        for (e in entries) {
            while (stack.size > 1 && e.indent <= stack.last().second) stack.removeAt(stack.size - 1)
            if (e.indent == listIndent && stack.size == 1 && roots.isNotEmpty() &&
                roots[0].item.ordered != e.ordered) {
                flush()
                stack.clear(); stack.add(null to -1)
            }
            val node = Node(e)
            val parent = stack.last().first
            if (parent == null) roots.add(node) else parent.children.add(node)
            stack.add(node to e.indent)
        }
        flush()
        return out to i
    }

    private fun makeItems(nodes: List<Node>): List<MdItem> = nodes.map { n ->
        val task = Regex("^\\[([ xX])\\]\\s+").find(n.item.text)
        val text = if (task != null) {
            n.item.text.substring(task.value.length) to (task.groupValues[1] != " ")
        } else n.item.text to null
        val children = if (n.children.isEmpty()) emptyList()
        else listOf(MdBlock.ListBlock(n.children[0].item.ordered, makeItems(n.children)))
        MdItem(text.first, children, text.second)
    }

    private fun listStarter(line: String): MatchResult? =
        Regex("^(\\s*)([-*+]|\\d+[.)])\\s+(.*)$").find(line)

    private fun matchesBlockStart(line: String): Boolean =
        Regex("^ {0,3}(#{1,6})\\s").containsMatchIn(line) ||
            Regex("^ {0,3}>").containsMatchIn(line) ||
            Regex("^\\s*(```|~~~)").containsMatchIn(line) ||
            Regex("^ {0,3}([-*_])(\\s*\\1){2,}\\s*$").containsMatchIn(line) ||
            listStarter(line) != null

    private fun isTableSep(line: String): Boolean =
        line.contains("-") && line.contains("|") &&
            Regex("^\\s*\\|?\\s*:?-{1,}:?\\s*(\\|\\s*:?-{1,}:?\\s*)*\\|?\\s*$").matches(line)

    private fun splitRow(line: String): List<String> {
        var t = line.trim()
        if (t.startsWith("|")) t = t.substring(1)
        if (t.endsWith("|")) t = t.substring(0, t.length - 1)
        val cells = ArrayList<String>()
        val cur = StringBuilder()
        var esc = false
        for (c in t) {
            if (esc) { cur.append(c); esc = false }
            else if (c == '\\') { cur.append(c); esc = true }
            else if (c == '|') { cells.add(cur.toString()); cur.setLength(0) }
            else cur.append(c)
        }
        cells.add(cur.toString())
        return cells.map { it.trim() }
    }

    /** 0 left, 1 center, 2 right. */
    private fun aligns(sep: String): List<Int> = splitRow(sep).map { c ->
        val left = c.startsWith(":")
        val right = c.endsWith(":")
        if (left && right) 1 else if (right) 2 else 0
    }
}
