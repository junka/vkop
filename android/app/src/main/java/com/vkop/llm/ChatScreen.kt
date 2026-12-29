package com.vkop.llm

import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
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
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.automirrored.filled.Send
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

@Composable
fun ChatScreen(state: AppState, colors: VkopColors) {
    val ctx = LocalContext.current
    val listState = rememberLazyListState()
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
        if (uri != null) {
            val pair = ctx.readImageBytes(uri)
            if (pair != null) state.addImageBytes(pair.first, pair.second, uri.lastPathSegment ?: "image")
            else state.engineStatus = "读取图片失败或超过 32 MB"
        }
    }
    // Scroll to bottom when new content arrives.
    LaunchedEffect(state.messages.size, state.messages.lastOrNull()?.meta, state.messages.lastOrNull()?.blocks?.hashCode()) {
        if (state.messages.isNotEmpty()) listState.animateScrollToItem(state.messages.size - 1)
    }

    Column(Modifier.fillMaxSize().background(colors.surface0)) {
        if (state.messages.isEmpty()) {
            Column(Modifier.weight(1f).fillMaxWidth().padding(24.dp),
                verticalArrangement = Arrangement.Center, horizontalAlignment = Alignment.CenterHorizontally) {
                Text("vkop 本地对话", fontSize = 17.sp, fontWeight = FontWeight.SemiBold,
                    color = colors.textSecondary)
                Spacer(Modifier.height(6.dp))
                Text("流式返回，支持思考过程与 Markdown 渲染" +
                    if (state.imageSupported) "，可附加图片" else "",
                    fontSize = 13.sp, color = colors.textMuted)
            }
        } else {
            LazyColumn(
                state = listState, modifier = Modifier.weight(1f).fillMaxWidth(),
                contentPadding = PaddingValues(12.dp), verticalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                items(state.messages, key = { it.id }) { item ->
                    MessageView(item, colors)
                }
            }
        }
        Composer(state, colors, onAttach = { picker.launch("image/*") })
    }
}

@Composable
private fun MessageView(item: ChatItem, colors: VkopColors) {
    val isUser = item.role == "user"
    Row(Modifier.fillMaxWidth(), horizontalArrangement = if (isUser) Arrangement.End else Arrangement.Start) {
        Column(Modifier.widthIn(max = 520.dp).clip(RoundedCornerShape(12.dp))
            .background(if (isUser) colors.userBubble else colors.assistantBubble)
            .then(if (isUser) Modifier else Modifier.border(1.dp, colors.border, RoundedCornerShape(12.dp)))
            .padding(12.dp)) {
            if (isUser) {
                val imgs = item.parts.filterIsInstance<Part.Image>()
                if (imgs.isNotEmpty()) {
                    Row(Modifier.horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        for (im in imgs) {
                            val bmp = remember(im.data) {
                                android.graphics.BitmapFactory.decodeByteArray(im.data, 0, im.data.size)
                                    ?.asImageBitmap()
                            }
                            if (bmp != null) {
                                Image(bmp, contentDescription = im.name, contentScale = ContentScale.Crop,
                                    modifier = Modifier.size(140.dp).clip(RoundedCornerShape(8.dp)))
                            }
                        }
                    }
                    Spacer(Modifier.height(8.dp))
                }
                val text = item.parts.filterIsInstance<Part.Text>().joinToString("\n") { it.text }
                if (text.isNotEmpty()) Text(text, color = colors.textPrimary, fontSize = 14.sp)
            } else {
                if (item.blocks.isEmpty() && !item.done) {
                    Text("思考中…", color = colors.textMuted, fontSize = 13.sp)
                }
                for (b in item.blocks) {
                    when (b) {
                        is AnswerBlock.Thinking -> ThinkingView(b.text, colors)
                        is AnswerBlock.Answer -> {
                            if (b.text.isNotEmpty()) MarkdownView(b.text, colors)
                        }
                        is AnswerBlock.Tool -> ToolView(b.name, b.json, colors)
                    }
                }
                if (item.meta.isNotEmpty()) {
                    Text(item.meta, fontSize = 11.5.sp, color = colors.textMuted,
                        modifier = Modifier.padding(top = 6.dp))
                }
                if (!item.done) {
                    Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = 6.dp)) {
                        androidx.compose.material3.CircularProgressIndicator(
                            Modifier.size(12.dp), strokeWidth = 1.5.dp, color = colors.primary)
                        Text(" 生成中…", fontSize = 12.sp, color = colors.textMuted)
                    }
                }
            }
        }
    }
}

@Composable
private fun ThinkingView(text: String, colors: VkopColors) {
    var open by remember { mutableStateOf(false) }
    Column(Modifier.fillMaxWidth().padding(bottom = 6.dp).clip(RoundedCornerShape(8.dp))
        .background(colors.thinkBg).padding(horizontal = 10.dp, vertical = 6.dp)) {
        Row(Modifier.clickable { open = !open }, verticalAlignment = Alignment.CenterVertically) {
            Text(if (open) "▾ " else "▸ ", fontSize = 12.sp, color = colors.textMuted)
            Text("思考过程", fontSize = 12.sp, color = colors.textMuted)
        }
        if (open) {
            Text(text, fontSize = 13.sp, color = colors.textSecondary,
                modifier = Modifier.padding(top = 4.dp))
        }
    }
}

@Composable
private fun ToolView(name: String, json: String, colors: VkopColors) {
    Column(Modifier.fillMaxWidth().padding(top = 4.dp).clip(RoundedCornerShape(8.dp))
        .background(colors.codeBg).padding(8.dp)) {
        Text(name.ifEmpty { "tool_call" }, fontSize = 12.sp, fontWeight = FontWeight.SemiBold,
            color = colors.textSecondary)
        Text(json, fontSize = 12.sp, fontFamily = FontFamily.Monospace, color = colors.textPrimary)
    }
}

@Composable
private fun Composer(state: AppState, colors: VkopColors, onAttach: () -> Unit) {
    val eng = state.engine
    Column(Modifier.fillMaxWidth().background(colors.surface1)
        .border(1.dp, colors.border).padding(8.dp)) {
        if (state.pendingImages.isNotEmpty()) {
            Row(Modifier.horizontalScroll(rememberScrollState()).padding(bottom = 6.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                for ((i, im) in state.pendingImages.withIndex()) {
                    Box(Modifier.size(64.dp).clip(RoundedCornerShape(8.dp)).background(colors.surface2)
                        .border(1.dp, colors.border, RoundedCornerShape(8.dp))) {
                        if (im.bitmap != null) {
                            Image(im.bitmap, contentDescription = im.name, contentScale = ContentScale.Crop,
                                modifier = Modifier.fillMaxSize())
                        }
                        IconButton(onClick = { state.removePendingImage(i) },
                            modifier = Modifier.align(Alignment.TopEnd).size(22.dp)) {
                            Icon(Icons.Filled.Close, contentDescription = "移除", tint = colors.critical,
                                modifier = Modifier.size(14.dp))
                        }
                    }
                }
            }
        }
        OutlinedTextField(
            value = state.prompt, onValueChange = { state.prompt = it },
            modifier = Modifier.fillMaxWidth().heightIn(min = 56.dp, max = 180.dp),
            placeholder = { Text("输入消息…", color = colors.textMuted, fontSize = 14.sp) },
            textStyle = androidx.compose.ui.text.TextStyle(fontSize = 14.sp, color = colors.textPrimary),
            maxLines = 6, shape = RoundedCornerShape(10.dp),
            colors = androidx.compose.material3.OutlinedTextFieldDefaults.colors(
                focusedBorderColor = colors.primary, unfocusedBorderColor = colors.border,
                focusedContainerColor = colors.surface2, unfocusedContainerColor = colors.surface2,
                cursorColor = colors.primary),
        )
        Spacer(Modifier.height(6.dp))
        Row(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
            verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            if (state.imageSupported) {
                OutlinedButton(onClick = onAttach, contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp),
                    modifier = Modifier.height(34.dp)) {
                    Icon(Icons.Filled.Add, contentDescription = "添加图片", modifier = Modifier.size(16.dp),
                        tint = colors.textSecondary)
                    Text(" 图片", fontSize = 12.sp, color = colors.textSecondary)
                }
            }
            ParamField("max_tokens", state.maxTokensText, 64, colors) { state.maxTokensText = it }
            Text("上限 ${state.maxOutputCap}", fontSize = 11.sp, color = colors.textMuted)
            ThinkLevelPicker(state, colors)
            TextButton(onClick = { state.clearChat() }, enabled = !state.generating,
                contentPadding = PaddingValues(horizontal = 8.dp, vertical = 4.dp)) {
                Text("清空对话", fontSize = 12.5.sp, color = colors.textSecondary)
            }
            Button(onClick = { state.send() }, enabled = eng != null && !state.generating,
                contentPadding = PaddingValues(horizontal = 12.dp, vertical = 4.dp),
                modifier = Modifier.height(34.dp),
                colors = ButtonDefaults.buttonColors(containerColor = colors.primary)) {
                Icon(Icons.AutoMirrored.Filled.Send, contentDescription = null, modifier = Modifier.size(15.dp))
                Text(" 发送", fontSize = 12.5.sp)
            }
            OutlinedButton(onClick = { state.stop() }, enabled = state.generating,
                contentPadding = PaddingValues(horizontal = 12.dp, vertical = 4.dp),
                modifier = Modifier.height(34.dp)) {
                Text("停止", fontSize = 12.5.sp, color = colors.textSecondary)
            }
        }
    }
}

@Composable
private fun ThinkLevelPicker(state: AppState, colors: VkopColors) {
    var open by remember { mutableStateOf(false) }
    Box {
        Row(Modifier.height(34.dp).clip(RoundedCornerShape(6.dp)).background(colors.surface2)
                .border(1.dp, colors.border, RoundedCornerShape(6.dp))
                .clickable { open = true }.padding(horizontal = 10.dp),
                verticalAlignment = Alignment.CenterVertically) {
            Text("思考强度 ${ThinkLevels.label(state.thinkLevel)} ▾",
                fontSize = 12.sp, color = colors.textPrimary)
        }
        DropdownMenu(expanded = open, onDismissRequest = { open = false }) {
            ThinkLevels.labels.forEachIndexed { i, name ->
                DropdownMenuItem(text = { Text(name, fontSize = 12.5.sp) },
                    onClick = {
                        state.thinkLevel = i
                        state.persistence()
                        open = false
                    })
            }
        }
    }
}

@Composable
private fun ParamField(label: String, value: String, widthDp: Int, colors: VkopColors,
                      onChange: (String) -> Unit) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Text(label, fontSize = 11.5.sp, color = colors.textSecondary, modifier = Modifier.padding(end = 3.dp))
        OutlinedTextField(
            value = value, onValueChange = onChange, singleLine = true,
            modifier = Modifier.width(widthDp.dp).height(46.dp),
            textStyle = androidx.compose.ui.text.TextStyle(fontSize = 12.sp, color = colors.textPrimary),
            colors = androidx.compose.material3.OutlinedTextFieldDefaults.colors(
                focusedBorderColor = colors.primary, unfocusedBorderColor = colors.border,
                focusedContainerColor = colors.surface2, unfocusedContainerColor = colors.surface2,
                cursorColor = colors.primary),
        )
    }
}
