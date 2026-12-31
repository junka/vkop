package com.vkop.llm

import android.Manifest
import android.content.pm.PackageManager
import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.core.content.FileProvider
import java.io.File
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
import androidx.compose.material.icons.filled.Call
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.automirrored.filled.Send
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.FilledIconButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.IconButtonDefaults
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Surface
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
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

@Composable
fun ChatScreen(state: AppState, colors: VkopColors) {
    val ctx = LocalContext.current
    val listState = rememberLazyListState()
    // One pending camera capture: Photo Uri from FileProvider + the backing file
    // (created before launching the camera, read back after it returns).
    var cameraUri by remember { mutableStateOf<Uri?>(null) }
    var cameraFile by remember { mutableStateOf<File?>(null) }
    fun acceptImage(uri: Uri?, fallbackName: String) {
        if (uri == null) return
        val pair = ctx.readImageBytes(uri)
        if (pair != null) state.addImageBytes(pair.first, pair.second, uri.lastPathSegment ?: fallbackName)
        else state.engineStatus = "读取图片失败或超过 32 MB"
    }
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
        acceptImage(uri, "image")
    }
    val cameraLauncher = rememberLauncherForActivityResult(ActivityResultContracts.TakePicture()) { ok ->
        if (ok) acceptImage(cameraUri, "camera.jpg")
        cameraFile?.delete()
        cameraUri = null
        cameraFile = null
    }
    fun launchCamera() {
        val dir = File(ctx.cacheDir, "camera").also { it.mkdirs() }
        val file = File(dir, "photo_${System.currentTimeMillis()}.jpg")
        val uri = FileProvider.getUriForFile(ctx, "${ctx.packageName}.fileprovider", file)
        cameraFile = file
        cameraUri = uri
        cameraLauncher.launch(uri)
    }
    val cameraPerm = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) launchCamera() else state.engineStatus = "需要相机权限才能拍照"
    }
    fun ensureCamera(action: () -> Unit) {
        val ok = ctx.checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED
        if (ok) action() else cameraPerm.launch(Manifest.permission.CAMERA)
    }
    val recordPerm = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) state.startVoiceInput() else state.voiceError = "需要麦克风权限才能语音输入"
    }
    fun ensureMic(action: () -> Unit) {
        val ok = ctx.checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED
        if (ok) action() else recordPerm.launch(Manifest.permission.RECORD_AUDIO)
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
                Text("始终相伴，你的个人助理",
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
        Composer(
            state, colors,
            onGallery = { picker.launch("image/*") },
            onCamera = { ensureCamera { launchCamera() } },
            onVoice = { ensureMic { state.startVoiceInput() } },
            onCall = { ensureMic { state.startVoiceCall() } },
        )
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
private fun Composer(
    state: AppState,
    colors: VkopColors,
    onGallery: () -> Unit,
    onCamera: () -> Unit,
    onVoice: () -> Unit,
    onCall: () -> Unit,
) {
    val eng = state.engine
    Surface(color = colors.surface1, tonalElevation = 0.dp, shadowElevation = 0.dp) {
        Column(Modifier.fillMaxWidth().padding(horizontal = 8.dp, vertical = 8.dp)) {
            if (state.pendingImages.isNotEmpty()) {
                Row(Modifier.horizontalScroll(rememberScrollState()).padding(bottom = 6.dp),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    for ((i, im) in state.pendingImages.withIndex()) {
                        Box(Modifier.size(64.dp).clip(RoundedCornerShape(10.dp)).background(colors.surface2)
                            .border(1.dp, colors.border, RoundedCornerShape(10.dp))) {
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

            if (state.callMode) {
                VoiceCallPanel(state, colors)
            } else {
                Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.Bottom,
                    horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                    var attachMenu by remember { mutableStateOf(false) }
                    Box {
                        IconButton(onClick = { attachMenu = true },
                            modifier = Modifier.size(44.dp)) {
                            Icon(Icons.Filled.Add, contentDescription = "添加图片",
                                tint = colors.textSecondary,
                                modifier = Modifier.size(22.dp))
                        }
                        DropdownMenu(expanded = attachMenu,
                            onDismissRequest = { attachMenu = false }) {
                            DropdownMenuItem(text = { Text("相册", fontSize = 13.sp) },
                                onClick = { attachMenu = false; onGallery() })
                            DropdownMenuItem(text = { Text("拍照", fontSize = 13.sp) },
                                onClick = { attachMenu = false; onCamera() })
                        }
                    }
                    OutlinedTextField(
                        value = state.prompt, onValueChange = {
                            state.prompt = it
                            state.voiceError = null
                        },
                        modifier = Modifier.weight(1f).heightIn(min = 48.dp, max = 160.dp),
                        placeholder = {
                            Text(if (state.voiceListening) "正在聆听…" else "输入消息…",
                                color = colors.textMuted, fontSize = 14.sp)
                        },
                        textStyle = TextStyle(fontSize = 14.sp, color = colors.textPrimary),
                        maxLines = 5, shape = RoundedCornerShape(24.dp),
                        colors = OutlinedTextFieldDefaults.colors(
                            focusedBorderColor = colors.primary, unfocusedBorderColor = colors.border,
                            focusedContainerColor = colors.surface2,
                            unfocusedContainerColor = colors.surface2,
                            cursorColor = colors.primary),
                    )
                    // WeChat-style voice toggle: tap to talk (speech-to-text),
                    // tap again to finish. Hidden while generating.
                    IconButton(
                        onClick = {
                            if (state.voiceListening) state.stopVoiceInput() else onVoice()
                        },
                        enabled = !state.generating,
                        modifier = Modifier.size(44.dp),
                    ) {
                        Icon(AppIcons.Mic, contentDescription = "语音输入",
                            tint = if (state.voiceListening) colors.primary else colors.textSecondary,
                            modifier = Modifier.size(22.dp))
                    }
                    if (state.generating) {
                        FilledIconButton(onClick = { state.stop() },
                            modifier = Modifier.size(44.dp),
                            colors = IconButtonDefaults.filledIconButtonColors(
                                containerColor = colors.critical, contentColor = colors.surface1)) {
                            Icon(AppIcons.Stop, contentDescription = "停止", modifier = Modifier.size(20.dp))
                        }
                    } else {
                        val canSend = eng != null && !state.checkingInput &&
                            (state.prompt.isNotBlank() || state.pendingImages.isNotEmpty())
                        FilledIconButton(onClick = { state.send() }, enabled = canSend,
                            modifier = Modifier.size(44.dp),
                            colors = IconButtonDefaults.filledIconButtonColors(
                                containerColor = colors.primary,
                                contentColor = colors.surface1,
                                disabledContainerColor = colors.surface2,
                                disabledContentColor = colors.textMuted)) {
                            Icon(Icons.AutoMirrored.Filled.Send, contentDescription = "发送",
                                modifier = Modifier.size(20.dp))
                        }
                    }
                }
                if (state.voiceListening) {
                    Text(
                        "● 正在聆听" + if (state.voicePartial.isNotBlank()) "：${state.voicePartial}" else "…",
                        fontSize = 11.5.sp, color = colors.primary,
                        modifier = Modifier.padding(start = 4.dp, top = 4.dp),
                    )
                }
            }

            val err = state.composerError ?: state.voiceError
            if (err != null) {
                Text(err, fontSize = 11.5.sp, color = colors.critical,
                    modifier = Modifier.padding(start = 4.dp, top = 6.dp))
            }
            Spacer(Modifier.height(4.dp))
            Row(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                Readout("max_tokens", state.maxOutputCap.toString(), colors)
                Readout("输入上限", if (state.inputLimit > 0) formatNum(state.inputLimit) else "—", colors)
                ThinkLevelPicker(state, colors)
                if (!state.callMode) {
                    IconButton(onClick = onCall, enabled = eng != null && !state.generating,
                        modifier = Modifier.size(32.dp)) {
                        Icon(Icons.Filled.Call, contentDescription = "语音通话",
                            tint = if (eng != null) colors.textSecondary else colors.textMuted,
                            modifier = Modifier.size(16.dp))
                    }
                    Text("语音通话", fontSize = 11.5.sp, color = colors.textSecondary)
                }
                TextButton(onClick = { state.clearChat() }, enabled = !state.generating,
                    contentPadding = PaddingValues(horizontal = 8.dp, vertical = 4.dp)) {
                    Text("清空对话", fontSize = 12.5.sp, color = colors.textSecondary)
                }
            }
        }
    }
}

/** Hands-free call panel: listen -> ask -> speak -> listen. */
@Composable
private fun VoiceCallPanel(state: AppState, colors: VkopColors) {
    Surface(color = colors.surface2, shape = RoundedCornerShape(16.dp),
        modifier = Modifier.fillMaxWidth()) {
        Column(Modifier.padding(12.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                CircularProgressIndicator(Modifier.size(14.dp), strokeWidth = 2.dp, color = colors.primary)
                Text(state.callStatus.ifEmpty { "通话中" }, fontSize = 13.sp,
                    fontWeight = FontWeight.SemiBold, color = colors.textPrimary,
                    modifier = Modifier.weight(1f))
                FilledIconButton(onClick = { state.endVoiceCall() }, modifier = Modifier.size(40.dp),
                    colors = IconButtonDefaults.filledIconButtonColors(
                        containerColor = colors.critical, contentColor = colors.surface1)) {
                    Icon(AppIcons.Stop, contentDescription = "挂断", modifier = Modifier.size(18.dp))
                }
            }
            if (state.callTranscript.isNotBlank()) {
                Text("你：${state.callTranscript}", fontSize = 12.5.sp, color = colors.textSecondary,
                    modifier = Modifier.padding(top = 6.dp))
            }
            if (state.voicePartial.isNotBlank()) {
                Text("… ${state.voicePartial}", fontSize = 12.5.sp, color = colors.primary,
                    modifier = Modifier.padding(top = 4.dp))
            }
            if (state.callReply.isNotBlank()) {
                Text(speakable(state.callReply).take(400), fontSize = 12.5.sp, color = colors.textPrimary,
                    maxLines = 6, modifier = Modifier.padding(top = 4.dp))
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

/** A read-only key/label value readout, like web_ui.html's `<span class="k">`. */
@Composable
private fun Readout(label: String, value: String, colors: VkopColors) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Text(label, fontSize = 11.5.sp, color = colors.textMuted, modifier = Modifier.padding(end = 3.dp))
        Text(value, fontSize = 11.5.sp, color = colors.textSecondary, fontWeight = FontWeight.SemiBold)
    }
}

private fun formatNum(n: Int): String = String.format(java.util.Locale.ROOT, "%,d", n)
