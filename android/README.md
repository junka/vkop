# Android 移植

`android/` 把 vkop 的 LLM 推理引擎编成 Android 原生共享库 `libvkop_jni.so`，并带一个最小的 Android App（`com.vkop.llm`）：
本地聊天界面 + 内置一个 OpenAI 兼容的 HTTP 推理服务（`/v1/chat/completions`、`/v1/models`、`/health`）。
推理走的是和 `llm_serve` 同一个 `vkop::llm::InferenceServer`（从 `llm/exporter/driver/llm_serve.cpp` 抽到
`llm/exporter/driver/inference_server.hpp`），所以 chat template、前缀复用、分块 prefill、采样、停止符、流式 UTF-8 delta 全部共享。

## 需要什么

- JDK 17（Gradle 8.9 不能跑 JDK 25）
- Android SDK：`platform-tools`、`platforms;android-34`、`build-tools;34.0.0`
- NDK 27.0.12077973
- 设备/模拟器支持 Vulkan 1.2（`minSdk = 33` 起系统 `libvulkan.so` 导出 `vkWaitSemaphores`/`vkResetQueryPool` 等 1.2 入口；vkop 的可选高级路径仍按设备能力动态开关）

```sh
export ANDROID_HOME=$HOME/android-sdk
export ANDROID_NDK_HOME=$ANDROID_HOME/ndk/27.0.12077973
export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
echo "sdk.dir=$ANDROID_HOME" > android/local.properties     # 不提交
```

## 构建

### 1. CMake + NDK 直接交叉编译（不需要 Gradle）

```sh
cmake -S android/app/src/main/cpp -B build-android -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-33 \
  -DANDROID_STL=c++_static -DCMAKE_BUILD_TYPE=Release
cmake --build build-android -j8
# → build-android/libvkop_jni.so
```

根 CMakeLists 为 Android 加了这些开关：
- `ANDROID=ON` 时 `VKOP_BUILD_SHADERS` 默认 `OFF`（glslc / Python 是主机工具；shader 已内嵌在每个 `.vkopbin` 制品里）、host-only 可执行文件/测试/benchmark 默认关闭；
- `USE_PLATFORM_ANDROID=ON` 时自动定义 `VK_USE_PLATFORM_ANDROID_KHR`，并关闭 XCB/XLIB（Android 也定义 `__linux__`，不能走桌面 Linux 分支）；
- `third_party/utf8proc/` 是随仓库的 utf8proc 2.9.0 源码，交叉编译且无系统 `libutf8proc` 时由 `llm/tokenizer/CMakeLists.txt` 编成私有静态库（不依赖 host 的 pkg-config）；
- `core/Tensor.hpp` 在 Android 上走可移植的 fp16 转换路径（NDK 默认目标没有 f16c / armv8.2-fp16 指令）；
- `vulkan/VulkanLib.cpp` 在 Android 上 `dlopen("libvulkan.so")`，并在符号不存在时回退到 `vkGetInstanceProcAddr(VK_NULL_HANDLE, name)`。

### 2. Gradle 构建 APK

```sh
cd android
./gradlew assembleDebug --offline    # 或联网一次让它拉依赖
# → app/build/outputs/apk/debug/app-debug.apk（arm64-v8a + x86_64）
```

Gradle 用 `externalNativeBuild` 调同一个 `android/app/src/main/cpp/CMakeLists.txt`，`abiFilters = arm64-v8a, x86_64`，C++ 静态链接（STL `c++_static`），APK 里只多带两个 `libvkop_jni.so`。

## 模型制品

App 默认从 `/storage/emulated/0/Android/data/com.vkop.llm/files/models/` 读取（界面里可改路径）：
- `llm.vkopbin`：`onnx2vkop` 转出的 LLM 图（shader 内嵌）
- `embed_tokens.bin`：`llm/server/embed_table.py` 抽出的 fp16 `[vocab, hidden]`
- `qwen3_vl.bin`：`llm/tokenizer/tokenizer_to_bin.py` 产出的 tokenizer（含 chat template）

```sh
adb push llm.vkopbin embed_tokens.bin qwen3_vl.bin \
  /storage/emulated/0/Android/data/com.vkop.llm/files/models/
```

模型文件需要**用当前构建的 shader 归档重新转换**（与桌面 `llm_serve` 同一要求），换个设备 shader 路由按运行时设备能力自动选。

## App 怎么用

界面用 Jetpack Compose 重写，能力和操作对齐桌面 `llm/server/web_ui.html`：

- **对话**：流式输出、`<think>` 思考过程折叠、Markdown 渲染（标题/列表/表格/代码块+复制/链接/引用/删除线）、`<tool_call>` 工具调用块、每条回复的输入/输出 token、TTFT、TPOT、KV 复用/新算、结束原因；固定 system prompt（与桌面 `web_ui.html` 相同的中文语言规则）、送模型的中文消息末尾追加语言后缀、「思考强度」下拉（关闭/低/中/高/最高，映射成 system prompt 末尾的推理深度指令，与桌面一致）；`max_tokens` 与「输入上限」（= `max_kv - max_output`）为只读读数，不再由对话页每次编辑；单条消息超过 `max_kv - max_output` 时用引擎 tokenizer 精确计数并在发送前拦下（消息留在输入框），历史超出窗口时从最旧的 user+assistant 轮次裁剪并显示提示（同桌面 `web_ui.html` 的滑动窗口）；发送/停止/清空对话；支持选图（≤8 张 / 32 MB，用 `visual.vkopbin`）。历史按模型原始流回显，保证 KV 前缀逐字节复用。
- **语音**：输入区采用微信式布局（左侧附加按钮、圆角输入框、右侧麦克风/发送/停止按钮）。点麦克风调用系统 `SpeechRecognizer` 做语音转文字，识别中实时把结果写回输入框（需授予 `RECORD_AUDIO`，纯系统识别、不依赖模型制品）；「语音通话」按钮进入免手持循环：聆听 → 发送给本地模型 → 用系统 `TextToSpeech` 播报回复（Markdown 已剥离）→ 继续聆听，面板内可随时挂断。识别不到语音时自动重新聆听。
- **状态**：引擎统计每 2 秒刷新（`kv_rows / max_kv` 占用条、设备堆/预算或显存、系统内存、KV 前缀命中率、解码速度、token 总计）、TTFT / TPOT 柱状图、模型状态与最近请求表。
- **设置**：默认只显示模型与制品（三个制品路径 + 视觉塔开关与路径、加载/卸载模型、引擎状态与模型目录）。`max_kv` / `kv_kind` / `prefill_chunk` / `max_output`（对应桌面 `--max-output`，默认 1024，下一轮对话生效）以及本地 HTTP 服务的 host/port 启停都是调试用的，收在折叠的「高级设置（调试）」里，默认不展示。本地 OpenAI 兼容服务与桌面一样把请求的 `max_tokens` 截到 `max_output`，并在 `/v1/models` 暴露 `max_input_tokens` / `max_tokens`、`/health` 暴露 `max_kv` / `max_output`。

1. 先在 **设置** 里确认制品路径（默认在 `/storage/emulated/0/Android/data/com.vkop.llm/files/models/`），点 **加载模型**（首次加载会编译 Vulkan pipeline，需要一段时间；可设 `VK_PIPELINE_CACHE=1` 走 `<model>.pcache`）。
2. 回到 **对话** 输入消息（**停止** 中断本轮，**清空对话** 清空历史与 KV 前缀）。
3. 需要从局域网调用 HTTP 服务时（调试用，默认折叠）：在设置的「高级设置（调试）」里把 host 改成 `0.0.0.0`（默认 `127.0.0.1`，仅本机），点 **启动服务**。之后：

```sh
curl http://<手机IP>:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"vkop-local","messages":[{"role":"user","content":"你好"}],"stream":true}'
```

接口与 `llm/server/anthropic_server.py` 的 OpenAI-compatible 子集对齐：
- `POST /v1/chat/completions`：`messages`、`max_tokens`（或 `max_completion_tokens`）、`temperature`、`thinking_level`（0–4，可选，追加 system 推理深度指令，同 `web_ui.html`）、`top_k`、`top_p`、`repetition_penalty`、`stream`（SSE，`data: {...}\n\n` 与 `data: [DONE]`）；非流式返回 `chat.completion` + `usage`。
- `GET /v1/models`、`GET /health`（返回设备名与 KV 窗口）。
- 同一时刻只处理一个生成（引擎单线程 + `synchronized`，HTTP 请求与 UI 共用同一引擎）。

## JNI 边界

```text
Kotlin: MainActivity / HttpServer（线程/JSON/HTTP）
  │  LlmEngine（@Synchronized 封装，UTF-8 <-> String）
  │  NativeLlm（object + @JvmStatic，external 方法与 vkop_jni.cpp 的 Java_com_vkop_llm_NativeLlm_* 一一对应；
  │  消息按「每条消息的 part 区间」传扁平数组，图片字节随同一次 JNI 调用进 native，走 GENM/COUNTM 同款多模态路径）
C++: android/app/src/main/cpp/vkop_jni.cpp
  └─ InferenceServer / Engine（同 llm_serve）
       ├─ libvkop.a（Vulkan 后端，符号全部 dlopen 运行时解析）
       ├─ libvload.a（.vkopbin 加载）
       └─ libtokenizer.a + utf8proc_vendored（tokenizer）
```

- 没有 C++ 异常穿出 JNI：失败抛 Java `RuntimeException`，生成中途出错且前缀不可信时与 `llm_serve` 一样调用 `invalidate_prefix_state()`。
- `nativeStats` 返回与 `llm_serve` STATS 帧同字段的 JSON（KV/显存预算/分页/复用计数/视觉计数），native 在每轮生成、reset、create 后刷新缓存，面板轮询不会卡在生成锁上；`nativeSupportsImages` 对应 READY 的视觉能力位。
- Kotlin/Java `String` 在 JNI 里按 UTF-16 逐码点转成真正的 UTF-8（`GetStringUTFChars` 的 modified UTF-8 会把 emoji 弄坏）；流式 `DELTA` 以 `byte[]` 回传，Kotlin 侧用 `StandardCharsets.UTF_8` 解码，跨 token 拆开的 codepoint 由 native 的 `emit_delta` 处理。
- 引擎和 Vulkan 层的 `printf` 日志在首次 JNI 调用时重定向到 logcat（tag `vkop`）：`adb logcat -s vkop`。

## 已验证 / 未验证

| 部分 | 状态 |
| --- | --- |
| `libvkop.a` / `libvload.a` / `libtokenizer.a`（NDK arm64-v8a、x86_64） | ✅ CMake + Ninja 交叉编译通过 |
| `libvkop_jni.so`（arm64-v8a、x86_64） | ✅ 链接通过，8 个 JNI 符号导出，仅依赖 libc/libm/libdl/liblog/libandroid |
| `app-debug.apk`（Compose UI、含 `classes*.dex`、双 ABI `.so`、manifest minSdk 33） | ✅ Gradle `assembleDebug --offline` 通过 |
| 流式拆分器（think/text/tool_call）与 Markdown 块解析器 | ✅ 主机 Kotlin 单测脚本通过 |
| 桌面 `llm_serve`（抽取 `InferenceServer` 后） | ✅ 主机编译通过，行为未改 |
| 真机 / 模拟器运行（Vulkan 设备、加载、生成、HTTP） | ❌ 未在设备上验证（当前环境无 adb 设备） |

### 已知注意事项

- 设备必须有 Vulkan 1.2 驱动且支持 vkop 需要的 compute 能力；软件实现（SwiftShader/llvmpipe）会被 `Engine` 拒绝（`no valid vulkan device`）。
- `VK_PIPELINE_CACHE=1` 默认开会把 `.pcache` 写到模型旁边；Android 外部文件目录可写，但首次仍要编译全部 pipeline。
- 大模型（如 2B fp16 ~3.4GB + embed ~600MB + KV）需要足够 RAM/VRAM；小模型可用 int8/w4 制品，KV 窗口用 `--max-kv auto` 的等价默认（当前 JNI 传 `maxKv=0, kvBudgetMb=0`，按设备堆 25% 自动定窗口）。
- 后台/切屏时 Android 可能回收前台进程；长时间服务建议保持 App 在前台（当前未实现 foreground service）。
