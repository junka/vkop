# benchmark

## vkbench — CNN 分类基准

GPU-only 推理（CPU 利用率 < 2%，耗时在 batch cmd 提交），100 轮取平均。

```bash
# 下载并转换模型
python3 model/download_models.py
python3 -m onnx2vkop.cli -i onnx_models/resnet50.onnx [-q int8]

# 运行
DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/lib \
VK_ICD_FILENAMES=/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json \
./build/benchmark/vkbench onnx_models/resnet50_fp16.vkopbin <image.jpg> benchmark/imagenet_classes.txt
```

macOS 注意：`DYLD_*` 必须写在启动命令上（env 前缀）；经 `/usr/bin/env`、`bash -c` 继承会被 SIP 剥掉，dlopen 失败后 SIGSEGV。vkbench 的 INFO（`avg time` 等）在 stdout，`[graph] …` 在 stderr。

`VKOP_CNN_PROFILE=1` 在基准结束后输出 inference avg/p50/p90/p99、preprocess、postprocess 分解；per-op GPU 计时和 H2D/D2H 统计由 `vkop-bench --profile-out` 提供。

## vkop-bench — 通用驱动

不挑模型、不需要外部数据（dtype 匹配的随机输入，或 `--load-inputs` 的 `.npy`）：

```bash
build/benchmark/vkop-bench <model.vkopbin> [options]
```

| 选项 | 作用 |
|---|---|
| `--iters N` / `--warmup N` | 计时 / 预热轮数（默认 10 / 3） |
| `--precision fp16\|fp32` | 图精度（默认 fp16） |
| `--backend buffer\|image` | 运行时后端（默认 buffer），不匹配报可读错误并提示 `--backend image` |
| `--shape name:d1xd2x...` | 动态输入 resize，可重复 |
| `--seed N` | 随机输入种子（默认 `0xc0ffee`，可复现） |
| `--load-inputs DIR` / `--save-outputs DIR` | 喂 `.npy` / 末轮输出裸 `.bin`（逐字节 A/B 用） |
| `--profile-out FILE` | 逐 op GPU 计时 JSON（隐式开 submit profiling） |
| `--list-devices` / `--device N` | 列出 / 选择物理设备（DISCRETE > INTEGRATED > VIRTUAL > CPU） |
| `--list-inputs` / `--time-load-only` | 打印输入信息 / 只测 `LoadModel` |

相关环境变量（逻辑都在 libvkop）：

| 变量 | 作用 |
|---|---|
| `VK_PIPELINE_CACHE=1` | pipeline 序列化到 `<model>.vkopbin.pcache`（要配 `MESA_SHADER_CACHE_DISABLE=1` 才量得出差别） |
| `VKOP_SHADER_DEBUG=1` | 逐 op 打 shader 来源 hit/miss |
| `VKOP_SUBMIT_PROF=1` | 逐 op GPU 时间到 stderr |

### RenderDoc 捕获

推理路径是纯 headless compute（无 swapchain、无 present），RenderDoc 的 F12 / 按帧号捕获都没有"帧"可抓；唯一可靠入口是 in-app API（`vulkan/Renderdoc.hpp`），在 `Runtime::Run()` 边界开合。相关环境变量：

| 变量 | 作用 |
|---|---|
| `VKOP_RDOC=1` | 打开捕获机制（未在 RenderDoc 下启动时打一条 warning 并静默跳过）；同时隐式打开 debug 标注 |
| `VKOP_RDOC_RUN=<n>` | 只捕获第 n 次 `Runtime::Run()`（1 起；默认 1。bench 有 warmup，要抓计时轮就设成 warmup+1） |
| `VKOP_DEBUG_LABELS=1` | 单独开 debug_utils 标注（不开捕获）：每次 dispatch 前插节点名 label，Event Browser 里能看到 `Matmul /q_proj` 而不是 `vkCmdDispatch #512` |
| `VKOP_NO_HOST_IMAGE_COPY=1` | 关掉 `vkCopyMemoryToImageEXT` 直拷路径（其宿主指针没有 VkDeviceMemory，capture 无法快照），退回 staging 拷贝 |
| `VKOP_STRICT_FLUSH=1` | VMA 构建下把 coherent 内存的 flush/invalidate 变成显式 `vkFlushMappedMemoryRanges`（RenderDoc 只能从 map/unmap/flush 事件重建宿主写入；`build/` 非 VMA 构建本来就会发，不需要它） |

标准流程（Windows，`build/` 为 USE_VMA=OFF）：

1. RenderDoc 启动 `build\bin\Release\vkop_bench.exe`（或 bench_matmul 微基准，dispatch 少、无 GB 级权重，是首选调试目标）。
2. 进程环境设 `VKOP_RDOC=1` `VKOP_RDOC_RUN=4`（warmup 3 轮后抓第 4 轮 = 首个计时轮）。
3. capture 落盘后在 RenderDoc 的 Event Browser 里按 label 找到目标 op，Shader 窗口可源码级单步（SPIR-V 全部带 `-g` 且无优化，`OpSource` 内联了完整 GLSL）。
4. coop/sg 变体单步支持弱；`VKOP_NO_COOP=1` 可退回非 coop 路径对照。

Shader 只从模型内嵌归档来，**运行期没有替换 shader 的开关**：profile 跑的就是部署跑的 kernel，换 shader 必须重转。`Model.kernel_plans` 把 per-op kernel 选择写进文件，Python 筛归档、C++ 查 key 共用一张表，漂移即硬失败。

## bench_route — MatMul / Attention route 扫描（route 调优用这个）

对每个 shape 枚举 knob 能引导到的所有 route（`VKOP_KSPLIT_Q` × `VKOP_KSPLIT_WIDE` auto/off/on × `VKOP_KSPLIT512`，m>1 再加 `VKOP_NO_TILE`），按实际录下的 route（tag/q/wide/grid）去重，和 selector 自己的选择对比：

```bash
VKOP_NO_COOP=1 build/benchmark/bench_route --weight int8            # 默认 qwen3-2b 五个 decode shape
VKOP_NO_COOP=1 build/benchmark/bench_route --weight int4 --m 4 --shapes 2048x2048,6144x2048 --csv out.csv
```

- 起点是当前环境的 knob，所以 `*` 行就是这个环境下真实运行会选的 route；`+` 是最快且结果正确的 route；summary 里收益 >5% 的标 `<- retune`。
- **计时用 chain**：同一个 op 在一个 command buffer 里背靠背录 n 次（中间 pipeline barrier，和 graph runtime 的 level 一样），一对 timestamp 包住整段。n 自适应到每个样本 ≥ `--target-ms`（默认 40 ms）。原因：560X 上单次 dispatch 有约 0.38 ms 的地板（GPU 空闲降频），chain 太短（32 次、约 5 ms）也测不准。chain 轮流使用多份权重（独立 op，相当于不同的图节点），让工作集 ≥ `--ws-mb`（默认 64 MB），避免从 L2 读。
- 候选按轮交错采样（奇数轮倒序），先跑一轮丢弃的热身，报中位数和 spread。
- 每个候选的输出都和 fp32 CPU 参考对比，误差超过 2e-2 标 `WRONG`，不参与选最优。
- 实测和模型 `VKOP_SUBMIT_PROF` 的 per-op 时间对得上：bench 偏慢 5–10%，ranking 不受影响。
- **Attention 子命令**：`bench_route attention [--shapes qwen3-2b|S:PAST,...] [--heads H:Hkv:D] [--wgs auto,64,...]`。用的是 LLM driver 的 KV-cache 形态：cache 预分配到 kv_len，present 通过 `alias_gpu_buffer` 和 cache 共用同一块 buffer（in-place）。候选通过 op attribute 引导：`flash`（`flash=1` 同时把 `flash_min_rows`/`flash_min_wgs` 降到 1，是真正的强制）、`kv_split`、`kv_split_wgs`；按 `route_info()`（tag + split 数）去重。默认 preset 覆盖 decode 256..16k、S=16/64 小块、256 行 prefill chunk。校准：dec@32 的 row 为 46–51 µs，模型内约 44 µs/层。
- 笔记本长时间满载会降频（`pmset -g therm` 的 `CPU_Speed_Limit` 降到 36–58 时，560X 的绝对时间整体慢约 1.7 倍，长 shape 的 spread 会到 50% 以上）。交错采样能保住排序，但绝对值要在 `CPU_Speed_Limit = 100` 时再读。

## bench_matmul — MatMul GEMV 微基准

decode 形状 fp16 buffer 后端（Qwen3-2B 投影权重形状），走真实 MatMul op + replay cache。
每个形状打两行：`gpu`（op 自己 recording 里的时间戳跨度 = 一次 dispatch 的 kernel 时间）
和 `wall`（同一批 submit 的宿主墙钟平均，含 R 次 `vkQueueSubmit`）。**只有 gpu 行是带宽
测量**；wall/gpu 比值 >1 说明宿主喂不满队列（submit-bound），≈1 才是 kernel 受限。
附带 memcpy 带宽上限（默认 256MB，`BENCH_MEMPROBE_MB` 可调）和空提交开销两个参照。

权重默认在 correctness probe 之后换成 LCG 随机字节再重新上传（`BENCH_PATTERN=1` 保留
列斜坡用于 A/B）；probe 本身始终跑，不再像旧 `BENCH_RANDOM=1` 那样被跳过。

```bash
# 构建：x86_64 g++-14，链 libvkop + libvload，-DVKOP_DEV_SHADER_ARCHIVE 指向
# build/vkop_shaders.bin（libvkop 不带 SPIR-V），完整命令见源码头注释
# CMake 目标产物在 build/benchmark/bench_matmul；仓库根的 build/bench_matmul 是
# 手工 g++ 命令的产物，不随 cmake --build 更新（拿旧二进制测过一轮，见下）
#
# 运行（x86_64 二进制用 /usr/local 的 Vulkan SDK 栈，不是 /opt/homebrew）：
DYLD_FALLBACK_LIBRARY_PATH=/usr/local/lib \
VK_ICD_FILENAMES=/usr/local/etc/vulkan/icd.d/MoltenVK_icd.json \
VKOP_NO_COOP=1 ./build/benchmark/bench_matmul   # 或 ... K N [reps] 自定义形状
```

2026-10-21 实测（AMD Radeon Pro 560X，MoltenVK x86_64，reps=30，correctness probe 全过）
**旧口径：下表全是 wall 平均，含 host submit，不是 GPU 带宽**（见「计时口径修正」）：

| 项 | 耗时 | 带宽 |
|---|---|---|
| memcpy 256MB（读+写） | 7.43 ms | 72.2 GB/s |
| 空提交开销 | 0.024 ms | — |
| q/k/v/o K=2048 N=2048 | 0.311 ms | 27.0 GB/s |
| gate/up K=2048 N=6144 | 0.842 ms | 29.9 GB/s |
| down K=6144 N=2048 | 0.940 ms | 26.8 GB/s |
| lm_head K=2048 N=151936 | 19.50 ms | 31.9 GB/s |

### 计时口径修正（2026-11-18，560X）

三件事，按发现顺序：

**1. 旧的 `BENCH_GPU_TS=1` 括号式时间戳在这台机器上是坏的。** 它把一对空 command
buffer（只含 reset+timestamp）提交在 replay 循环前后，量「队列跨度」。实测同一形状
（int8 K=2048 N=2048，4.19MB）：reps=1 → 0.005ms、reps=10 → 0.001ms（**7654 GB/s**，
本机拷贝上限 71 GB/s）、reps=100 三次独立跑 → 0.010 / 0.168 / 0.340ms（34x 散布）。
采样点根本没落在被量的工作上。**此前基于它得到的「q/o GPU≈0.16ms、host≈0.13ms、
~0.10ms 固定 GPU 启动成本、对 q 不敏感」全部作废，需要用新口径重测。**

改成 runtime 自己在用的机制：`Operator::set_prof_query(pool, base)`，时间戳写在 op
recording 内部（`VKOP_SUBMIT_PROF` 同一条路径），CACHED replay 每次重新发射同一对
query，循环结束后读到的是**最后一次 replay** 的跨度。新口径稳定且物理：

| 形状（权重字节） | gpu | GB/s | wall | wall/gpu |
|---|---|---|---|---|
| int8 K=2048 N=2048（4.19MB） | 0.217–0.249 ms | 17–19 | 0.39–0.57 ms | 1.7–2.4x（submit-bound） |
| fp16 K=2048 N=2048（8.39MB） | 0.335 ms | 25.0 | 0.581 ms | 1.73x |
| int8 K=2048 N=16384（33.5MB） | 0.510–0.825 ms | 40–66 | 0.68–0.76 ms | 0.74–1.48x |
| int8 K=2048 N=151936（311MB） | 5.719 ms | 54.4 | 5.606 ms | 0.98x（gpu-bound） |
| fp16 K=2048 N=151936（622MB） | 13.511 ms | 46.1 | 10.750 ms | 0.80x |

参照：1GB memcpy 30.273ms = **70.9 GB/s**（读+写口径，另一次 71.9），空提交 0.0158ms。
311MB 的 int8 lm_head 拿到上限的 77%，量级对了。

注意 gpu 是**单次采样**（最后一次 replay），wall 是 reps 平均，所以大形状上 wall/gpu
会 <1（fp16 lm_head 0.80x）——那是方差，不是负 host。沿用本 README 的 min-of-3 口径。

**2. wall 当 GB/s 打印是错的。** 小 decode 形状上 host submit 占 wall 的 40–60%
（4.19MB int8：wall 0.39–0.57ms vs gpu 0.22–0.25ms）。现在 wall 行显式标 `wall`，
并给 wall/gpu 比值而不是差值（差值在 gpu-bound 形状上会是负数）。

**3. 可压缩权重：默认换成随机，但本机没测出差异。** 旧默认权重是列斜坡
（每列 7 个重复字节值），在会压缩内存的部件上不是带宽激励。现在 probe 跑完再换随机
字节重传（`copyToGPU` 上传后会 clear+shrink 宿主 vector，refill 前必须 resize，否则
第二次上传 memcpy 空指针 → SIGSEGV，踩过）。但 560X 上 A/B 落在方差内：

| 形状 | 随机 | 斜坡（`BENCH_PATTERN=1`） |
|---|---|---|
| int8 4.19MB | 0.230 / 0.217 ms | 0.237 / 0.232 ms |
| int8 33.5MB | 0.825 / 0.510 ms | 0.923 / 0.843 ms |

GCN 的 DCC 压的是 image，不是 storage buffer 读，所以这张卡从来没压过斜坡。
**此前「104 GB/s 超物理读数是可压缩权重造成的」归因错误**——那是第 1 条的坏时间戳。
默认保留随机填充是为了去掉这个假设，不是为了修一个本机测到的伪影。

## bench_matmul_fp8 — fp8 weight-only 解码 A/B

`bench_matmul_i8` 的 fp8 版本：形状、op、路由完全相同，只有权重张量的
`elem_kind` 从 int8 换成 `float8e4m3fn`。两个二进制在同一台机器上跑，差异就
只剩「字节→float」这一步。

```bash
# b3（Ada）。VKOP_ADA_ARCHIVE 是必需的：CMake 烧进去的归档路径是构建机的
# 绝对路径，拷到 b3 上不存在（/home/gwm 对 wjj 不可读）。
export VKOP_ADA_ARCHIVE=/tmp/vkop_shaders.bin
bench_matmul_fp8 1 896 4864 40                     # E4M3
VKOP_FP8_E5M2=1 bench_matmul_fp8 1 896 4864 40     # E5M2
VKOP_BDA=1      bench_matmul_fp8 1 896 4864 40     # BDA 寻址
VKOP_KSPLIT512=1 bench_matmul_fp8 1 896 4864 40    # 512-lane
```

**格式由模型决定，不由 bench 决定**。`VKOP_FP8_E5M2` 只是把 bench 构造的权重
张量标成 `kFloat8E5M2`，走的是和真实模型完全不动的同一条链：

```
.vkopbin tensor 类型  float8e4m3fn / float8e5m2
  → core/runtime.cpp      set_elem_kind(kind)
  → ops/Matmul.hpp        weight_fp8 = E4M3 || E5M2; para_.fp8_e5m2 = (== E5M2)
  → matmul.comp           uPC.e5m2 → fe4m3vec4 / fe5m2vec4
```

两条 fp8 网格共用一个 kernel、一条路由、一个 push-constant 分叉，没有硬编码。

2026-11-11 实测（RTX 4000 Ada，M=1，K=896 N=4864，reps=40，min-of-3，
correctness probe 全过）。「软件解码」那一行用同一个二进制、同一份 archive
去掉 5 个 `_fp8_hw_` key 后跑，所以两行只差解码指令：

| 变体 | 吞吐 |
|---|---|
| fp8 软件解码（无 fp8 key） | 38.0 GB/s |
| fp8 E4M3 硬件 | 111.0 GB/s |
| fp8 E5M2 硬件 | **127.9 GB/s** |
| fp8 E4M3 硬件 + BDA | 107.8 GB/s |
| fp8 E5M2 硬件 + BDA | 114.2 GB/s |
| fp8 E4M3 硬件 + 512-lane | 138.5 GB/s |
| fp8 E5M2 硬件 + 512-lane | **144.4 GB/s** |
| int8 对照 | 87.4 GB/s |

硬件解码约为软件解码的 3 倍（111 vs 38），512-lane 上到 144。int8 在同一
shape 只有 87，所以 fp8 硬件路径已经比 int8 更快——一次向量 `OpFConvert`
比 int8 的逐元素 XOR+convert 更省。

**数值波动**：同一配置在不同会话间会漂 ±10%（512-lane 一档见过 131–147），
是 GPU 时钟而非 kernel 差异。上表是一次 min-of-3 会话内的数据，跨表比较
请以「同一行内」的相对关系为准。

交错 A/B（同一进程各跑 5 轮，E4M3 / E5M2 交替）：

| run | E4M3 | E5M2 |
|---|---|---|
| 1 | 117.0 | 123.7 |
| 2 | 115.8 | 130.5 |
| 3 | 116.9 | 122.6 |
| 4 | 116.5 | 128.9 |
| 5 | 110.4 | 128.2 |

E5M2 稳定快 6–12%。两者的解码指令数相同（每权重 1 字节、一次 32 位加载 +
一条 `OpFConvert %v4float`），所以差距不在解码本身，而在两条网格把同一份
权重字节解释成不同的数值之后，后续 fp16 累加的取值范围和舍入不同。
**没有进一步归因**——要断言是哪一段，得单独做 profile，这里不猜。

**prefill（M≥16）没有收益，也不需要补**：那时路由切到 `tiled`，用通用
`buffer_matmul_fp16` 模块（软件解码），但 tiled 已经是 shared-memory /
计算受限，实测 fp8 与 int8 持平：

| M | fp8 E4M3 | int8 |
|---|---|---|
| 16 | 38.6 | 41.6 |
| 32 | 38.4 | 41.1 |
| 64 | 39.9 | 40.6 |
| 128 | 21.8 | 22.8 |

所以 `buffer_matmul_fp8_hw_fp16`（通用 fp8 模块）目前在 archive 里是冗余的：
只有 WIDE 系列真正被 host 用到。留着它是因为 tiled kernel 的 `unpack_w8` 在
`-DFP8_HW` 下同样会走硬件解码，将来若 tiled 变成解码受限可以直接接上。

## bench_matmul_fp8a8 — fp8 x fp8（图里给 fp8 激活）的引擎级校验

`bench_matmul_fp8` 的姊妹：那条是 fp16 激活 x fp8 权重（weight-only 解码），
这条是**两个操作数都是 fp8**——转换器 `Fp8A8ActivationFold` 把 Q/DQ 折进节点后
的形态，路由 `kCoopmatFp8`（`shaders/buffer/matmul_coop_fp8.comp`）。

它走的是完整的引擎路径（`ops::create_from_type` + `onExecute` + replay），所以
除 kernel 算术外，还校验路由选择、descriptor 绑定、`a_scale` 是否进了 epilogue、
以及 pack 尾。kernel 级（直接驱动 SPIR-V）的探针是
`tools/float8_probe/f8_a8_matmul.cpp`。

```bash
export VKOP_ADA_ARCHIVE=/tmp/f8bench/vkop_shaders.bin
bench_matmul_fp8a8                                  # 默认 Qwen2.5-0.5B 形状, M=1
bench_matmul_fp8a8 256 1024 2048 20                 # M K N reps
VKOP_FP8_E5M2=1 bench_matmul_fp8a8 1 2048 512       # E5M2 臂
VKOP_BDA=1      bench_matmul_fp8a8 1 2048 512       # BDA 臂
F8_BIGINT=1     bench_matmul_fp8a8 1 4864 512       # 整数操作数: 累加上限探针
```

**没有 force 开关**：一旦设备列出 fp8 MMA，路由就无条件选中（fp8 激活没有别的
消费方），所以不存在 `VKOP_COOP_FP8`。

**精度口径（重要）**：b3 / RTX 4000 Ada 的 fp8 cooperative matrix 声明 FLOAT32
累加器，但多次 MMA 之间的累加链是窄的——**累加和越大越丢精度**（和 >2^13 开始，
交替符号让和恒为 0 时 K=65536 仍精确）。kernel 用 `ACC_SEG=16` 分段累加修掉：
每 16 个 K-tile flush 到 shared、用普通 fp32 寄存器累加、清零重来。修前 K=4864
相对误差 2.44%，修后 0.014%，代价约 **10%**（2048×4864×2048: 17.55 vs 19.34
TF/s）——买 170× 的精度很划算，但**不是零**：早先测成零是因为当时整条引擎路径
受 scratch 放置拖累只跑到 ~2.9 TF/s，离 kernel 自身上限太远，去掉工作也看不出来。

bench 的容差据此分两档：默认 `1%`（真实量化量级的实测是 0–0.05%），
`F8_BIGINT` 放宽到 `5%` 作为上限探针。

**速率口径**：这条路由以前测到 2.6–2.8 TF/s，那是 **scratch 放置的问题，不是
kernel**——同一份 SPIR-V、同一套 grid，kernel 单独跑 16.2 TF/s。`MatMul` 的
scratch+pack 路径租的是 `HOST_VISIBLE|HOST_COHERENT`（无 `DEVICE_LOCAL`）的
buffer，在独显上落到系统内存，而 cooperative GEMM 每轮把整个 `M*N*4` 的 fp32
乘积写进去，于是每次都按 PCIe 传输付账。改成 device-local 后 2048³ 从
2.77 → 14.90 TF/s。

device-local 是 GPU 写的 buffer 唯一合理的落点，所以这个改动是全局做的；但**不是
每条路由都能拿到这个增益**。抽检的两条：

- fp16 `coopmat` 在设备有 SELF_PACK 构建时会选它（`coop_selfpack_ok`），kernel
  自己打包写输出、根本不做 scratch+pack，所以修复碰不到它（实测 M=2048
  K=2048 N=4096 前后完全一致）。
- int8 `coopmat_i8` 确实把整个 `M*N` fp32 写进 scratch，但它在 b3 上每次
  dispatch 要 15–28 ms，远未到带宽天花板，VRAM 与 host 的差别落在噪声里
  （15.4 vs 15.0 ms；28.7 vs 26.5 ms）。

→ `docs/vulkan-1.4-side-by-side.md`

### ksplit 512-lane 变体（已证伪，勿重试）

问的是：ksplit 的 shared-memory fold（`ks_flat` + barrier）若真有可榨的尾巴，
把 block 从 256 lane 加到 512（同 `ksplit_q` 列覆盖、K 切深翻倍）应该能看到收益——
这也是「要不要换 subgroup 实现」的前置实验。2026-10-22 实测（560X，`VKOP_KSPLIT512=1`，
17 个 MatMul 单测含 byte-WIDE 形状全过）：

**测量口径（踩过的坑）**：`bench_matmul K N [reps]`，M 来自 `BENCH_M`；不要写成
`M K N reps`——那样会变成 K=1/reps=大数，跑几分钟且量的是空 dispatch。中段 N 用
`reps=20` 只有 ~26ms 采样，方差可达 50%（N=16384 三次跑出 1.42/0.93/1.41）；本表全部
用 `reps=200`（小 N）/`reps=50`（大 N）、A/B 交错、min-of-3。另：同一进程里连跑四个内置
形状时 lm_head 曾出现 13.6ms 的坏点，独立三次与前后的内置跑均为 9.83–9.86ms——**单点
异常一律重测，不要拿一次采样下结论**。

fp16 WIDE，K=2048，min-of-3 交错（ms）：

| N | 256-lane | 512-lane |
|---|---|---|
| 8192 | **1.144** | 1.327 |
| 12288 | 1.660 | 1.650 |
| 16384 | **0.923** | 0.955 |
| 24576 | 1.391 | 1.372 |
| 32768 | 1.872 | 1.900 |
| 49152 | 2.830 | 2.864 |
| 65536 | 3.797 | 3.870 |
| 98304 | 5.935 | 5.947 |
| 131072 | 8.147 | 8.138 |
| 151936 | 9.830 | 9.810 |

int8 WIDE，K=896（真实量化模型路径），min-of-3 交错（ms）：

| N | 256-lane | 512-lane |
|---|---|---|
| 896 | 0.104 | 0.103 |
| 4864（gate/up） | **0.167** | 0.212（+27%） |
| 8192 | **0.283** | 0.314（+11%） |
| 16384 | **0.514** | 0.684（+33%） |
| 32768 | 0.458 | 0.477 |
| 65536 | 0.853 | 0.872 |
| 151936（lm_head） | 2.300 | **2.250** |

结论：**512-lane 没有可用收益，subgroup 归约不立项。**
- 大 N 上两者持平（fp16 151936：+0.2%；int8 151936：−2.2%），都在噪声边缘；fold+barrier
  的尾巴在带宽饱和形状上本就被别的 block 的 streaming 盖住，翻倍切深无油水。
- 中 N 段 512 明显更差（int8 N=4864/16384 掉 27%/33%），因为同 q 下 `n_slice` 翻倍、
  单 lane chunk 减半。
- 中 N 段的真正问题是 **q 下限 32 block 把切分推得太深**：int8 N=16384（q=32、n_slice=8、
  chunk=112）只有 28 GB/s，而 N=32768（q=64、n_slice=4、chunk=224）是 70 GB/s——两倍数据
  反而更快。这是 256-lane 自己的 q 启发式问题，与 lane 宽度无关，可作为独立后续实验
  （放开 32-block 下限、改用「chunk 长度下限」选 q）。
- 开关保留（默认关，探测失败自动回落 256-lane），仅作 fold-tail 对照工具。

### int8 q 选择的 block 下限：32 → 8

上表暴露的「int8 N=16384 只有 28 GB/s、N=32768 反而 70 GB/s」不是 lane 宽度问题，也不是
q 方向问题（方向修复早就在），而是 **block 下限 32 在中段把 K 切得太深**：`q` 搜索的
`while (q > 4 && UP_DIV(n/16, q) < 32) q /= 2` 会把 q 压到让 `n_slice` 翻倍、单 lane
chunk 减半。实测（560X，256-lane，`BENCH_INT8=1`，min-of-3；`VKOP_KSPLIT_FLOOR` 扫
4/8/16/32，ms）：

| N | floor 4 | floor 8 | floor 16 | floor 32（旧） |
|---|---|---|---|---|
| 4864 | 0.152 | **0.127** | 0.180 | 0.158 |
| 8192 | 0.243 | **0.133** | 0.271 | 0.287 |
| 16384 | 0.411 | **0.260** | 0.258 | 0.515 |
| 32768 | 0.474 | 0.473 | 0.479 | 0.461 |
| 65536 | 0.924 | 0.935 | 0.910 | 0.938 |
| 151936 | 2.34 | 2.35 | 2.333 | 2.341 |

大 N 的 ±3% 在 min-of-5 复测下消失（32768：0.533 vs 0.535；65536：0.879 vs 0.877；
151936：2.261 vs 2.242），因为那里 floor 已不再约束（q=256 本身就够 37 个 block）。
所以取 floor=8：中段 −20%…−50%，大 N 不动。floor=16 是陷阱——它在 N=8192 落到 chunk
112（0.271）、在 N=16384 落到 chunk 224（0.258），只覆盖一头。

顺带把 `VKOP_KSPLIT_Q` 变成真正的 override：以前 pin 住的 q 仍会被 floor 走回去，
N=16384 下 q=32/64/128 三个 pin 得到同一个数，就是这个原因。

实机验证（12 token）：输出逐 token 一致；`MatMul` 单测 18 项全过。fp16 WIDE 分支的下限
仍是 32（未动，实测 N=16384 已到 72.7 GB/s，不受此问题影响）。

### tile vs GEMV 交叉点（`tiled_min_m` profile 标定）

2026-10-25 实测（Mac 双卡：AMD Radeon Pro 560X `BENCH_DEV=0`、Intel UHD
Graphics 630 `BENCH_DEV=1`，均 MoltenVK x86_64，`VKOP_NO_COOP=1`；Windows
GTX 1070 为原生 NVIDIA 驱动，见表下 1070 条目；
`bench_matmul` / `bench_matmul_i8`，每个点 3 轮取最小，单轮仍是平均值，
Mac run-to-run 抖动可达 30–50%，改阈值前应按同一口径复测）。tile 一次固定
算满 `TILE_M=64` 行，所以 m 方向耗时平坦；split-K GEMV 每多一行多流一遍权重。
split-K 只在 `batch*m <= 8` 时启用，这条窗口决定了阈值的上限：

| 设备 | 权重 | K | N | GEMV 每行 | tile | 交叉点 |
|---|---|---|---|---|---|---|
| 560X | int8 | 2048 | 6144 | ~0.30 ms | 2.46 ms | ≈8 |
| 560X | int8 | 2048 | 151936 | ~4.4 ms | 64 ms | ≈14（超出窗口） |
| 560X | fp16 | 2048 | 6144 | ~0.65 ms | 2.26 ms | ≈4 |
| 560X | fp16 | 2048 | 151936 | ~8.3 ms | 48.3 ms | ≈6 |
| 1070 | int8 | 2048 | 6144 | 2.43 ms @m=8 | ~0.97 ms | ≈9（窗口边界） |
| 1070 | int8 | 2048 | 151936 | 11.1 ms @m=8 | ~18.1 ms | ≈9（窗口边界） |
| 1070 | fp16 | 2048 | 2048 | 0.29 ms @m=8 | 0.36 ms | ≈9（窗口边界） |
| 1070 | fp16 | 2048 | 6144 | 0.93 ms @m=8 | 0.82 ms | ≈7 |
| 1070 | fp16 | 2048 | 151936 | 21.9 ms @m=8 | 16.4 ms | ≈7 |
| UHD630 | int8 | 2048 | 6144 | ~1.4 ms | 21 ms | > 8 |
| UHD630 | int8 | 2048 | 151936 | ~14.8 ms | 500 ms | > 8 |
| UHD630 | fp16 | 2048 | 6144 | ~1.1 ms | 15 ms | > 8 |
| UHD630 | fp16 | 2048 | 151936 | ~22.7 ms | 360 ms | > 8 |

- 560X int8 在窗口内一直是 GEMV 更快：m=8、N=6144 时 2.43 vs tile 2.46（持平），
  N=151936 时 36 vs 64 ms（1.8x）；交叉点 ≈14 已越过窗口，取不到。所以
  `byte_min_m = byte_wide_min_m = 9`——GEMV 吃满 `batch*m <= 8`，tile 从 9 开始。
- 1070（上表 1070 行）同样在窗口边界交接：int8 m=8 GEMV 0.35（N=6144）/ 11.1
  （N=151936）ms，tile 分别 0.97 / 18.1，GEMV 赢满窗口；m=9 起 GEMV 门关闭、
  形状落到 column-parallel（0.52 / 25.8 ms），tile（0.39 / 18.0）全面接手，所以
  `byte_min_m = byte_wide_min_m = 9`。fp16 在小 N 也是 GEMV 赢到 m=8（0.29 vs
  0.36 ms），但大 N 上每行多流一倍字节，提前翻车：lm_head m=7 起 tile 16.7 vs
  GEMV 19.2、gate/up m=8 起 0.82 vs 0.93，所以 `fp16_min_m = 9` 且
  `wide_n = 6144`、`fp16_wide_min_m = 7`。
- 560X fp16 每行权重是双倍字节，交叉点落在窗口内：m=4、N=6144 时 GEMV 2.99 vs
  tile 2.26；m=6、N=151936 时 49.7 vs 48.4。`wide_n=65536` 切出 lm_head 这一档。
- UHD630 的 MSL tile 更差，两个 dtype 的交叉点都在窗口外：int8 m=8 时 GEMV
  10.3 ms vs tile 21.2 ms（N=6144，2x）、119 vs 508（N=151936，4.3x）；
  fp16 m=8 时 7.95 vs 15（2x）、173 vs 366（2.1x）。所以
  `byte_min_m = fp16_min_m = 9`、`wide_n=0`（不需要分档）。
- 窗口外（m ≥ 9）GEMV 不再可用，退化为 column-parallel：560X int8 N=6144
  6.8 ms、N=151936 135 ms，fp16 5.7 / 134 ms，都明显慢于 tile，所以 tile
  必须从 9 接上。UHD630 上 fp16 同样是 tile 更快（26/645 vs 15/360），int8
  N=6144 两者相当（22 vs 21），N=151936 column-parallel 略快（393 vs 500，
  m=9..11 段）——按 dtype 统一取 9，不做第二档。
- 阈值来自 `core/KernelSelect.cpp` 的 `kBuiltinDeviceRows[]`（每行是一个
  `DeviceMatch` 匹配条件 + 一份 `DeviceProfile`，首个命中生效；也可用
  `vkop_profile.csv` 覆盖）：`driverID ==
  MOLTENVK` 且
  `vendorID == 0x1002`（AMD）套用上表 560X 值 `byte_min_m=9`、`fp16_min_m=4`、
  `wide_n=65536`（`byte_wide_min_m=9`、`fp16_wide_min_m=6`）；`vendorID ==
  0x8086`（Intel）套用 `byte_min_m=9`、`fp16_min_m=9`、`wide_n=0`。非 MoltenVK
  且非 UMA（原生驱动独显，判据 `memoryHeapCount > 1`）套用 1070 值
  `byte_min_m=byte_wide_min_m=9`、`fp16_min_m=9`、`wide_n=6144`、
  `fp16_wide_min_m=7`。ARL/Ada 保持默认 `2`/`3`、`wide_n=0`（Ada 的 byte
  交叉点未实测，同属 VRAM 机制，如需重标定改这一处 profile 即可）。power-of-two
  ≥ 64 KiB 行 stride（fp16 N=32768/65536/131072、byte N=65536/131072）仍优先
  走 12，profile 不覆盖该分支。
- e2e 不受影响：int8、prompt m≈9 时 N=6144 的 tile 3.75 ms 对 column-parallel
  6.5 ms，lm_head 走 tile；变的是 `batch*m <= 8` 的 decode 与极短 prompt。
- 同机 coop 不可用：M=16 时加不加 `VKOP_NO_COOP=1` 都是 2.597 ms（走 tile），
  因此 `8aea65f` 的 coop 几何选择在本机不派发；`matmul_coop16` /
  `matmul_coop_i8` 只是随包占字节。
- 复现（已按 HEAD 重编 libvkop + archive + 两个 bench）。`BENCH_DEV` 选卡，
  窗口内 GEMV 与窗口外 tile 各一条，N=151936 用 reps=8 控制耗时：

```bash
export DYLD_FALLBACK_LIBRARY_PATH=/usr/local/lib \
  VK_ICD_FILENAMES=/usr/local/etc/vulkan/icd.d/MoltenVK_icd.json VKOP_NO_COOP=1

# 560X：GEMV ~2.33 ms / tile ~2.3 ms
BENCH_M=3 BENCH_DEV=0 ./build/bench_matmul 2048 6144 30
BENCH_M=4 BENCH_DEV=0 ./build/bench_matmul 2048 6144 30

# UHD630：同一形状，GEMV ~7.9 ms / tile ~15 ms
BENCH_M=8 BENCH_DEV=1 ./build/bench_matmul 2048 6144 20
BENCH_M=9 BENCH_DEV=1 ./build/bench_matmul 2048 6144 20

# int8 lm_head：560X m=8 GEMV ~35 ms，UHD630 m=8 GEMV ~119 ms
./build/bench_matmul_i8 8 2048 151936 8
BENCH_DEV=1 ./build/bench_matmul_i8 8 2048 151936 5
```

2026-10-25 实测（GTX 1070，Windows 10，NVIDIA 582.28，无 coopmat，
`bench_matmul` MSVC Release 静态链 vkop.lib，reps=30，correctness probe 全过）：

| 项 | 耗时 | 带宽 |
|---|---|---|
| memcpy 256MB（读+写） | 2.71 ms | 198.3 GB/s |
| 空提交开销 | 0.062 ms | — |
| q/k/v/o K=2048 N=2048 | 0.085 ms | 98.7 GB/s |
| gate/up K=2048 N=6144 | 0.179 ms | 140.6 GB/s |
| down K=6144 N=2048 | 0.160 ms | 157.1 GB/s |
| lm_head K=2048 N=151936 | 2.83 ms | 220.0 GB/s |

（M=1 全部走 ksplit/WIDE GEMV；lm_head 220 GB/s 说明 WIDE 的 16 列/lane
在 1070 上已把显存读满。）

Windows 注意：**`BENCH_SKIP_MEMPROBE=1` 必开**。memprobe 的 256MB×reps 拷贝
紧跟在测量窗口前，会让后续 GEMV 数字整体偏慢且抖动变大（A/B 相对值受影响
小于绝对值）。Windows 侧构建用 `build/bench_matmul_build.cmd`（MSVC cl.exe
+ `/WHOLEARCHIVE:vkop.lib`，dash 风格参数避免 MSYS 路径改写），交叉点复现：

```bash
export BENCH_SKIP_MEMPROBE=1
# fp16：窗口内 GEMV 赢（M=3 0.14 vs tile 0.36 ms），窄 N 到 m=8 仍是 GEMV
BENCH_M=3 ./build/bench_matmul.exe            # vs VKOP_NO_TILE=1 同形状
BENCH_M=8 ./build/bench_matmul.exe 2048 2048  # GEMV 0.28 / tile 0.36 ms
# fp16 宽档（N>=6144）m=7 起交 tile：gate/up 0.82-0.85 / lm_head 16.4-16.7 ms
BENCH_M=7 ./build/bench_matmul.exe
# int8：m<=8 GEMV（0.18/0.35/11.1 ms），m>=9 tile（0.39/0.97/18.0 ms）
BENCH_M=8 BENCH_INT8=1 ./build/bench_matmul.exe
BENCH_M=9 BENCH_INT8=1 ./build/bench_matmul.exe
```

## 端到端：LLM 对话与文生图（Apple M5 Max，2026-11-20）

环境：Apple M5 Max、36 GB 统一内存、MoltenVK，`main@cc0314a`，`-O0` Debug 构建（`CMakeLists.txt`
写死）。所有模型都用当前 shader 归档重转。每次**只跑一个进程**，没有后台负载。本机实测 GPU 读带宽上限约
**438 GB/s**（Metal 顺序读 1 GiB），decode 是带宽受限的，下表的「带宽」= 权重字节 ÷ 每 token 时间。

### LLM（greedy，prompt "Explain in detail how a transformer language model works."，生成 64 token）

| 模型 | 权重 | prompt | prefill（首轮冷启动） | decode llm_chat | decode llm_serve | 带宽 | 对 ORT |
|---|---|---|---|---|---|---|---|
| Qwen3-VL-2B fp16 | 3.46 GB | 19 | 95 ms | **13.8 ms**（72.7 tok/s） | 14.5 ms | 250 GB/s | 48/48 一致 |
| Qwen3-VL-2B int8 | 1.74 GB | 19 | 72 ms | 17.5 ms（57.0 tok/s） | 18.3 ms | 99 GB/s | 48/48 一致 |
| Qwen3-VL-2B int4 | 0.98 GB | 19 | 257 ms | **11.2 ms**（88.9 tok/s） | 12.1 ms | 88 GB/s | 第 10 步分叉（量化误差） |
| GLM-Edge-1.5B fp16 | 2.96 GB | 16 | 57 ms | 12.7 ms（78.6 tok/s） | 13.5 ms | 233 GB/s | 48/48 一致 |
| Phi-4-mini fp16 | 7.69 GB | 13 | 89 ms | 24.1 ms（41.4 tok/s） | 24.8 ms | 319 GB/s | 32/32 一致 |
| Qwen3-4B fp16 | 8.06 GB | 19 | 194 ms | 30.9 ms（32.4 tok/s） | 31.8 ms | 261 GB/s | 16/16 一致 |
| Qwen3-VL-2B 多模态（224² 图） | +0.83 GB 视觉塔 | 65 | 视觉塔 109 ms + prefill 127 ms | 13.9 ms | — | — | 回答 "The image is green." |

- llm_chat 的 decode 是 `VKOP_PROFILE=1` 报的均值（p50 与均值相差 < 0.4 ms）。llm_serve 是客户端经 RPC 管道
  量到的相邻 `DELTA` 间隔，比 chat 多约 0.6–0.9 ms 的管道开销；两者首轮输出逐字一致。
- serve 第二轮复用 KV 前缀（例如 2B：97 token 里复用 82 个），prefill 只要 41 ms。
- 「对 ORT」：`llm/exporter/check/greedy_ref.py`（CPU ORT 逐步 greedy）与 vkop 逐 token 比较。
- 反常点，留作后续优化：**int8 比 fp16 慢**（字节少一半，decode 反而 17.5 ms vs 13.8 ms，只有 99 GB/s），
  **int4 的 prefill 是 fp16 的 2.7 倍**。fp16 模型只用到带宽上限的 57–73%：MatMul 本身接近上限
  （lm_head 435 GB/s），差距在每步约 560 个小 op 的调度。

**长 prompt prefill（2026-11-21）。** 两轮对话，第一轮 1399 token，第二轮再算 1336 token（KV 2736），
Qwen3-VL-2B fp16，第二轮 prefill 的 wall 时间：

| 配置 | 第二轮 prefill |
|---|---|
| 逐行 attention kernel（`VKOP_ATTN_FLASH=0`） | 1103 ms |
| SIMT flash attention | 565 ms |
| flash 走 8×8 coopmat（`attention_flash_coop8.comp`，仅 MoltenVK） | **538 ms**（比 SIMT flash 快 5%） |
| 以上全部换回 SIMT（MatMul 与 attention 都不走 coopmat） | 657 ms |
| 同一模型保留 `fuse_swiglu_down_proj` 融合（coopmat 全开） | 1462 ms |

SwiGLU 的旧融合 `fuse_swiglu_down_proj` 把 gate、up、down 三个 GEMM 并成一个 kernel，是为 decode 的小 M 写的，
到 prefill 的 M≈1400 时比不融合慢 2.7 倍（第一轮 1556 → 570 ms），decode 上也不比不融合快。

**SwiGLU gate/up 融合（2026-11-22，转换器默认）。** `fuse_swiglu_gate_up` 只融合前两段：gate、up 两个 GEMM 和
silu(g)·u 合成一个 MatMul（`swiglu=1`），权重 Wg、Wu 按 4 列交错拼成 [K, 2N]，down 仍是普通 MatMul。fp16 WIDE
split-K GEMV（decode）和 Apple coopmat GEMM（prefill）在自己的收尾里算 silu(g)·u，其余路由先写 [M, 2N] 暂存再跑一个
pack pass（`matmul_swiglu_pack.comp`）。量化权重不做这个融合。同一台机器交替测 3 次：

| 转换方式 | decode（64 token 均值） | 第二轮 prefill |
|---|---|---|
| 旧 down 融合（`--no-fusions=fuse_swiglu_gate_up`） | 13.9–14.1 ms | 1470–1481 ms |
| 不融合 | 14.0–14.1 ms | 545 ms |
| **gate/up 融合** | **13.3–13.4 ms** | **539–540 ms** |

decode 每 token 少 2 次 dispatch，gate/up 合成一个更宽的 GEMV 也更接近带宽上限；输出与不融合的模型前 48 个 token
一致。Qwen-Image 文本塔（M=78）的前向 0.62–0.68 s → 0.25 s（旧 down 融合的 `down_act_gemv` 在这个 M 上最慢），
DiT（M=1024）每步不变。prefill 还会对全部位置算 lm_head 和 TopK，只有最后一个位置有用。注意：2026-11-19 转换的
`llm.vkopbin` 配现在的 runtime 第一个 token 就错（输出 "!"），要重新转换。

**视觉塔（2026-11-22，672×672 图，seq 1764，同一进程第二张图）**：201.7 ms → **164 ms**。
GEMM 全是 transB=1（导出时保留 [N, K] 权重），以前只能走 64×64 SIMT tile，现在 coop8 MatMul 直接读 [N, K]
（201.7 → 168 ms）；位置编码的 int64 索引链改在 host 端算（输入都已在 host 有效时，int64 二元运算和 Range 不再
上 GPU），图里的 readback 从 6 次降到 0（168 → 164 ms，冷启动 243 → 238 ms）。顺带修了 Gather 零拷贝视图的
一个错：视图只截到元素个数，而读者按 4 元素对齐分配，第一次绑定就把视图换成了全 0 的新缓冲区。
2026-11-19 转换的 `visual.vkopbin` 配现在的 runtime 也是错的（输出 "!!!!"），已重新转换。

复现（脚本只是把下面两条包起来串行跑，并比较输出）：

```bash
export DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/lib \
       VK_ICD_FILENAMES=/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json
printf 'Explain in detail how a transformer language model works.\n' | VKOP_PROFILE=1 \
  ./build/llm_chat llm/exporter/llm.vkopbin llm/exporter/embed_tokens.bin llm/tokenizer/qwen3_vl.bin 64
# 转换（每个模型约 10–30 s，权重流式读取，峰值内存约 0.2 GB）
cd model/pypi && python3 -m onnx2vkop.cli -i ../../llm/exporter/llm.onnx \
  -o ../../llm/exporter/llm.vkopbin -q fp16 --extra-shaders TopK --master-archive ../../build/vkop_shaders.bin
```

### 文生图：Qwen-Image-2.1，512×512，40 步

`image_gen dit_prefill_static.vkopbin dit_decode_static.vkopbin "A red fox sitting on a wooden bench in a sunlit park" 40 7`

| 阶段 | 时间 | 说明 |
|---|---|---|
| 文本塔 加载 / 前向 | 2.24 s / 0.25 s | 13.9 GB，用完即释放；SwiGLU 走 gate/up 融合 |
| DiT prefill 加载 / 前向 | 2.5 s / 0.19 s | 13.8 GB，32 层 KV |
| DiT decode 加载 | 1.87 s | 14.2 GB |
| **去噪 40 步** | **53.3 s（约 1.33 s/步，随芯片温度变化）** | m = 1024 图像 token；MatMul 占每步约 90%；在 MoltenVK 上 MatMul 和 flash attention 都走 8×8 coopmat（simdgroup_matrix） |
| VAE 加载 / 解码 | 0.3 s / 0.62 s | fp16 图（`-q fp16`），3×3 卷积在 MoltenVK 上走 coopmat implicit GEMM |
| **端到端** | **60.9 s** | 机器较热时测得 |

2026-11-21 测量。之前是去噪 94.0 s（2.3 s/步）、VAE 解码 4.1 s、端到端 104.4 s；加 coopmat 之前是去噪 62.9 s、端到端 71.2 s；只有 MatMul 走 coopmat 时是 55.3 s / 62.7 s。逐项改动和每步算子拆分见
`image/exporter/BASELINE.md` 的 2026-11-21 一节。

DiT 要用 `--no-fusions=fuse_swiglu_down_proj` 转换。SwiGLU 融合 kernel 是给 decode 的小 M 设计的，到 m = 1024
时要按 128 行切块，并且每块都占一份大 scratch。同一模型保留融合时是 4.9 s/步、峰值 wired 27.5 GB、加载时
内存压力曾到 critical。DiT 的权重存在 Constant 节点里，要先提升成 initializer 才能流式转换
（`dit_*_static_lifted.onnx`）：

```bash
cd model/pypi && python3 -m onnx2vkop.cli -i ../../image/exporter/dit_decode_static_lifted.onnx \
  -o ../../image/exporter/dit_decode_static.vkopbin --no-fusions=fuse_swiglu_down_proj \
  --master-archive ../../build/vkop_shaders.bin
```

36 GB 机器上一次只跑一个这类任务：文生图单次峰值 21 GB。实测过一次 OOM 重启：模型转换、fp32 的
Phi-4 ORT 参考（约 15 GB）和 8 GB 的 llm_chat 同时在跑。

## coop8 的设备适用性（2026-11-22，AMD / Intel Mac 实测）

Apple 的 8×8×8 coopmat 三个模块（`matmul_coop8.comp`、`attention_flash_coop8.comp`、
`conv_coop8.comp`）依赖 MoltenVK 把 8×8 coopmat 降成 Metal `simdgroup_matrix`。这个降级只在
Apple GPU 上成立；同一份 MoltenVK 在 AMD / Intel Mac 上会让 `vkCreateComputePipelines` 返回
`VK_ERROR_INITIALIZATION_FAILED`（-3）。路由现在按 **驱动 + 厂商** 一起判定
（`core::device_supports_apple_coop8()`：MoltenVK 且 vendorID `0x106B`），AMD / Intel Mac 首次
dispatch 直接走 SIMT 内核，不再尝试建一条不存在的管线；Apple Silicon 上仍使用本文上面的 M5 Max
实测值。M5 是标定点，不是能力边界：`simdgroup_matrix` 从 Apple7 起就有，判定没有绑死某个 M 系列 SKU。

实测环境：iMac 2019，AMD Radeon Pro 560X / Intel UHD Graphics 630，MoltenVK 1.4，
`main@62ecd78` + 本判定，`VKOP_NO_COOP=1`（KHR coopmat 探针在这两块卡上会失败）。判定前，
MatMul / Attention / Conv2d 三个 coop8 模块都会打印 `-3` 后回退；判定后不再出现拒绝日志，路由分别
落到 `tiled`、SIMT tiled、SIMT implicit GEMM。

**128×128 fp16 tile（`18b3406`，通用）**，M=256、K=2048、N=4096，reps=5，同块交替 3 轮取最小值：

| GPU | `VKOP_TILE128=1` | `VKOP_TILE128=0` | 提升 |
|---|---|---|---|
| AMD Radeon Pro 560X | 4.18 ms | 5.64 ms | 1.35x |
| Intel UHD Graphics 630 | 47.3 ms | 91.3 ms | 1.93x |

**implicit-GEMM Conv2d（`7234a5c`，通用）**，3×3 288→288 @512，reps=1，两轮：

| GPU | igemm fp32 / fp16 | direct fp32 / fp16 | 提升 |
|---|---|---|---|
| AMD Radeon Pro 560X | 535 / 493 ms | 7366 / 6980 ms | 13.8x / 14.2x |

Intel UHD 630 上 `bench_conv` 的第一个形状（约 391 GFLOP）会触发 device lost，疑似 iGPU 看门狗
超时，未拿到 direct / igemm 的完整对比；MatMul 的 tile128 对比已完成。

复现：

```bash
export DYLD_FALLBACK_LIBRARY_PATH=/usr/local/lib \
       VK_ICD_FILENAMES=/usr/local/etc/vulkan/icd.d/MoltenVK_icd.json \
       VKOP_NO_COOP=1
BENCH_M=256 BENCH_DEV=0 ./build/benchmark/bench_matmul 2048 4096 5
VKOP_TILE128=0 BENCH_M=256 BENCH_DEV=0 ./build/benchmark/bench_matmul 2048 4096 5
VKOP_CONV_NO_IGEMM=1 BENCH_DEV=0 ./build/benchmark/bench_conv 1
```

Apple coop8 的实测时间仍以上面的 M5 Max 表格为准；这两块卡只验证了通用优化与正确回退。

## 跨 GPU 参考数据（resnet，100 轮平均）

| GPU | Model | Operators |Precision | latency (ms) |
| --- | ----- | --------- | -------- | ----------- |
| A2000| alexnet | 13 | fp32 | 6.91 |
| A2000| alexnet | 13 | fp16 | 6.01 |
| A2000| densenet121 | 246 | fp32 | 25.45 |
| A2000| densenet121 | 246 | fp16 | 22.26 |
| A2000| densenet161 | 326 | fp32 | 55.83 |
| A2000| densenet161 | 326 | fp16 | 46.75 |
| A2000| densenet201 | 406 | fp32 | 50.69 |
| A2000| densenet201 | 406 | fp16 | 45.92 |
| A2000| efficientnet_b0 | 124 | fp32 | 12.12 |
| A2000| efficientnet_b0 | 124 | fp16 | 11.94 |
| A2000| inceptionv3 | 120 | fp32 | 27.49 |
| A2000| inceptionv3 | 120 | fp16 | 20.62 |
| A2000| mobilenetv2 | 64 | fp32 | 3.60 |
| A2000| mobilenetv2 | 64 | fp16 | 3.24 |
| A2000| resnet18 | 31 | fp32 | 7.71 |
| A2000| resnet18 | 31 | fp16 | 6.81 |
| A2000| resnet34 | 55 | fp32 | 14.08 |
| A2000| resnet34 | 55 | fp16 | 12.02 |
| A2000| resnet50 | 72 | fp32 | 18.36 |
| A2000| resnet50 | 72 | fp16 | 14.80 |
| A2000| resnet101 | 140 | fp32 | 33.61 |
| A2000| resnet101 | 140 | fp16 | 26.66 |
| A2000| resnet152 | 208 | fp32 | 47.04 |
| A2000| resnet152 | 208 | fp16 | 37.79 |
| A2000| shufflenet_v2_x1_0 | 136 | fp32 | 4.24 |
| A2000| shufflenet_v2_x1_0 | 136 | fp16 | 3.89 |
| A2000| squeezenet1_0 | 38 | fp32 | 4.82 |
| A2000| squeezenet1_0 | 38 | fp16 | 3.96 |
| A2000| vgg16 | 23 | fp32 | 57.85 |
| A2000| vgg16 | 23 | fp16 | 46.56 |
| T2000| resnet18 | 31 | fp16 | 17.04 |
| T2000| resnet34 | 73 | fp16 | 30.03 |
| T2000| resnet50 | 90 | fp16 | 35.30 |
| Tegra Orin| resnet18 | 31 | fp32 | 14.76 |
| Tegra Orin| resnet18 | 31 | fp16 | 11.38 |
| Tegra Orin| resnet18 | 31 | int8 | 10.93 |
| Tegra Orin| resnet50 | 72 | fp16 | 26.61 |
| Tegra Thor| resnet50 | 72 | fp32 | 20.89 |
|Intel ARL| resnet18 | 31 | fp32 | 33.75 |
|Intel ARL| resnet18 | 31 | fp16 | 28.59 |
|Intel ARL| resnet34 | 55 | fp32 | 62.29|
|Intel ARL| resnet34 | 55 | fp16 | 55.75|
|Apple M5 Max (MoltenVK)| resnet18 | 31 | fp32 | 3.80 |
|Apple M5 Max (MoltenVK)| resnet18 | 31 | fp16 | 3.60 |
|Apple M5 Max (MoltenVK)| resnet34 | 55 | fp32 | 6.82 |
|Apple M5 Max (MoltenVK)| resnet34 | 55 | fp16 | 6.41 |
|Apple M5 Max (MoltenVK)| resnet50 | 72 | fp32 | 7.86 |
|Apple M5 Max (MoltenVK)| resnet50 | 72 | fp16 | 7.43 |

## 性能开关要点（Apple M5 Max，resnet50 fp16）

- `VKOP_GRAPH_SUBMIT=0` 是最大项（2.2x），已默认开。提交/屏障路径总共只值 ~4%：`VKOP_MERGE_LEVELS=8`（转换期 level 合并，−3.9%）和 `VKOP_GRAPH_NO_BARRIER=1`（−2.8%）花同一份预算、不叠加。基线剩下的优化空间在 kernel，不在提交路径。
- Conv 权重 image 的 fold 布局（`weight_pack`）现在由转换器写在节点上、默认开启，运行时的 `VKOP_CONV_WEIGHT_FOLD` A/B 开关已删除。原开关的收益是省 VkImage array pitch 而非 payload 字节（r18 fp32 −38%、r50 fp16 −15%），且依赖 kx innermost 循环序。
- `VKOP_REPLAY` 在 graph 模式被显式关闭（CNN 无从生效）；`VKOP_NO_ALIAS_BARRIER` 在 CNN 上 ±0（收益在 LLM decode 的 buffer 回收路径）。
- 方法：**配对轮换**（A,B,A,B...）按 rep 配对看逐对胜负，min-of-N 不可靠；跨批次绝对值会漂 ~4%，只有同批次相对值可信；`VKOP_OPPROF` 只是 host record 开销（resnet50 全图 0.23ms），GPU 时间看 `VKOP_RUN_PROFILE=1`。

## resnet 与 tiled GEMM

resnet 在 vkbench 里跑不到 tiled GEMM：vkbench 不切 buffer 后端，53 个 Conv 全走 image 后端的 naive `grouped_conv2d()`（无 shared memory）；buffer 后端的 conv 同样 naive，而 shared-memory tiled GEMM（`shaders/buffer/matmul.comp`）只服务 MatMul。要有收益只能：把 tiling 移植进 `shaders/image/conv2d.comp`，或 im2col + MatMul（激活膨胀 ~9x + 需要 buffer 后端）。参考：本机 fp16 相对 fp32 仅 5~6%（A2000 上 ~24%），说明 image conv kernel 没吃到 fp16 算力红利。
