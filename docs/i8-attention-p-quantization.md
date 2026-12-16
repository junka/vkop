# int8 注意力：P 该用哪种量化网格，以及顺序为什么致命

对应内核 `shaders/buffer/attention_flash_i8_coop.comp`（路由 `flash_i8_coop`），
int8（w8a8）路线里注意力的那一半。算子侧在 `ops/Attention.hpp`
（`i8_operands` / `flash_i8_device_ok` / `flash_pipeline`），转换器在
`model/pypi/onnx2vkop/fp8_attention.py` 的 `I8AttentionFold`。

## 结论先说

| KV 长度 | 本内核（逐 tile absmax） | 固定 int8 网格 | 缩放顺序写错 |
|---|---|---|---|
| 32   | **1.7%** | 98% | 98% |
| 64   | **1.8%** | 82% | 82% |
| 128  | **3.0%** | 88% | 87% |
| 256  | **2.1%** | 89% | 88% |
| 512  | **2.4%** | 70% | 60% |
| 1024 | **2.6%** | 63% | 66% |

（fp64 参考，int8 对称 per-tensor Q/K/V，最大相对误差 / 输出绝对值峰值。）

三条都是同一个模拟器算的，只有一处代码不同。数值很稳：从 32 到 1024 平在
1.7–3.0%，而另外两条路在同一个量级上灾难性失败。引擎测试
（`tests/I8AttentionTest.cpp`）的容差取 5%，即留了 1.7 倍余量，同时离 60% 很远。

## 为什么必须逐 tile

int8 没有指数位，P 只能落在一个固定步长的网格上，而 P 的分布取决于 softmax
的参考值 `m_ref`。两条错误的直觉：

1. **按惰性参考的窗口定网格**（`LSB = 2^8/127`）。惰性参考让每个 tile 的最大 P
   恰好等于 1.0，于是 `p/LSB < 0.5` 对**每个元素**成立 —— 全部量化成 0。
   这是第一版模拟的答案：17 倍误差。
2. **按 1.0 定网格**（`LSB = 1/127`）在单 tile 上没问题（1.5%），但 P 全为正数，
   `rint` 的舍入误差不抵消，**偏差逐 tile 累积**：1.5%（1 tile）→ 7.3%（2）→
   14.1%（4）→ 21.6%（8）。fp8 不受这个影响是因为 E4M3 的误差相对于每个数值
   本身，而 softmax 会把公共因子归一化掉。

所以 P 每个 tile 重新定标：对 32 个分数取行最大值，`P_q = round(P * 127 / max)`，
再把 `psc` 在进入 O 之前乘回去，于是每个 tile 的 P.V 都落在绝对单位上。误差因此
**相对于当前 tile**，不再累积。

代价是 fp8 路径不付的两件事：每个 tile 一次 32 宽的行最大值（两次 shuffle，
软最大值参考本来就要），以及**每个 tile 一次 O 累加器 flush** —— 因为 `psc` 变了，
int32 部分积不能跨 tile 携带。这个 flush 就是 fp8 内核在 `ATTN_O_SEG` 路径里
已经做过的 coopMatStore 往返，只是这里每 tile 都做。

## 顺序：`O = alpha * O_old + P_new · V_new`

`alpha` 缩放的是**这一 tile 之前**的累积，不是刚算出来的这一 tile。写反了非常安
静：会把最新、最大的那块 P 乘上一个本来是给陈旧数据准备的因子。上表第三列就是
这个 bug —— 60–112%。

因此实现是：

1. 判参考值移动（`tmax > m_ref + ATTN_RESCALE_LOG2`）；
2. 若移动，`l *= alpha`、`osum *= alpha`（`osum` 是普通 fp32 寄存器，且同一行的
   两条 lane `alpha` 相同，所以这步不需要屏障，也不需要 fp8 内核那个逐行 `sA` 数组）；
3. 用**本 tile** 的 `psc` 量化 P，`l += float(p_q) * psc`；
4. `O += P_q · V`（int32 MMA）；
5. flush：`osum += int32 部分积 * psc`（只有本 tile 的 `psc`）。

## 其它设计点

- **累加器是精确的**：SINT8×SINT8→SINT32 是整数 MMA，`|a*b| <= 127*127`，
  `2^31 / 16129 = 133k` 项才会溢出，所以整个 KV 轴不需要 fp8 内核那套
  `ATTN_O_SEG` 分段。需要处理的只有缩放。
- **`l` 从量化后的 P 求和**（`float(q) * psc`），和分子同一组数，归一化才对得上。
- **全屏蔽行**：`tmax = -inf` 时 `exp2(0 - (-FLT_MAX))` 是 +inf，flush 里的
  `0 * inf` 会是 NaN。`psc` 此时回退为 1：该行量化出来本来全 0，`l` 保持 0，
  收尾的 `l + 1e-30` 给出 0 而不是 NaN。

## 设备门控：查 tile，不要查 SPIR-V

glslang 会给**每一个** 8 位 coopmat 模块塞进 `Float8CooperativeMatrixEXT`
（capability 6022），包括纯 int8 的模块（实测：最小 8x8x32 SINT8 探针的 cap 集就是
`[1,39,5345,6022]`）。所以扫模块的 capability 集**无法**区分 int8 和 fp8，
主机必须问驱动 `supports_coopmat_sint8_tile(16,16,32)`。

这个内核写死 16x16x32：16x8 的 MMA 会把一个查询行的 32 列拆到两个不同的行上，
softmax 的行归约会混。源码对别的形状 `#error`。ARL 只列出 8x8x32，所以本机
（ARL）永远不跑这条路由 —— 这是设计属性，不是缺口。b3/Ada 才有 16x16x32。

## 复现

模拟器在 `docs/scripts/i8attn_kernel_order.py`（逐行镜像内核：int8 操作数、
log2 域、惰性参考、逐 tile 量化、逐 tile flush），三个变体只有顺序/网格一处不同：

    python docs/scripts/i8attn_kernel_order.py

它跑在 CPU 上，不需要任何 GPU，所以本地 ARL 也能跑。引擎侧的数值要 b3
（`tests/I8AttentionTest.cpp` 在 ARL 上 skip）。两边的容差是同一个量级：
模拟 1.7–3.0%，测试卡 5%。
