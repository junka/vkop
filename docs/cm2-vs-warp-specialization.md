# cm2 能不能借鉴"专用 warps 做搬运/落地"？

结论先行：**结构不能照搬，但那条实测结论（`KUNROLL` = 声明互相独立的 fragment）恰好是
cm2 里唯一已经存在的"解耦"手段，而且已经开到 8 了。** cm2 的真实瓶颈不是搬运没能与计算
重叠，而是本节第 3 节列的三个东西：L2 容量、workgroup 数的并发度、以及 40 TF/s 的
int8 上限。以下是逐条依据，都来自本仓库的实测记录，不是推测。

## 1. CUDA 侧的结论，先划清它到底证明了什么

`tools/probes/cuda_launch/README.md` Step 18（本次实测，b3 / RTX 4000 Ada，同一二进制
交错 A/B，`bad=0`）：

| 4096³ | 2 CTA/SM | 1 CTA/SM |
|---|---|---|
| shipped `mma.sync`（所有 warp 既搬又算） | **88.3 TF/s** | 69.1（S=4） |
| 专用 producer warp | 50.8（S=3） | 65.3（S=4） |

- 在 shipped 的 2 CTA/SM 上，专用 warp 是 **-41%**。原因直接：4 个 consumer warp 已经
  不够喂满 mma，再抽走一个去搬运，计算发射就先塌了。
- 只有在 **1 CTA/SM** 时才不亏（-5%），而那正是 tcgen05 被迫的 occupancy。
  tcgen05 之所以需要 producer warp（v20 从 62%→80% cuBLAS），是因为 TMEM 占满 SM
  后**根本不可能有第二个 CTA** 来填气泡。这个前提在 mma.sync 上不成立 → **结论反转**。
- 真正赚钱的是 **128×256 tile + 1 producer**（本来就只有 1 CTA/SM）：82.6 vs 74.9
  （+10%），2048³ / 8192 M / 尾块 / m=128 全是 +9~11%。
- producer 宽度从 1 warp 加到 2 warp：83.0 vs 82.8，**完全无差** → 收益不是发射宽度，
  而是"拷贝不再插在同一个 warp 的两条 mma 之间"。

所以能往外借鉴的，不是"专用 warp"这个形，而是它的**机制**：把拷贝与计算解耦，让计算
不再等自己搬。这一个判据读 cm2 就够用了。

## 2. cm2 里"搬运"到底是什么形态

`shaders/buffer/matmul_coop_i8_cm2.comp` 的 K 循环（`KUNROLL == 1` 分支）：

```glsl
for (int k0 = 0; k0 < K; k0 += CK) {
    coopMatLoadTensorNV(matA, uInputA.data, a_off, sliceTensorLayoutNV(layA, m0, WG_M, k0, CK));
    coopMatLoadTensorNV(matB, uInputB.data, b_off, sliceTensorLayoutNV(layB, ...));
    matC = coopMatMulAdd(matA, matB, matC);
}
```

三点和 CUDA 侧同构、三点不同构：

- **同构**：`coopMatLoadTensorNV` 是**从 global 直接进 fragment**，没有 shared 中转 →
  没有"staging 与计算争 issue slot"这回事。CUDA 侧要用 producer warp，前提恰恰是
  `cp.async` 由**和 mma 同一批线程**发射；cm2 的 load 是指令级异步的 tensor 寻址，天生
  不是同一件事。
- **同构**：它也确实是**同步**的——GLSL 没有"load 完成事件"，`coopMatLoadTensorNV`
  返回即可用。所以真正能"重叠"的唯一手段是**让相邻两次 load 互相独立，交给编译器调度**。
  这就是 `-DKUNROLL` 做的，见 `CMakeLists.txt:185` 的实测表：
  `2048x2048 m=256: u1 95.8 → u8 84.7 µs (1.13x)`，`4096³ m=256: 340.5 → 317.3`。
  注释里写的理由与 CUDA 侧的"解耦"完全同一个道理：fragment 声明在 unrolled body 内
  → 不再共享一对 loop-carried 变量 → 编译器才能重叠。**这条已经做了，且已饱和（u8）。**
- **不同构**：cm2 没有 stage 概念、没有 mbarrier、没有第二个"角色"可分。workgroup 里
  的 256 个 invocation 都在 `gl_ScopeWorkgroup` 这一个 coopmat 上协作——把其中几个 warp
  改成"只发 load"，就少了 1/8 的 fragment 计算能力，且 `coopMatLoadTensorNV` 是
  workgroup 集体操作，**不能只由部分 invocation 执行**。这是语言层的硬约束，不是调优。
- **不同构**：cm2 的 epilogue 已经走 `coopMatStore → shared → pack` 的两段式
  （`matmul_coop_i8_cm2.comp:450`），与 CUDA 侧 `store_epi`"经 smem 合并写"是同一个
  优化，**也已经做了**。CUDA 侧 epilogue 的其余收益（wide TMEM load、TMA store、
  accumulator 流水）全部是 tcgen05/TMEM 独有的，cm2 没有对应物。

一句话：cm2 的架构里**没有可以"专用化"的第二类角色**，而它唯一可行的解耦手段
（独立 fragment 交给编译器调度）已经开到头了。

## 3. cm2 的真实瓶颈，以及为什么"搬运"不是它

本仓库对 cm2 的实测结论（`cm2-performance-ceiling`、`cm2-fp16-l2-bound-and-grid-order`）：

1. **fp16 是 L2 容量瓶颈**。N 从 8192（B = 33.6 MB，在 48 MB L2 内）到 12288
   （50.3 MB，越界）时，N 只涨 1.5 倍、时间涨 2.36 倍（22.1 → 14.1 TF/s）。
   修法是 grid 转置（x=M 让同一 N 列的 M tile 连续调度），1.6x。这与"搬运重叠"无关，
   是**流量**问题。
2. **int8 卡在 ~40 TF/s = 37% 峰值**，m≥1024 后不再涨；已排除 DRAM 带宽、K 循环
   串行 load/MMA（加 `-DPIPE2` 双缓冲**慢 3.8%**）。注意这条：**cm2 里"再加一层缓冲"
   的尝试已经做过且是负收益**——如果真想学 CUDA 的"深流水"，这里是先验的反例。
3. **tile 不能加大**：128×64 全面慢于 64×64（工作组总数减半，并发度掉得比复用赚得多），
   256×128 直接超过 100 KB shared 上限。

第 2 条的 `-DPIPE2` 负收益很关键：CUDA 侧 producer warp 之所以不亏，是因为它加了
**一个角色**而不是**一份数据**；单纯翻倍 fragment（cm2 的 PIP E2）只是抬高寄存器压力。
这两者在 CUDA 侧也被分别验证过（`WS_PWARPS=2` 无差别 vs `S=3→S=4` 有价值），结论一致。

## 4. 如果还要在 cm2 上再挖，按证据排序

只有两条有正收益先例，都不叫"专用 warp"：

1. **继续压 L2 访问**（历史 +61%）。grid 转置已做；下一步是 **CTA rasterization /
   band**（CUDA 侧 `l2swiz` 在 B 越界时 1.32–1.35x，见 README "L2 workgroup swizzle"）。
   cm2 现在只有"转置"，没有"band"。这是唯一一个 CUDA 侧已验证、cm2 尚未实现的
   结构级改动，而且它改的是 **dispatch 顺序**，不动 shader 的协作模型。
2. **K 维并行**（`cm2-performance-ceiling` 的结论）：一个输出 tile 由多个 workgroup
   切 K，这是绕过 40 TF/s 的唯一方向。它和 producer warp 无关，是路由/归约的改动。

不建议再试的，都有实测：
- 加 fragment 缓冲（`-DPIPE2`，-3.8%）
- 加 tile 尺寸（128×64 -4.7%，256 超 smem）
- 把 swizzle 再加一层（`non-cm2-coopmat-geometry-order`：计算受限，非 L2，无效）

## 5. 可移植性边界（一句话版本）

- **能借的**：把搬运移出计算的关键路径 → cm2 上等价物是 `KUNROLL` 的独立 fragment，
  已开 8；CUDA 侧对应物是 producer warp，只在 1 CTA/SM 时成立。
- **不能借的**：多角色 warp specialization。cm2 的 coopmat 是 workgroup 集体操作，
  没有"只搬运的 invocation"这种角色；且 2 CTA/SM 等价物（并发 workgroup）在 cm2
  已经是常态，气泡本就被填掉了。
- **优先级**：cm2 要再往上走，L2 band / rasterization 和 K 维并行各占一头，
  搬运重叠不在其中。

## 复现

- CUDA 侧所有数字：`tools/probes/cuda_launch/ws_bench.cu`、`ws_s1_bench.cu`、
  `kernels/gemm_f16_ws.cu`；完整结论与陷阱在 `tools/probes/cuda_launch/README.md`
  Step 18。
- cm2 侧结论出处：`CMakeLists.txt:185`（KUNROLL 表）、`shaders/buffer/matmul_coop_i8_cm2.comp`
  头注释（scope 与 tensor 寻址的取舍）、memory `cm2-performance-ceiling` /
  `cm2-fp16-l2-bound-and-grid-order`。
