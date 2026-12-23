// Host driver for the PPU reference kernels: load a PPU object, launch it,
// time it, and (optionally) check it against a CPU reference.
//
// Header-free on purpose. hgcc cannot compile host code on this box (see
// build-and-run.sh), and the PPU SDK's CUDA headers are the same ones that
// break it, so this resolves libcuda.so.1 with dlopen/dlsym exactly like
// tools/vulkan-icd-ppu/src/runtime.hpp does. The object it loads comes from
// build-ref-kernel.sh (hgcc --bc -> opt -> llc), not from hgcc's host path.
//
// Usage:
//   ./run_ref gemm <M> <N> <K> <iters>      sweep every gemm geometry
//   ./run_ref peak [iters] [blocks]         MMA-only ceiling
//
// Environment: VK_PPU_DEVICE_INDEX selects the device (the PPU box is shared;
// device 0 is usually busy).

#include <dlfcn.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using CUresult = int;
using CUdevice = int;
using CUcontext = void *;
using CUstream = void *;
using CUmodule = void *;
using CUfunction = void *;
using CUevent = void *;
using CUdeviceptr = unsigned long long;

constexpr CUresult CUDA_SUCCESS = 0;

struct Driver {
  CUresult (*cuInit)(unsigned);
  CUresult (*cuDeviceGet)(CUdevice *, int);
  CUresult (*cuCtxCreate)(CUcontext *, unsigned, CUdevice);
  CUresult (*cuCtxDestroy)(CUcontext);
  CUresult (*cuCtxSynchronize)();
  CUresult (*cuMemAlloc)(CUdeviceptr *, size_t);
  CUresult (*cuMemFree)(CUdeviceptr);
  CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void *, size_t);
  CUresult (*cuMemcpyDtoH)(void *, CUdeviceptr, size_t);
  CUresult (*cuModuleLoad)(CUmodule *, const char *);
  CUresult (*cuModuleLoadData)(CUmodule *, const void *);
  CUresult (*cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
  CUresult (*cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned,
                             unsigned, unsigned, unsigned, unsigned,
                             CUstream, void **, void **);
  CUresult (*cuEventCreate)(CUevent *, unsigned);
  CUresult (*cuEventRecord)(CUevent, CUstream);
  CUresult (*cuEventElapsedTime)(float *, CUevent, CUevent);
  const char *(*cuGetErrorString)(CUresult, const char **);
};

Driver g_d;

// The PPU shim exports the versioned entry points (cuMemAlloc_v2, cuCtxCreate_v2,
// ...), the same ones tools/vulkan-icd-ppu/src/runtime.hpp resolves. Binding the
// unversioned names silently succeeds on some and fails with CUDA_ERROR_INVALID_VALUE
// on others, so the dlsym below spells the suffix the shim actually has while the
// struct keeps the plain member names.
#define LOAD(sym)                                                        \
  g_d.sym = reinterpret_cast<decltype(g_d.sym)>(dlsym(h, #sym));         \
  if (g_d.sym == nullptr) {                                              \
    std::fprintf(stderr, "missing libcuda symbol %s\n", #sym);           \
    return false;                                                        \
  }
#define LOAD_V(plain, sym)                                               \
  g_d.plain = reinterpret_cast<decltype(g_d.plain)>(dlsym(h, sym));      \
  if (g_d.plain == nullptr) {                                            \
    std::fprintf(stderr, "missing libcuda symbol %s\n", sym);            \
    return false;                                                        \
  }

bool load_driver() {
  void *h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  if (h == nullptr) {
    std::fprintf(stderr, "dlopen(libcuda.so.1): %s\n", dlerror());
    return false;
  }
  LOAD(cuInit)
  LOAD(cuDeviceGet)
  LOAD_V(cuCtxCreate, "cuCtxCreate_v2")
  LOAD_V(cuCtxDestroy, "cuCtxDestroy_v2")
  LOAD(cuCtxSynchronize)
  LOAD_V(cuMemAlloc, "cuMemAlloc_v2")
  LOAD_V(cuMemFree, "cuMemFree_v2")
  LOAD_V(cuMemcpyHtoD, "cuMemcpyHtoD_v2")
  LOAD_V(cuMemcpyDtoH, "cuMemcpyDtoH_v2")
  LOAD(cuModuleLoad)
  LOAD(cuModuleLoadData)
  LOAD(cuModuleGetFunction)
  LOAD(cuLaunchKernel)
  LOAD(cuEventCreate)
  LOAD(cuEventRecord)
  LOAD(cuEventElapsedTime)
  LOAD(cuGetErrorString)
  return true;
}
#undef LOAD
#undef LOAD_V

#define CK(expr)                                                          \
  do {                                                                    \
    CUresult r_ = (expr);                                                 \
    if (r_ != CUDA_SUCCESS) {                                             \
      const char *s_ = "?";                                               \
      g_d.cuGetErrorString(r_, &s_);                                      \
      std::fprintf(stderr, "%s failed: %d (%s) at %s:%d\n", #expr, r_, s_, \
                   __FILE__, __LINE__);                                   \
      std::exit(1);                                                       \
    }                                                                     \
  } while (0)

std::vector<uint8_t> read_file(const char *path) {
  FILE *f = std::fopen(path, "rb");
  if (f == nullptr) {
    std::fprintf(stderr, "cannot open %s\n", path);
    std::exit(1);
  }
  std::fseek(f, 0, SEEK_END);
  const long n = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  std::vector<uint8_t> b(static_cast<size_t>(n));
  if (n > 0 && std::fread(b.data(), 1, b.size(), f) != b.size()) {
    std::fprintf(stderr, "short read on %s\n", path);
    std::exit(1);
  }
  std::fclose(f);
  return b;
}

CUmodule load_module(const char *path) {
  const std::vector<uint8_t> bytes = read_file(path);
  CUmodule m = nullptr;
  CK(g_d.cuModuleLoadData(&m, bytes.data()));
  return m;
}

// One launch timed with CUDA events, repeated `reps` times; returns the
// per-launch milliseconds. Event timing around a single launch is what makes
// this comparable to a Vulkan timestamp: both measure the GPU, not the host.
double time_launch(CUfunction fn, unsigned gx, unsigned gy, unsigned gz,
                   unsigned bx, void **args, int reps) {
  CUevent a = nullptr, b = nullptr;
  CK(g_d.cuEventCreate(&a, 0));
  CK(g_d.cuEventCreate(&b, 0));
  // One warm launch so the first-touch cost is not in the measurement.
  CK(g_d.cuLaunchKernel(fn, gx, gy, gz, bx, 1, 1, 0, nullptr, args, nullptr));
  CK(g_d.cuCtxSynchronize());
  double best = 1e30;
  for (int i = 0; i < reps; i++) {
    CK(g_d.cuEventRecord(a, nullptr));
    CK(g_d.cuLaunchKernel(fn, gx, gy, gz, bx, 1, 1, 0, nullptr, args, nullptr));
    CK(g_d.cuEventRecord(b, nullptr));
    CK(g_d.cuCtxSynchronize());
    float ms = 0;
    CK(g_d.cuEventElapsedTime(&ms, a, b));
    if (ms < best) best = ms;
  }
  return best;
}

float half_at(const std::vector<uint16_t> &v, size_t i) {
  // fp16 -> fp32 without _cvtss_sh: the host compiler here is plain g++ and
  // may not have f16c enabled for the intrinsic path.
  const uint16_t h = v[i];
  const uint32_t sign = (h >> 15) & 1u;
  const uint32_t exp = (h >> 10) & 0x1fu;
  const uint32_t man = h & 0x3ffu;
  float r;
  if (exp == 0) {
    r = std::ldexp(static_cast<float>(man), -24);
  } else if (exp == 31) {
    r = man ? static_cast<float>(NAN) : static_cast<float>(INFINITY);
  } else {
    r = std::ldexp(static_cast<float>(man | 0x400u), static_cast<int>(exp) - 25);
  }
  return sign ? -r : r;
}

uint16_t f2h(float v) {
  // Enough for the small quarter-step patterns the reference inputs use; not a
  // general fp32->fp16 converter (no subnormals, no rounding beyond truncation).
  uint32_t u;
  std::memcpy(&u, &v, sizeof(u));
  const uint32_t sign = (u >> 16) & 0x8000u;
  const int e = static_cast<int>((u >> 23) & 0xffu) - 127 + 15;
  const uint32_t m = u & 0x7fffffu;
  if (e <= 0) return static_cast<uint16_t>(sign);
  if (e >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) |
                               (m >> 13));
}

int run_gemm(int M, int N, int K, int iters) {
  if ((M % 16) || (N % 16) || (K % 16)) {
    std::fprintf(stderr, "gemm: M, N, K must all be multiples of 16\n");
    return 1;
  }

  std::vector<uint16_t> hA(static_cast<size_t>(M) * K),
      hB(static_cast<size_t>(K) * N);
  for (size_t i = 0; i < hA.size(); i++)
    hA[i] = f2h(static_cast<float>((i * 7) % 13) * 0.125f);
  for (size_t i = 0; i < hB.size(); i++)
    hB[i] = f2h(static_cast<float>((i * 5) % 11) * 0.25f);

  CUdeviceptr dA = 0, dB = 0, dC = 0;
  CK(g_d.cuMemAlloc(&dA, hA.size() * 2));
  CK(g_d.cuMemAlloc(&dB, hB.size() * 2));
  CK(g_d.cuMemAlloc(&dC, static_cast<size_t>(M) * N * 4));
  CK(g_d.cuMemcpyHtoD(dA, hA.data(), hA.size() * 2));
  CK(g_d.cuMemcpyHtoD(dB, hB.data(), hB.size() * 2));

  CUmodule mod = load_module("geom_kernels.o");

  // A CPU reference for one output element pair per row keeps the check cheap
  // without skipping validation entirely: a wrong fragment layout shows up as
  // a large error at any sampled index.
  auto check = [&](const std::vector<float> &out) {
    double worst = 0;
    for (int si = 0; si < 16; si++) {
      const int i = (si * 997) % M;
      const int j = (si * 391) % N;
      double s = 0;
      for (int k = 0; k < K; k++)
        s += static_cast<double>(half_at(hA, static_cast<size_t>(i) * K + k)) *
             static_cast<double>(half_at(hB, static_cast<size_t>(k) * N + j));
      worst = std::fmax(worst, std::fabs(out[static_cast<size_t>(i) * N + j] - s));
    }
    return worst;
  };

  std::vector<float> out(static_cast<size_t>(M) * N);
  struct Geom {
    const char *name;
    int am, an;
  } geoms[] = {
      {"1x1_nodb", 1, 1}, {"2x1", 2, 1}, {"2x2", 2, 2}, {"4x2", 4, 2},
      {"8x2", 8, 2},      {"4x4", 4, 4}, {"8x4", 8, 4},
  };
  std::printf("\n  PPU reference GEMM sweep  M=%d N=%d K=%d  (%d launches, min)\n",
              M, N, K, iters);
  std::printf("  %-12s %10s %10s %9s  %s\n", "geometry", "ms", "TFLOPS",
              "maxabs", "grid");
  for (const Geom &g : geoms) {
    char sym[64];
    std::snprintf(sym, sizeof(sym),
                  g.am == 1 && g.an == 1 ? "gemm_1x1_db0" : "gemm_%dx%d_db1",
                  g.am, g.an);
    CUfunction fn = nullptr;
    if (g_d.cuModuleGetFunction(&fn, mod, sym) != CUDA_SUCCESS) {
      std::printf("  %-12s  (kernel %s not in object)\n", g.name, sym);
      continue;
    }
    const int rows = 2 * g.am * 16, cols = 4 * g.an * 16;
    const unsigned gx = static_cast<unsigned>(N / cols);
    const unsigned gy = static_cast<unsigned>(M / rows);
    int m = M, n = N, k = K;
    void *args[] = {&dA, &dB, &dC, &m, &n, &k};
    const double ms = time_launch(fn, gx, gy, 1, 256, args, iters);
    CK(g_d.cuMemcpyDtoH(out.data(), dC, out.size() * 4));
    const double tf = 2.0 * M * N * K / (ms * 1e-3) / 1e12;
    std::printf("  %-12s %10.3f %10.2f %9.1e  %ux%u\n", g.name, ms, tf,
                check(out), gx, gy);
  }

  CK(g_d.cuMemFree(dA));
  CK(g_d.cuMemFree(dB));
  CK(g_d.cuMemFree(dC));
  return 0;
}

// Attribution run: the 8x2 geometry with one stage at a time removed
// (gemm_ablate.cu). Every row runs the same grid and the same K loop, so the
// difference between a row and `full` is the cost of the stage it drops.
// Only `full` is expected to be numerically correct; the rest are timed only.
int run_ablate(int M, int N, int K, int iters) {
  std::vector<uint16_t> hA(static_cast<size_t>(M) * K),
      hB(static_cast<size_t>(K) * N);
  for (size_t i = 0; i < hA.size(); i++)
    hA[i] = f2h(static_cast<float>((i * 7) % 13) * 0.125f);
  for (size_t i = 0; i < hB.size(); i++)
    hB[i] = f2h(static_cast<float>((i * 5) % 11) * 0.25f);

  CUdeviceptr dA = 0, dB = 0, dC = 0;
  CK(g_d.cuMemAlloc(&dA, hA.size() * 2));
  CK(g_d.cuMemAlloc(&dB, hB.size() * 2));
  CK(g_d.cuMemAlloc(&dC, static_cast<size_t>(M) * N * 4));
  CK(g_d.cuMemcpyHtoD(dA, hA.data(), hA.size() * 2));
  CK(g_d.cuMemcpyHtoD(dB, hB.data(), hB.size() * 2));

  CUmodule mod = load_module("gemm_ablate.o");

  // 8x2 fixed, matching geom_kernels: 256 rows x 128 cols per workgroup.
  const unsigned gx = static_cast<unsigned>(N / 128);
  const unsigned gy = static_cast<unsigned>(M / 256);
  const double base = 2.0 * M * N * K;

  std::printf("\n  8x2 stage attribution  M=%d N=%d K=%d  grid %ux%u  (%d launches, min)\n",
              M, N, K, gx, gy, iters);
  std::printf("  %-10s %9s %9s %9s  %s\n", "variant", "ms", "TFLOPS",
              "% of full", "kept");
  struct Row {
    const char *name, *sym, *kept;
  } rows[] = {
      {"full", "gemm_full", "stage+gather+mma"},
      {"no_mma", "gemm_no_mma", "stage+gather"},
      {"no_gather", "gemm_no_gather", "stage+mma"},
      {"no_stage", "gemm_no_stage", "gather+mma"},
      {"mma_only", "gemm_mma_only", "mma"},
  };
  double full_ms = 0;
  for (const Row &r : rows) {
    CUfunction fn = nullptr;
    if (g_d.cuModuleGetFunction(&fn, mod, r.sym) != CUDA_SUCCESS) {
      std::printf("  %-10s  (kernel %s not in object)\n", r.name, r.sym);
      continue;
    }
    int m = M, n = N, k = K;
    void *args[] = {&dA, &dB, &dC, &m, &n, &k};
    const double ms = time_launch(fn, gx, gy, 1, 256, args, iters);
    if (full_ms == 0) full_ms = ms;
    std::printf("  %-10s %9.3f %9.2f %8.1f%%  %s\n", r.name, ms,
                base / (ms * 1e-3) / 1e12, 100.0 * full_ms / ms, r.kept);
  }

  CK(g_d.cuMemFree(dA));
  CK(g_d.cuMemFree(dB));
  CK(g_d.cuMemFree(dC));
  return 0;
}

// Pipelined staging vs. the reference loop order, at the same geometry.
// Correctness is checked here because the reordering touches the data path.
int run_pipe(int M, int N, int K, int iters) {
  std::vector<uint16_t> hA(static_cast<size_t>(M) * K),
      hB(static_cast<size_t>(K) * N);
  for (size_t i = 0; i < hA.size(); i++)
    hA[i] = f2h(static_cast<float>((i * 7) % 13) * 0.125f);
  for (size_t i = 0; i < hB.size(); i++)
    hB[i] = f2h(static_cast<float>((i * 5) % 11) * 0.25f);

  CUdeviceptr dA = 0, dB = 0, dC = 0;
  CK(g_d.cuMemAlloc(&dA, hA.size() * 2));
  CK(g_d.cuMemAlloc(&dB, hB.size() * 2));
  CK(g_d.cuMemAlloc(&dC, static_cast<size_t>(M) * N * 4));
  CK(g_d.cuMemcpyHtoD(dA, hA.data(), hA.size() * 2));
  CK(g_d.cuMemcpyHtoD(dB, hB.data(), hB.size() * 2));

  auto check = [&](const std::vector<float> &out) {
    double worst = 0;
    for (int si = 0; si < 16; si++) {
      const int i = (si * 997) % M;
      const int j = (si * 391) % N;
      double s = 0;
      for (int k = 0; k < K; k++)
        s += static_cast<double>(half_at(hA, static_cast<size_t>(i) * K + k)) *
             static_cast<double>(half_at(hB, static_cast<size_t>(k) * N + j));
      worst = std::fmax(worst, std::fabs(out[static_cast<size_t>(i) * N + j] - s));
    }
    return worst;
  };

  std::vector<float> out(static_cast<size_t>(M) * N);
  const double base = 2.0 * M * N * K;

  struct Tgt {
    const char *obj, *sym, *label;
    int rows, cols;
  // rows/cols MUST match the kernel's own ROWS = 2*AM*16, COLS = 4*AN*16
  // (gemm_pipe.cu). They used to say 256 for 4x4 (AM=4 -> 128), which halved
  // gy: only half the output rows were computed while the TFLOPS formula
  // divided the full 2MNK by the half-size timing, inflating pipe 4x4 by 2x
  // (84.8 -> really ~42 TF). The maxabs check missed it because dC happened to
  // be reallocated over the previous target's correct full-matrix result.
  } tgts[] = {
      {"geom_kernels.o", "gemm_8x2_db1", "ref 8x2 (barrier before mma)", 256, 128},
      {"gemm_pipe.o", "gemm_pipe_8x2", "pipe 8x2 (mma over the loads)", 256, 128},
      {"gemm_pipe.o", "gemm_pipe_4x4", "pipe 4x4 (mma over the loads)", 128, 256},
      {"gemm_pipe.o", "gemm_pipe_4x8", "pipe 4x8 (mma over the loads)", 128, 512},
      {"gemm_pipe.o", "gemm_pipe_8x4", "pipe 8x4 (mma over the loads)", 256, 256},
  };

  std::printf("\n  pipelined staging  M=%d N=%d K=%d  (%d launches, min)\n", M,
              N, K, iters);
  std::printf("  %-32s %9s %9s %9s\n", "kernel", "ms", "TFLOPS", "maxabs");
  for (const Tgt &t : tgts) {
    CUmodule mod = load_module(t.obj);
    CUfunction fn = nullptr;
    if (g_d.cuModuleGetFunction(&fn, mod, t.sym) != CUDA_SUCCESS) {
      std::printf("  %-32s  (kernel %s not in %s)\n", t.label, t.sym, t.obj);
      continue;
    }
    const unsigned gx = static_cast<unsigned>(N / t.cols);
    const unsigned gy = static_cast<unsigned>(M / t.rows);
    int m = M, n = N, k = K;
    void *args[] = {&dA, &dB, &dC, &m, &n, &k};
    const double ms = time_launch(fn, gx, gy, 1, 256, args, iters);
    CK(g_d.cuMemcpyDtoH(out.data(), dC, out.size() * 4));
    std::printf("  %-32s %9.3f %9.2f %9.1e\n", t.label, ms,
                base / (ms * 1e-3) / 1e12, check(out));
  }

  CK(g_d.cuMemFree(dA));
  CK(g_d.cuMemFree(dB));
  CK(g_d.cuMemFree(dC));
  return 0;
}

// Bisect harness: load one object and run the named kernel with float buffers.
// Used while bringing up the device path (see the notes in build-and-run.sh on
// hgcc's broken host compilation); not part of the normal sweep.
int run_probe(const char *obj, const char *fn_name, int n, int threads) {
  std::vector<float> h(n), o(n);
  for (int i = 0; i < n; i++) h[i] = static_cast<float>(i);
  CUdeviceptr dA = 0, dC = 0;
  CK(g_d.cuMemAlloc(&dA, n * 4));
  CK(g_d.cuMemAlloc(&dC, n * 4));
  CK(g_d.cuMemcpyHtoD(dA, h.data(), n * 4));
  CUmodule mod = load_module(obj);
  CUfunction f = nullptr;
  CK(g_d.cuModuleGetFunction(&f, mod, fn_name));
  void *a[] = {&dA, &dC};
  const double ms = time_launch(f, 1, 1, 1, threads, a, 3);
  CK(g_d.cuMemcpyDtoH(o.data(), dC, o.size() * 4));
  std::printf("  %s: %.4f ms  out[0]=%.1f out[1]=%.1f (expect 0, 2)\n", fn_name,
              ms, o[0], o[1]);
  CK(g_d.cuMemFree(dA));
  CK(g_d.cuMemFree(dC));
  return 0;
}

// The IR-only peak probe: make_peak_ir.py emits LLVM IR that calls
// llvm.ppu.mma directly over constant fragments, with no __half anywhere.
//
// It exists to give the GEMM sweep a denominator. `run_ref peak` (mma_peak.cu)
// issues one dependent chain and therefore measures latency -- 110.6 TFLOPS.
// The instruction's throughput ceiling needs several independent accumulators
// in flight, which is what this mode's `chains` argument selects: 4 chains
// reaches 137.1 TFLOPS and is where the machine saturates.
//
// Because llc is what every path ends at, the instruction stream here is the
// hardware's, not a translation artifact -- the disassembly is N back-to-back
// v.mma with no operand moves between them.
int run_peak_ir(const char *obj, int chains, int iters, int blocks, int threads) {
  std::vector<float> out(static_cast<size_t>(blocks) * threads * 8);
  CUdeviceptr dC = 0;
  CK(g_d.cuMemAlloc(&dC, out.size() * 4));

  CUmodule mod = load_module(obj);
  CUfunction fn = nullptr;
  CK(g_d.cuModuleGetFunction(&fn, mod, "mma_peak"));
  void *args[] = {&dC, &iters};
  const double ms = time_launch(fn, blocks, 1, 1, threads, args, 5);

  double checksum = 0;
  CK(g_d.cuMemcpyDtoH(out.data(), dC, out.size() * 4));
  for (float v : out) checksum += v;

  const int warps = (threads / 32) * blocks;
  const double flops = static_cast<double>(chains) * iters * 8192.0 * warps;
  std::printf("\n  PPU MMA ceiling: %s  %d blocks x %d threads, "
              "%d rounds x %d chains (%d warps)\n", obj, blocks, threads, iters,
              chains, warps);
  std::printf("  %10.3f ms   %8.2f TFLOPS   checksum %.3g\n", ms,
              flops / (ms * 1e-3) / 1e12, checksum);
  CK(g_d.cuMemFree(dC));
  return 0;
}

int run_peak(int iters, int blocks) {
  std::vector<uint16_t> hA(256, f2h(0.25f)), hB(256, f2h(0.5f));
  CUdeviceptr dA = 0, dB = 0, dC = 0;
  CK(g_d.cuMemAlloc(&dA, hA.size() * 2));
  CK(g_d.cuMemAlloc(&dB, hB.size() * 2));
  CK(g_d.cuMemAlloc(&dC, 256 * 4));
  CK(g_d.cuMemcpyHtoD(dA, hA.data(), hA.size() * 2));
  CK(g_d.cuMemcpyHtoD(dB, hB.data(), hB.size() * 2));

  CUmodule mod = load_module("mma_peak.o");

  // Path check first: a plain kernel proves the module load and launch call are
  // wired correctly, so a failure in the MMA kernel can be attributed to that
  // kernel rather than to this driver.
  {
    CUfunction f = nullptr;
    CK(g_d.cuModuleGetFunction(&f, mod, "noop_fill"));
    int n = 256;
    void *a[] = {&dC, &n};
    const double ms = time_launch(f, 1, 1, 1, 256, a, 3);
    std::vector<float> o(256);
    CK(g_d.cuMemcpyDtoH(o.data(), dC, o.size() * 4));
    std::printf("  launch path: noop_fill %.4f ms, C[255]=%.0f (expect 255)\n",
                ms, o[255]);
  }

  CUfunction fn = nullptr;
  CK(g_d.cuModuleGetFunction(&fn, mod, "mma_peak"));
  void *args[] = {&dA, &dB, &dC, &iters};
  // One warp = one subgroup, which is what the working wmma probe on this
  // device launches. See the kernel's comment on why the block is 32 wide.
  const unsigned threads = 32;
  const double ms = time_launch(fn, blocks, 1, 1, threads, args, 5);
  // One subgroup per block, one 16x16x16 MMA per iteration: 8192 FLOPs.
  const double flops = 1.0 * iters * 8192.0 * blocks;
  std::printf("\n  PPU tensor-core ceiling: %d blocks x 1 subgroup, "
              "%d MMAs each\n", blocks, iters);
  std::printf("  %10.3f ms   %8.2f TFLOPS  (fp16 in, fp32 accumulate)\n", ms,
              flops / (ms * 1e-3) / 1e12);
  std::printf("  This is an upper bound: no staging, no barriers, fragments "
              "resident.\n  A real GEMM's distance from it is feed cost, not "
              "translation cost.\n");

  CK(g_d.cuMemFree(dA));
  CK(g_d.cuMemFree(dB));
  CK(g_d.cuMemFree(dC));
  return 0;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr,
                 "usage: run_ref gemm <M> <N> <K> <iters>\n"
                 "       run_ref peak [iters] [blocks]\n"
                 "       run_ref peak-ir [iters] [blocks]\n");
    return 2;
  }
  if (!load_driver()) return 1;

  CK(g_d.cuInit(0));
  int dev = 0;
  if (const char *e = std::getenv("VK_PPU_DEVICE_INDEX")) dev = std::atoi(e);
  CUdevice cu = 0;
  CK(g_d.cuDeviceGet(&cu, dev));
  CUcontext ctx = nullptr;
  CK(g_d.cuCtxCreate(&ctx, 0, cu));

  int rc;
  const std::string mode = argv[1];
  if (mode == "gemm") {
    if (argc < 6) {
      std::fprintf(stderr, "gemm needs M N K iters\n");
      return 2;
    }
    rc = run_gemm(std::atoi(argv[2]), std::atoi(argv[3]), std::atoi(argv[4]),
                  std::atoi(argv[5]));
  } else if (mode == "pipe") {
    if (argc < 6) {
      std::fprintf(stderr, "pipe needs M N K iters\n");
      return 2;
    }
    rc = run_pipe(std::atoi(argv[2]), std::atoi(argv[3]), std::atoi(argv[4]),
                  std::atoi(argv[5]));
  } else if (mode == "ablate") {
    if (argc < 6) {
      std::fprintf(stderr, "ablate needs M N K iters\n");
      return 2;
    }
    rc = run_ablate(std::atoi(argv[2]), std::atoi(argv[3]),
                    std::atoi(argv[4]), std::atoi(argv[5]));
  } else if (mode == "peak-ir") {
    // peak-ir [object] [chains] [iters] [blocks] [threads]
    const char *obj = argc > 2 ? argv[2] : "mma_peak_ir.o";
    rc = run_peak_ir(obj, argc > 3 ? std::atoi(argv[3]) : 4,
                     argc > 4 ? std::atoi(argv[4]) : 20000,
                     argc > 5 ? std::atoi(argv[5]) : 1024,
                     argc > 6 ? std::atoi(argv[6]) : 32);
  } else if (mode == "peak") {
    rc = run_peak(argc > 2 ? std::atoi(argv[2]) : 20000,
                  argc > 3 ? std::atoi(argv[3]) : 1024);
  } else if (mode == "probe") {
    if (argc < 4) {
      std::fprintf(stderr, "probe needs <object> <kernel>\n");
      return 2;
    }
    rc = run_probe(argv[2], argv[3], argc > 4 ? std::atoi(argv[4]) : 64,
                   argc > 5 ? std::atoi(argv[5]) : 32);
  } else {
    std::fprintf(stderr, "unknown mode '%s'\n", mode.c_str());
    return 2;
  }

  g_d.cuCtxDestroy(ctx);
  return rc;
}
