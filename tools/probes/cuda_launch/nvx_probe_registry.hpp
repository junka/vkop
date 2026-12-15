// Dispatcher plumbing for the VK_NV_cuda_kernel_launch correctness probes.
//
// These five (byte / dtype / nib / nvfp4 / gemm_bridge) were the last standalone
// executables in this directory: each carried its own main(), so building one
// spent the shared-header prefix again and nothing could run them as a sweep.
// They now register themselves and a single nvx_probes binary dispatches by
// name, the same way tools/probes/probe_common.hpp does for the vkop op probes.
//
// It is a separate copy of that idea rather than a reuse of probe_common.hpp
// because these probes link ONLY libvulkan -- no libvkop, no vload -- which is
// the portability claim of the NVX bridge. Pulling in the vkop dispatcher would
// drag those libraries into a binary that is supposed to run on a board with no
// vkop build.
//
// One deliberate difference from probe_common: each probe runs in a FORKED
// child, even though these probes keep no process-wide state between runs. The
// reason is failure, not state: the shared harness exits() on a bad path (slurp
// cannot open the PTX, a VkResult check fails), so in-process a single probe's
// setup error takes down an `all` sweep before the next probe gets a chance. The
// fork gives each probe the fresh process its main() assumed, and a signal
// death is turned into an ordinary failure the parent can report.
#ifndef VKOP_PROBES_CUDA_LAUNCH_NVX_PROBE_REGISTRY_HPP_
#define VKOP_PROBES_CUDA_LAUNCH_NVX_PROBE_REGISTRY_HPP_

#include <vector>

namespace nvx {

struct NvxProbe {
    const char *name;
    const char *help;
    // The probe's former main(). argv[0] is the probe's own name and argv[1..]
    // are whatever the caller typed after it, so a probe that read argc/argv
    // still sees the same layout it always did.
    int (*run)(int argc, char **argv);
};

void register_nvx_probe(NvxProbe probe);
const std::vector<NvxProbe> &all_nvx_probes();

// At the end of each probe file, inside namespace nvx:
//   REGISTER_NVX_PROBE("byte", "int8 / fp8-e4m3 / fp8-e5m2 byte-weight GEMM",
//                      run_byte);
#define REGISTER_NVX_PROBE(probe_name, probe_help, probe_run)                \
    struct RegisterNvxProbe_##probe_run {                                    \
        RegisterNvxProbe_##probe_run() {                                      \
            ::nvx::register_nvx_probe({probe_name, probe_help, probe_run});   \
        }                                                                     \
    };                                                                        \
    [[maybe_unused]] RegisterNvxProbe_##probe_run register_nvx_probe_##probe_run

} // namespace nvx

#endif // VKOP_PROBES_CUDA_LAUNCH_NVX_PROBE_REGISTRY_HPP_
