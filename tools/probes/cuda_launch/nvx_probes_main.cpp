// Dispatcher for the NVX correctness probes (byte / dtype / nib / nvfp4 /
// gemm_bridge). Formerly five standalone executables.
//
//   nvx_probes                    list every probe
//   nvx_probes <name> [args...]   run one probe; extra args go to the probe
//   nvx_probes all [args...]      run every probe, in-process, in order
//
// Arguments are forwarded verbatim: argv[0] becomes the probe's own name and
// argv[1..] the caller's tail, which is exactly the layout each probe's main()
// used to see, so recorded command lines still work with the name inserted:
//   ./byte_probe gemm.ptx 256 256 128 1 s8
//     ->  ./nvx_probes byte gemm.ptx 256 256 128 1 s8
//
// A probe returns 0 (ok), 1 (setup failed), 2 (wrong answer), 4 (device lost),
// or 3 (Skipped: no NVX device on this machine). `all` treats 3 as a skip, not a
// failure, and reports the counts.
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <vector>

#include "nvx_probe_registry.hpp"
#include "nvx_probe_common.hpp"

namespace nvx {

namespace {
std::vector<NvxProbe> &registry() {
    static std::vector<NvxProbe> probes;
    return probes;
}
} // namespace

void register_nvx_probe(NvxProbe probe) { registry().push_back(probe); }
const std::vector<NvxProbe> &all_nvx_probes() { return registry(); }

namespace {

const NvxProbe *find_probe(const char *name) {
    for (const NvxProbe &p : all_nvx_probes()) {
        if (std::strcmp(p.name, name) == 0) return &p;
    }
    return nullptr;
}

void list_probes() {
    std::printf("usage: nvx_probes <name> [args...] | nvx_probes all [args...]\n\n");
    std::printf("  %-14s %s\n", "all", "run every probe");
    for (const NvxProbe &p : all_nvx_probes()) {
        std::printf("  %-14s %s\n", p.name, p.help ? p.help : "");
    }
    std::printf("\nargs go to the probe itself, e.g.\n"
                "  nvx_probes byte gemm.ptx 256 256 128 1 s8\n"
                "  nvx_probes all gemm.ptx\n");
}

// Run one probe in a forked child. See the registry header: the shared harness
// exits() on a setup error, so a probe must not share this process with the next.
int run_one(const NvxProbe &probe, const std::vector<char *> &args) {
    std::fflush(nullptr);
    int pipefd[2];
    if (pipe(pipefd) != 0) { perror("pipe"); return 2; }
    const pid_t pid = fork();
    if (pid < 0) { perror("fork"); close(pipefd[0]); close(pipefd[1]); return 2; }
    if (pid == 0) {
        close(pipefd[0]);   // child keeps only the write end
        std::vector<char *> child_argv;
        child_argv.reserve(args.size() + 2);
        child_argv.push_back(const_cast<char *>(probe.name));
        for (char *a : args) child_argv.push_back(a);
        child_argv.push_back(nullptr);
        const int rc = probe.run(static_cast<int>(child_argv.size()) - 1, child_argv.data());
        std::fflush(nullptr);
        // Hand the rc back through the pipe: exit() bypasses the return, so a
        // probe that exits(1) still reports 1 here rather than a bare signal.
        ssize_t w = write(pipefd[1], &rc, sizeof rc);
        (void)w;
        _exit(0);
    }
    close(pipefd[1]);
    int rc = -1;
    ssize_t got = read(pipefd[0], &rc, sizeof rc);
    close(pipefd[0]);
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) { perror("waitpid"); return 2; }
    if (WIFSIGNALED(status)) {
        std::printf("%s: killed by signal %d\n", probe.name, WTERMSIG(status));
        return 1;
    }
    // No value in the pipe means the child exited without returning (the
    // harness's exit()): fall back to its exit status.
    return (got == (ssize_t)sizeof rc) ? rc : WEXITSTATUS(status);
}

} // namespace
} // namespace nvx

int main(int argc, char **argv) {
    using namespace nvx;

    const char *name = nullptr;
    std::vector<char *> args;
    for (int i = 1; i < argc; ++i) {
        if (!name) name = argv[i];
        else       args.push_back(argv[i]);
    }

    if (!name || std::strcmp(name, "-h") == 0 || std::strcmp(name, "--help") == 0) {
        list_probes();
        return name ? 0 : 2;
    }

    if (std::strcmp(name, "all") == 0) {
        int failed = 0, skipped = 0, ran = 0;
        for (const NvxProbe &p : all_nvx_probes()) {
            std::printf("\n===== %s =====\n", p.name);
            const int rc = run_one(p, args);
            ran++;
            // 3 is kSkip: no NVX device here, which is not a probe failure.
            if (rc == nvx::kSkip) {
                std::printf("---- %s SKIPPED (no NVX device)\n", p.name);
                skipped++;
            } else if (rc != 0) {
                std::printf("---- %s FAILED (rc=%d)\n", p.name, rc);
                failed++;
            }
        }
        std::printf("\n%s: %d probe(s) ran, %d skipped, %d failed\n",
                    failed ? "FAIL" : "PASS", ran, skipped, failed);
        return failed == 0 ? 0 : 1;
    }

    const NvxProbe *probe = find_probe(name);
    if (!probe) {
        std::printf("FAIL: unknown probe '%s'\n\n", name);
        list_probes();
        return 2;
    }
    return run_one(*probe, args);
}
