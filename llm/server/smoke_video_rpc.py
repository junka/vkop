#!/usr/bin/env python3
"""Smoke-test the h3_serve line protocol (no HTTP involved).

Runs: COUNT, a rejected request (bad size, no GPU), a fresh prompt (text tower,
then the DiT and decoders load), the same prompt with another seed (prompt
cache hit, DiT still resident), a STOP after one step, UNLOAD, BYE. Prints
every protocol line, the per-request metrics, and with --peakmem the process's
peak phys_footprint.

  python3 llm/server/smoke_video_rpc.py --out-dir /tmp/vid \\
      --dit ~/models/h3_fl2va_turbo4v2/dit_int4.vkopbin --te ~/models/h3_fl2va_te4/te.vkopbin \\
      --embed ~/models/h3_fl2va_te/embed_tokens.bf16 --vae ~/models/h3_fl2va_vae/vae.vkopbin \\
      --audio-vae ~/models/h3_fl2va_avae/avae_fp32.vkopbin --steps 4 --shift-video 6
"""
import argparse
import base64
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def b64(s):
    return base64.b64encode(s.encode()).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=os.path.join(ROOT, "build", "h3_serve"))
    for k in ("dit", "te", "embed", "vae"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--audio-vae", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--shift-video", type=float, default=6.0)
    ap.add_argument("--size", default="512x288")
    ap.add_argument("--frames", type=int, default=56)
    ap.add_argument("--prompt", default="A golden retriever puppy runs across a sunlit meadow "
                    "toward the camera, ears flapping, warm golden-hour light, cinematic. "
                    "Audio: cheerful birdsong and the soft rustle of grass.")
    ap.add_argument("--log", default=None, help="backend log file (default: stderr)")
    ap.add_argument("--peakmem", default=None, help="tools/peakmem binary: record the peak")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    x = lambda p: os.path.expanduser(p)  # noqa: E731
    argv = [a.bin, "--dit", x(a.dit), "--te", x(a.te), "--embed", x(a.embed),
            "--vae", x(a.vae), "--out-dir", a.out_dir, "--steps", str(a.steps),
            "--shift-video", repr(a.shift_video)]
    if a.audio_vae:
        argv += ["--audio-vae", x(a.audio_vae)]
    # macOS strips DYLD_* from a SIP-protected python's environment: say it again.
    env = dict(os.environ, VKOP_ACTIVATION_REUSE="1")
    env.setdefault("DYLD_FALLBACK_LIBRARY_PATH", "/opt/homebrew/lib")
    env.setdefault("VK_ICD_FILENAMES", "/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json")
    r_in, w_in = os.pipe()
    r_out, w_out = os.pipe()
    log = open(a.log, "w") if a.log else sys.stderr
    proc = subprocess.Popen(argv + ["--rpc-in", str(r_in), "--rpc-out", str(w_out)],
                            pass_fds=(r_in, w_out), stdout=log, stderr=log, env=env, cwd=ROOT)
    os.close(r_in)
    os.close(w_out)
    w = os.fdopen(w_in, "wb", buffering=0)
    r = os.fdopen(r_out, "rb")
    peak = None
    if a.peakmem:
        peak_file = os.path.join(a.out_dir, "peak.txt")
        peak = subprocess.Popen([a.peakmem, str(proc.pid), os.path.join(a.out_dir, "peak.tl")],
                                stdout=open(peak_file, "w"))

    def send(line):
        print(">", line if len(line) < 90 else line[:87] + "...")
        w.write((line + "\n").encode())

    def recv():
        line = r.readline().decode().rstrip("\n")
        if not line:
            raise SystemExit(f"h3_serve closed the pipe (exit {proc.poll()})")
        kind, _, rest = line.partition(" ")
        shown = line
        if kind == "ERROR":
            rid, _, msg = rest.partition(" ")
            shown = f"ERROR {rid} {base64.b64decode(msg).decode()}"
        elif kind in ("VIDEO", "DONE"):
            f = rest.split()
            shown = f"{kind} {f[0]} " + (base64.b64decode(f[-1]).decode() if kind == "VIDEO"
                                         else f[1])
        print("<", shown)
        return kind, rest

    def gen(rid, seed, stop_after=None):
        w_, h_ = a.size.split("x")
        t0 = time.time()
        send(f"GEN {rid} {w_} {h_} {a.frames} 0 {seed} {b64(a.prompt)}")
        video, metrics = None, None
        while True:
            kind, rest = recv()
            f = rest.split()
            if kind == "STEP" and stop_after and int(f[1]) == stop_after:
                send(f"STOP {rid}")
            elif kind == "VIDEO":
                video = base64.b64decode(f[1]).decode()
            elif kind == "DONE":
                metrics = json.loads(base64.b64decode(f[2]))
                print("  metrics", json.dumps(metrics))
                print(f"  wall {time.time() - t0:.1f}s")
                return f[1], video, metrics
            elif kind == "ERROR":
                return "error", None, None

    print("<", r.readline().decode().rstrip())  # READY
    send(f"COUNT c1 {b64(a.prompt)}")
    recv()
    send(f"GEN bad 500 288 56 4 1 {b64(a.prompt)}")
    recv()
    reason, video, m1 = gen("fresh", 42)
    ok = reason == "done" and video and os.path.getsize(video) > 0
    if video:
        shutil.copy(video, os.path.join(a.out_dir, "fresh_keep.mp4"))
    reason2, video2, m2 = gen("cached", 7)
    ok = ok and reason2 == "done" and m2 and m2["prompt_cache_hit"] and m2["load_s"] == 0
    reason3, video3, _ = gen("stopped", 9, stop_after=1)
    ok = ok and reason3 == "stop" and video3 is None
    send("UNLOAD")
    recv()
    send("BYE")
    recv()
    proc.wait()
    if peak:
        peak.wait()
        print("  " + open(os.path.join(a.out_dir, "peak.txt")).read().strip())
    print("SMOKE", "OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
