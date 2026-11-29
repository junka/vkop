"""h3_serve behind the gateway: process, protocol, job queue and the video routes.

MiniMax-H3 FL2VA turns a prompt into a short video with sound, and one request
takes minutes (512x288x56 frames on the 4-step DiT: ~40 s; 1344x768: ~5 min).
So the routes follow the asynchronous shape of OpenAI's Videos API: create a
job, poll it, download the result.

  POST   /v1/videos                 create a job
    {"prompt": "...",
     "model": "vkop-minimax-h3",      # optional; must name this model
     "size": "512x288",               # WxH, multiples of 32 in 256..1920
     "seconds": "2.3",                # or "frames": 56 (24 fps; snapped up to 17k+5)
     "steps": 4, "seed": 7}           # vkop extensions, both optional
    -> 200 {"id": "video_...", "object": "video", "status": "queued", ...}
  GET    /v1/videos/{id}            the job: status queued | in_progress |
                                    completed | failed, progress 0..100
  GET    /v1/videos/{id}/content    the mp4 (H.264 + AAC), once completed
  GET    /v1/videos                 every job the gateway still holds, newest first
  DELETE /v1/videos/{id}            cancel (a running job stops at the next
                                    denoising step) and forget it, file included

Jobs run one at a time, in order, on one worker thread; the GPU itself is
arbitrated by model_manager (the LLM is unloaded first if both do not fit).
A finished job's file stays until it is deleted or pushed out by newer jobs
(--video-keep-jobs).
"""
import base64
import collections
import json
import os
import re
import secrets
import shutil
import sys
import tempfile
import threading
import time

from anthropic_server import Backend, _decode_err

FPS = 24


class VideoBackend(Backend):
    """One h3_serve process. Reuses Backend's spawn/relaunch plumbing."""

    def __init__(self, argv, env=None, mem_gb=18.0):
        self.mem_gb = float(mem_gb)
        self.max_prompt_tokens = 0
        self.default_steps = 0
        self._loaded = False  # graphs resident in the process (not just alive)
        self.out_dir = tempfile.mkdtemp(prefix="vkop-video-")
        super().__init__(argv + ["--out-dir", self.out_dir], env, max_kv=0)

    # -- ModelManager worker interface -------------------------------------
    @property
    def resident(self):
        return self._loaded and self.proc.poll() is None

    def evict(self):
        """Release the graphs; the process and its prompt cache stay."""
        with self._lock:
            if self.proc.poll() is not None:
                self._loaded = False
                return
            self._send("UNLOAD")
            while True:
                kind, _, rest = self._recv().partition(" ")
                if kind == "OK":
                    break
                if kind == "ERROR":
                    raise RuntimeError(_decode_err(rest))
            self._loaded = False

    # -- protocol ----------------------------------------------------------
    def wait_ready(self, timeout=120.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"h3_serve exited with {self.proc.returncode}")
            kind, _, rest = self._recv().partition(" ")
            if kind == "READY":
                # READY <abi> <max_prompt_tokens> <default_steps>
                f = rest.split()
                self.abi = int(f[0])
                self.max_prompt_tokens, self.default_steps = int(f[1]), int(f[2])
                self._loaded = False  # a fresh process holds no graphs
                return
            if kind == "FATAL":
                raise RuntimeError(base64.b64decode(rest).decode("utf-8", "replace"))
        raise RuntimeError("h3_serve did not become ready")

    def count(self, prompt, rid="c", wait=True):
        """Tokens in `prompt`, or None when `wait` is False and a generation
        holds the process (COUNT would queue behind minutes of GPU work)."""
        if not self._lock.acquire(blocking=wait):
            return None
        try:
            self._ensure_alive()
            self._send(f"COUNT {rid} {base64.b64encode(prompt.encode()).decode()}")
            while True:
                kind, _, rest = self._recv().partition(" ")
                if kind == "COUNTED":
                    return int(rest.split()[1])
                if kind == "ERROR":
                    raise RuntimeError(_decode_err(rest))
        finally:
            self._lock.release()

    def generate(self, rid, prompt, width, height, frames, steps, seed):
        """Yield ('stage', name), ('step', step, steps), ('video', path),
        ('done', reason, metrics)."""
        with self._lock:
            self._ensure_alive()
            self._send(f"GEN {rid} {width} {height} {frames} {steps} {seed} "
                       f"{base64.b64encode(prompt.encode()).decode()}")
            while True:
                kind, _, rest = self._recv().partition(" ")
                f = rest.split()
                if kind == "STAGE":
                    if f[1] in ("load", "denoise"):
                        self._loaded = True
                    yield ("stage", f[1])
                elif kind == "STEP":
                    yield ("step", int(f[1]), int(f[2]))
                elif kind == "VIDEO":
                    yield ("video", base64.b64decode(f[1]).decode())
                elif kind == "DONE":
                    yield ("done", f[1], json.loads(base64.b64decode(f[2])))
                    return
                elif kind == "ERROR":
                    raise RuntimeError(_decode_err(rest))

    def stop(self, rid):
        self._send(f"STOP {rid}")

    def close(self):
        super().close()
        shutil.rmtree(self.out_dir, ignore_errors=True)


# --------------------------------------------------------------------------
# Requests
# --------------------------------------------------------------------------
class BadVideoRequest(ValueError):
    pass


_SIZE = re.compile(r"^(\d+)x(\d+)$")


def snap_frames(frames):
    """h3_serve's temporal snap: at least 5, then up to the next 17k+5."""
    frames = max(5, int(frames))
    while frames % 17 != 5:
        frames += 1
    return frames


def parse_request(req, model_name, default_steps, default_size="512x288",
                  default_seconds=2.3, max_steps=100, max_frames=241):
    """Request JSON -> dict(prompt, width, height, frames, steps, seed)."""
    prompt = req.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise BadVideoRequest("prompt must be a non-empty string")
    model = req.get("model")
    if model is not None and model != model_name:
        raise BadVideoRequest(f"model {model!r} is not available (this gateway "
                              f"serves {model_name!r})")
    size = req.get("size") or default_size
    m = _SIZE.match(size) if isinstance(size, str) else None
    if not m:
        raise BadVideoRequest('size must look like "512x288"')
    width, height = int(m.group(1)), int(m.group(2))
    if not (256 <= width <= 1920 and 256 <= height <= 1920) or width % 32 or height % 32:
        raise BadVideoRequest("width and height must be multiples of 32 in 256..1920")
    if "frames" in req:
        frames = req["frames"]
        if not isinstance(frames, int) or isinstance(frames, bool) \
                or not 5 <= frames <= max_frames:
            raise BadVideoRequest(f"frames must be an integer in 5..{max_frames}")
    else:
        seconds = req.get("seconds", default_seconds)
        try:
            seconds = float(seconds)  # OpenAI sends it as a string
        except (TypeError, ValueError):
            raise BadVideoRequest("seconds must be a number (or a numeric string)")
        if not 0.2 <= seconds <= max_frames / FPS:
            raise BadVideoRequest(f"seconds must be in 0.2..{max_frames / FPS:g}")
        frames = round(seconds * FPS)
    frames = snap_frames(frames)
    if frames > max_frames:
        raise BadVideoRequest(f"at most {max_frames} frames "
                              f"({max_frames / FPS:g} s at {FPS} fps)")
    steps = req.get("steps", default_steps)
    if not isinstance(steps, int) or isinstance(steps, bool) \
            or not 1 <= steps <= max_steps:
        raise BadVideoRequest(f"steps must be an integer in 1..{max_steps}")
    seed = req.get("seed")
    if seed is None:
        seed = secrets.randbelow(2**31)
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**32:
        raise BadVideoRequest("seed must be a non-negative 32-bit integer")
    return {"prompt": prompt, "width": width, "height": height, "frames": frames,
            "steps": steps, "seed": seed}


# --------------------------------------------------------------------------
# Jobs
# --------------------------------------------------------------------------
# How far along a job is at the start of each stage, and the share the
# denoising steps fill: the steps are most of the time on every size.
_STAGE_PROGRESS = {"text": 2, "load": 6, "denoise": 10, "audio": 85, "vae": 88}


class Job:
    def __init__(self, params, model):
        self.id = "video_" + secrets.token_hex(12)
        self.params = params
        self.model = model
        self.status = "queued"
        self.progress = 0
        self.stage = None
        self.created_at = int(time.time())
        self.completed_at = None
        self.path = None
        self.error = None
        self.metrics = {}
        self.cancel = False

    def to_json(self):
        p = self.params
        out = {
            "id": self.id,
            "object": "video",
            "model": self.model,
            "status": self.status,
            "progress": self.progress,
            "created_at": self.created_at,
            "completed_at": self.completed_at,
            "size": f"{p['width']}x{p['height']}",
            "seconds": f"{p['frames'] / FPS:.2f}",
            "prompt": p["prompt"],
            "vkop": {"frames": p["frames"], "steps": p["steps"], "seed": p["seed"],
                     "stage": self.stage, **self.metrics},
        }
        if self.error:
            out["error"] = self.error
        return out


class JobQueue:
    """FIFO of jobs, one worker thread, bounded history.

    `run(job, on_event)` does the work (see VideoService.run); everything here
    is bookkeeping, so it is testable with a fake runner and no GPU.
    """

    def __init__(self, run, keep=32, log=None):
        self._run = run
        self.keep = int(keep)
        self.jobs = collections.OrderedDict()  # id -> Job, oldest first
        self._pending = collections.deque()
        self._cv = threading.Condition()
        self._log = log or (lambda msg: print(msg, file=sys.stderr))
        self._current = None
        self._thread = threading.Thread(target=self._loop, name="video-jobs", daemon=True)
        self._thread.start()

    def submit(self, job):
        with self._cv:
            self.jobs[job.id] = job
            self._pending.append(job)
            self._trim()
            self._cv.notify()
        return job

    def get(self, jid):
        with self._cv:
            return self.jobs.get(jid)

    def list(self):
        with self._cv:
            return list(reversed(self.jobs.values()))

    def delete(self, jid, stop=None):
        """Forget a job. A queued one never runs; a running one is asked to
        stop (`stop(job)`), and its file is removed when it ends."""
        with self._cv:
            job = self.jobs.pop(jid, None)
            if job is None:
                return None
            job.cancel = True
            if job in self._pending:
                self._pending.remove(job)
            running = job is self._current
        if running and stop is not None:
            stop(job)
        elif not running:
            _remove(job.path)
        return job

    def _trim(self):
        # Oldest finished jobs go first; queued and running ones are never
        # dropped (their owners are still waiting on them).
        while len(self.jobs) > self.keep:
            victim = next((j for j in self.jobs.values()
                           if j.status in ("completed", "failed")), None)
            if victim is None:
                return
            del self.jobs[victim.id]
            _remove(victim.path)

    def _loop(self):
        while True:
            with self._cv:
                while not self._pending:
                    self._cv.wait()
                job = self._pending.popleft()
                self._current = job
            t0 = time.time()
            try:
                job.status = "in_progress"
                self._run(job)
                if job.cancel:
                    _remove(job.path)
                elif job.status != "failed":
                    job.status, job.progress = "completed", 100
            except Exception as e:  # backend error: the job fails, the queue goes on
                job.status = "failed"
                job.error = {"code": "generation_failed", "message": str(e)}
            finally:
                job.completed_at = int(time.time())
                with self._cv:
                    self._current = None
                self._log(f"[video] {job.id} {job.status} "
                          f"{job.params['width']}x{job.params['height']}x"
                          f"{job.params['frames']} steps={job.params['steps']} "
                          f"seed={job.params['seed']} wall={time.time() - t0:.1f}s"
                          + (f" error={job.error['message']}" if job.error else ""))


def _remove(path):
    if path:
        try:
            os.unlink(path)
        except OSError:
            pass


class VideoService:
    """The model manager's video worker plus the job queue in front of it."""

    # Jobs run in the background: an interactive request (chat, an image)
    # that arrives while jobs are queued goes before the next one.
    PRIORITY = -1

    def __init__(self, manager, name, model_name, keep_jobs=32, limits=None):
        self.limits = {"max_steps": 100, "max_frames": 241,
                       "default_size": "512x288", "default_seconds": 2.3,
                       **(limits or {})}
        self.manager = manager
        self.name = name
        self.model_name = model_name
        self.backend = manager.workers[name]
        self.queue = JobQueue(self.run, keep=keep_jobs)

    def run(self, job):
        p = job.params
        if job.cancel:
            return
        with self.manager.use(self.name, priority=self.PRIORITY) as be:
            for fr in be.generate(job.id, p["prompt"], p["width"], p["height"],
                                  p["frames"], p["steps"], p["seed"]):
                if fr[0] == "stage":
                    job.stage = fr[1]
                    job.progress = max(job.progress, _STAGE_PROGRESS.get(fr[1], 0))
                elif fr[0] == "step":
                    lo, hi = _STAGE_PROGRESS["denoise"], _STAGE_PROGRESS["audio"]
                    job.progress = max(job.progress, lo + (hi - lo) * fr[1] // fr[2])
                elif fr[0] == "video":
                    job.path = fr[1]
                elif fr[0] == "done":
                    job.metrics = fr[2]
                    if fr[1] == "stop":
                        job.status = "failed"
                        job.error = {"code": "cancelled", "message": "the job was cancelled"}

    def stop(self, job):
        self.backend.stop(job.id)


# --------------------------------------------------------------------------
# HTTP routes (called from anthropic_server.Handler)
# --------------------------------------------------------------------------
_JOB_PATH = re.compile(r"^/v1/videos/(video_[0-9a-f]+)(/content)?$")


def handle_create(handler, req):
    svc = handler.video
    if svc is None:
        handler._error(404, "not_found_error", "no video model configured")
        return
    be = svc.backend
    try:
        params = parse_request(req, svc.model_name, be.default_steps,
                               **svc.limits)
        # Tokenizer only, no GPU -- but the process is busy for minutes while
        # a job runs, so only ask when it is free; otherwise the job itself
        # reports an over-long prompt.
        tokens = be.count(params["prompt"], wait=False)
        if tokens is not None and tokens > be.max_prompt_tokens:
            raise BadVideoRequest(f"prompt is {tokens} tokens; the text tower "
                                  f"takes at most {be.max_prompt_tokens}")
    except BadVideoRequest as e:
        handler._error(400, "invalid_request_error", str(e))
        return
    job = svc.queue.submit(Job(params, svc.model_name))
    handler._json(200, job.to_json())


def handle_get(handler, path):
    """GET /v1/videos[/{id}[/content]]; returns False when `path` is not ours."""
    svc = handler.video
    if path == "/v1/videos":
        if svc is None:
            handler._error(404, "not_found_error", "no video model configured")
        else:
            handler._json(200, {"object": "list",
                                "data": [j.to_json() for j in svc.queue.list()]})
        return True
    m = _JOB_PATH.match(path)
    if not m:
        return False
    job = svc.queue.get(m.group(1)) if svc is not None else None
    if job is None:
        handler._error(404, "not_found_error", f"no video {m.group(1)!r}")
        return True
    if not m.group(2):
        handler._json(200, job.to_json())
        return True
    if job.status != "completed" or not job.path:
        handler._error(409, "invalid_request_error",
                       f"video {job.id} is {job.status}, not completed")
        return True
    try:
        f = open(job.path, "rb")
    except OSError as e:
        handler._error(410, "not_found_error", f"the file is gone: {e}")
        return True
    with f:
        # Streamed from disk: a 1080p clip is tens of MB, no reason to hold
        # it in memory per download.
        handler.send_response(200)
        handler.send_header("Content-Type", "video/mp4")
        handler.send_header("Content-Length", str(os.fstat(f.fileno()).st_size))
        handler.send_header("Content-Disposition",
                            f'attachment; filename="{job.id}.mp4"')
        handler.end_headers()
        shutil.copyfileobj(f, handler.wfile, 1 << 20)
    return True


def handle_delete(handler, path):
    svc = handler.video
    m = _JOB_PATH.match(path)
    if svc is None or not m or m.group(2):
        return False
    job = svc.queue.delete(m.group(1), stop=svc.stop)
    if job is None:
        handler._error(404, "not_found_error", f"no video {m.group(1)!r}")
        return True
    handler._json(200, {"id": job.id, "object": "video.deleted", "deleted": True})
    return True
