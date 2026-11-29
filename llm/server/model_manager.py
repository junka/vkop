"""One GPU, several resident models: who runs, and who has to make room.

The gateway fronts more than one backend process (llm_serve, image_serve, ...)
but there is one GPU and one pool of unified memory. Two rules follow:

* GPU work is serialised. Two graphs running at once do not finish sooner --
  they share the same ALUs -- and every model's peak memory is sized assuming
  it has the device to itself.
* Resident models must fit a memory budget. On the 36 GB machine this was
  built on, Qwen-Image alone peaks at ~22 GB, so the LLM and the image graphs
  cannot both stay loaded. Before a model runs, the least recently used other
  models are evicted until the sum of resident estimates fits.

What "evict" means is the worker's business: llm_serve has no way to drop its
weights and keep running, so it exits (BYE also writes its KV prefix file, so
the respawn resumes warm); image_serve stays up and releases its graphs on
UNLOAD, keeping its per-prompt cache in host memory.

Who goes next is decided here too, not by the OS: a plain Lock hands the GPU
to whichever thread wakes first. Waiters carry a priority (interactive
requests 0, background video jobs below that) and are served highest first,
then in arrival order -- so a chat request that arrives while three video jobs
are queued runs after the job in flight, not after all three. A waiter can
also pass ``on_wait(waited_s, holder)``, called every ``tick`` seconds while it
waits; the HTTP layer uses it to keep a streamed reply alive (and to tell the
client what it is waiting behind) instead of sending nothing for minutes.

Workers are duck-typed: ``mem_gb`` (float), ``resident`` (bool property) and
``evict()``. Nothing here touches a process directly, which is what keeps this
testable without a GPU (tests/test_model_manager.py).
"""
import collections
import contextlib
import itertools
import sys
import threading
import time


class ModelManager:
    def __init__(self, budget_gb, log=None):
        self.budget_gb = float(budget_gb)
        self.workers = {}
        self._last_used = {}
        self._cv = threading.Condition()
        self._holder = None          # name of the model holding the GPU
        self._waiting = []           # [(-priority, seq, name)], kept sorted
        self._seq = itertools.count()
        self._log = log or (lambda msg: print(msg, file=sys.stderr))

    def add(self, name, worker):
        self.workers[name] = worker
        self._last_used[name] = 0.0 if not worker.resident else time.monotonic()

    def resident_gb(self, exclude=None):
        return sum(w.mem_gb for n, w in self.workers.items()
                   if n != exclude and w.resident)

    def _make_room(self, name):
        need = self.workers[name].mem_gb
        # Oldest first: the model idle longest is the least likely to be asked
        # for next, and it is the one whose reload the user notices least.
        others = sorted((n for n in self.workers if n != name),
                        key=lambda n: self._last_used[n])
        for other in others:
            if self.resident_gb(exclude=name) + need <= self.budget_gb:
                return
            w = self.workers[other]
            if not w.resident:
                continue
            t = time.monotonic()
            self._log(f"[mm] evicting {other} ({w.mem_gb:g} GB) to make room "
                      f"for {name} ({need:g} GB, budget {self.budget_gb:g} GB)")
            w.evict()
            self._log(f"[mm] {other} evicted in {time.monotonic() - t:.2f}s")
        if self.resident_gb(exclude=name) + need > self.budget_gb:
            # Only reachable when `name` alone is over budget: run it anyway --
            # refusing would make the model unusable -- but say so.
            self._log(f"[mm] {name} needs {need:g} GB, over the "
                      f"{self.budget_gb:g} GB budget on its own")

    def _acquire(self, name, priority, on_wait, tick):
        ticket = (-priority, next(self._seq), name)
        t0 = time.monotonic()
        with self._cv:
            self._waiting.append(ticket)
            self._waiting.sort()
            try:
                while self._holder is not None or self._waiting[0] != ticket:
                    self._cv.wait(tick if on_wait is not None else None)
                    if on_wait is not None and (
                            self._holder is not None or self._waiting[0] != ticket):
                        holder = self._holder
                        # Outside the condition: the callback writes to a
                        # socket and must not stall every other waiter.
                        self._cv.release()
                        try:
                            on_wait(time.monotonic() - t0, holder)
                        finally:
                            self._cv.acquire()
            except BaseException:
                self._waiting.remove(ticket)
                self._cv.notify_all()
                raise
            self._waiting.remove(ticket)
            self._holder = name
        return time.monotonic() - t0

    def _release(self):
        with self._cv:
            self._holder = None
            self._cv.notify_all()

    @contextlib.contextmanager
    def use(self, name, priority=0, on_wait=None, tick=5.0):
        """Hold the GPU for one request to `name`, with room made for it.

        The hold spans the whole request, including a streamed reply: the
        backend is busy until its DONE line, whether or not the HTTP client is
        still reading. Higher `priority` waiters go first; equal ones in
        arrival order. `on_wait(waited_s, holder)` runs every `tick` seconds
        while this request waits (an exception from it abandons the wait).
        """
        if name not in self.workers:
            raise KeyError(f"no model {name!r} (have {', '.join(self.workers)})")
        self._acquire(name, priority, on_wait, tick)
        try:
            self._make_room(name)
            self._last_used[name] = time.monotonic()
            try:
                yield self.workers[name]
            finally:
                self._last_used[name] = time.monotonic()
        finally:
            self._release()

    def status(self):
        with self._cv:
            holder = self._holder
            waiting = collections.Counter(n for _, _, n in self._waiting)
        return {n: {"resident": w.resident, "mem_gb": w.mem_gb,
                    "busy": n == holder, "waiting": waiting.get(n, 0)}
                for n, w in self.workers.items()}
