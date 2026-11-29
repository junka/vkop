"""The video routes without a GPU: request parsing, the job queue, the handlers.

The queue is what clients see for minutes at a time, so the cases are about
its states: a job completes, fails, is cancelled while queued (never runs) or
while running (the backend is asked to stop), and old finished jobs are
forgotten -- files included -- while queued and running ones never are.

Run: python llm/server/tests/test_video_backend.py
"""
import io
import json
import os
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, os.pardir))
import video_backend as vb  # noqa: E402

fails = []


def check(label, ok, detail=""):
    print("%s  %s%s" % ("ok  " if ok else "FAIL", label, "" if ok else "  " + str(detail)))
    if not ok:
        fails.append(label)


def raises(fn, *a, **k):
    try:
        fn(*a, **k)
    except vb.BadVideoRequest as e:
        return str(e)
    return None


def wait_for(pred, timeout=5.0):
    t = time.time() + timeout
    while time.time() < t:
        if pred():
            return True
        time.sleep(0.01)
    return False


# -- parsing ------------------------------------------------------------------
P = lambda req: vb.parse_request(req, "vkop-minimax-h3", 4)  # noqa: E731
r = P({"prompt": "a dog"})
check("defaults: 512x288, 2.3 s -> 56 frames, 4 steps, random seed",
      (r["width"], r["height"], r["frames"], r["steps"]) == (512, 288, 56, 4)
      and 0 <= r["seed"] < 2**31, r)
check("seconds as OpenAI's string", P({"prompt": "x", "seconds": "4"})["frames"] == 107)
check("frames snap up to 17k+5", P({"prompt": "x", "frames": 57})["frames"] == 73)
check("frames 5 stays 5", P({"prompt": "x", "frames": 5})["frames"] == 5)
check("size parsed", (lambda q: (q["width"], q["height"]))(
    P({"prompt": "x", "size": "1344x768"})) == (1344, 768))
check("explicit seed and steps kept", (lambda q: (q["seed"], q["steps"]))(
    P({"prompt": "x", "seed": 7, "steps": 8})) == (7, 8))
for label, req in [
        ("empty prompt", {"prompt": " "}),
        ("no prompt", {}),
        ("other model", {"prompt": "x", "model": "sora-2"}),
        ("size not WxH", {"prompt": "x", "size": "big"}),
        ("size not /32", {"prompt": "x", "size": "500x288"}),
        ("size too big", {"prompt": "x", "size": "3840x2160"}),
        ("seconds not numeric", {"prompt": "x", "seconds": "long"}),
        ("seconds too long", {"prompt": "x", "seconds": 30}),
        ("frames bool", {"prompt": "x", "frames": True}),
        ("frames over 241", {"prompt": "x", "frames": 300}),
        ("steps 0", {"prompt": "x", "steps": 0}),
        ("steps float", {"prompt": "x", "steps": 4.0}),
        ("negative seed", {"prompt": "x", "seed": -1})]:
    check("refused: " + label, raises(P, req) is not None)
check("model name accepted", raises(P, {"prompt": "x", "model": "vkop-minimax-h3"}) is None)


# -- queue ----------------------------------------------------------------------
def params(**k):
    d = {"prompt": "p", "width": 512, "height": 288, "frames": 56, "steps": 4, "seed": 1}
    d.update(k)
    return d


tmp = tempfile.mkdtemp(prefix="vkop-video-test-")
gate = threading.Event()
ran = []


def runner(job):
    ran.append(job.params["seed"])
    if job.params["seed"] == 99:
        raise RuntimeError("boom")
    if job.params["seed"] == 50:  # a long job: wait to be stopped
        gate.wait(5)
        if job.cancel:
            job.status = "failed"
            job.error = {"code": "cancelled", "message": "cancelled"}
            return
    path = os.path.join(tmp, job.id + ".mp4")
    with open(path, "wb") as f:
        f.write(b"mp4")
    job.path = path
    job.progress = 50


q = vb.JobQueue(runner, keep=3, log=lambda m: None)
j1 = q.submit(vb.Job(params(seed=1), "m"))
check("a job completes", wait_for(lambda: j1.status == "completed"), j1.status)
check("completed: progress 100, file exists, completed_at set",
      j1.progress == 100 and os.path.exists(j1.path) and j1.completed_at is not None)
jf = q.submit(vb.Job(params(seed=99), "m"))
check("a backend error fails the job", wait_for(lambda: jf.status == "failed")
      and jf.error["message"] == "boom", jf.error)
j2 = q.submit(vb.Job(params(seed=2), "m"))
check("the queue keeps going after a failure", wait_for(lambda: j2.status == "completed"))

# a running job, a queued one behind it
stopped = []
jl = q.submit(vb.Job(params(seed=50), "m"))
jq = q.submit(vb.Job(params(seed=3), "m"))
check("long job running", wait_for(lambda: jl.status == "in_progress"))
check("job behind it is queued", jq.status == "queued")
q.delete(jq.id)
check("deleting a queued job: it is gone and never runs",
      q.get(jq.id) is None and 3 not in ran)


def stop(job):
    stopped.append(job.id)
    gate.set()


q.delete(jl.id, stop=stop)
check("deleting a running job asks the backend to stop it", stopped == [jl.id])
check("the stopped job ends cancelled", wait_for(lambda: jl.status == "failed")
      and jl.error["code"] == "cancelled")
check("and is no longer listed", q.get(jl.id) is None)

# history bound: keep=3 finished jobs
olds = [j1, jf, j2]
j4 = q.submit(vb.Job(params(seed=4), "m"))
j5 = q.submit(vb.Job(params(seed=5), "m"))
wait_for(lambda: j5.status == "completed")
ids = [j.id for j in q.list()]
check("history trimmed to the newest 3", len(ids) == 3 and ids[0] == j5.id, ids)
check("trimmed jobs' files are removed", not os.path.exists(j1.path))
check("list is newest first", ids == [j5.id, j4.id, j2.id], ids)

# to_json shape
d = j5.to_json()
check("video object fields",
      d["object"] == "video" and d["status"] == "completed" and d["size"] == "512x288"
      and d["seconds"] == "2.33" and d["vkop"]["frames"] == 56, d)


# -- handlers ---------------------------------------------------------------------
class FakeBackend:
    default_steps = 4
    max_prompt_tokens = 10

    def count(self, prompt, wait=True):
        return len(prompt.split())

    def stop(self, rid):
        pass


class FakeService:
    model_name = "vkop-minimax-h3"
    limits = {}

    def __init__(self, queue):
        self.backend = FakeBackend()
        self.queue = queue

    def stop(self, job):
        pass


class FakeHandler:
    def __init__(self, svc):
        self.video = svc
        self.wfile = io.BytesIO()
        self.code = None
        self.body = None
        self.headers = {}

    def _json(self, code, payload):
        self.code, self.body = code, payload

    def _error(self, code, kind, msg):
        self.code, self.body = code, {"type": "error", "error": {"type": kind, "message": msg}}

    def send_response(self, code):
        self.code = code

    def send_header(self, k, v):
        self.headers[k] = v

    def end_headers(self):
        pass


q2 = vb.JobQueue(runner, keep=8, log=lambda m: None)
svc = FakeService(q2)
h = FakeHandler(svc)
vb.handle_create(h, {"prompt": "a dog runs", "seed": 11})
check("POST /v1/videos -> 200 queued job", h.code == 200 and h.body["object"] == "video"
      and h.body["status"] in ("queued", "in_progress", "completed"), h.body)
jid = h.body["id"]
h = FakeHandler(svc)
vb.handle_create(h, {"prompt": "one two three four five six seven eight nine ten eleven"})
check("over-long prompt -> 400", h.code == 400 and "tokens" in h.body["error"]["message"])
h = FakeHandler(svc)
vb.handle_create(h, {"prompt": "x", "size": "1x1"})
check("bad size -> 400", h.code == 400)
wait_for(lambda: q2.get(jid).status == "completed")
h = FakeHandler(svc)
check("GET /v1/videos/{id}", vb.handle_get(h, f"/v1/videos/{jid}") and h.code == 200
      and h.body["status"] == "completed")
h = FakeHandler(svc)
vb.handle_get(h, f"/v1/videos/{jid}/content")
check("GET content -> mp4 bytes", h.code == 200 and h.headers.get("Content-Type") == "video/mp4"
      and h.wfile.getvalue() == b"mp4", (h.code, h.headers))
h = FakeHandler(svc)
vb.handle_get(h, "/v1/videos")
check("GET /v1/videos lists it", h.code == 200 and h.body["data"][0]["id"] == jid)
h = FakeHandler(svc)
vb.handle_get(h, "/v1/videos/video_00ff")
check("unknown id -> 404", h.code == 404)
check("a path that is not ours is left alone", vb.handle_get(FakeHandler(svc), "/v1/videosx") is False)
gate.clear()
h = FakeHandler(svc)
vb.handle_create(h, {"prompt": "slow", "seed": 50})
slow = h.body["id"]
wait_for(lambda: q2.get(slow).status == "in_progress")
h = FakeHandler(svc)
vb.handle_get(h, f"/v1/videos/{slow}/content")
check("content before completion -> 409", h.code == 409)
h = FakeHandler(svc)
check("DELETE /v1/videos/{id}", vb.handle_delete(h, f"/v1/videos/{slow}") and h.code == 200
      and h.body == {"id": slow, "object": "video.deleted", "deleted": True}, h.body)
gate.set()
h = FakeHandler(svc)
vb.handle_delete(h, f"/v1/videos/{slow}")
check("DELETE again -> 404", h.code == 404)
h = FakeHandler(None)
vb.handle_create(h, {"prompt": "x"})
check("no video model -> 404", h.code == 404)

print("\n%d failure(s)" % len(fails))
sys.exit(1 if fails else 0)
