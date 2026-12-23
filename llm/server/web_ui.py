"""Built-in web UI: a single-page chat plus a live status dashboard.

Served from the same port as the API, so an operator can open
http://127.0.0.1:8787/ in a browser and talk to the model without any client
installation. Two routes:

  GET /            web_ui.html -- chat (posts /v1/messages with SSE) and
                   dashboard (polls /api/status every 2 s).
  GET /api/status  one JSON document combining what the dashboard shows:
                   token / latency / prefix-cache metrics, KV occupancy,
                   device heap budget (VK_EXT_memory_budget), weight paging,
                   backend process RSS, system memory and the model manager's
                   resident set.

Everything here is read-only and must stay cheap enough to poll while a round
is generating: Backend.stats() never blocks behind the generation lock (it
answers with the last snapshot marked stale instead), and no route here
relaunches a dead backend -- polling a dashboard must not load a model.
"""
import json
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PAGE_PATH = os.path.join(HERE, "web_ui.html")


def page_html():
    """The dashboard page, read once per process."""
    with open(PAGE_PATH, "rb") as f:
        return f.read()


def _parse_limit(query, default=20):
    if not query:
        return default
    for part in query.split("&"):
        k, _, v = part.partition("=")
        if k == "limit":
            try:
                return int(v)
            except ValueError:
                return default
    return default


def _read_kv_file(path):
    """Parse the `Key: value` lines of a /proc file into a dict."""
    out = {}
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                k, sep, v = line.partition(":")
                if sep:
                    out[k.strip()] = v.strip()
    except OSError:
        return None
    return out


def _kb_to_bytes(value):
    """'1234 kB' -> int bytes; None when it is not a number."""
    if value is None:
        return None
    parts = value.split()
    try:
        n = int(parts[0])
    except (ValueError, IndexError):
        return None
    if len(parts) > 1 and parts[1].lower() == "kb":
        n *= 1024
    return n


def _proc_mem(pid):
    """RSS / VMS of one process from /proc (Linux only; None elsewhere)."""
    if pid is None:
        return None
    status = _read_kv_file(f"/proc/{pid}/status")
    if status is None:
        return None
    return {
        "pid": int(pid),
        "rss_bytes": _kb_to_bytes(status.get("VmRSS")),
        "vms_bytes": _kb_to_bytes(status.get("VmSize")),
    }


def _system_memory():
    """Physical memory totals from /proc/meminfo; sysconf fallback."""
    status = _read_kv_file("/proc/meminfo")
    if status:
        total = _kb_to_bytes(status.get("MemTotal"))
        avail = _kb_to_bytes(status.get("MemAvailable"))
        if total is not None:
            return {
                "total_bytes": total,
                "available_bytes": avail,
                "used_bytes": (total - avail) if avail is not None else None,
            }
    try:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return None
    return {"total_bytes": total, "available_bytes": None, "used_bytes": None}


def build_status(handler, limit=20):
    """The dashboard's one JSON document. See the module docstring."""
    backend = handler.backend
    snap = handler.metrics.snapshot(limit) if handler.metrics is not None else {}

    stats = None
    try:
        stats = backend.stats()
    except Exception:
        stats = None

    models = {}
    if handler.manager is not None:
        try:
            models = handler.manager.status()
        except Exception:
            models = {}
    else:
        models["llm"] = {
            "resident": bool(getattr(backend, "resident", False)),
            "mem_gb": float(getattr(backend, "mem_gb", 0.0)),
            "busy": bool(getattr(backend, "busy", False)),
            "waiting": 0,
        }
    ids = {"llm": handler.default_model}
    if getattr(handler, "image_model", None):
        ids[handler.image_model] = getattr(handler, "image_name", None)
    if getattr(handler, "video", None) is not None:
        ids["video"] = handler.video.model_name
    for name, row in models.items():
        row["id"] = ids.get(name, name)

    manager = None
    if handler.manager is not None:
        manager = {
            "budget_gb": handler.manager.budget_gb,
            "resident_gb": handler.manager.resident_gb(),
        }

    sp = {k: v for k, v in (handler.sampling or {}).items() if v is not None}
    child = _proc_mem(getattr(getattr(backend, "proc", None), "pid", None))
    server = _proc_mem(os.getpid())
    system = _system_memory()
    generation = _generation_info(handler)

    return {
        "time": time.time(),
        "server": {
            "uptime_s": snap.get("uptime_s"),
            "started_at": getattr(handler, "started_at", None),
        },
        "model": {
            "id": handler.default_model,
            "max_kv": backend.max_kv,
            "max_output": handler.max_output,
            "sampling_defaults": sp or None,
            "device": (stats or {}).get("device_name"),
        },
        "backend": {
            "resident": bool(getattr(backend, "resident", False)),
            "busy": bool(getattr(backend, "busy", False)),
            "abi": getattr(backend, "abi", None),
            "process": child,
            "stats": stats,
        },
        "manager": manager,
        "models": models,
        "memory": {
            "system": system,
            "server": server,
            "backend": child,
            "mem_budget_gb": getattr(handler, "mem_budget_gb", None),
            "llm_mem_gb": getattr(handler, "llm_mem_gb", None),
        },
        "metrics": snap,
        "generation": generation,
    }


def _generation_info(handler):
    """What the gateway can generate besides chat: image and/or video.

    Built from the live backends (their READY limits), not from the CLI flags,
    so the web UI's generation form offers exactly what the running server
    accepts. A missing model is None, not an empty dict.
    """
    out = {"images": None, "videos": None}
    name = getattr(handler, "image_model", None)
    if name and handler.manager is not None and name in handler.manager.workers:
        be = handler.manager.workers[name]
        lim = getattr(handler, "image_limits", {}) or {}
        out["images"] = {
            "model": getattr(handler, "image_name", None) or name,
            "sizes": [f"{be.width}x{be.height}"],
            "default_steps": getattr(handler, "image_steps", 40),
            "max_steps": lim.get("max_steps", 200),
            "max_n": lim.get("max_n", 16),
            "max_prompt_tokens": getattr(be, "max_prompt_tokens", 0),
        }
    video = getattr(handler, "video", None)
    if video is not None:
        lim = dict(getattr(video, "limits", {}) or {})
        be = getattr(video, "backend", None)
        out["videos"] = {
            "model": video.model_name,
            "default_size": lim.get("default_size", "512x288"),
            "default_seconds": lim.get("default_seconds", 2.3),
            "max_frames": lim.get("max_frames", 241),
            "max_steps": lim.get("max_steps", 100),
            "default_steps": getattr(be, "default_steps", 4),
            "max_prompt_tokens": getattr(be, "max_prompt_tokens", 0),
        }
    return out


def handle_get(handler, path, query=""):
    """GET / and /api/status. Returns True when the route was handled."""
    if path in ("/", "/ui", "/web"):
        body = page_html()
        handler.send_response(200)
        handler.send_header("Content-Type", "text/html; charset=utf-8")
        handler.send_header("Cache-Control", "no-store")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)
        return True
    if path == "/api/status":
        try:
            payload = build_status(handler, _parse_limit(query))
        except Exception as e:  # a dashboard poll must never take the server down
            handler._error(500, "api_error", f"status failed: {e}")
            return True
        handler._json(200, payload)
        return True
    return False
