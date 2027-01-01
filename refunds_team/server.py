"""Small HTTP server so any agent, in any language, can play the environment.

Endpoints:
  GET  /health
  GET  /tasks
  POST /reset            {"task": "easy"}
  POST /step             {"session_id": "...", "tool": "...", "arguments": {...}}
                         or {"session_id": "...", "stop": true}
  GET  /report?session_id=...
  GET  /observation?session_id=...
"""

from __future__ import annotations

import json
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from .domain import TASK_IDS, TASKS
from .env import RefundWorldEnv

SESSIONS: dict[str, RefundWorldEnv] = {}
LOCK = threading.Lock()


def _task_list() -> list[dict[str, Any]]:
    return [
        {
            "task_id": task_id,
            "title": TASKS[task_id]["title"],
            "difficulty": TASKS[task_id]["difficulty"],
            "ticket": TASKS[task_id]["ticket"],
        }
        for task_id in TASK_IDS
    ]


class Handler(BaseHTTPRequestHandler):
    server_version = "RefundsDesk/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:  # keep output quiet
        return

    def _send(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception:
            return {}
        return data if isinstance(data, dict) else {}

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        route = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        if route in ("/", "/health"):
            self._send(
                200,
                {
                    "status": "ok",
                    "service": "refunds-desk-rl-environment",
                    "tasks": list(TASK_IDS),
                },
            )
            return
        if route == "/tasks":
            self._send(200, {"tasks": _task_list()})
            return
        if route in ("/report", "/observation"):
            session_id = (query.get("session_id") or [""])[0]
            with LOCK:
                env = SESSIONS.get(session_id)
            if env is None:
                self._send(404, {"error": "session_not_found"})
                return
            if route == "/report":
                report = env.result()
                report["agent"] = "external"
                self._send(200, report)
            else:
                self._send(200, {"observation": env.observation()})
            return
        self._send(404, {"error": "not_found", "path": parsed.path})

    def do_POST(self) -> None:  # noqa: N802
        route = urlparse(self.path).path.rstrip("/") or "/"
        body = self._body()
        if route == "/reset":
            task_id = str(body.get("task") or body.get("task_id") or "easy")
            if task_id not in TASKS:
                self._send(400, {"error": "unknown_task", "tasks": list(TASK_IDS)})
                return
            env = RefundWorldEnv(task_id)
            obs = env.reset()
            session_id = uuid.uuid4().hex[:12]
            with LOCK:
                SESSIONS[session_id] = env
            self._send(200, {"session_id": session_id, "observation": obs})
            return
        if route == "/step":
            session_id = str(body.get("session_id") or "")
            with LOCK:
                env = SESSIONS.get(session_id)
            if env is None:
                self._send(404, {"error": "session_not_found"})
                return
            if body.get("stop") is True:
                action: dict[str, Any] = {"stop": True}
            else:
                action = {"tool": body.get("tool"), "arguments": body.get("arguments") or {}}
            obs = env.step(action)
            payload: dict[str, Any] = {
                "session_id": session_id,
                "observation": obs,
                "done": obs["done"],
            }
            if obs["done"]:
                report = env.result()
                report["agent"] = "external"
                payload["report"] = report
            self._send(200, payload)
            return
        self._send(404, {"error": "not_found", "path": self.path})


def make_server(host: str = "0.0.0.0", port: int = 8000) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), Handler)


def serve(host: str = "0.0.0.0", port: int = 8000) -> None:
    server = make_server(host, port)
    print(f"Refunds Desk environment server on http://{host}:{port}")
    print("Try: curl -s -X POST http://127.0.0.1:%d/reset -H 'Content-Type: application/json' -d '{\"task\":\"easy\"}'" % port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
