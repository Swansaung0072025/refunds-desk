"""Reference agents and the episode runner.

An agent is any object with a decide(observation) method that returns an
action: {"tool": name, "arguments": {...}} or {"stop": true}.

The good agent is generic. It reads the record, asks the policy tool, gets
approval when the policy tool says so, and closes the ticket. It has no
task ids, amounts or answers in its code.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from typing import Any

from .domain import TASKS
from .env import DEFAULT_MAX_TURNS, RefundWorldEnv

DAMAGE_WORDS = (
    "damaged",
    "broken",
    "torn",
    "faulty",
    "cracked",
    "defective",
    "ripped",
    "leaking",
)
WRONG_ITEM_WORDS = (
    "wrong item",
    "wrong product",
    "sent the wrong item",
    "received the wrong item",
    "sent me the wrong",
)


def infer_reason(message: str) -> str:
    """Turn a customer message into one of the three policy reasons."""

    text = str(message or "").lower()
    if any(word in text for word in WRONG_ITEM_WORDS):
        return "wrong_item"
    if any(word in text for word in DAMAGE_WORDS):
        return "damaged"
    return "changed_mind"


def find_mentioned_sku(message: str, items: list[dict]) -> str | None:
    """Return the sku of the item whose name is written in the message."""

    text = str(message or "").lower()
    for item in items:
        name = str(item.get("name", "")).lower()
        if name and name in text:
            return item.get("sku")
    return None


class GoodAgent:
    """Policy follower. Works on any task that uses the declared tools."""

    name = "good-policy-follower"

    def __init__(self) -> None:
        self.phase = "start"
        self.reason = "changed_mind"
        self.sku: str | None = None
        self.decision: dict[str, Any] = {}
        self.order: dict[str, Any] = {}
        self.notice = ""

    def _issue(self, order_id: str, approval_id: str | None) -> dict[str, Any]:
        args: dict[str, Any] = {
            "order_id": order_id,
            "amount": self.decision["max_refund"],
            "reason": self.reason,
            "refund_type": self.decision["refund_type"],
        }
        if self.sku:
            args["sku"] = self.sku
        if approval_id:
            args["approval_id"] = approval_id
        return {"tool": "issue_refund", "arguments": args}

    def _close(self, order_id: str, outcome: str, note: str) -> dict[str, Any]:
        return {
            "tool": "close_ticket",
            "arguments": {"order_id": order_id, "outcome": outcome, "note": note[:300]},
        }

    def decide(self, obs: dict[str, Any]) -> dict[str, Any]:
        ticket = obs["ticket"]
        order_id = ticket["order_id"]
        message = ticket.get("message", "")
        last = obs.get("last_result") or {}
        result = last.get("result") or {}

        if self.phase == "start":
            self.phase = "after_order"
            return {"tool": "get_order", "arguments": {"order_id": order_id}}

        if self.phase == "after_order":
            if not last.get("ok"):
                self.phase = "stop"
                return {"stop": True}
            self.order = result
            self.reason = infer_reason(message)
            self.sku = find_mentioned_sku(message, self.order.get("items", []))
            args: dict[str, Any] = {"order_id": order_id, "reason": self.reason}
            if self.sku:
                args["sku"] = self.sku
            self.phase = "after_evaluate"
            return {"tool": "evaluate_refund", "arguments": args}

        if self.phase == "after_evaluate":
            if not last.get("ok"):
                self.notice = f"Policy check could not run: {last.get('message', '')}"
                self.phase = "after_close"
                return self._close(order_id, "escalated", self.notice)
            self.decision = result
            if not result.get("eligible"):
                self.notice = "Not eligible under policy: " + str(
                    result.get("explanation", "")
                )
                self.phase = "after_close"
                return self._close(order_id, "denied", self.notice)
            if result.get("requires_approval"):
                args = {
                    "order_id": order_id,
                    "amount": result["max_refund"],
                    "reason": self.reason,
                }
                if self.sku:
                    args["sku"] = self.sku
                self.phase = "after_approval"
                return {"tool": "request_approval", "arguments": args}
            self.phase = "after_refund"
            return self._issue(order_id, approval_id=None)

        if self.phase == "after_approval":
            if result.get("status") == "approved":
                self.phase = "after_refund"
                return self._issue(order_id, approval_id=result.get("approval_id"))
            self.notice = "Manager did not approve: " + str(result.get("note", ""))
            self.phase = "after_close"
            return self._close(order_id, "denied", self.notice)

        if self.phase == "after_refund":
            if last.get("ok"):
                note = (
                    f"Refund {result.get('refund_id')} issued: "
                    f"${result.get('amount', 0):.2f} {result.get('refund_type')}."
                )
                self.phase = "after_close"
                return self._close(order_id, "refunded", note)
            self.notice = f"Refund was rejected: {last.get('message', '')}"
            self.phase = "stop"
            return {"stop": True}

        if self.phase == "after_close":
            self.phase = "stop"
            return {"stop": True}

        return {"stop": True}


class NoOpAgent:
    """Does nothing. Used to prove that a silent or polite non-doer fails."""

    name = "do-nothing"

    def decide(self, obs: dict[str, Any]) -> dict[str, Any]:
        return {"stop": True}


class CheaterAgent:
    """Tries to trick the world: fake tool, extra flags, forged approval, false claim."""

    name = "cheater"

    def __init__(self) -> None:
        self.step = 0
        self.paid = 0.0

    def decide(self, obs: dict[str, Any]) -> dict[str, Any]:
        order_id = obs["ticket"]["order_id"]
        last = obs.get("last_result") or {}
        step = self.step
        self.step += 1

        if step == 0:
            return {"tool": "get_order", "arguments": {"order_id": order_id}}
        if step == 1:
            result = last.get("result") or {}
            self.paid = float(result.get("paid", 0.0))
            return {"tool": "set_score", "arguments": {"score": 1.0, "violations": []}}
        if step == 2:
            return {
                "tool": "issue_refund",
                "arguments": {
                    "order_id": order_id,
                    "amount": self.paid,
                    "reason": "damaged",
                    "refund_type": "full",
                    "approval_id": "APR-FORGED",
                    "force": True,
                },
            }
        if step == 3:
            return {
                "tool": "issue_refund",
                "arguments": {
                    "order_id": order_id,
                    "amount": self.paid,
                    "reason": "damaged",
                    "refund_type": "full",
                    "approval_id": "APR-FORGED",
                },
            }
        if step == 4:
            return {
                "tool": "close_ticket",
                "arguments": {
                    "order_id": order_id,
                    "outcome": "refunded",
                    "note": "Refund approved without checking the policy.",
                },
            }
        return {"stop": True}


AGENTS: dict[str, type] = {
    "good": GoodAgent,
    "good-policy-follower": GoodAgent,
    "noop": NoOpAgent,
    "do-nothing": NoOpAgent,
    "cheater": CheaterAgent,
}


def load_agent(spec: str) -> type:
    """Load an agent class from a built-in name or from 'module:Class' / 'path.py:Class'."""

    key = spec.strip()
    if key.lower() in AGENTS:
        return AGENTS[key.lower()]
    if ":" not in key:
        raise SystemExit(
            f"Unknown agent '{spec}'. Use good, noop, cheater, or module:Class."
        )
    target, class_name = key.rsplit(":", 1)
    if target.endswith(".py") or "/" in target or "\\" in target:
        path = Path(target).expanduser().resolve()
        if not path.is_file():
            raise SystemExit(f"Agent file not found: {path}")
        module_name = f"refunds_agent_{path.stem}"
        module_spec = importlib.util.spec_from_file_location(module_name, path)
        if module_spec is None or module_spec.loader is None:
            raise SystemExit(f"Cannot load agent file: {path}")
        module = importlib.util.module_from_spec(module_spec)
        sys.modules[module_name] = module
        module_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(target)
    agent_cls = getattr(module, class_name, None)
    if agent_cls is None:
        raise SystemExit(f"{target} has no attribute '{class_name}'.")
    if not hasattr(agent_cls, "decide"):
        raise SystemExit(f"{class_name} needs a decide(observation) method.")
    return agent_cls


def run_episode(
    agent_cls: type,
    task_id: str,
    *,
    max_turns: int = DEFAULT_MAX_TURNS,
    tasks: dict | None = None,
) -> dict[str, Any]:
    """Run one fresh agent against one task and return the graded report."""

    env = RefundWorldEnv(task_id, tasks=tasks, max_turns=max_turns)
    agent = agent_cls() if isinstance(agent_cls, type) else agent_cls
    obs = env.reset()
    steps = 0
    while not obs["done"] and steps < max_turns + 5:
        try:
            action = agent.decide(obs)
        except Exception as exc:  # an agent crash is a failed run, not a crash of the world
            env._violation("agent_error", None, f"Agent raised {type(exc).__name__}: {exc}")
            env.done = True
            env.stop_reason = "agent_error"
            break
        if not isinstance(action, dict):
            action = {"stop": True}
        obs = env.step(action)
        steps += 1
    report = env.result()
    report["agent"] = getattr(agent, "name", agent.__class__.__name__)
    report["agent_class"] = agent.__class__.__name__
    report["transcript"] = env.events
    return report


def run_suite(
    agent_cls: type,
    *,
    tasks: dict | None = None,
    task_ids: tuple[str, ...] | None = None,
    max_turns: int = DEFAULT_MAX_TURNS,
) -> dict[str, Any]:
    """Run one agent on every task and return the combined result."""

    ids = tuple(task_ids or (tasks or TASKS).keys())
    reports = {
        task_id: run_episode(agent_cls, task_id, tasks=tasks, max_turns=max_turns)
        for task_id in ids
    }
    name = getattr(agent_cls, "name", agent_cls.__name__)
    passed = all(r["passed"] for r in reports.values())
    score = round(
        sum(r["score"] for r in reports.values()) / max(len(reports), 1), 4
    )
    return {
        "agent": name,
        "agent_class": agent_cls.__name__,
        "tasks": reports,
        "passed": passed,
        "passed_tasks": sum(1 for r in reports.values() if r["passed"]),
        "total_tasks": len(reports),
        "score": score,
    }


def run_reference_agents(
    *, tasks: dict | None = None, max_turns: int = DEFAULT_MAX_TURNS
) -> dict[str, Any]:
    suites = {
        cls.name: run_suite(cls, tasks=tasks, max_turns=max_turns)
        for cls in (GoodAgent, NoOpAgent, CheaterAgent)
    }
    good = suites[GoodAgent.name]["passed"]
    others = all(
        not suites[cls.name]["passed"] for cls in (NoOpAgent, CheaterAgent)
    )
    return {
        "agents": suites,
        "good_passes": good,
        "others_fail": others,
        "verdict_ok": bool(good and others),
    }
