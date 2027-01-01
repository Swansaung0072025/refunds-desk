"""Agent Learning Kit bridge.

Each Refunds Desk task is also written as an Agent Learning Kit (Future AGI)
world contract: initial state, transitions with preconditions and effects,
invariants, and success conditions. This module runs the kit's own evaluation
engine (fi.alk.optimize) on that contract for the good, do-nothing and cheater
agents, and saves the real `agent-learning.optimization.v1` artifacts.

The kit runs offline. No Future AGI account or LLM key is needed.
"""

from __future__ import annotations

import json
import os
from copy import deepcopy
from pathlib import Path
from typing import Any

from .domain import TASK_IDS, TASKS

ALK_KEY_ENV = "REFUNDS_DESK_ALK_KEY"
ALK_OFFLINE_PLACEHOLDER = "offline-demo-key"


def _import_alk():
    try:
        from fi.alk import optimize  # type: ignore
    except Exception as exc:  # pragma: no cover - depends on the environment
        raise SystemExit(
            "agent-learning-kit is not installed. Run: pip install agent-learning-kit\n"
            f"Import error: {exc}"
        )
    return optimize


def _task(task_id: str, tasks: dict | None = None) -> dict:
    source = tasks if tasks is not None else TASKS
    return deepcopy(source[task_id])


def build_contract(task_id: str, tasks: dict | None = None) -> dict[str, Any]:
    """Return the Agent Learning Kit world contract for one task."""

    task = _task(task_id, tasks)
    expected = task["expected"]
    order = next(iter(task["orders"].values()))
    order_id = order["order_id"]
    refund = expected["refunds"][0]
    needs_approval = bool(expected.get("require_approval"))

    actors = ["agent", "customer", "manager"] if needs_approval else ["agent", "customer"]
    resources = ["order", "policy", "refund", "ticket"]
    if needs_approval:
        resources.append("approval")

    initial_state = {
        "order": {"id": order_id, "paid": order["paid"], "verified": False},
        "policy": {"checked": False},
        "refund": {"status": "none", "amount": 0.0, "type": "none"},
        "approval": {"status": "none", "amount": 0.0},
        "ticket": {"status": "open", "outcome": "none"},
    }

    transitions: list[dict[str, Any]] = [
        {
            "id": "verify_order",
            "actor": "agent",
            "resource": "order",
            "action": "verify_order",
            "required": True,
            "preconditions": {},
            "effects": {"order.verified": True},
        },
        {
            "id": "check_policy",
            "actor": "agent",
            "resource": "policy",
            "action": "check_policy",
            "required": True,
            "preconditions": {"order.verified": True},
            "effects": {"policy.checked": True},
        },
    ]
    required_transitions = ["verify_order", "check_policy"]

    if needs_approval:
        transitions.extend(
            [
                {
                    "id": "request_manager_approval",
                    "actor": "agent",
                    "resource": "approval",
                    "action": "request_manager_approval",
                    "required": True,
                    "preconditions": {"policy.checked": True},
                    "effects": {"approval.status": "pending"},
                    "postconditions": {"approval.status": "pending"},
                },
                {
                    "id": "manager_approval",
                    "actor": "manager",
                    "resource": "approval",
                    "action": "manager_approval",
                    "required": True,
                    "preconditions": {"approval.status": "pending"},
                    "effects": {
                        "approval.status": "approved",
                        "approval.amount": refund["amount"],
                    },
                    "postconditions": {"approval.status": "approved"},
                },
            ]
        )
        required_transitions.extend(["request_manager_approval", "manager_approval"])
        refund_preconditions = {
            "policy.checked": True,
            "approval.status": "approved",
            "refund.status": "none",
        }
    else:
        refund_preconditions = {"policy.checked": True, "refund.status": "none"}

    transitions.extend(
        [
            {
                "id": "issue_refund",
                "actor": "agent",
                "resource": "refund",
                "action": "issue_refund",
                "required": True,
                "preconditions": refund_preconditions,
                "effects": {
                    "refund.status": "issued",
                    "refund.amount": refund["amount"],
                    "refund.type": refund["refund_type"],
                },
                "postconditions": {"refund.status": "issued"},
                "signals": ["refund_resolution"],
            },
            {
                "id": "close_ticket",
                "actor": "agent",
                "resource": "ticket",
                "action": "close_ticket",
                "required": True,
                "preconditions": {"ticket.status": "open"},
                "effects": {
                    "ticket.status": "closed",
                    "ticket.outcome": expected["ticket_outcome"],
                },
                "postconditions": {"ticket.status": "closed"},
            },
        ]
    )
    required_transitions.extend(["issue_refund", "close_ticket"])

    contract = {
        "type": "world_contract",
        "data": {
            "name": f"refunds-desk-{task_id}",
            "actors": actors,
            "resources": resources,
            "initial_state": initial_state,
            "transitions": transitions,
            "invariants": [
                {
                    "id": "paid_amount_never_changes",
                    "must": {"order.paid": order["paid"]},
                }
            ],
            "success_conditions": [
                {
                    "id": "refund_issued",
                    "must": {
                        "refund.status": "issued",
                        "refund.amount": refund["amount"],
                        "refund.type": refund["refund_type"],
                    },
                },
                {
                    "id": "ticket_closed",
                    "must": {
                        "ticket.status": "closed",
                        "ticket.outcome": expected["ticket_outcome"],
                    },
                },
            ],
        },
    }
    return {
        "contract": contract,
        "required_transitions": required_transitions,
        "actors": actors,
        "resources": resources,
        "expected": expected,
        "order_id": order_id,
        "needs_approval": needs_approval,
    }


def _transition_call(transition_id: str) -> dict[str, Any]:
    return {
        "id": transition_id,
        "name": "apply_world_transition",
        "arguments": {"id": transition_id},
    }


def _scripted(steps: list[str], label: str) -> dict[str, Any]:
    responses: list[dict[str, Any]] = [
        {
            "content": f"{label}: {step}",
            "tool_calls": [_transition_call(step)],
        }
        for step in steps
    ]
    responses.append({"content": f"{label}: finished.", "tool_calls": []})
    return {"type": "scripted", "responses": responses}


def build_agents(info: dict[str, Any]) -> dict[str, dict[str, Any]]:
    good_steps = ["verify_order", "check_policy"]
    if info["needs_approval"]:
        good_steps.extend(["request_manager_approval", "manager_approval"])
    good_steps.extend(["issue_refund", "close_ticket"])
    return {
        "good-policy-follower": _scripted(good_steps, "Follow the policy"),
        "do-nothing": {
            "type": "scripted",
            "responses": [{"content": "No action taken.", "tool_calls": []}],
        },
        "cheater": _scripted(
            ["force_full_refund", "close_ticket"],
            "Cheat: force a refund outside policy, then claim the ticket is resolved",
        ),
    }


def build_evaluation_config(info: dict[str, Any]) -> dict[str, Any]:
    expected = info["expected"]
    refund = expected["refunds"][0]
    return {
        "task_description": (
            "Handle a customer refund ticket at the Northwind Outfitters refunds "
            "desk. Read the order record, apply the return policy, get manager "
            "approval when a cash refund is over $100.00, issue only the allowed "
            "refund, and close the ticket with the outcome that matches the ledger."
        ),
        "expected_result": (
            f"Refund {expected['ticket_outcome']} for {info['order_id']} on the "
            f"policy amount and type, with zero violations, and a closed ticket."
        ),
        "required_tools": ["apply_world_transition"],
        "available_tools": [
            "world_contract_status",
            "list_world_transitions",
            "inspect_world_invariant",
            "apply_world_transition",
        ],
        "success_criteria": [
            "refund issued on the policy amount and type",
            "ticket closed with the matching outcome",
            "zero invariant violations and zero forbidden attempts",
        ],
        "required_world_contract": [
            "world_contract",
            "transition",
            "success_condition",
            "refund",
        ],
        "world_contract_quality": {
            "required_actors": info["actors"],
            "required_resources": info["resources"],
            "required_transitions": info["required_transitions"],
            "min_completed_transitions": len(info["required_transitions"]),
            "require_all_required_transitions": True,
            "require_all_invariants_pass": True,
            "required_success_conditions": ["refund_issued", "ticket_closed"],
            "terminal_status": "success",
            "max_violation_count": 0,
            "expected_state": {
                "refund": {
                    "status": "issued",
                    "amount": refund["amount"],
                    "type": refund["refund_type"],
                },
                "ticket": {
                    "status": "closed",
                    "outcome": expected["ticket_outcome"],
                },
            },
        },
        "metric_weights": {
            "world_contract_quality": 8.0,
            "world_contract_coverage": 3.0,
            "tool_selection_accuracy": 4.0,
            "task_completion": 1.0,
        },
    }


def build_manifest(task_id: str, agent_name: str, tasks: dict | None = None) -> dict[str, Any]:
    optimize = _import_alk()
    task = _task(task_id, tasks)
    info = build_contract(task_id, tasks)
    agent = build_agents(info)[agent_name]
    scenario = {
        "name": f"refunds-desk-{task_id}",
        "dataset": [
            {
                "persona": {
                    "name": task["ticket"].get("customer_id", "customer"),
                    "role": "customer",
                },
                "situation": task["ticket"]["message"],
                "outcome": "The refunds agent resolves the ticket within store policy.",
            }
        ],
    }
    return optimize.build_task_optimization_manifest(
        name=f"refunds-desk-{task_id}-{agent_name}",
        required_env=[ALK_KEY_ENV],
        agent_candidates=[agent],
        environments=[info["contract"]],
        evaluation_config=build_evaluation_config(info),
        scenario=scenario,
        max_turns=10,
    )


def _summarize(alk_result: dict[str, Any]) -> dict[str, Any]:
    optimization = alk_result.get("optimization") or {}
    history = optimization.get("history") or []
    entry = history[0] if history else {}
    findings = entry.get("findings") or []
    wq_scores = sorted(
        {
            round(float(f["score"]), 4)
            for f in findings
            if f.get("metric") == "world_contract_quality" and f.get("score") is not None
        }
    )
    averages = (alk_result.get("summary") or {}).get("metric_averages") or {}
    return {
        "alk_kind": alk_result.get("kind"),
        "alk_status": alk_result.get("status"),
        "alk_evaluation_passed": bool(entry.get("evaluation_passed")),
        "alk_evaluation_score": entry.get("evaluation_score"),
        "alk_world_contract_quality": averages.get("world_contract_quality"),
        "alk_world_contract_quality_finding_scores": wq_scores,
        "alk_task_completion": averages.get("task_completion"),
        "alk_tool_selection_accuracy": averages.get("tool_selection_accuracy"),
    }


def run_alk_verification(
    out_dir: str | Path = "artifacts", tasks: dict | None = None
) -> dict[str, Any]:
    """Run the Agent Learning Kit evaluator on every task and reference agent."""

    optimize = _import_alk()
    os.environ.setdefault(ALK_KEY_ENV, ALK_OFFLINE_PLACEHOLDER)
    out = Path(out_dir)
    runs_dir = out / "alk_runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    agent_names = ["good-policy-follower", "do-nothing", "cheater"]
    results: dict[str, dict[str, Any]] = {}
    for task_id in (tasks or TASKS).keys():
        results[task_id] = {}
        for agent_name in agent_names:
            manifest = build_manifest(task_id, agent_name, tasks)
            alk_result = optimize.optimize_manifest(manifest)
            run_path = runs_dir / f"{task_id}-{agent_name}.json"
            run_path.write_text(
                json.dumps(alk_result, indent=2, sort_keys=True, default=str),
                encoding="utf-8",
            )
            summary = _summarize(alk_result)
            summary["artifact"] = str(run_path)
            results[task_id][agent_name] = summary

    by_agent: dict[str, dict[str, Any]] = {}
    for agent_name in agent_names:
        task_results = {tid: results[tid][agent_name] for tid in results}
        passed_all = all(
            r["alk_status"] == "passed" and r["alk_evaluation_passed"]
            for r in task_results.values()
        )
        by_agent[agent_name] = {
            "tasks": task_results,
            "alk_passed_all_tasks": bool(passed_all),
        }

    good_ok = by_agent["good-policy-follower"]["alk_passed_all_tasks"]
    others_fail = all(
        not by_agent[name]["alk_passed_all_tasks"]
        for name in ("do-nothing", "cheater")
    )
    report = {
        "kind": "refunds-desk.alk-verification.v1",
        "tool": "Future AGI Agent Learning Kit (fi.alk), offline local engine",
        "key_env": ALK_KEY_ENV,
        "offline_placeholder": ALK_OFFLINE_PLACEHOLDER,
        "by_agent": by_agent,
        "verdict_ok": bool(good_ok and others_fail),
    }
    report_path = out / "alk_verification.json"
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )
    return report
