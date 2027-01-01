"""Command line for the Refunds Desk practice world."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .agents import load_agent, run_episode, run_reference_agents, run_suite
from .domain import TASK_IDS, TASKS


def _write_json(path: str | Path, payload: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )


def _print_summary(result: dict[str, Any], *, verbose: bool = False) -> None:
    print("Refunds Desk - reference agents on three tasks")
    print()
    header = f"{'Agent':<22}{'Easy':<8}{'Medium':<8}{'Hard':<8}{'Overall':<9}Score"
    print(header)
    print("-" * len(header))
    for name, suite in result["agents"].items():
        cells = []
        for task_id in TASK_IDS:
            report = suite["tasks"][task_id]
            cells.append("PASS" if report["passed"] else "FAIL")
        overall = "PASS" if suite["passed"] else "FAIL"
        print(
            f"{name:<22}{cells[0]:<8}{cells[1]:<8}{cells[2]:<8}{overall:<9}"
            f"{suite['score']:.4f}"
        )
    print()
    if verbose:
        for name, suite in result["agents"].items():
            for task_id in TASK_IDS:
                report = suite["tasks"][task_id]
                failed = [c for c in report["checks"] if not c["ok"]]
                if failed:
                    print(f"[{name} / {task_id}]")
                    for c in failed:
                        print(f"  - {c['name']}: {c['detail']}")
            print()
    if result["verdict_ok"]:
        print("VERDICT: PASS - only the good agent passes all three tasks.")
    else:
        print("VERDICT: FAIL - the world did not separate the agents correctly.")


def _run_reference(args: argparse.Namespace, *, strict: bool) -> int:
    result = run_reference_agents()
    verbose = not args.quiet if strict else args.verbose
    _print_summary(result, verbose=verbose)
    out = args.out or "artifacts/judge_test_report.json"
    _write_json(out, result)
    print(f"\nReport written to {out}")
    return (0 if result["verdict_ok"] else 1) if strict else 0


def cmd_demo(args: argparse.Namespace) -> int:
    return _run_reference(args, strict=False)


def cmd_judge_test(args: argparse.Namespace) -> int:
    return _run_reference(args, strict=True)


def cmd_run(args: argparse.Namespace) -> int:
    agent_cls = load_agent(args.agent)
    if args.task == "all":
        suite = run_suite(agent_cls)
        report: Any = suite
        passed = suite["passed"]
        print(
            f"Agent {suite['agent']}: "
            f"{suite['passed_tasks']}/{suite['total_tasks']} tasks passed, "
            f"score {suite['score']:.4f}, overall {'PASS' if passed else 'FAIL'}"
        )
        for task_id, task_report in suite["tasks"].items():
            failed = [c for c in task_report["checks"] if not c["ok"]]
            print(
                f"  {task_id:<7} {'PASS' if task_report['passed'] else 'FAIL'} "
                f"({task_report['checks_passed']}/{task_report['checks_total']} checks, "
                f"{task_report['turns_used']} turns)"
            )
            for c in failed:
                print(f"    - {c['name']}: {c['detail']}")
    else:
        report = run_episode(agent_cls, args.task)
        passed = report["passed"]
        print(
            f"Agent {report['agent']} on {args.task}: "
            f"{'PASS' if passed else 'FAIL'} "
            f"({report['checks_passed']}/{report['checks_total']} checks, "
            f"{report['turns_used']} turns)"
        )
        for c in report["checks"]:
            mark = "ok  " if c["ok"] else "FAIL"
            print(f"  [{mark}] {c['name']}: {c['detail']}")
    if args.out:
        _write_json(args.out, report)
        print(f"Report written to {args.out}")
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if passed else 1


def cmd_tasks(args: argparse.Namespace) -> int:
    for task_id in TASK_IDS:
        task = TASKS[task_id]
        print(f"{task_id}: {task['title']}")
        print(f"  ticket: {task['ticket']['ticket_id']} -> {task['ticket']['order_id']}")
        print(f"  message: {task['ticket']['message']}")
        print()
    return 0


def cmd_alk_verify(args: argparse.Namespace) -> int:
    from .alk_bridge import run_alk_verification

    report = run_alk_verification(args.out)
    print("Agent Learning Kit verification (offline local engine)")
    print()
    for agent_name, data in report["by_agent"].items():
        status = "PASS" if data["alk_passed_all_tasks"] else "FAIL"
        parts = []
        for task_id, task_data in data["tasks"].items():
            parts.append(
                f"{task_id}={'pass' if task_data['alk_evaluation_passed'] else 'fail'}"
                f"(score={task_data['alk_evaluation_score']})"
            )
        print(f"{agent_name:<22} {status}  " + "  ".join(parts))
    verdict = report["verdict_ok"]
    print()
    print(
        "VERDICT: PASS - Agent Learning Kit passes only the good agent."
        if verdict
        else "VERDICT: FAIL"
    )
    print(f"Summary: {Path(args.out) / 'alk_verification.json'}")
    print(f"Full artifacts: {Path(args.out) / 'alk_runs'}")
    return 0 if verdict else 1


def cmd_serve(args: argparse.Namespace) -> int:
    from .server import serve

    serve(args.host, args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="refunds_team",
        description="Refunds Desk: a deterministic RL practice world for a refunds team.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="Run the good, do-nothing and cheater agents on all tasks.")
    demo.add_argument("--out", default=None)
    demo.add_argument("--verbose", action="store_true")
    demo.set_defaults(func=cmd_demo)

    judge = sub.add_parser(
        "judge-test",
        help="Strict test: the good agent must pass all three tasks, the others must fail.",
    )
    judge.add_argument("--out", default=None)
    judge.add_argument("--quiet", action="store_true")
    judge.set_defaults(func=cmd_judge_test)

    run = sub.add_parser("run", help="Run one agent (built-in or module:Class) on one task or all.")
    run.add_argument("--agent", required=True, help="good, noop, cheater, or module:Class")
    run.add_argument("--task", default="all", help="easy, medium, hard or all")
    run.add_argument("--out", default=None, help="Write the JSON report here.")
    run.add_argument("--json", action="store_true", help="Print the JSON report.")
    run.set_defaults(func=cmd_run)

    tasks = sub.add_parser("tasks", help="Show the three tasks.")
    tasks.set_defaults(func=cmd_tasks)

    alk = sub.add_parser(
        "alk-verify",
        help="Run the Agent Learning Kit contract evaluation for all tasks and reference agents.",
    )
    alk.add_argument("--out", default="artifacts")
    alk.set_defaults(func=cmd_alk_verify)

    srv = sub.add_parser("serve", help="Start the HTTP server for external agents.")
    srv.add_argument("--host", default="0.0.0.0")
    srv.add_argument("--port", type=int, default=8000)
    srv.set_defaults(func=cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
