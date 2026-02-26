#!/usr/bin/env python3
"""Adapter: evaluate ARC tasks from a local directory."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

from arc_agi_mvp import (
    evaluate_arc_directory,
    hamming_loss,
    load_arc_tasks,
    learn_program,
    run_program,
)

Task = Tuple[str, list, list]


def split_tasks(tasks: List[Task], seed: int, val_frac: float, test_frac: float) -> Tuple[List[Task], List[Task], List[Task]]:
    train: List[Task] = []
    val: List[Task] = []
    test: List[Task] = []
    for task in tasks:
        task_id = task[0]
        key = f"{seed}:{task_id}".encode("utf-8")
        # Deterministic bucket in [0,1)
        bucket = int(hashlib.sha256(key).hexdigest()[:8], 16) / float(16**8)
        if bucket < test_frac:
            test.append(task)
        elif bucket < test_frac + val_frac:
            val.append(task)
        else:
            train.append(task)
    return train, val, test


def evaluate_subset(
    tasks: List[Task],
    label: str,
    max_depth: int,
    beam_width: int,
    lambda_complexity: float,
    require_test_output: bool,
    debug_dir: str,
) -> None:
    total_cases = 0
    solved_cases = 0
    solved_tasks = 0
    seen_tasks = 0

    for task_id, train_pairs, test_pairs in tasks:
        seen_tasks += 1
        program = learn_program(
            train_pairs,
            max_depth=max_depth,
            beam_width=beam_width,
            lambda_complexity=lambda_complexity,
        )
        if program is None:
            print(f"[{label}] [FAIL] {task_id}: no program")
            continue

        task_total = 0
        task_solved = 0
        debug_rows = []
        for test_in, test_out in test_pairs:
            if test_out is None:
                if require_test_output:
                    continue
                continue
            pred = run_program(program, test_in)
            ok = pred == test_out
            task_total += 1
            task_solved += int(ok)
            debug_rows.append(
                {
                    "test_input": [list(row) for row in test_in],
                    "expected_output": [list(row) for row in test_out],
                    "predicted_output": [list(row) for row in pred],
                    "correct": ok,
                    "hamming_loss": hamming_loss(pred, test_out),
                }
            )

        if task_total == 0:
            continue
        total_cases += task_total
        solved_cases += task_solved
        if task_solved == task_total:
            solved_tasks += 1
        print(f"[{label}] [TASK] {task_id} solved_cases={task_solved}/{task_total} program={program.describe()}")

        if debug_dir:
            out_dir = Path(debug_dir) / label
            out_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                "split": label,
                "task_id": task_id,
                "program_steps": list(program.steps),
                "program_color_map": program.color_map,
                "task_solved_cases": task_solved,
                "task_total_cases": task_total,
                "tests": debug_rows,
            }
            with (out_dir / f"{task_id}.debug.json").open("w", encoding="utf-8") as f:
                import json

                json.dump(payload, f, indent=2)

    if total_cases == 0:
        print(f"[{label}] No evaluable ARC test cases.")
        return {"cases_total": 0, "cases_solved": 0, "tasks_total": seen_tasks, "tasks_solved": 0}
    print(
        f"[{label}] case_accuracy={solved_cases}/{total_cases}={solved_cases/max(total_cases,1):.4f} "
        f"task_accuracy={solved_tasks}/{seen_tasks}={solved_tasks/max(seen_tasks,1):.4f}"
    )
    return {
        "cases_total": total_cases,
        "cases_solved": solved_cases,
        "tasks_total": seen_tasks,
        "tasks_solved": solved_tasks,
    }


def wilson_interval(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    phat = k / n
    denom = 1.0 + (z * z) / n
    center = (phat + (z * z) / (2 * n)) / denom
    margin = (z / denom) * math.sqrt((phat * (1 - phat) / n) + (z * z) / (4 * n * n))
    lo = max(0.0, center - margin)
    hi = min(1.0, center + margin)
    return lo, hi


def mean_ci(values: List[float], z: float = 1.96) -> Tuple[float, float, float]:
    if not values:
        return 0.0, 0.0, 0.0
    m = sum(values) / len(values)
    if len(values) == 1:
        return m, m, m
    var = sum((x - m) ** 2 for x in values) / (len(values) - 1)
    se = math.sqrt(var / len(values))
    return m, max(0.0, m - z * se), min(1.0, m + z * se)


def summarize_repeated(results: List[Dict[str, Dict[str, int]]]) -> None:
    for split in ("train", "val", "test"):
        case_rates: List[float] = []
        task_rates: List[float] = []
        total_cases = 0
        total_cases_solved = 0
        total_tasks = 0
        total_tasks_solved = 0

        for run in results:
            r = run.get(split, {})
            ctot = int(r.get("cases_total", 0))
            csol = int(r.get("cases_solved", 0))
            ttot = int(r.get("tasks_total", 0))
            tsol = int(r.get("tasks_solved", 0))
            if ctot > 0:
                case_rates.append(csol / ctot)
                total_cases += ctot
                total_cases_solved += csol
            if ttot > 0:
                task_rates.append(tsol / ttot)
                total_tasks += ttot
                total_tasks_solved += tsol

        if not case_rates and not task_rates:
            print(f"[{split}] repeated: no evaluable data")
            continue

        if case_rates:
            m, lo, hi = mean_ci(case_rates)
            wlo, whi = wilson_interval(total_cases_solved, total_cases)
            print(
                f"[{split}] repeated case_rate_mean={m:.4f} mean95=[{lo:.4f},{hi:.4f}] "
                f"pooled={total_cases_solved}/{total_cases} pooled95=[{wlo:.4f},{whi:.4f}]"
            )
        if task_rates:
            m, lo, hi = mean_ci(task_rates)
            wlo, whi = wilson_interval(total_tasks_solved, total_tasks)
            print(
                f"[{split}] repeated task_rate_mean={m:.4f} mean95=[{lo:.4f},{hi:.4f}] "
                f"pooled={total_tasks_solved}/{total_tasks} pooled95=[{wlo:.4f},{whi:.4f}]"
            )


def build_repeated_summary(results: List[Dict[str, Dict[str, int]]]) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for split in ("train", "val", "test"):
        case_rates: List[float] = []
        task_rates: List[float] = []
        total_cases = 0
        total_cases_solved = 0
        total_tasks = 0
        total_tasks_solved = 0

        for run in results:
            r = run.get(split, {})
            ctot = int(r.get("cases_total", 0))
            csol = int(r.get("cases_solved", 0))
            ttot = int(r.get("tasks_total", 0))
            tsol = int(r.get("tasks_solved", 0))
            if ctot > 0:
                case_rates.append(csol / ctot)
                total_cases += ctot
                total_cases_solved += csol
            if ttot > 0:
                task_rates.append(tsol / ttot)
                total_tasks += ttot
                total_tasks_solved += tsol

        record: Dict[str, float] = {
            "cases_total": float(total_cases),
            "cases_solved": float(total_cases_solved),
            "tasks_total": float(total_tasks),
            "tasks_solved": float(total_tasks_solved),
        }
        if case_rates:
            m, lo, hi = mean_ci(case_rates)
            wlo, whi = wilson_interval(total_cases_solved, total_cases)
            record.update(
                {
                    "case_rate_mean": m,
                    "case_rate_mean_ci_lo": lo,
                    "case_rate_mean_ci_hi": hi,
                    "case_rate_pooled": total_cases_solved / max(total_cases, 1),
                    "case_rate_pooled_ci_lo": wlo,
                    "case_rate_pooled_ci_hi": whi,
                }
            )
        if task_rates:
            m, lo, hi = mean_ci(task_rates)
            wlo, whi = wilson_interval(total_tasks_solved, total_tasks)
            record.update(
                {
                    "task_rate_mean": m,
                    "task_rate_mean_ci_lo": lo,
                    "task_rate_mean_ci_hi": hi,
                    "task_rate_pooled": total_tasks_solved / max(total_tasks, 1),
                    "task_rate_pooled_ci_lo": wlo,
                    "task_rate_pooled_ci_hi": whi,
                }
            )
        out[split] = record
    return out


def write_summary_json(path: str, payload: Dict) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def write_summary_csv(path: str, payload: Dict) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    per_seed_rows = payload.get("per_seed", [])
    repeated = payload.get("repeated", {})
    lines = []
    lines.append("section,seed,split,cases_solved,cases_total,tasks_solved,tasks_total,case_rate,task_rate")
    for row in per_seed_rows:
        lines.append(
            "per_seed,{seed},{split},{cases_solved},{cases_total},{tasks_solved},{tasks_total},{case_rate:.6f},{task_rate:.6f}".format(
                seed=row["seed"],
                split=row["split"],
                cases_solved=row["cases_solved"],
                cases_total=row["cases_total"],
                tasks_solved=row["tasks_solved"],
                tasks_total=row["tasks_total"],
                case_rate=row["case_rate"],
                task_rate=row["task_rate"],
            )
        )
    lines.append("")
    lines.append(
        "section,split,case_rate_mean,case_rate_mean_ci_lo,case_rate_mean_ci_hi,case_rate_pooled,case_rate_pooled_ci_lo,case_rate_pooled_ci_hi,task_rate_mean,task_rate_mean_ci_lo,task_rate_mean_ci_hi,task_rate_pooled,task_rate_pooled_ci_lo,task_rate_pooled_ci_hi"
    )
    for split in ("train", "val", "test"):
        r = repeated.get(split, {})
        lines.append(
            "repeated,{split},{cr_m:.6f},{cr_lo:.6f},{cr_hi:.6f},{cr_p:.6f},{crp_lo:.6f},{crp_hi:.6f},{tr_m:.6f},{tr_lo:.6f},{tr_hi:.6f},{tr_p:.6f},{trp_lo:.6f},{trp_hi:.6f}".format(
                split=split,
                cr_m=r.get("case_rate_mean", 0.0),
                cr_lo=r.get("case_rate_mean_ci_lo", 0.0),
                cr_hi=r.get("case_rate_mean_ci_hi", 0.0),
                cr_p=r.get("case_rate_pooled", 0.0),
                crp_lo=r.get("case_rate_pooled_ci_lo", 0.0),
                crp_hi=r.get("case_rate_pooled_ci_hi", 0.0),
                tr_m=r.get("task_rate_mean", 0.0),
                tr_lo=r.get("task_rate_mean_ci_lo", 0.0),
                tr_hi=r.get("task_rate_mean_ci_hi", 0.0),
                tr_p=r.get("task_rate_pooled", 0.0),
                trp_lo=r.get("task_rate_pooled_ci_lo", 0.0),
                trp_hi=r.get("task_rate_pooled_ci_hi", 0.0),
            )
        )
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def append_history_jsonl(path: str, payload: Dict) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": payload.get("config", {}),
        "repeated": payload.get("repeated", {}),
    }
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ARC benchmark runner")
    p.add_argument("--arc-dir", type=str, required=True, help="Directory containing ARC *.json task files")
    p.add_argument("--mode", choices=["direct", "split"], default="direct")
    p.add_argument("--max-depth", type=int, default=2)
    p.add_argument("--beam-width", type=int, default=20)
    p.add_argument("--lambda-complexity", type=float, default=0.05)
    p.add_argument("--max-tasks", type=int, default=0, help="0 means all tasks")
    p.add_argument("--require-test-output", action="store_true")
    p.add_argument("--debug-dir", type=str, default="")
    p.add_argument("--split-seed", type=int, default=7)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--test-frac", type=float, default=0.15)
    p.add_argument("--num-splits", type=int, default=1, help="Number of consecutive split seeds to evaluate")
    p.add_argument("--summary-json", type=str, default="", help="Optional path to write summary JSON")
    p.add_argument("--summary-csv", type=str, default="", help="Optional path to write summary CSV")
    p.add_argument("--history-jsonl", type=str, default="", help="Optional path to append compact run summaries")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "split":
        tasks = load_arc_tasks(args.arc_dir)
        if not tasks:
            print(f"No ARC tasks found in: {args.arc_dir}")
            return
        if args.max_tasks > 0:
            tasks = tasks[: args.max_tasks]
        all_results: List[Dict[str, Dict[str, int]]] = []
        per_seed_rows: List[Dict[str, float]] = []
        for i in range(args.num_splits):
            seed = args.split_seed + i
            train, val, test = split_tasks(tasks, seed, args.val_frac, args.test_frac)
            print(
                f"split_seed={seed} total={len(tasks)} "
                f"train={len(train)} val={len(val)} test={len(test)}"
            )
            run_result: Dict[str, Dict[str, int]] = {}
            run_result["train"] = evaluate_subset(
                train,
                "train",
                args.max_depth,
                args.beam_width,
                args.lambda_complexity,
                args.require_test_output,
                args.debug_dir,
            )
            run_result["val"] = evaluate_subset(
                val,
                "val",
                args.max_depth,
                args.beam_width,
                args.lambda_complexity,
                args.require_test_output,
                args.debug_dir,
            )
            run_result["test"] = evaluate_subset(
                test,
                "test",
                args.max_depth,
                args.beam_width,
                args.lambda_complexity,
                args.require_test_output,
                args.debug_dir,
            )
            all_results.append(run_result)
            for split in ("train", "val", "test"):
                r = run_result.get(split, {})
                ctot = int(r.get("cases_total", 0))
                csol = int(r.get("cases_solved", 0))
                ttot = int(r.get("tasks_total", 0))
                tsol = int(r.get("tasks_solved", 0))
                per_seed_rows.append(
                    {
                        "seed": float(seed),
                        "split": split,
                        "cases_total": float(ctot),
                        "cases_solved": float(csol),
                        "tasks_total": float(ttot),
                        "tasks_solved": float(tsol),
                        "case_rate": (csol / ctot) if ctot > 0 else 0.0,
                        "task_rate": (tsol / ttot) if ttot > 0 else 0.0,
                    }
                )

        summary_payload: Dict = {
            "config": {
                "arc_dir": args.arc_dir,
                "max_depth": args.max_depth,
                "beam_width": args.beam_width,
                "lambda_complexity": args.lambda_complexity,
                "split_seed_start": args.split_seed,
                "num_splits": args.num_splits,
                "val_frac": args.val_frac,
                "test_frac": args.test_frac,
            },
            "per_seed": per_seed_rows,
            "repeated": build_repeated_summary(all_results),
        }
        if args.num_splits > 1:
            print(f"\nRepeated split summary over {args.num_splits} seeds:")
            summarize_repeated(all_results)
        if args.summary_json:
            write_summary_json(args.summary_json, summary_payload)
            print(f"wrote summary json: {args.summary_json}")
        if args.summary_csv:
            write_summary_csv(args.summary_csv, summary_payload)
            print(f"wrote summary csv: {args.summary_csv}")
        if args.history_jsonl:
            append_history_jsonl(args.history_jsonl, summary_payload)
            print(f"appended history jsonl: {args.history_jsonl}")
        return

    evaluate_arc_directory(
        arc_dir=args.arc_dir,
        max_depth=args.max_depth,
        beam_width=args.beam_width,
        lambda_complexity=args.lambda_complexity,
        max_tasks=args.max_tasks,
        require_test_output=args.require_test_output,
        debug_dir=args.debug_dir,
    )


if __name__ == "__main__":
    main()
