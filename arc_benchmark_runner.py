#!/usr/bin/env python3
"""Adapter: evaluate ARC tasks from a local directory."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import List, Tuple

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
        return
    print(
        f"[{label}] case_accuracy={solved_cases}/{total_cases}={solved_cases/max(total_cases,1):.4f} "
        f"task_accuracy={solved_tasks}/{seen_tasks}={solved_tasks/max(seen_tasks,1):.4f}"
    )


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
        train, val, test = split_tasks(tasks, args.split_seed, args.val_frac, args.test_frac)
        print(
            f"split_seed={args.split_seed} total={len(tasks)} "
            f"train={len(train)} val={len(val)} test={len(test)}"
        )
        evaluate_subset(
            train,
            "train",
            args.max_depth,
            args.beam_width,
            args.lambda_complexity,
            args.require_test_output,
            args.debug_dir,
        )
        evaluate_subset(
            val,
            "val",
            args.max_depth,
            args.beam_width,
            args.lambda_complexity,
            args.require_test_output,
            args.debug_dir,
        )
        evaluate_subset(
            test,
            "test",
            args.max_depth,
            args.beam_width,
            args.lambda_complexity,
            args.require_test_output,
            args.debug_dir,
        )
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
