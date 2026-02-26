#!/usr/bin/env python3
"""Adapter: evaluate ARC tasks from a local directory."""

from __future__ import annotations

import argparse

from arc_agi_mvp import evaluate_arc_directory


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ARC benchmark runner")
    p.add_argument("--arc-dir", type=str, required=True, help="Directory containing ARC *.json task files")
    p.add_argument("--max-depth", type=int, default=2)
    p.add_argument("--beam-width", type=int, default=20)
    p.add_argument("--lambda-complexity", type=float, default=0.05)
    p.add_argument("--max-tasks", type=int, default=0, help="0 means all tasks")
    p.add_argument("--require-test-output", action="store_true")
    p.add_argument("--debug-dir", type=str, default="")
    return p.parse_args()


def main() -> None:
    args = parse_args()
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
