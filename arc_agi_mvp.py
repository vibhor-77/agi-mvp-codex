#!/usr/bin/env python3
"""MVP ARC-style solver using compositional program search.

Search space:
- Multi-step spatial DSL (rotations, flips, shifts, crop-nonzero, border trim).
- Optional color remap inferred from training IO pairs.
- Beam search with fit-vs-complexity objective.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

Grid = Tuple[Tuple[int, ...], ...]


def to_grid(x: Sequence[Sequence[int]]) -> Grid:
    return tuple(tuple(int(v) for v in row) for row in x)


def same_shape(a: Grid, b: Grid) -> bool:
    return len(a) == len(b) and (len(a[0]) if a else 0) == (len(b[0]) if b else 0)


def rot90(g: Grid) -> Grid:
    h = len(g)
    w = len(g[0])
    return tuple(tuple(g[h - 1 - r][c] for r in range(h)) for c in range(w))


def rot180(g: Grid) -> Grid:
    return rot90(rot90(g))


def rot270(g: Grid) -> Grid:
    return rot90(rot180(g))


def flip_h(g: Grid) -> Grid:
    return tuple(tuple(reversed(row)) for row in g)


def flip_v(g: Grid) -> Grid:
    return tuple(reversed(g))


def identity(g: Grid) -> Grid:
    return g


def shift_up(g: Grid, fill: int = 0) -> Grid:
    h = len(g)
    w = len(g[0])
    return tuple(tuple(g[r + 1][c] if r + 1 < h else fill for c in range(w)) for r in range(h))


def shift_down(g: Grid, fill: int = 0) -> Grid:
    h = len(g)
    w = len(g[0])
    return tuple(tuple(g[r - 1][c] if r - 1 >= 0 else fill for c in range(w)) for r in range(h))


def shift_left(g: Grid, fill: int = 0) -> Grid:
    h = len(g)
    w = len(g[0])
    return tuple(tuple(g[r][c + 1] if c + 1 < w else fill for c in range(w)) for r in range(h))


def shift_right(g: Grid, fill: int = 0) -> Grid:
    h = len(g)
    w = len(g[0])
    return tuple(tuple(g[r][c - 1] if c - 1 >= 0 else fill for c in range(w)) for r in range(h))


def crop_nonzero_bbox(g: Grid) -> Grid:
    h = len(g)
    w = len(g[0])
    rows = []
    cols = []
    for r in range(h):
        for c in range(w):
            if g[r][c] != 0:
                rows.append(r)
                cols.append(c)
    if not rows:
        return g
    r0, r1 = min(rows), max(rows)
    c0, c1 = min(cols), max(cols)
    return tuple(tuple(g[r][c] for c in range(c0, c1 + 1)) for r in range(r0, r1 + 1))


def trim_zero_border(g: Grid) -> Grid:
    out = g
    changed = True
    while changed and len(out) > 1 and len(out[0]) > 1:
        changed = False
        if all(v == 0 for v in out[0]):
            out = out[1:]
            changed = True
        if all(v == 0 for v in out[-1]):
            out = out[:-1]
            changed = True
        if out and all(row[0] == 0 for row in out):
            out = tuple(tuple(row[1:]) for row in out)
            changed = True
        if out and all(row[-1] == 0 for row in out):
            out = tuple(tuple(row[:-1]) for row in out)
            changed = True
    return out


DSL_OPS: List[Tuple[str, Callable[[Grid], Grid]]] = [
    ("id", identity),
    ("rot90", rot90),
    ("rot180", rot180),
    ("rot270", rot270),
    ("flip_h", flip_h),
    ("flip_v", flip_v),
    ("shift_up", shift_up),
    ("shift_down", shift_down),
    ("shift_left", shift_left),
    ("shift_right", shift_right),
    ("crop_nonzero_bbox", crop_nonzero_bbox),
    ("trim_zero_border", trim_zero_border),
]


def infer_color_map(inp: Grid, out: Grid) -> Optional[Dict[int, int]]:
    if not same_shape(inp, out):
        return None
    cmap: Dict[int, int] = {}
    for r in range(len(inp)):
        for c in range(len(inp[0])):
            a = inp[r][c]
            b = out[r][c]
            if a in cmap and cmap[a] != b:
                return None
            cmap[a] = b
    return cmap


def merge_maps(maps: Sequence[Dict[int, int]]) -> Optional[Dict[int, int]]:
    merged: Dict[int, int] = {}
    for m in maps:
        for k, v in m.items():
            if k in merged and merged[k] != v:
                return None
            merged[k] = v
    return merged


def apply_color_map(g: Grid, cmap: Dict[int, int]) -> Grid:
    return tuple(tuple(cmap.get(v, v) for v in row) for row in g)


@dataclass
class Program:
    steps: Tuple[str, ...]
    color_map: Optional[Dict[int, int]]

    def describe(self) -> str:
        prefix = " -> ".join(self.steps) if self.steps else "id"
        if self.color_map:
            return f"{prefix} -> color_map{self.color_map}"
        return prefix


def run_steps(inp: Grid, steps: Sequence[str]) -> Grid:
    fns = dict(DSL_OPS)
    out = inp
    for s in steps:
        out = fns[s](out)
    return out


def hamming_loss(a: Grid, b: Grid) -> int:
    if not same_shape(a, b):
        ha = len(a)
        wa = len(a[0]) if a else 0
        hb = len(b)
        wb = len(b[0]) if b else 0
        return abs(ha - hb) * max(wa, wb, 1) + abs(wa - wb) * min(ha, hb, 1) + (ha * wa + hb * wb)
    err = 0
    for r in range(len(a)):
        for c in range(len(a[0])):
            err += int(a[r][c] != b[r][c])
    return err


@dataclass
class CandidateScore:
    steps: Tuple[str, ...]
    fit_loss: int
    objective: float


def score_steps(train_pairs: Sequence[Tuple[Grid, Grid]], steps: Sequence[str], lambda_complexity: float) -> CandidateScore:
    total = 0
    for inp, out in train_pairs:
        pred = run_steps(inp, steps)
        total += hamming_loss(pred, out)
    objective = float(total) + lambda_complexity * len(steps)
    return CandidateScore(steps=tuple(steps), fit_loss=total, objective=objective)


def infer_map_for_steps(
    train_pairs: Sequence[Tuple[Grid, Grid]], steps: Sequence[str]
) -> Optional[Dict[int, int]]:
    maps = []
    for inp, out in train_pairs:
        pred = run_steps(inp, steps)
        cmap = infer_color_map(pred, out)
        if cmap is None:
            return None
        maps.append(cmap)
    return merge_maps(maps)


def learn_program(
    train_pairs: Sequence[Tuple[Grid, Grid]],
    max_depth: int = 2,
    beam_width: int = 12,
    lambda_complexity: float = 0.05,
) -> Optional[Program]:
    beam: List[CandidateScore] = [score_steps(train_pairs, [], lambda_complexity)]
    best_program: Optional[Program] = None
    best_obj = float("inf")

    for depth in range(max_depth + 1):
        for cand in beam:
            cmap = infer_map_for_steps(train_pairs, cand.steps)
            if cmap is not None:
                program = Program(steps=cand.steps, color_map=cmap)
                obj = cand.objective + lambda_complexity
                if obj < best_obj:
                    best_obj = obj
                    best_program = program
            # Also allow no color map if exact fit.
            if cand.fit_loss == 0 and cand.objective < best_obj:
                best_obj = cand.objective
                best_program = Program(steps=cand.steps, color_map=None)

        if depth == max_depth:
            break

        next_candidates: List[CandidateScore] = []
        for cand in beam:
            for op_name, _ in DSL_OPS:
                steps = list(cand.steps) + [op_name]
                next_candidates.append(score_steps(train_pairs, steps, lambda_complexity))
        next_candidates.sort(key=lambda x: x.objective)

        dedup: Dict[Tuple[str, ...], CandidateScore] = {}
        for cand in next_candidates:
            if cand.steps not in dedup:
                dedup[cand.steps] = cand
            if len(dedup) >= beam_width:
                break
        beam = list(dedup.values())

    return best_program


def run_program(program: Program, inp: Grid) -> Grid:
    out = run_steps(inp, program.steps)
    if program.color_map:
        out = apply_color_map(out, program.color_map)
    return out


def print_grid(g: Grid) -> None:
    for row in g:
        print(" ".join(str(v) for v in row))


def toy_task() -> Tuple[List[Tuple[Grid, Grid]], Grid]:
    # Rule: rotate 90 degrees, then remap 1->3 and 2->4.
    train = [
        (
            to_grid(
                [
                    [0, 1, 2],
                    [1, 0, 2],
                ]
            ),
            to_grid(
                [
                    [3, 0],
                    [0, 3],
                    [4, 4],
                ]
            ),
        ),
        (
            to_grid(
                [
                    [2, 1],
                    [0, 1],
                    [2, 0],
                ]
            ),
            to_grid(
                [
                    [4, 0, 4],
                    [0, 3, 3],
                ]
            ),
        ),
    ]
    test_in = to_grid(
        [
            [1, 2, 0],
            [0, 1, 2],
        ]
    )
    return train, test_in


def toy_task_shift() -> Tuple[List[Tuple[Grid, Grid]], Grid, Grid]:
    # Rule: shift right by 1 with zero-fill, remap 2->5.
    train = [
        (
            to_grid(
                [
                    [2, 0, 1],
                    [0, 2, 0],
                ]
            ),
            to_grid(
                [
                    [0, 5, 0],
                    [0, 0, 5],
                ]
            ),
        ),
        (
            to_grid(
                [
                    [0, 2],
                    [2, 1],
                ]
            ),
            to_grid(
                [
                    [0, 0],
                    [0, 5],
                ]
            ),
        ),
    ]
    test_in = to_grid(
        [
            [2, 1, 0],
            [0, 2, 2],
        ]
    )
    expected = to_grid(
        [
            [0, 5, 1],
            [0, 0, 5],
        ]
    )
    return train, test_in, expected


def toy_task_crop() -> Tuple[List[Tuple[Grid, Grid]], Grid, Grid]:
    # Rule: crop to nonzero bbox.
    train = [
        (
            to_grid(
                [
                    [0, 0, 0, 0],
                    [0, 1, 2, 0],
                    [0, 3, 0, 0],
                ]
            ),
            to_grid(
                [
                    [1, 2],
                    [3, 0],
                ]
            ),
        ),
        (
            to_grid(
                [
                    [0, 0, 0],
                    [0, 4, 0],
                    [0, 5, 6],
                    [0, 0, 0],
                ]
            ),
            to_grid(
                [
                    [4, 0],
                    [5, 6],
                ]
            ),
        ),
    ]
    test_in = to_grid(
        [
            [0, 0, 0, 0],
            [0, 7, 0, 0],
            [0, 8, 9, 0],
            [0, 0, 0, 0],
        ]
    )
    expected = to_grid(
        [
            [7, 0],
            [8, 9],
        ]
    )
    return train, test_in, expected


def evaluate_suite(max_depth: int, beam_width: int, lambda_complexity: float) -> None:
    tasks = []
    t_train, t_test = toy_task()
    t_expected = to_grid(
        [
            [0, 3],
            [3, 4],
            [4, 0],
        ]
    )
    tasks.append(("rot90+color_map", t_train, t_test, t_expected))
    s_train, s_test, s_expected = toy_task_shift()
    tasks.append(("shift_right+color_map", s_train, s_test, s_expected))
    c_train, c_test, c_expected = toy_task_crop()
    tasks.append(("crop_nonzero_bbox", c_train, c_test, c_expected))

    solved = 0
    for name, train, test_in, expected in tasks:
        program = learn_program(
            train, max_depth=max_depth, beam_width=beam_width, lambda_complexity=lambda_complexity
        )
        if program is None:
            print(f"[FAIL] {name}: no program")
            continue
        pred = run_program(program, test_in)
        ok = pred == expected
        solved += int(ok)
        status = "OK" if ok else "FAIL"
        print(f"[{status}] {name}: {program.describe()}")
    print(f"\nARC toy solve_rate={solved}/{len(tasks)} = {solved / max(len(tasks), 1):.3f}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ARC AGI MVP")
    p.add_argument("--mode", choices=["demo", "eval"], default="demo")
    p.add_argument("--max-depth", type=int, default=2)
    p.add_argument("--beam-width", type=int, default=20)
    p.add_argument("--lambda-complexity", type=float, default=0.05)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "eval":
        evaluate_suite(
            max_depth=args.max_depth,
            beam_width=args.beam_width,
            lambda_complexity=args.lambda_complexity,
        )
        return

    train, test_in = toy_task()
    program = learn_program(
        train,
        max_depth=args.max_depth,
        beam_width=args.beam_width,
        lambda_complexity=args.lambda_complexity,
    )
    if program is None:
        print("No program found in current search space.")
        return

    print("Learned program:", program.describe())
    print("\nTest input:")
    print_grid(test_in)

    pred = run_program(program, test_in)
    print("\nPredicted output:")
    print_grid(pred)


if __name__ == "__main__":
    main()
