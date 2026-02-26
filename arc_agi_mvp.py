#!/usr/bin/env python3
"""MVP ARC-style solver using compositional symbolic transforms.

Search space:
- Spatial transforms: identity, rotations, flips.
- Optional color remap inferred from training IO pairs.
"""

from __future__ import annotations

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


SPATIAL_TRANSFORMS: List[Tuple[str, Callable[[Grid], Grid]]] = [
    ("id", identity),
    ("rot90", rot90),
    ("rot180", rot180),
    ("rot270", rot270),
    ("flip_h", flip_h),
    ("flip_v", flip_v),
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
    spatial_name: str
    color_map: Optional[Dict[int, int]]

    def describe(self) -> str:
        if self.color_map:
            return f"{self.spatial_name} -> color_map{self.color_map}"
        return self.spatial_name


def learn_program(train_pairs: Sequence[Tuple[Grid, Grid]]) -> Optional[Program]:
    for spatial_name, spatial_fn in SPATIAL_TRANSFORMS:
        inferred_maps = []
        ok = True
        for inp, out in train_pairs:
            transformed = spatial_fn(inp)
            cmap = infer_color_map(transformed, out)
            if cmap is None:
                ok = False
                break
            inferred_maps.append(cmap)
        if not ok:
            continue
        merged = merge_maps(inferred_maps)
        if merged is None:
            continue
        return Program(spatial_name=spatial_name, color_map=merged)
    return None


def run_program(program: Program, inp: Grid) -> Grid:
    spatial_fn = dict(SPATIAL_TRANSFORMS)[program.spatial_name]
    out = spatial_fn(inp)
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


def main() -> None:
    train, test_in = toy_task()
    program = learn_program(train)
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
