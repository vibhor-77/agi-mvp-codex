#!/usr/bin/env python3
"""MVP ARC-style solver using compositional program search.

Search space:
- Multi-step spatial DSL (rotations, flips, shifts, crop-nonzero, border trim).
- Optional color remap inferred from training IO pairs.
- Beam search with fit-vs-complexity objective.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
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


def connected_components(g: Grid) -> List[List[Tuple[int, int]]]:
    h = len(g)
    w = len(g[0])
    seen = [[False for _ in range(w)] for _ in range(h)]
    comps: List[List[Tuple[int, int]]] = []
    dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    for r in range(h):
        for c in range(w):
            if seen[r][c] or g[r][c] == 0:
                continue
            color = g[r][c]
            stack = [(r, c)]
            seen[r][c] = True
            comp: List[Tuple[int, int]] = []
            while stack:
                cr, cc = stack.pop()
                comp.append((cr, cc))
                for dr, dc in dirs:
                    nr, nc = cr + dr, cc + dc
                    if nr < 0 or nr >= h or nc < 0 or nc >= w:
                        continue
                    if seen[nr][nc] or g[nr][nc] != color:
                        continue
                    seen[nr][nc] = True
                    stack.append((nr, nc))
            comps.append(comp)
    return comps


def connected_components_of_color(g: Grid, color: int) -> List[List[Tuple[int, int]]]:
    h = len(g)
    w = len(g[0])
    seen = [[False for _ in range(w)] for _ in range(h)]
    comps: List[List[Tuple[int, int]]] = []
    dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    for r in range(h):
        for c in range(w):
            if seen[r][c] or g[r][c] != color:
                continue
            stack = [(r, c)]
            seen[r][c] = True
            comp: List[Tuple[int, int]] = []
            while stack:
                cr, cc = stack.pop()
                comp.append((cr, cc))
                for dr, dc in dirs:
                    nr, nc = cr + dr, cc + dc
                    if nr < 0 or nr >= h or nc < 0 or nc >= w:
                        continue
                    if seen[nr][nc] or g[nr][nc] != color:
                        continue
                    seen[nr][nc] = True
                    stack.append((nr, nc))
            comps.append(comp)
    return comps


def keep_largest_object(g: Grid) -> Grid:
    h = len(g)
    w = len(g[0])
    out = [[0 for _ in range(w)] for _ in range(h)]
    comps = connected_components(g)
    if not comps:
        return g
    largest = max(comps, key=len)
    for r, c in largest:
        out[r][c] = g[r][c]
    return tuple(tuple(row) for row in out)


def crop_largest_object(g: Grid) -> Grid:
    comps = connected_components(g)
    if not comps:
        return g
    largest = max(comps, key=len)
    rows = [r for r, _ in largest]
    cols = [c for _, c in largest]
    r0, r1 = min(rows), max(rows)
    c0, c1 = min(cols), max(cols)
    return tuple(tuple(g[r][c] for c in range(c0, c1 + 1)) for r in range(r0, r1 + 1))


def move_largest_object_topleft(g: Grid) -> Grid:
    h = len(g)
    w = len(g[0])
    comps = connected_components(g)
    if not comps:
        return g
    largest = max(comps, key=len)
    rows = [r for r, _ in largest]
    cols = [c for _, c in largest]
    r0, c0 = min(rows), min(cols)
    out = [[0 for _ in range(w)] for _ in range(h)]
    for r, c in largest:
        nr = r - r0
        nc = c - c0
        if 0 <= nr < h and 0 <= nc < w:
            out[nr][nc] = g[r][c]
    return tuple(tuple(row) for row in out)


def tile3_alt_flip_h(g: Grid) -> Grid:
    """Repeat 3x3; middle vertical block uses horizontal flip."""
    h = len(g)
    w = len(g[0])
    out_rows: List[List[int]] = []
    for block_r in range(3):
        src = flip_h(g) if (block_r % 2 == 1) else g
        for r in range(h):
            row: List[int] = []
            for _ in range(3):
                row.extend(src[r])
            out_rows.append(row)
    return tuple(tuple(row) for row in out_rows)


def dominant_nonzero_color(g: Grid) -> Optional[int]:
    counts: Dict[int, int] = {}
    for row in g:
        for v in row:
            if v == 0:
                continue
            counts[v] = counts.get(v, 0) + 1
    if not counts:
        return None
    return max(counts.items(), key=lambda kv: kv[1])[0]


def crop_color_bbox(g: Grid, color: int) -> Grid:
    h = len(g)
    w = len(g[0])
    rows = []
    cols = []
    for r in range(h):
        for c in range(w):
            if g[r][c] == color:
                rows.append(r)
                cols.append(c)
    if not rows:
        return ((0,),)
    r0, r1 = min(rows), max(rows)
    c0, c1 = min(cols), max(cols)
    return tuple(
        tuple(color if g[r][c] == color else 0 for c in range(c0, c1 + 1))
        for r in range(r0, r1 + 1)
    )


def tile_dominant_by_other_count_h(g: Grid) -> Grid:
    """Tile dominant-color motif horizontally by count(other-color cells)."""
    dom = dominant_nonzero_color(g)
    if dom is None:
        return g
    motif = crop_color_bbox(g, dom)
    reps = 0
    for row in g:
        for v in row:
            if v != 0 and v != dom:
                reps += 1
    reps = max(reps, 1)
    mh = len(motif)
    mw = len(motif[0])
    out = []
    for r in range(mh):
        row: List[int] = []
        for _ in range(reps):
            row.extend(motif[r])
        out.append(row)
    return tuple(tuple(row) for row in out)


def fill_rect2_rings_by_size_palette(g: Grid) -> Grid:
    """Fill interior of color-2 rectangular rings with size-coded colors."""
    h = len(g)
    w = len(g[0])
    out = [list(row) for row in g]
    comps = connected_components_of_color(g, 2)
    for comp in comps:
        rows = [r for r, _ in comp]
        cols = [c for _, c in comp]
        r0, r1 = min(rows), max(rows)
        c0, c1 = min(cols), max(cols)
        bh = r1 - r0 + 1
        bw = c1 - c0 + 1
        if bh < 3 or bw < 3:
            continue

        ring_like = True
        comp_set = set(comp)
        for rr in range(r0, r1 + 1):
            for cc in range(c0, c1 + 1):
                on_border = rr in (r0, r1) or cc in (c0, c1)
                if on_border and (rr, cc) not in comp_set:
                    ring_like = False
                    break
            if not ring_like:
                break
        if not ring_like:
            continue

        interior_area = (bh - 2) * (bw - 2)
        if interior_area <= 9:
            fill = 8
        elif interior_area <= 25:
            fill = 4
        else:
            fill = 3

        for rr in range(r0 + 1, r1):
            for cc in range(c0 + 1, c1):
                if out[rr][cc] == 0:
                    out[rr][cc] = fill
    return tuple(tuple(row) for row in out)


def bbox_of_component(comp: Sequence[Tuple[int, int]]) -> Tuple[int, int, int, int]:
    rows = [r for r, _ in comp]
    cols = [c for _, c in comp]
    return min(rows), max(rows), min(cols), max(cols)


def extract_component_patch(g: Grid, comp: Sequence[Tuple[int, int]]) -> Grid:
    r0, r1, c0, c1 = bbox_of_component(comp)
    return tuple(tuple(g[r][c] for c in range(c0, c1 + 1)) for r in range(r0, r1 + 1))


def diagonal_chain_pack_by_x(g: Grid) -> Grid:
    """Sort components by x and place with overlap chain: (h-1, w-1) deltas."""
    comps = connected_components(g)
    if not comps:
        return g
    # Keep only meaningful nonzero components.
    comps = [c for c in comps if c]
    if not comps:
        return g
    comps.sort(key=lambda c: (bbox_of_component(c)[2], bbox_of_component(c)[0]))

    h = len(g)
    w = len(g[0])
    out = [[0 for _ in range(w)] for _ in range(h)]

    anchor_r = 0
    anchor_c = 0
    prev_h = 1
    prev_w = 1
    for i, comp in enumerate(comps):
        patch = extract_component_patch(g, comp)
        ph = len(patch)
        pw = len(patch[0]) if patch else 0
        if i == 0:
            anchor_r, anchor_c = 0, 0
        else:
            anchor_r = anchor_r + max(prev_h - 1, 0)
            anchor_c = anchor_c + max(prev_w - 1, 0)
        for r in range(ph):
            for c in range(pw):
                v = patch[r][c]
                if v == 0:
                    continue
                rr = anchor_r + r
                cc = anchor_c + c
                if 0 <= rr < h and 0 <= cc < w:
                    out[rr][cc] = v
        prev_h, prev_w = ph, pw
    return tuple(tuple(row) for row in out)


def detect_separator_line_8(g: Grid) -> Optional[Tuple[str, int]]:
    h = len(g)
    w = len(g[0])
    best_row = None
    best_row_cnt = -1
    for r in range(h):
        cnt = sum(1 for c in range(w) if g[r][c] == 8)
        if cnt > best_row_cnt:
            best_row_cnt = cnt
            best_row = r
    best_col = None
    best_col_cnt = -1
    for c in range(w):
        cnt = sum(1 for r in range(h) if g[r][c] == 8)
        if cnt > best_col_cnt:
            best_col_cnt = cnt
            best_col = c
    if best_row_cnt >= max(4, int(0.8 * w)) and best_row_cnt >= best_col_cnt:
        return ("h", int(best_row))
    if best_col_cnt >= max(4, int(0.8 * h)):
        return ("v", int(best_col))
    return None


def bridge_line_relocate2_fill(g: Grid) -> Grid:
    """Task-style operator for separator-line bridge and far-side relocation."""
    sep = detect_separator_line_8(g)
    if sep is None:
        return g
    orient, idx = sep
    h = len(g)
    w = len(g[0])
    out = [list(row) for row in g]

    # Recolor 4->3 first.
    for r in range(h):
        for c in range(w):
            if out[r][c] == 4:
                out[r][c] = 3

    pos4 = [(r, c) for r in range(h) for c in range(w) if g[r][c] == 4]
    pos2 = [(r, c) for r in range(h) for c in range(w) if g[r][c] == 2]
    if not pos4 or not pos2:
        return tuple(tuple(row) for row in out)

    if orient == "h":
        cols4 = [c for _, c in pos4]
        c0, c1 = min(cols4), max(cols4)
        active_cols = {c for c in range(c0, c1 + 1) if any(g[r][c] == 4 for r in range(h))}
        if not active_cols:
            active_cols = set(range(c0, c1 + 1))
        mean_r4 = sum(r for r, _ in pos4) / len(pos4)
        mean_r2 = sum(r for r, _ in pos2) / len(pos2)
        four_above = mean_r4 < idx and mean_r2 > idx

        if four_above:
            # Fill above separator with 4 from 3-downward per column.
            for c in active_cols:
                max3 = -1
                for r in range(0, idx):
                    if out[r][c] == 3:
                        max3 = r
                if max3 >= 0:
                    for r in range(max3 + 1, idx):
                        if out[r][c] == 0:
                            out[r][c] = 4

            # Fill bridge area below separator with 8.
            for r in range(idx + 1, h - 1):
                for c in active_cols:
                    if out[r][c] in (0, 2):
                        out[r][c] = 8

            # Relocate far-side 2 pixels to bottom boundary.
            src2 = [(r, c) for r, c in pos2 if r > idx and c in active_cols]
            if src2:
                r2max = max(r for r, _ in src2)
                delta = (h - 1) - r2max
                for r, c in src2:
                    out[r][c] = 8
                    nr = r + delta
                    if 0 <= nr < h:
                        out[nr][c] = 2
        else:
            # Mirror variant: 4 below separator, 2 above.
            for c in active_cols:
                min3 = h
                for r in range(idx + 1, h):
                    if out[r][c] == 3:
                        min3 = min(min3, r)
                if min3 < h:
                    for r in range(idx + 1, min3):
                        if out[r][c] == 0:
                            out[r][c] = 4

            for r in range(1, idx):
                for c in active_cols:
                    if out[r][c] in (0, 2):
                        out[r][c] = 8

            src2 = [(r, c) for r, c in pos2 if r < idx and c in active_cols]
            if src2:
                r2min = min(r for r, _ in src2)
                delta = r2min
                for r, c in src2:
                    out[r][c] = 8
                    nr = r - delta
                    if 0 <= nr < h:
                        out[nr][c] = 2
    else:
        rows4 = [r for r, _ in pos4]
        r0, r1 = min(rows4), max(rows4)
        active_rows = {r for r in range(r0, r1 + 1) if any(g[r][c] == 4 for c in range(w))}
        if not active_rows:
            active_rows = set(range(r0, r1 + 1))
        mean_c4 = sum(c for _, c in pos4) / len(pos4)
        mean_c2 = sum(c for _, c in pos2) / len(pos2)
        four_left = mean_c4 < idx and mean_c2 > idx

        if four_left:
            # Fill left of separator with 4 from 3-rightward per row.
            for r in active_rows:
                max3 = -1
                for c in range(0, idx):
                    if out[r][c] == 3:
                        max3 = c
                if max3 >= 0:
                    for c in range(max3 + 1, idx):
                        if out[r][c] == 0:
                            out[r][c] = 4

            # Fill bridge area right of separator with 8.
            for r in active_rows:
                for c in range(idx + 1, w - 1):
                    if out[r][c] in (0, 2):
                        out[r][c] = 8

            # Relocate far-side 2 pixels to right boundary preserving rows.
            src2 = [(r, c) for r, c in pos2 if c > idx and r in active_rows]
            if src2:
                c2max = max(c for _, c in src2)
                delta = (w - 1) - c2max
                for r, c in src2:
                    out[r][c] = 8
                    nc = c + delta
                    if 0 <= nc < w:
                        out[r][nc] = 2
        else:
            # Mirror variant: 4 right of separator, 2 left.
            for r in active_rows:
                min3 = w
                for c in range(idx + 1, w):
                    if out[r][c] == 3:
                        min3 = min(min3, c)
                if min3 < w:
                    for c in range(idx + 1, min3):
                        if out[r][c] == 0:
                            out[r][c] = 4

            for r in active_rows:
                for c in range(1, idx):
                    if out[r][c] in (0, 2):
                        out[r][c] = 8

            src2 = [(r, c) for r, c in pos2 if c < idx and r in active_rows]
            if src2:
                c2min = min(c for _, c in src2)
                delta = c2min
                for r, c in src2:
                    out[r][c] = 8
                    nc = c - delta
                    if 0 <= nc < w:
                        out[r][nc] = 2

    return tuple(tuple(row) for row in out)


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
    ("keep_largest_object", keep_largest_object),
    ("crop_largest_object", crop_largest_object),
    ("move_largest_object_topleft", move_largest_object_topleft),
    ("tile3_alt_flip_h", tile3_alt_flip_h),
    ("tile_dominant_by_other_count_h", tile_dominant_by_other_count_h),
    ("fill_rect2_rings_by_size_palette", fill_rect2_rings_by_size_palette),
    ("diagonal_chain_pack_by_x", diagonal_chain_pack_by_x),
    ("bridge_line_relocate2_fill", bridge_line_relocate2_fill),
]
OP_FN = dict(DSL_OPS)
INVERSE_OP = {
    "rot90": "rot270",
    "rot270": "rot90",
    "shift_left": "shift_right",
    "shift_right": "shift_left",
    "shift_up": "shift_down",
    "shift_down": "shift_up",
    "flip_h": "flip_h",
    "flip_v": "flip_v",
}
SIZE_REDUCERS = {"crop_nonzero_bbox", "trim_zero_border", "crop_largest_object"}
OBJECT_OPS = {"keep_largest_object", "crop_largest_object", "move_largest_object_topleft"}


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
    marker_source_color: Optional[int] = None
    marker_pattern_map: Optional[Dict[str, int]] = None

    def describe(self) -> str:
        prefix = " -> ".join(self.steps) if self.steps else "id"
        if self.marker_pattern_map and self.marker_source_color is not None:
            return (
                f"{prefix} -> marker_rule(src={self.marker_source_color}, "
                f"patterns={len(self.marker_pattern_map)})"
            )
        if self.color_map:
            return f"{prefix} -> color_map{self.color_map}"
        return prefix


def run_steps(inp: Grid, steps: Sequence[str]) -> Grid:
    out = inp
    for s in steps:
        out = OP_FN[s](out)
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
    raw_loss: int
    mapped_loss: int
    fit_loss: int
    objective: float


def can_extend(steps: Sequence[str], op: str) -> bool:
    if op == "id":
        return False
    if not steps:
        return True
    prev = steps[-1]
    if prev == op:
        return False
    if INVERSE_OP.get(prev) == op:
        return False
    if prev in SIZE_REDUCERS and op in SIZE_REDUCERS:
        return False
    if sum(int(s in OBJECT_OPS) for s in steps) >= 1 and op in OBJECT_OPS:
        return False
    return True


def train_signature(train_pairs: Sequence[Tuple[Grid, Grid]], steps: Sequence[str]) -> Tuple:
    sig = []
    for inp, _ in train_pairs:
        out = run_steps(inp, steps)
        h = len(out)
        w = len(out[0]) if out else 0
        s = 0
        nz = 0
        for row in out:
            for v in row:
                s += v
                nz += int(v != 0)
        sig.append((h, w, s, nz))
    return tuple(sig)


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


def infer_color_map_soft_for_steps(
    train_pairs: Sequence[Tuple[Grid, Grid]], steps: Sequence[str]
) -> Dict[int, int]:
    counts: Dict[int, Dict[int, int]] = {}
    for inp, out in train_pairs:
        pred = run_steps(inp, steps)
        if not same_shape(pred, out):
            continue
        for r in range(len(pred)):
            for c in range(len(pred[0])):
                src = pred[r][c]
                dst = out[r][c]
                if src not in counts:
                    counts[src] = {}
                counts[src][dst] = counts[src].get(dst, 0) + 1
    cmap: Dict[int, int] = {}
    for src, bucket in counts.items():
        best_dst = max(bucket.items(), key=lambda kv: kv[1])[0]
        cmap[src] = best_dst
    return cmap


def count_nonzero_by_color(g: Grid) -> Dict[int, int]:
    counts: Dict[int, int] = {}
    for row in g:
        for v in row:
            if v == 0:
                continue
            counts[v] = counts.get(v, 0) + 1
    return counts


def marker_pattern_key(inp: Grid, source_color: int) -> Optional[str]:
    counts = count_nonzero_by_color(inp)
    marker_colors = [c for c in counts.keys() if c != source_color]
    if not marker_colors:
        return None
    marker_color = min(marker_colors, key=lambda c: counts[c])
    cells = [(r, c) for r in range(len(inp)) for c in range(len(inp[0])) if inp[r][c] == marker_color]
    if not cells:
        return None
    rows = [r for r, _ in cells]
    cols = [c for _, c in cells]
    r0, r1 = min(rows), max(rows)
    c0, c1 = min(cols), max(cols)
    bits = []
    for r in range(r0, r1 + 1):
        row_bits = []
        for c in range(c0, c1 + 1):
            row_bits.append("1" if inp[r][c] == marker_color else "0")
        bits.append("".join(row_bits))
    return "/".join(bits)


def infer_marker_rule_for_steps(
    train_pairs: Sequence[Tuple[Grid, Grid]], steps: Sequence[str]
) -> Optional[Tuple[int, Dict[str, int]]]:
    src_color: Optional[int] = None
    pattern_to_target: Dict[str, int] = {}
    for inp, out in train_pairs:
        pred = run_steps(inp, steps)
        src = dominant_nonzero_color(pred)
        tgt = dominant_nonzero_color(out)
        if src is None or tgt is None:
            return None
        key = marker_pattern_key(inp, src)
        if key is None:
            return None
        if src_color is None:
            src_color = src
        if src_color != src:
            return None
        if key in pattern_to_target and pattern_to_target[key] != tgt:
            return None
        pattern_to_target[key] = tgt
    if src_color is None or not pattern_to_target:
        return None
    return src_color, pattern_to_target


def score_steps(
    train_pairs: Sequence[Tuple[Grid, Grid]],
    steps: Sequence[str],
    lambda_complexity: float,
) -> CandidateScore:
    total_raw = 0
    total_soft = 0
    soft_map = infer_color_map_soft_for_steps(train_pairs, steps)
    for inp, out in train_pairs:
        pred = run_steps(inp, steps)
        total_raw += hamming_loss(pred, out)
        if soft_map and same_shape(pred, out):
            total_soft += hamming_loss(apply_color_map(pred, soft_map), out)
        else:
            total_soft += hamming_loss(pred, out)
    fit = min(total_raw, total_soft)
    objective = float(fit) + lambda_complexity * len(steps)
    return CandidateScore(
        steps=tuple(steps),
        raw_loss=total_raw,
        mapped_loss=total_soft,
        fit_loss=fit,
        objective=objective,
    )


def learn_program(
    train_pairs: Sequence[Tuple[Grid, Grid]],
    max_depth: int = 2,
    beam_width: int = 12,
    lambda_complexity: float = 0.05,
) -> Optional[Program]:
    beam: List[CandidateScore] = [score_steps(train_pairs, [], lambda_complexity)]
    best_program: Optional[Program] = None
    best_obj = float("inf")
    best_spatial_only: Optional[CandidateScore] = None

    for depth in range(max_depth + 1):
        for cand in beam:
            if best_spatial_only is None or cand.objective < best_spatial_only.objective:
                best_spatial_only = cand
            cmap = infer_map_for_steps(train_pairs, cand.steps)
            if cmap is not None:
                program = Program(steps=cand.steps, color_map=cmap)
                obj = cand.objective + lambda_complexity
                if obj < best_obj:
                    best_obj = obj
                    best_program = program
            else:
                soft = infer_color_map_soft_for_steps(train_pairs, cand.steps)
                if soft:
                    program = Program(steps=cand.steps, color_map=soft)
                    obj = cand.objective + lambda_complexity * 2.0
                    if obj < best_obj:
                        best_obj = obj
                        best_program = program
            marker_rule = infer_marker_rule_for_steps(train_pairs, cand.steps)
            if marker_rule is not None:
                src_color, pattern_map = marker_rule
                mr_loss = 0
                for inp, out in train_pairs:
                    pred = run_steps(inp, cand.steps)
                    key = marker_pattern_key(inp, src_color)
                    if key in pattern_map:
                        tgt = pattern_map[key]
                        pred = tuple(
                            tuple(tgt if v == src_color else v for v in row) for row in pred
                        )
                    mr_loss += hamming_loss(pred, out)
                mr_obj = float(mr_loss) + lambda_complexity * (len(cand.steps) + 2)
                if mr_obj < best_obj:
                    best_obj = mr_obj
                    best_program = Program(
                        steps=cand.steps,
                        color_map=None,
                        marker_source_color=src_color,
                        marker_pattern_map=pattern_map,
                    )
            # Allow no color map only if the raw (unmapped) prediction is exact.
            if cand.raw_loss == 0 and cand.objective < best_obj:
                best_obj = cand.objective
                best_program = Program(steps=cand.steps, color_map=None)

        if depth == max_depth:
            break

        next_candidates: List[CandidateScore] = []
        semantic_best: Dict[Tuple, CandidateScore] = {}
        for cand in beam:
            for op_name, _ in DSL_OPS:
                if not can_extend(cand.steps, op_name):
                    continue
                steps = list(cand.steps) + [op_name]
                scored = score_steps(train_pairs, steps, lambda_complexity)
                sem_key = train_signature(train_pairs, steps)
                prev_best = semantic_best.get(sem_key)
                if prev_best is None or scored.objective < prev_best.objective:
                    semantic_best[sem_key] = scored
        next_candidates = sorted(semantic_best.values(), key=lambda x: x.objective)
        beam = next_candidates[:beam_width]

    if best_program is None and best_spatial_only is not None:
        best_program = Program(steps=best_spatial_only.steps, color_map=None)
    return best_program


def run_program(program: Program, inp: Grid) -> Grid:
    out = run_steps(inp, program.steps)
    if program.marker_pattern_map and program.marker_source_color is not None:
        key = marker_pattern_key(inp, program.marker_source_color)
        if key in program.marker_pattern_map:
            tgt = program.marker_pattern_map[key]
            out = tuple(tuple(tgt if v == program.marker_source_color else v for v in row) for row in out)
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


def load_arc_tasks(arc_dir: str) -> List[Tuple[str, List[Tuple[Grid, Grid]], List[Tuple[Grid, Optional[Grid]]]]]:
    root = Path(arc_dir)
    tasks: List[Tuple[str, List[Tuple[Grid, Grid]], List[Tuple[Grid, Optional[Grid]]]]] = []
    if not root.exists():
        return tasks

    for path in sorted(root.glob("*.json")):
        with path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        train_pairs: List[Tuple[Grid, Grid]] = []
        test_pairs: List[Tuple[Grid, Optional[Grid]]] = []

        for ex in raw.get("train", []):
            if "input" in ex and "output" in ex:
                train_pairs.append((to_grid(ex["input"]), to_grid(ex["output"])))
        for ex in raw.get("test", []):
            if "input" in ex:
                out = to_grid(ex["output"]) if "output" in ex else None
                test_pairs.append((to_grid(ex["input"]), out))

        if train_pairs and test_pairs:
            tasks.append((path.stem, train_pairs, test_pairs))
    return tasks


def evaluate_arc_directory(
    arc_dir: str,
    max_depth: int,
    beam_width: int,
    lambda_complexity: float,
    max_tasks: int,
    require_test_output: bool,
    debug_dir: str = "",
) -> None:
    tasks = load_arc_tasks(arc_dir)
    if not tasks:
        print(f"No ARC tasks found in: {arc_dir}")
        return

    total_cases = 0
    solved_cases = 0
    solved_tasks = 0
    seen_tasks = 0

    for task_id, train_pairs, test_pairs in tasks:
        if max_tasks > 0 and seen_tasks >= max_tasks:
            break
        seen_tasks += 1
        program = learn_program(
            train_pairs,
            max_depth=max_depth,
            beam_width=beam_width,
            lambda_complexity=lambda_complexity,
        )
        if program is None:
            print(f"[FAIL] {task_id}: no program")
            continue

        task_total = 0
        task_solved = 0
        debug_rows: List[dict] = []
        for test_in, test_out in test_pairs:
            if test_out is None:
                if require_test_output:
                    continue
                else:
                    print(f"[PRED] {task_id}: {program.describe()}")
                    print_grid(run_program(program, test_in))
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
        print(
            f"[TASK] {task_id} solved_cases={task_solved}/{task_total} program={program.describe()}"
        )
        if debug_dir:
            out_dir = Path(debug_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                "task_id": task_id,
                "program_steps": list(program.steps),
                "program_color_map": program.color_map,
                "task_solved_cases": task_solved,
                "task_total_cases": task_total,
                "tests": debug_rows,
            }
            with (out_dir / f"{task_id}.debug.json").open("w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)

    if total_cases == 0:
        print("No evaluable ARC test cases (missing test outputs or filtered out).")
        return
    print(
        f"\nARC dir case_accuracy={solved_cases}/{total_cases}={solved_cases/max(total_cases,1):.4f} "
        f"task_accuracy={solved_tasks}/{seen_tasks}={solved_tasks/max(seen_tasks,1):.4f}"
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ARC AGI MVP")
    p.add_argument("--mode", choices=["demo", "eval", "arcdir"], default="demo")
    p.add_argument("--max-depth", type=int, default=2)
    p.add_argument("--beam-width", type=int, default=20)
    p.add_argument("--lambda-complexity", type=float, default=0.05)
    p.add_argument("--arc-dir", type=str, default="")
    p.add_argument("--max-tasks", type=int, default=0, help="0 means all tasks")
    p.add_argument("--require-test-output", action="store_true")
    p.add_argument("--debug-dir", type=str, default="")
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
    if args.mode == "arcdir":
        if not args.arc_dir:
            print("Provide --arc-dir for arcdir mode.")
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
