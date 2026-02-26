#!/usr/bin/env python3
"""Render ARC metrics history (JSONL) into a small HTML dashboard."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple


def load_history(path: str) -> List[dict]:
    p = Path(path)
    if not p.exists():
        return []
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def extract_series(rows: List[dict], split: str, key: str) -> Tuple[List[str], List[float]]:
    xs: List[str] = []
    ys: List[float] = []
    for r in rows:
        ts = r.get("timestamp_utc", "")
        rep = r.get("repeated", {}).get(split, {})
        if key in rep:
            xs.append(ts)
            ys.append(float(rep[key]))
    return xs, ys


def polyline_points(values: List[float], x0: float, y0: float, w: float, h: float) -> str:
    if not values:
        return ""
    n = len(values)
    points = []
    for i, v in enumerate(values):
        x = x0 + (w * i / max(n - 1, 1))
        y = y0 + (1.0 - max(0.0, min(1.0, v))) * h
        points.append(f"{x:.1f},{y:.1f}")
    return " ".join(points)


def latest_value(rows: List[dict], split: str, key: str) -> str:
    if not rows:
        return "N/A"
    rep = rows[-1].get("repeated", {}).get(split, {})
    if key not in rep:
        return "N/A"
    return f"{float(rep[key]):.4f}"


def build_html(rows: List[dict], title: str) -> str:
    series = {}
    for split in ("train", "val", "test"):
        _, case_vals = extract_series(rows, split, "case_rate_pooled")
        _, task_vals = extract_series(rows, split, "task_rate_pooled")
        series[(split, "case")] = case_vals
        series[(split, "task")] = task_vals

    width = 980
    height = 360
    pad = 55
    plot_w = width - 2 * pad
    plot_h = height - 2 * pad

    colors = {
        ("train", "case"): "#1f77b4",
        ("train", "task"): "#6baed6",
        ("val", "case"): "#2ca02c",
        ("val", "task"): "#74c476",
        ("test", "case"): "#d62728",
        ("test", "task"): "#fb6a4a",
    }

    lines = []
    for k, vals in series.items():
        pts = polyline_points(vals, pad, pad, plot_w, plot_h)
        if not pts:
            continue
        lines.append(
            f'<polyline fill="none" stroke="{colors[k]}" stroke-width="2.4" points="{pts}" />'
        )

    # Grid
    grid = []
    for i in range(6):
        y = pad + i * (plot_h / 5.0)
        v = 1.0 - i / 5.0
        grid.append(f'<line x1="{pad}" y1="{y:.1f}" x2="{pad+plot_w}" y2="{y:.1f}" stroke="#ddd" />')
        grid.append(
            f'<text x="{pad-10}" y="{y+4:.1f}" text-anchor="end" font-size="12" fill="#666">{v:.1f}</text>'
        )
    for i in range(6):
        x = pad + i * (plot_w / 5.0)
        grid.append(f'<line x1="{x:.1f}" y1="{pad}" x2="{x:.1f}" y2="{pad+plot_h}" stroke="#f0f0f0" />')

    latest_ts = rows[-1].get("timestamp_utc", "N/A") if rows else "N/A"
    try:
        latest_ts = datetime.fromisoformat(latest_ts.replace("Z", "+00:00")).strftime("%Y-%m-%d %H:%M UTC")
    except Exception:
        pass

    legend_rows = []
    for split in ("train", "val", "test"):
        c = latest_value(rows, split, "case_rate_pooled")
        t = latest_value(rows, split, "task_rate_pooled")
        legend_rows.append(
            f"<tr><td>{split}</td><td>{c}</td><td>{t}</td></tr>"
        )

    return f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>{title}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif; margin: 24px; color: #222; }}
    h1 {{ margin: 0 0 6px 0; }}
    .sub {{ color: #666; margin-bottom: 16px; }}
    table {{ border-collapse: collapse; margin-top: 12px; }}
    td, th {{ border: 1px solid #ddd; padding: 6px 10px; text-align: left; }}
    th {{ background: #fafafa; }}
    .legend {{ font-size: 13px; color: #555; margin-top: 8px; }}
    .swatch {{ display: inline-block; width: 14px; height: 3px; vertical-align: middle; margin-right: 6px; }}
  </style>
</head>
<body>
  <h1>{title}</h1>
  <div class="sub">Generated from history.jsonl | latest run: {latest_ts}</div>
  <svg width="{width}" height="{height}" viewBox="0 0 {width} {height}">
    {"".join(grid)}
    <rect x="{pad}" y="{pad}" width="{plot_w}" height="{plot_h}" fill="none" stroke="#bbb" />
    {"".join(lines)}
  </svg>
  <div class="legend">
    <div><span class="swatch" style="background:#1f77b4"></span>train case</div>
    <div><span class="swatch" style="background:#6baed6"></span>train task</div>
    <div><span class="swatch" style="background:#2ca02c"></span>val case</div>
    <div><span class="swatch" style="background:#74c476"></span>val task</div>
    <div><span class="swatch" style="background:#d62728"></span>test case</div>
    <div><span class="swatch" style="background:#fb6a4a"></span>test task</div>
  </div>
  <table>
    <thead><tr><th>Split</th><th>Latest Pooled Case</th><th>Latest Pooled Task</th></tr></thead>
    <tbody>
      {"".join(legend_rows)}
    </tbody>
  </table>
</body>
</html>
"""


def write_text_summary(rows: List[dict], path: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        p.write_text("No history rows found.\n", encoding="utf-8")
        return
    last = rows[-1]
    rep = last.get("repeated", {})
    lines = []
    lines.append(f"timestamp_utc: {last.get('timestamp_utc', 'N/A')}")
    for split in ("train", "val", "test"):
        r = rep.get(split, {})
        lines.append(
            f"{split}: case_pooled={r.get('case_rate_pooled', 'N/A')} "
            f"task_pooled={r.get('task_rate_pooled', 'N/A')}"
        )
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plot ARC metrics history from JSONL")
    p.add_argument("--history-jsonl", type=str, required=True)
    p.add_argument("--out-html", type=str, required=True)
    p.add_argument("--title", type=str, default="ARC Metrics Dashboard")
    p.add_argument("--out-text", type=str, default="")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_history(args.history_jsonl)
    html = build_html(rows, args.title)
    out = Path(args.out_html)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"wrote html: {args.out_html}")
    if args.out_text:
        write_text_summary(rows, args.out_text)
        print(f"wrote text: {args.out_text}")


if __name__ == "__main__":
    main()
