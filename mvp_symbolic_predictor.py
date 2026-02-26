#!/usr/bin/env python3
"""MVP: compositional symbolic predictor for 1D token streams.

Core idea:
- Build candidate basis expressions from composable primitive functions.
- Fit coefficients for each candidate model.
- Select by validation loss + complexity penalty.
- Predict future tokens recursively.
"""

from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass
from itertools import combinations
from typing import Callable, List, Sequence, Tuple


EPS = 1e-8
MAX_ABS = 1e6


def clamp(v: float, lo: float = -MAX_ABS, hi: float = MAX_ABS) -> float:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def safe_div(a: float, b: float) -> float:
    if abs(b) < EPS:
        return 0.0
    return clamp(a / b)


def safe_log(a: float) -> float:
    return clamp(math.log(abs(a) + EPS))


def safe_exp(a: float) -> float:
    return clamp(math.exp(max(min(a, 20.0), -20.0)))


@dataclass(frozen=True)
class Expr:
    name: str
    depth: int
    fn: Callable[[float, float], float]

    def eval(self, x: float, t: float) -> float:
        try:
            v = self.fn(x, t)
            if not math.isfinite(v):
                return 0.0
            return clamp(v)
        except (OverflowError, ValueError, ZeroDivisionError):
            return 0.0


@dataclass
class CandidateModel:
    feature_names: Tuple[str, ...]
    coeffs: List[float]
    mse_train: float
    mse_val: float
    objective: float

    @property
    def complexity(self) -> int:
        return len(self.feature_names) + len(self.coeffs)


def solve_linear_system(a: List[List[float]], b: List[float]) -> List[float]:
    """Gauss-Jordan elimination with partial pivoting."""
    n = len(a)
    aug = [row[:] + [b[i]] for i, row in enumerate(a)]

    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot_row][col]) < EPS:
            aug[pivot_row][col] = EPS
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]

        pivot = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= pivot

        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if abs(factor) < EPS:
                continue
            for j in range(col, n + 1):
                aug[r][j] -= factor * aug[col][j]

    return [aug[i][n] for i in range(n)]


def fit_ridge_coeffs(
    xs: List[List[float]], y: List[float], ridge_alpha: float = 1e-6
) -> List[float]:
    """Solve (X^T X + alpha I)c = X^T y."""
    if not xs or not xs[0]:
        return []
    n = len(xs)
    p = len(xs[0])
    xtx = [[0.0 for _ in range(p)] for _ in range(p)]
    xty = [0.0 for _ in range(p)]

    for i in range(n):
        row = xs[i]
        yi = y[i]
        for j in range(p):
            xj = row[j]
            xty[j] += xj * yi
            for k in range(j, p):
                xtx[j][k] += xj * row[k]

    for j in range(p):
        for k in range(j):
            xtx[j][k] = xtx[k][j]
        xtx[j][j] += ridge_alpha

    return solve_linear_system(xtx, xty)


def predict_matrix(xs: List[List[float]], coeffs: Sequence[float]) -> List[float]:
    out = []
    for row in xs:
        s = 0.0
        for j, c in enumerate(coeffs):
            s += c * row[j]
        out.append(s)
    return out


def mse(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    n = len(y_true)
    if n == 0:
        return float("inf")
    s = 0.0
    for a, b in zip(y_true, y_pred):
        d = a - b
        s += d * d
    return s / n


def generate_stream(kind: str, length: int, noise: float, seed: int) -> List[float]:
    rng = random.Random(seed)
    xs: List[float] = []

    if kind == "quadratic":
        x = 0.25
        for t in range(length):
            x = 0.15 + 0.82 * x - 0.18 * x * x + 0.04 * math.sin(0.05 * t)
            x += rng.gauss(0.0, noise)
            x = clamp(x, -4.0, 4.0)
            xs.append(x)
    elif kind == "trigpoly":
        x = 0.4
        for t in range(length):
            x = 0.1 + 0.70 * x - 0.12 * x * x + 0.28 * math.sin(0.08 * t) + 0.05 * math.cos(1.7 * x)
            x += rng.gauss(0.0, noise)
            x = clamp(x, -4.0, 4.0)
            xs.append(x)
    elif kind == "logistic":
        x = 0.314
        r = 3.85
        for _ in range(length):
            x = r * x * (1.0 - x)
            x += rng.gauss(0.0, noise)
            x = clamp(x, -4.0, 4.0)
            xs.append(x)
    else:
        raise ValueError(f"Unknown stream kind: {kind}")

    return xs


def build_expression_library(max_depth: int, max_expr: int) -> List[Expr]:
    exprs_by_depth: List[List[Expr]] = [[] for _ in range(max_depth + 1)]
    seen = set()

    base = [
        Expr("x", 0, lambda x, t: x),
        Expr("t", 0, lambda x, t: t),
        Expr("1", 0, lambda x, t: 1.0),
    ]
    exprs_by_depth[0] = base[:]
    for e in base:
        seen.add(e.name)

    unary_ops = [
        ("sin", lambda v: math.sin(v)),
        ("cos", lambda v: math.cos(v)),
        ("exp", safe_exp),
        ("log", safe_log),
        ("sq", lambda v: clamp(v * v)),
    ]
    binary_ops = [
        ("+", lambda a, b: clamp(a + b)),
        ("-", lambda a, b: clamp(a - b)),
        ("*", lambda a, b: clamp(a * b)),
        ("/", safe_div),
    ]

    all_exprs = base[:]

    for d in range(1, max_depth + 1):
        level: List[Expr] = []

        for prev_d in range(d):
            for a in exprs_by_depth[prev_d]:
                for op_name, op in unary_ops:
                    nm = f"{op_name}({a.name})"
                    if nm in seen:
                        continue
                    seen.add(nm)
                    level.append(
                        Expr(
                            nm,
                            d,
                            lambda x, t, aa=a, oop=op: oop(aa.eval(x, t)),
                        )
                    )
                    if len(all_exprs) + len(level) >= max_expr:
                        break
                if len(all_exprs) + len(level) >= max_expr:
                    break
            if len(all_exprs) + len(level) >= max_expr:
                break

        if len(all_exprs) + len(level) < max_expr:
            for d1 in range(d):
                d2 = d - 1 - d1
                for a in exprs_by_depth[d1]:
                    for b in exprs_by_depth[d2]:
                        if a.name > b.name:
                            continue
                        for op_name, op in binary_ops:
                            nm = f"({a.name}{op_name}{b.name})"
                            if nm in seen:
                                continue
                            seen.add(nm)
                            level.append(
                                Expr(
                                    nm,
                                    d,
                                    lambda x, t, aa=a, bb=b, oop=op: oop(aa.eval(x, t), bb.eval(x, t)),
                                )
                            )
                            if len(all_exprs) + len(level) >= max_expr:
                                break
                        if len(all_exprs) + len(level) >= max_expr:
                            break
                    if len(all_exprs) + len(level) >= max_expr:
                        break
                if len(all_exprs) + len(level) >= max_expr:
                    break

        exprs_by_depth[d] = level
        all_exprs.extend(level)
        if len(all_exprs) >= max_expr:
            break

    return all_exprs[:max_expr]


def build_dataset(
    seq: Sequence[float], exprs: Sequence[Expr], start: int, end: int
) -> Tuple[List[List[float]], List[float]]:
    """Build rows for t in [start, end), target is seq[t+1]."""
    x_rows: List[List[float]] = []
    y: List[float] = []
    for t in range(start, end):
        xt = seq[t]
        feats = [e.eval(xt, float(t)) for e in exprs]
        x_rows.append(feats)
        y.append(seq[t + 1])
    return x_rows, y


def build_subset_matrix(matrix: Sequence[Sequence[float]], idxs: Sequence[int]) -> List[List[float]]:
    out = []
    for row in matrix:
        sub = [1.0]
        for i in idxs:
            sub.append(row[i])
        out.append(sub)
    return out


def correlation_score(x: Sequence[float], y: Sequence[float]) -> float:
    n = len(x)
    if n == 0:
        return 0.0
    mx = sum(x) / n
    my = sum(y) / n
    num = 0.0
    dx = 0.0
    dy = 0.0
    for a, b in zip(x, y):
        da = a - mx
        db = b - my
        num += da * db
        dx += da * da
        dy += db * db
    den = math.sqrt(dx * dy) + EPS
    return abs(num / den)


def train_symbolic_model(
    seq: Sequence[float],
    horizon: int,
    max_depth: int,
    max_expr: int,
    top_features: int,
    max_terms: int,
    lambda_complexity: float,
    ridge_alpha: float,
) -> Tuple[CandidateModel, List[Expr], dict]:
    if len(seq) < 30:
        raise ValueError("Need at least 30 points for train/val/test split.")

    exprs = build_expression_library(max_depth=max_depth, max_expr=max_expr)

    n = len(seq)
    n_train = int(0.6 * n)
    n_val = int(0.2 * n)
    train_start = 0
    train_end = n_train - 1
    val_start = n_train
    val_end = n_train + n_val - 1
    test_start = n_train + n_val
    test_end = n - 1

    x_train_all, y_train = build_dataset(seq, exprs, train_start, train_end)
    x_val_all, y_val = build_dataset(seq, exprs, val_start, val_end)

    corr = []
    for i, e in enumerate(exprs):
        col = [row[i] for row in x_train_all]
        corr.append((correlation_score(col, y_train), i, e.name))
    corr.sort(reverse=True, key=lambda z: z[0])
    selected_idxs = [i for _, i, _ in corr[:top_features]]

    best: CandidateModel | None = None
    for k in range(1, max_terms + 1):
        for combo in combinations(selected_idxs, k):
            x_train = build_subset_matrix(x_train_all, combo)
            x_val = build_subset_matrix(x_val_all, combo)
            coeffs = fit_ridge_coeffs(x_train, y_train, ridge_alpha=ridge_alpha)
            train_pred = predict_matrix(x_train, coeffs)
            val_pred = predict_matrix(x_val, coeffs)
            tr_mse = mse(y_train, train_pred)
            va_mse = mse(y_val, val_pred)
            complexity = (k + 1) + k
            objective = va_mse + lambda_complexity * complexity
            cand = CandidateModel(
                feature_names=tuple(exprs[i].name for i in combo),
                coeffs=coeffs,
                mse_train=tr_mse,
                mse_val=va_mse,
                objective=objective,
            )
            if best is None or cand.objective < best.objective:
                best = cand

    if best is None:
        raise RuntimeError("No candidate model produced.")

    info = {
        "split": {
            "train_range": (train_start, train_end),
            "val_range": (val_start, val_end),
            "test_range": (test_start, test_end),
        },
        "selected_feature_pool": [exprs[i].name for i in selected_idxs],
        "horizon": horizon,
        "test_start": test_start,
    }
    return best, exprs, info


def predict_one_step(x_t: float, t: int, model: CandidateModel, expr_lookup: dict) -> float:
    y = model.coeffs[0]  # intercept
    for j, nm in enumerate(model.feature_names):
        y += model.coeffs[j + 1] * expr_lookup[nm].eval(x_t, float(t))
    return clamp(y)


def rollout_predictions(
    seq: Sequence[float], model: CandidateModel, exprs: Sequence[Expr], start_t: int, horizon: int
) -> Tuple[List[float], List[float]]:
    expr_lookup = {e.name: e for e in exprs}

    preds: List[float] = []
    actual: List[float] = []
    x_curr = seq[start_t]

    for step in range(horizon):
        t = start_t + step
        yhat = predict_one_step(x_curr, t, model, expr_lookup)
        preds.append(yhat)
        actual_idx = t + 1
        if actual_idx < len(seq):
            actual_val = seq[actual_idx]
            actual.append(actual_val)
            x_curr = actual_val
        else:
            x_curr = yhat

    return preds, actual


def model_equation(model: CandidateModel) -> str:
    terms = [f"{model.coeffs[0]:+.6f}"]
    for i, name in enumerate(model.feature_names):
        terms.append(f"{model.coeffs[i + 1]:+.6f}*{name}")
    return "x_(t+1) = " + " ".join(terms)


def online_feedback_loop(seq: Sequence[float], args: argparse.Namespace) -> Tuple[float, CandidateModel | None]:
    if args.online_steps <= 0:
        return float("nan"), None

    start_t = max(35, int(0.3 * len(seq)))
    end_t = min(len(seq) - 2, start_t + args.online_steps - 1)
    if end_t < start_t:
        return float("nan"), None

    errors = []
    last_model: CandidateModel | None = None
    for t in range(start_t, end_t + 1):
        window = seq[: t + 1]
        model, exprs, _ = train_symbolic_model(
            seq=window,
            horizon=1,
            max_depth=args.max_depth,
            max_expr=args.max_expr,
            top_features=args.top_features,
            max_terms=args.max_terms,
            lambda_complexity=args.lambda_complexity,
            ridge_alpha=args.ridge_alpha,
        )
        expr_lookup = {e.name: e for e in exprs}
        pred = predict_one_step(seq[t], t, model, expr_lookup)
        nxt = seq[t + 1]
        errors.append((nxt - pred) ** 2)
        last_model = model

    return sum(errors) / max(len(errors), 1), last_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compositional symbolic predictor MVP")
    p.add_argument("--source", choices=["quadratic", "trigpoly", "logistic"], default="quadratic")
    p.add_argument("--length", type=int, default=240)
    p.add_argument("--noise", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--horizon", type=int, default=12)
    p.add_argument("--max-depth", type=int, default=2)
    p.add_argument("--max-expr", type=int, default=80)
    p.add_argument("--top-features", type=int, default=12)
    p.add_argument("--max-terms", type=int, default=3)
    p.add_argument("--lambda-complexity", type=float, default=0.002)
    p.add_argument("--ridge-alpha", type=float, default=1e-6)
    p.add_argument(
        "--online-steps",
        type=int,
        default=0,
        help="If >0, run expanding-window online refit/predict loop for this many steps.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seq = generate_stream(kind=args.source, length=args.length, noise=args.noise, seed=args.seed)
    model, exprs, info = train_symbolic_model(
        seq=seq,
        horizon=args.horizon,
        max_depth=args.max_depth,
        max_expr=args.max_expr,
        top_features=args.top_features,
        max_terms=args.max_terms,
        lambda_complexity=args.lambda_complexity,
        ridge_alpha=args.ridge_alpha,
    )

    test_start = info["test_start"]
    preds, actual = rollout_predictions(
        seq=seq,
        model=model,
        exprs=exprs,
        start_t=test_start,
        horizon=args.horizon,
    )

    actual_mse = mse(actual, preds[: len(actual)]) if actual else float("nan")
    print("=== Symbolic Predictor MVP ===")
    print(f"source={args.source} length={args.length} noise={args.noise} seed={args.seed}")
    print(f"library_size={len(exprs)} top_feature_pool={len(info['selected_feature_pool'])}")
    print(f"split={info['split']}")
    print("")
    print("Selected model:")
    print(model_equation(model))
    print(
        f"train_mse={model.mse_train:.8f} val_mse={model.mse_val:.8f} "
        f"objective={model.objective:.8f} complexity={model.complexity}"
    )
    print("")
    print(f"Rollout horizon={args.horizon} from t={test_start}:")
    for i, yhat in enumerate(preds):
        if i < len(actual):
            print(f"step={i+1:02d} pred={yhat:+.6f} actual={actual[i]:+.6f} delta={actual[i]-yhat:+.6f}")
        else:
            print(f"step={i+1:02d} pred={yhat:+.6f} actual=N/A")
    if actual:
        print(f"\nrollout_mse={actual_mse:.8f}")

    if args.online_steps > 0:
        online_mse, last_model = online_feedback_loop(seq, args)
        print("")
        print(f"online_loop_steps={args.online_steps} online_next_token_mse={online_mse:.8f}")
        if last_model is not None:
            print("last_online_model:")
            print(model_equation(last_model))


if __name__ == "__main__":
    main()
