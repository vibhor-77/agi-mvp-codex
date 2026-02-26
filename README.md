# AGI MVP: Compositional Symbolic Predictor

This MVP implements a small "abstraction + composability" learner:

- It builds candidate symbolic basis functions from primitives (`x`, `t`, constants, trig, polynomial, arithmetic composition).
- It fits coefficients for candidate models.
- It selects the best model with:
  - prediction error (validation MSE)
  - complexity penalty (`MSE + lambda * complexity`)
- It rolls the model forward to predict the next `N` tokens.

## Run

```bash
python3 mvp_symbolic_predictor.py
```

Example:

```bash
python3 mvp_symbolic_predictor.py --source trigpoly --length 300 --horizon 20 --max-depth 2 --max-terms 3
```

Online expanding-window feedback loop:

```bash
python3 mvp_symbolic_predictor.py --source quadratic --online-steps 20
```

## Main flags

- `--source`: `quadratic | trigpoly | logistic`
- `--length`: stream length
- `--noise`: gaussian noise level
- `--horizon`: prediction horizon `N`
- `--max-depth`: expression composition depth
- `--max-expr`: max expressions in library
- `--top-features`: shortlist size before combinational search
- `--max-terms`: max basis terms in a candidate model
- `--lambda-complexity`: penalty weight
- `--online-steps`: if >0, refit repeatedly on expanding data and report next-token MSE

## Notes

- Current dynamics model is one-step autoregressive: `x_(t+1) = f(x_t, t)`.
- This is a strawman symbolic learner, not full theorem-level symbolic regression.

---

# Incremental Sub-Goals

## 1) Zork (text-world exploration)

File: `zork_mvp_agent.py`

What it implements:

- Action selection with exploration-exploitation (UCB).
- Feedback shaping from textual responses.
- Tiny memory over seen tokens.
- Toy Zork-like environment for local validation.

Run:

```bash
python3 zork_mvp_agent.py
```

## 2) ARC AGI (abstraction + composability)

File: `arc_agi_mvp.py`

What it implements:

- Searches compositional programs:
  - spatial transform (`id`, rotations, flips)
  - optional inferred color map
- Learns from train input/output pairs.
- Applies learned program to a test input.

Run:

```bash
python3 arc_agi_mvp.py
```
