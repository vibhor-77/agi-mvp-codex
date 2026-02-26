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
