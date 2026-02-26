# AGI MVP: Compositional Symbolic Predictor

## Quick Start

```bash
./setup.sh
source .venv/bin/activate
```

Optional Zork/Jericho dependencies:

```bash
./setup.sh --with-zork
source .venv/bin/activate
```

This MVP implements a small "abstraction + composability" learner:

- It builds candidate symbolic basis functions from primitives (`x`, `t`, constants, trig, polynomial, arithmetic composition).
- It fits coefficients for candidate models.
- It selects the best model with:
  - prediction error (validation MSE)
  - complexity penalty (`MSE + lambda * complexity`)
- It rolls the model forward to predict the next `N` tokens.

## 4 Pillars -> Architecture -> Results

The project is organized around these 4 pillars:

1. `Feedback loops`
2. `Approximability`
3. `Abstraction and composability`
4. `Exploration`

These pillars are implemented as a compounding loop:

- Better abstractions/compositions create better candidate programs or policies.
- Better approximations score and rank those candidates more reliably.
- Better exploration finds higher-value hypotheses/actions.
- Feedback from outcomes updates memory, scores, and future search bias.

How this maps to code:

- `Feedback loops`
  - `mvp_symbolic_predictor.py`: `--online-steps` expanding-window refit loop.
  - `zork_mvp_agent.py`: state/action stats, transition counts, goal-progress rewards, planning updates.
  - `arc_agi_mvp.py` + `arc_benchmark_runner.py`: train/test fit loop, debug artifacts, repeated split evaluation.
- `Approximability`
  - `mvp_symbolic_predictor.py`: ridge regression for coefficient fitting, MSE-based objective.
  - `arc_agi_mvp.py`: exact and soft color-map inference, hamming-loss scoring, complexity-regularized objective.
  - `arc_benchmark_runner.py`: pooled metrics + confidence intervals over repeated splits.
- `Abstraction and composability`
  - `mvp_symbolic_predictor.py`: compositional symbolic expression library and candidate model search.
  - `arc_agi_mvp.py`: compositional DSL + beam search over program steps (spatial/object/relational operators).
  - `zork_mvp_agent.py`: compositional policy terms (global reward, local reward, novelty, affordance, lookahead).
- `Exploration`
  - `zork_mvp_agent.py`: UCB-style exploration plus novelty bonuses and repeat penalties.
  - `arc_agi_mvp.py`: beam search with typed constraints and semantic dedup to explore more useful hypotheses.
  - `arc_benchmark_runner.py`: deterministic split sweeps (`--num-splits`) to explore robustness across partitions.

Why this architecture worked so far:

- ARC improved from early near-zero real-task solve rate to full solve on the current local set (`7/7` cases, `6/6` tasks) by iteratively expanding compositional operators, improving scoring, and using feedback/debug loops.
- Zork agent moved from toy exploration to state-aware, planning-guided action selection with automatic and interactive benchmark paths.
- The metrics pipeline (`summary json/csv`, `history jsonl`, `plot_metrics.py`) closes the loop so architecture changes are tied to measurable gains, not anecdotal demos.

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

- Action selection with state-aware exploration-exploitation (global + local UCB).
- Feedback shaping from textual responses.
- Transition novelty and repeat penalties.
- Goal progress rewards (key, unlock, enter new room).
- Toy Zork-like environment for local validation.

Run:

```bash
python3 zork_mvp_agent.py
```

Evaluate:

```bash
python3 zork_mvp_agent.py --mode eval --episodes 100 --max-steps 25
```

Interactive (for real text-game transcripts):

```bash
python3 zork_mvp_agent.py --mode interact --max-steps 200 --planning-depth 2
```

## 2) ARC AGI (abstraction + composability)

File: `arc_agi_mvp.py`

What it implements:

- Searches compositional programs with beam search:
  - spatial DSL (`id`, rotations, flips, shifts, crop/trim)
  - optional inferred color map
- Learns from train input/output pairs.
- Applies learned program to a test input.

Run:

```bash
python3 arc_agi_mvp.py
```

Evaluate toy suite:

```bash
python3 arc_agi_mvp.py --mode eval
```

Evaluate local ARC JSON directory:

```bash
python3 arc_agi_mvp.py --mode arcdir --arc-dir /path/to/arc/tasks --require-test-output
```

Or via adapter:

```bash
python3 arc_benchmark_runner.py --arc-dir /path/to/arc/tasks --require-test-output
```

Write per-task debug artifacts:

```bash
python3 arc_benchmark_runner.py --arc-dir /path/to/arc/tasks --debug-dir /path/to/debug
```

Split-aware evaluation (deterministic by task id hash):

```bash
python3 arc_benchmark_runner.py --mode split --arc-dir /path/to/arc/tasks --split-seed 7 --val-frac 0.15 --test-frac 0.15
```

Repeated split evaluation with confidence summaries:

```bash
python3 arc_benchmark_runner.py --mode split --arc-dir /path/to/arc/tasks --num-splits 5 --split-seed 7
```

Export repeated split metrics:

```bash
python3 arc_benchmark_runner.py --mode split --arc-dir /path/to/arc/tasks --num-splits 5 --summary-json /path/to/summary.json --summary-csv /path/to/summary.csv
```

Append compact run history (JSONL):

```bash
python3 arc_benchmark_runner.py --mode split --arc-dir /path/to/arc/tasks --num-splits 5 --history-jsonl /path/to/history.jsonl
```

Render history dashboard:

```bash
python3 plot_metrics.py --history-jsonl /path/to/history.jsonl --out-html /path/to/history_dashboard.html --out-text /path/to/history_latest.txt
```

Run auto episodes on a Jericho-compatible game file:

```bash
python3 zork_jericho_adapter.py --game-path /path/to/zork1.z5 --episodes 20 --max-steps 200
```

Current toy baseline:

- Zork toy solve rate: `1.000` over 100 episodes
- ARC toy suite solve rate: `3/3`

Current local ARC benchmark baseline (`data/arc/tasks` in this workspace):

- case accuracy: `7/7 = 1.0000`
- task accuracy: `6/6 = 1.0000`
