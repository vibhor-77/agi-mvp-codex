#!/usr/bin/env python3
"""Adapter: run ZorkMVPAagent on real Jericho/Frotz games."""

from __future__ import annotations

import argparse
from typing import Any, Tuple

from zork_mvp_agent import ACTION_SET, ZorkMVPAagent


def unpack_reset(x: Any) -> str:
    if isinstance(x, tuple):
        return str(x[0])
    return str(x)


def unpack_step(x: Any) -> Tuple[str, bool]:
    if isinstance(x, tuple):
        # Common forms:
        # (obs, reward, done, info)
        # (obs, score, done)
        obs = str(x[0]) if len(x) > 0 else ""
        done = bool(x[2]) if len(x) > 2 else False
        return obs, done
    return str(x), False


def run_episode(env: Any, max_steps: int, seed: int, planning_depth: int, verbose: bool) -> bool:
    agent = ZorkMVPAagent(actions=ACTION_SET, rng_seed=seed, planning_depth=planning_depth)
    obs = unpack_reset(env.reset())
    agent.update_memory(obs)
    if verbose:
        print("Initial:", obs)

    for step in range(1, max_steps + 1):
        action = agent.choose_action()
        obs_raw = env.step(action)
        obs, done = unpack_step(obs_raw)
        reward = agent.learn(action, obs)
        if verbose:
            print(f"step={step:03d} action={action!r} shaped_reward={reward:+.2f} done={done}")
            print(f"feedback={obs}")
        if done:
            return True
    return False


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Zork/Jericho adapter")
    p.add_argument("--game-path", type=str, required=True, help="Path to .z5/.z3 game file (e.g. zork1.z5)")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--planning-depth", type=int, default=2)
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    try:
        from jericho import FrotzEnv  # type: ignore
    except ImportError:
        print("Jericho is not installed.")
        print("Run: ./setup.sh --with-zork")
        print("If install fails, use transcript mode: python3 zork_mvp_agent.py --mode interact")
        return

    solved = 0
    env = FrotzEnv(args.game_path)
    for i in range(args.episodes):
        hit = run_episode(
            env=env,
            max_steps=args.max_steps,
            seed=args.seed + i,
            planning_depth=args.planning_depth,
            verbose=args.verbose,
        )
        solved += int(hit)
        if args.verbose:
            print(f"[episode {i+1}] solved={hit}")
    print(
        f"episodes={args.episodes} solved={solved} "
        f"solve_rate={solved / max(args.episodes, 1):.3f}"
    )


if __name__ == "__main__":
    main()
