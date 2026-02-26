#!/usr/bin/env python3
"""MVP scaffold for Zork-like text environments.

Focus:
- Exploration with feedback loops.
- Compact world-state memory.
- Action scoring via UCB + textual reward shaping.
"""

from __future__ import annotations

import argparse
import math
import random
import re
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple


ACTION_SET = [
    "look",
    "inventory",
    "north",
    "south",
    "east",
    "west",
    "open door",
    "take key",
    "unlock door",
    "examine room",
]

POSITIVE_HINTS = ("taken", "unlocked", "open", "score", "you see", "new room")
NEGATIVE_HINTS = ("can't", "cannot", "don't understand", "nothing happens", "blocked")


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z']+", text.lower())


def reward_from_feedback(text: str) -> float:
    s = text.lower()
    r = 0.0
    for token in POSITIVE_HINTS:
        if token in s:
            r += 1.0
    for token in NEGATIVE_HINTS:
        if token in s:
            r -= 1.0
    return r


@dataclass
class ActionStats:
    pulls: int = 0
    total_reward: float = 0.0

    @property
    def mean_reward(self) -> float:
        if self.pulls == 0:
            return 0.0
        return self.total_reward / self.pulls


@dataclass
class ZorkMVPAagent:
    actions: Sequence[str]
    exploration_c: float = 1.2
    rng_seed: int = 7
    seen_tokens: Dict[str, int] = field(default_factory=dict)
    stats: Dict[str, ActionStats] = field(default_factory=dict)
    state_action_stats: Dict[Tuple[str, str], ActionStats] = field(default_factory=dict)
    transition_counts: Dict[Tuple[str, str, str], int] = field(default_factory=dict)
    goal_flags: Dict[str, bool] = field(default_factory=dict)
    current_obs: str = ""
    t: int = 0
    planning_depth: int = 2

    def __post_init__(self) -> None:
        self.rng = random.Random(self.rng_seed)
        for action in self.actions:
            self.stats[action] = ActionStats()
        self.goal_flags = {"has_key": False, "door_unlocked": False, "entered_new_room": False}

    def update_memory(self, observation: str) -> None:
        self.current_obs = observation
        for token in tokenize(observation):
            self.seen_tokens[token] = self.seen_tokens.get(token, 0) + 1

    def choose_action(self) -> str:
        self.t += 1
        state_sig = self._state_signature(self.current_obs)
        # Try each action at least once.
        for action, st in self.stats.items():
            if st.pulls == 0:
                return action

        best = None
        best_score = -1e18
        for action, st in self.stats.items():
            local = self.state_action_stats.get((state_sig, action))
            local_mean = local.mean_reward if local is not None and local.pulls > 0 else 0.0
            exploit = 0.65 * st.mean_reward + 0.35 * local_mean
            explore_denom = local.pulls if local is not None and local.pulls > 0 else st.pulls
            explore = self.exploration_c * math.sqrt(math.log(self.t + 1) / max(explore_denom, 1))
            novelty_bonus = 0.03 if self._action_mentions_unseen_token(action) else 0.0
            transition_novelty = 0.25 / (1 + self._transition_repeats(state_sig, action))
            repeat_penalty = 0.15 * self._transition_repeats(state_sig, action)
            affordance_bonus = self._affordance_bonus(state_sig, action)
            plan_bonus = self._plan_value(state_sig, action, depth=self.planning_depth)
            score = (
                exploit
                + explore
                + novelty_bonus
                + transition_novelty
                + affordance_bonus
                + plan_bonus
                - repeat_penalty
            )
            if score > best_score:
                best_score = score
                best = action
        return best if best is not None else self.rng.choice(list(self.actions))

    def _action_mentions_unseen_token(self, action: str) -> bool:
        for tok in tokenize(action):
            if self.seen_tokens.get(tok, 0) == 0:
                return True
        return False

    def learn(self, action: str, feedback: str) -> float:
        prev_state = self._state_signature(self.current_obs)
        next_state = self._state_signature(feedback)
        r = reward_from_feedback(feedback) + self._goal_progress_reward(feedback)
        st = self.stats[action]
        st.pulls += 1
        st.total_reward += r
        key = (prev_state, action)
        local = self.state_action_stats.get(key)
        if local is None:
            local = ActionStats()
            self.state_action_stats[key] = local
        local.pulls += 1
        local.total_reward += r
        tr = (prev_state, action, next_state)
        self.transition_counts[tr] = self.transition_counts.get(tr, 0) + 1
        self.update_memory(feedback)
        return r

    def _state_signature(self, observation: str) -> str:
        s = observation.lower()
        has_key = "carrying: brass key" in s or "holding the brass key" in s or "already have the key" in s
        door_unlocked = "door is unlocked" in s or "you unlock the door" in s
        door_locked = "door is locked" in s or "locked door" in s
        seen_corridor = "corridor" in s
        return (
            f"key={int(has_key)}|unlocked={int(door_unlocked)}|locked={int(door_locked)}|"
            f"corridor={int(seen_corridor)}"
        )

    def _transition_repeats(self, state_sig: str, action: str) -> int:
        total = 0
        for (s, a, _), c in self.transition_counts.items():
            if s == state_sig and a == action:
                total += c
        return total

    def _goal_progress_reward(self, feedback: str) -> float:
        s = feedback.lower()
        reward = 0.0
        if not self.goal_flags["has_key"] and (
            "taken" in s or "carrying: brass key" in s or "holding the brass key" in s
        ):
            self.goal_flags["has_key"] = True
            reward += 2.0
        if not self.goal_flags["door_unlocked"] and ("you unlock the door" in s or "door is unlocked" in s):
            self.goal_flags["door_unlocked"] = True
            reward += 2.0
        if not self.goal_flags["entered_new_room"] and ("new room" in s or "score +1" in s):
            self.goal_flags["entered_new_room"] = True
            reward += 4.0
        return reward

    def _affordance_bonus(self, state_sig: str, action: str) -> float:
        score = 0.0
        has_key = "key=1" in state_sig
        unlocked = "unlocked=1" in state_sig
        corridor = "corridor=1" in state_sig
        if not has_key and action == "take key":
            score += 0.8
        if has_key and not unlocked and action == "unlock door":
            score += 1.0
        if unlocked and action == "open door":
            score += 0.7
        if corridor and action == "north":
            score += 1.5
        if action in ("south", "east", "west"):
            score -= 0.4
        return score

    def _estimate_transition_reward(self, state_sig: str, action: str) -> float:
        local = self.state_action_stats.get((state_sig, action))
        if local is not None and local.pulls > 0:
            return local.mean_reward
        global_st = self.stats[action]
        if global_st.pulls > 0:
            return 0.5 * global_st.mean_reward + 0.1
        return 0.2

    def _likely_next_state(self, state_sig: str, action: str) -> str:
        best_next = state_sig
        best_count = -1
        for (s, a, nxt), c in self.transition_counts.items():
            if s == state_sig and a == action and c > best_count:
                best_next = nxt
                best_count = c
        return best_next

    def _plan_value(self, state_sig: str, action: str, depth: int) -> float:
        immediate = self._estimate_transition_reward(state_sig, action)
        uncertainty_bonus = 0.2 / (1 + self._transition_repeats(state_sig, action))
        if depth <= 1:
            return 0.25 * immediate + uncertainty_bonus
        next_state = self._likely_next_state(state_sig, action)
        best_future = -1e9
        for nxt_action in self.actions:
            v = self._plan_value(next_state, nxt_action, depth - 1)
            if v > best_future:
                best_future = v
        if best_future < -1e8:
            best_future = 0.0
        return 0.25 * immediate + 0.55 * best_future + uncertainty_bonus


class ToyZorkEnv:
    """Small deterministic environment for local validation."""

    def __init__(self) -> None:
        self.has_key = False
        self.door_unlocked = False
        self.done = False

    def reset(self) -> str:
        self.has_key = False
        self.door_unlocked = False
        self.done = False
        return "You are in a dusty room. A locked door blocks the north exit. A brass key lies here."

    def step(self, action: str) -> Tuple[str, bool]:
        a = action.lower().strip()
        if self.done:
            return "Game over.", True

        if a == "look" or a == "examine room":
            return self._describe(), False
        if a == "inventory":
            if self.has_key:
                return "You are carrying: brass key.", False
            return "You are empty-handed.", False
        if a == "take key":
            if self.has_key:
                return "You already have the key.", False
            self.has_key = True
            return "Taken.", False
        if a == "unlock door":
            if not self.has_key:
                return "You can't unlock the door without a key.", False
            if self.door_unlocked:
                return "The door is already unlocked.", False
            self.door_unlocked = True
            return "You unlock the door.", False
        if a == "open door":
            if not self.door_unlocked:
                return "The door is locked.", False
            return "You open the door. You see a corridor to the north.", False
        if a == "north":
            if not self.door_unlocked:
                return "You are blocked by the locked door.", False
            self.done = True
            return "You enter a new room. Score +1.", True
        if a in ("south", "east", "west"):
            return "Nothing happens.", False
        return "I don't understand that command.", False

    def _describe(self) -> str:
        door_state = "unlocked" if self.door_unlocked else "locked"
        key_state = "You are holding the brass key." if self.has_key else "A brass key lies here."
        return f"You are in a dusty room. The north door is {door_state}. {key_state}"


def demo_episode(max_steps: int = 25, seed: int = 7) -> bool:
    env = ToyZorkEnv()
    agent = ZorkMVPAagent(actions=ACTION_SET, rng_seed=seed, planning_depth=2)
    obs = env.reset()
    agent.update_memory(obs)
    print("Initial:", obs)
    total = 0.0
    solved = False
    for step in range(1, max_steps + 1):
        action = agent.choose_action()
        nxt, done = env.step(action)
        r = agent.learn(action, nxt)
        total += r
        print(f"step={step:02d} action={action!r} reward={r:+.1f} done={done} feedback={nxt}")
        if done:
            solved = True
            break
    print(f"\nTotal shaped reward: {total:+.2f}")
    print("Top actions by mean reward:")
    ranked = sorted(agent.stats.items(), key=lambda kv: kv[1].mean_reward, reverse=True)
    for action, st in ranked[:5]:
        print(f"- {action:12s} pulls={st.pulls:2d} mean={st.mean_reward:+.3f}")
    return solved


def evaluate(episodes: int, max_steps: int, base_seed: int) -> None:
    solved = 0
    for i in range(episodes):
        env = ToyZorkEnv()
        agent = ZorkMVPAagent(actions=ACTION_SET, rng_seed=base_seed + i, planning_depth=2)
        obs = env.reset()
        agent.update_memory(obs)
        hit = False
        for step in range(max_steps):
            action = agent.choose_action()
            nxt, done = env.step(action)
            agent.learn(action, nxt)
            if done:
                hit = True
                break
        solved += int(hit)
    print(
        f"episodes={episodes} max_steps={max_steps} solved={solved} "
        f"solve_rate={solved / max(episodes, 1):.3f}"
    )


def interactive_loop(max_steps: int, seed: int, planning_depth: int) -> None:
    agent = ZorkMVPAagent(actions=ACTION_SET, rng_seed=seed, planning_depth=planning_depth)
    print("Paste initial game observation:")
    obs = input("> ").strip()
    agent.update_memory(obs)
    for step in range(1, max_steps + 1):
        action = agent.choose_action()
        print(f"[agent] step={step:02d} suggested_action={action}")
        print("Paste game feedback for that action (or 'quit'):")
        feedback = input("> ").strip()
        if feedback.lower() in ("quit", "exit"):
            break
        reward = agent.learn(action, feedback)
        print(f"[agent] shaped_reward={reward:+.2f}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Zork MVP agent")
    p.add_argument("--mode", choices=["demo", "eval", "interact"], default="demo")
    p.add_argument("--max-steps", type=int, default=25)
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--planning-depth", type=int, default=2)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.mode == "demo":
        demo_episode(max_steps=args.max_steps, seed=args.seed)
    elif args.mode == "eval":
        evaluate(episodes=args.episodes, max_steps=args.max_steps, base_seed=args.seed)
    else:
        interactive_loop(max_steps=args.max_steps, seed=args.seed, planning_depth=args.planning_depth)
