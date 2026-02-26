#!/usr/bin/env python3
"""MVP scaffold for Zork-like text environments.

Focus:
- Exploration with feedback loops.
- Compact world-state memory.
- Action scoring via UCB + textual reward shaping.
"""

from __future__ import annotations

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
    t: int = 0

    def __post_init__(self) -> None:
        self.rng = random.Random(self.rng_seed)
        for action in self.actions:
            self.stats[action] = ActionStats()

    def update_memory(self, observation: str) -> None:
        for token in tokenize(observation):
            self.seen_tokens[token] = self.seen_tokens.get(token, 0) + 1

    def choose_action(self) -> str:
        self.t += 1
        # Try each action at least once.
        for action, st in self.stats.items():
            if st.pulls == 0:
                return action

        best = None
        best_score = -1e18
        for action, st in self.stats.items():
            exploit = st.mean_reward
            explore = self.exploration_c * math.sqrt(math.log(self.t + 1) / st.pulls)
            novelty_bonus = 0.03 if self._action_mentions_unseen_token(action) else 0.0
            score = exploit + explore + novelty_bonus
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
        r = reward_from_feedback(feedback)
        st = self.stats[action]
        st.pulls += 1
        st.total_reward += r
        self.update_memory(feedback)
        return r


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


def demo_episode(max_steps: int = 25) -> None:
    env = ToyZorkEnv()
    agent = ZorkMVPAagent(actions=ACTION_SET)
    obs = env.reset()
    agent.update_memory(obs)
    print("Initial:", obs)
    total = 0.0
    for step in range(1, max_steps + 1):
        action = agent.choose_action()
        nxt, done = env.step(action)
        r = agent.learn(action, nxt)
        total += r
        print(f"step={step:02d} action={action!r} reward={r:+.1f} done={done} feedback={nxt}")
        if done:
            break
    print(f"\nTotal shaped reward: {total:+.2f}")
    print("Top actions by mean reward:")
    ranked = sorted(agent.stats.items(), key=lambda kv: kv[1].mean_reward, reverse=True)
    for action, st in ranked[:5]:
        print(f"- {action:12s} pulls={st.pulls:2d} mean={st.mean_reward:+.3f}")


if __name__ == "__main__":
    demo_episode()
