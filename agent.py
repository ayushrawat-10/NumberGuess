# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Agents for the NumGuess Environment.

This file contains different agent strategies that play the number guessing game.
Run this script to see how different strategies compare — it demonstrates
that the environment's reward shaping correctly rewards smarter play.

Usage:
    uv run python agent.py
"""

import random

from models import NumguessAction, NumguessObservation
from server.NumGuess_environment import NumguessEnvironment


# =============================================================================
# Agent 1: Random Agent (dumb baseline)
# =============================================================================

class RandomAgent:
    """
    Guesses a random number each time. No strategy at all.
    This is the worst possible agent — it ignores all feedback.
    """

    def __init__(self):
        self.low = 1
        self.high = 100

    def reset(self, observation: NumguessObservation):
        self.low = observation.min_number
        self.high = observation.max_number

    def act(self, observation: NumguessObservation) -> NumguessAction:
        # Completely random — ignores feedback
        guess = random.randint(self.low, self.high)
        return NumguessAction(guess=guess)


# =============================================================================
# Agent 2: Binary Search Agent (optimal strategy)
# =============================================================================

class BinarySearchAgent:
    """
    Uses binary search — always guesses the midpoint of the remaining range.
    This is mathematically optimal: can find any number in [1, 100]
    within ceil(log2(100)) = 7 attempts.
    """

    def __init__(self):
        self.low = 1
        self.high = 100

    def reset(self, observation: NumguessObservation):
        self.low = observation.min_number
        self.high = observation.max_number

    def act(self, observation: NumguessObservation) -> NumguessAction:
        # Narrow the range based on feedback
        if observation.feedback in ("too_high", "near_high"):
            self.high = observation.guess - 1
        elif observation.feedback in ("too_low", "near_low"):
            self.low = observation.guess + 1

        # Always guess the middle of the remaining range
        guess = (self.low + self.high) // 2
        return NumguessAction(guess=guess)


# =============================================================================
# Agent 3: Feedback-Aware Agent (uses "near" hints)
# =============================================================================

class SmartAgent:
    """
    Like binary search, but takes advantage of near_high/near_low feedback.
    When the feedback says "near", it takes smaller steps instead of
    jumping to the midpoint — this can find the answer faster.
    """

    def __init__(self):
        self.low = 1
        self.high = 100

    def reset(self, observation: NumguessObservation):
        self.low = observation.min_number
        self.high = observation.max_number

    def act(self, observation: NumguessObservation) -> NumguessAction:
        if observation.feedback == "near_high":
            # We're close but too high — search just below the last guess
            self.high = observation.guess - 1
            # Take a small step down instead of jumping to midpoint
            guess = observation.guess - max(1, (self.high - self.low) // 4)
            guess = max(self.low, guess)
        elif observation.feedback == "near_low":
            # We're close but too low — search just above the last guess
            self.low = observation.guess + 1
            # Take a small step up instead of jumping to midpoint
            guess = observation.guess + max(1, (self.high - self.low) // 4)
            guess = min(self.high, guess)
        elif observation.feedback in ("too_high",):
            self.high = observation.guess - 1
            guess = (self.low + self.high) // 2
        elif observation.feedback in ("too_low",):
            self.low = observation.guess + 1
            guess = (self.low + self.high) // 2
        else:
            # First guess — start with binary search
            guess = (self.low + self.high) // 2

        return NumguessAction(guess=guess)


# =============================================================================
# Run all agents and compare results
# =============================================================================

def run_agent(agent, env, num_episodes=50):
    """
    Run an agent for multiple episodes and collect stats.

    Returns:
        dict with win_rate, avg_attempts, avg_reward
    """
    wins = 0
    total_attempts = 0
    total_reward = 0.0

    for _ in range(num_episodes):
        obs = env.reset()
        agent.reset(obs)
        episode_reward = 0.0

        while not obs.done:
            action = agent.act(obs)
            obs = env.step(action)
            episode_reward += obs.reward

        if obs.feedback == "correct":
            wins += 1
        total_attempts += obs.attempt_number
        total_reward += episode_reward

    return {
        "win_rate": wins / num_episodes,
        "avg_attempts": total_attempts / num_episodes,
        "avg_reward": total_reward / num_episodes,
    }


def print_results(name, stats):
    """Pretty-print agent results."""
    status = "[*]" if stats["win_rate"] > 0.9 else "[ ]"
    print(f"  {status} {name:20s} | "
          f"Win Rate: {stats['win_rate']:5.1%} | "
          f"Avg Attempts: {stats['avg_attempts']:4.1f} | "
          f"Avg Reward: {stats['avg_reward']:+6.2f}")


if __name__ == "__main__":
    NUM_EPISODES = 100

    env = NumguessEnvironment()

    print(f"\n{'='*70}")
    print(f"  NumGuess Agent Comparison — {NUM_EPISODES} episodes each")
    print(f"  Range: [1, 100] | Max Attempts: 7")
    print(f"{'='*70}\n")

    # --- Run each agent ---
    agents = [
        ("Random Agent", RandomAgent()),
        ("Binary Search Agent", BinarySearchAgent()),
        ("Smart Agent", SmartAgent()),
    ]

    for name, agent in agents:
        stats = run_agent(agent, env, NUM_EPISODES)
        print_results(name, stats)

    print(f"\n{'='*70}")
    print("  Random agent should score worst (low win rate, negative reward).")
    print("  Binary search should win ~100% (always finds in <=7 attempts).")
    print("  Smart agent should win ~100% with fewer attempts on average.")
    print(f"{'='*70}\n")

    # --- Show a detailed single episode with Binary Search ---
    print("  --- Detailed Episode (Binary Search Agent):")
    print(f"  {'-'*60}")

    agent = BinarySearchAgent()
    obs = env.reset()
    agent.reset(obs)

    print(f"  [?] Secret number is hidden. Range: [{obs.min_number}, {obs.max_number}]")
    print()

    step = 0
    while not obs.done:
        action = agent.act(obs)
        obs = env.step(action)
        step += 1

        icon = {"correct": "[OK]", "too_high": "[vv]", "too_low": "[^^]",
                "near_high": "[v]", "near_low": "[^]", "out_of_range": "[!!]"}.get(obs.feedback, "[?]")

        print(f"  Step {step}: Guessed {action.guess:3d} -> {icon} {obs.feedback:10s} "
              f"(reward: {obs.reward:+.3f}, remaining: {obs.attempts_remaining})")

    secret = obs.metadata.get("secret_number", "?")
    if obs.feedback == "correct":
        print(f"\n  >>> Found it! Secret was {secret}, solved in {obs.attempt_number} attempts!")
    else:
        print(f"\n  >>> Failed! Secret was {secret}")
