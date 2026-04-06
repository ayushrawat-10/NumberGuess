# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
NumGuess Environment Implementation.

A number guessing game RL environment where an agent must guess a secret
number within a configurable range. The agent receives directional feedback
(too high / too low / correct) and shaped rewards designed to encourage
efficient binary-search-like convergence.
"""

import random
from uuid import uuid4

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

try:
    from ..models import NumguessAction, NumguessObservation
except ImportError:
    from models import NumguessAction, NumguessObservation


class NumguessEnvironment(Environment):
    """
    A number guessing game environment.

    The server picks a random secret number in [min_number, max_number].
    Each step, the agent submits a guess. The environment returns whether
    the guess is too high, too low, or correct, along with a shaped reward.
    An episode ends when the agent guesses correctly or exhausts all attempts.

    Reward structure (capped at ±1.0):
        - Correct guess:         +1.0
        - Closer than previous:  +0.5 × improvement_ratio
        - Farther than previous: -0.5
        - Same distance:         -0.1
        - Out of range:          -1.0
        - Proximity bonus:       +0.5 × (1 - distance/range_size) on every valid guess

    Example:
        >>> env = NumguessEnvironment()
        >>> obs = env.reset()
        >>> print(obs.feedback)  # "welcome"
        >>>
        >>> obs = env.step(NumguessAction(guess=50))
        >>> print(obs.feedback)  # "too_high" or "too_low" or "correct"
    """

    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(
        self,
        min_number: int = 1,
        max_number: int = 100,
        max_attempts: int = 7,
    ):
        """
        Initialize the NumGuess environment.

        Args:
            min_number: Lower bound of the guessing range (inclusive).
            max_number: Upper bound of the guessing range (inclusive).
            max_attempts: Maximum number of guesses per episode.
        """
        self.min_number = min_number
        self.max_number = max_number
        self.max_attempts = max_attempts
        self._range_size = max_number - min_number

        # Episode state
        self._secret_number: int = 0
        self._attempts: int = 0
        self._previous_distance: int | None = None
        self._history: list[dict] = []
        self._done: bool = False
        self._state = State(episode_id=str(uuid4()), step_count=0)

    def reset(self) -> NumguessObservation:
        """
        Reset the environment — pick a new secret number and start a fresh episode.

        Returns:
            NumguessObservation with feedback="welcome" and range information.
        """
        self._secret_number = random.randint(self.min_number, self.max_number)
        self._attempts = 0
        self._previous_distance = None
        self._history = []
        self._done = False
        self._state = State(episode_id=str(uuid4()), step_count=0)

        return NumguessObservation(
            feedback="welcome",
            guess=0,
            attempts_remaining=self.max_attempts,
            attempt_number=0,
            min_number=self.min_number,
            max_number=self.max_number,
            history=[],
            done=False,
            reward=0.0,
        )

    def step(self, action: NumguessAction) -> NumguessObservation:  # type: ignore[override]
        """
        Execute a step — evaluate the agent's guess against the secret number.

        Args:
            action: NumguessAction containing the guess.

        Returns:
            NumguessObservation with feedback, reward, and done flag.
        """
        if self._done:
            # Episode already finished, return terminal observation
            return NumguessObservation(
                feedback="game_over",
                guess=action.guess,
                attempts_remaining=0,
                attempt_number=self._attempts,
                min_number=self.min_number,
                max_number=self.max_number,
                history=list(self._history),
                done=True,
                reward=0.0,
            )

        self._state.step_count += 1
        self._attempts += 1
        guess = action.guess

        # --- Out of range check ---
        if guess < self.min_number or guess > self.max_number:
            feedback = "out_of_range"
            reward = -1.0
            self._history.append({"attempt_number": self._attempts, "guess": guess, "feedback": feedback})

            done = self._attempts >= self.max_attempts
            self._done = done

            return NumguessObservation(
                feedback=feedback,
                guess=guess,
                attempts_remaining=self.max_attempts - self._attempts,
                attempt_number=self._attempts,
                min_number=self.min_number,
                max_number=self.max_number,
                history=list(self._history),
                done=done,
                reward=reward,
                metadata={
                    "secret_number": self._secret_number if done else "hidden",
                    "step": self._state.step_count,
                },
            )

        # --- Calculate distance and feedback ---
        distance = abs(guess - self._secret_number)


        if guess == self._secret_number:
            feedback = "correct"
            reward = 1.0
            done = True
        elif guess > self._secret_number and abs(guess-self._secret_number) <= self._range_size/10:
            feedback = "near_high"
            done = self._attempts >= self.max_attempts
            reward = self._compute_reward(distance)
        elif guess > self._secret_number:
            feedback = "too_high"
            done = self._attempts >= self.max_attempts
            reward = self._compute_reward(distance)
        elif guess < self._secret_number and abs(guess-self._secret_number) <= self._range_size/10:
            feedback = "near_low"
            done = self._attempts >= self.max_attempts
            reward = self._compute_reward(distance)
        else:
            feedback = "too_low"
            done = self._attempts >= self.max_attempts
            reward = self._compute_reward(distance)

        self._previous_distance = distance
        self._history.append({"attempt_number": self._attempts, "guess": guess, "feedback": feedback})
        self._done = done

        return NumguessObservation(
            feedback=feedback,
            guess=guess,
            attempts_remaining=self.max_attempts - self._attempts,
            attempt_number=self._attempts,
            min_number=self.min_number,
            max_number=self.max_number,
            history=list(self._history),
            done=done,
            reward=reward,
            metadata={
                "secret_number": self._secret_number if done else "hidden",
                "step": self._state.step_count,
            },
        )

    def _compute_reward(self, distance: int) -> float:
        """
        Compute shaped reward for a valid but incorrect guess.

        Components:
            1. Proximity bonus: 0.5 × (1 - distance/range_size)
            2. Improvement signal:
               - Closer than before: +0.5 × (improvement / previous_distance)
               - Farther than before: -0.5
               - Same distance: -0.1
               - First guess: 0.0 (no comparison available)

        Returns:
            Combined reward, clamped to [-1.0, 1.0].
        """
        # Proximity bonus — always positive, closer = higher
        if self._range_size > 0:
            proximity = 0.5 * (1.0 - distance / self._range_size)
        else:
            proximity = 0.5

        # Improvement signal — compare with previous guess
        if self._previous_distance is None:
            improvement = 0.0  # first guess, no comparison
        elif distance < self._previous_distance:
            # Got closer — reward proportional to how much closer
            improvement_ratio = (self._previous_distance - distance) / self._previous_distance
            improvement = 0.5 * improvement_ratio
        elif distance > self._previous_distance:
            # Got farther — flat penalty
            improvement = -0.5
        else:
            # Same distance — mild penalty
            improvement = -0.1

        reward = proximity + improvement
        return max(-1.0, min(1.0, reward))

    @property
    def state(self) -> State:
        """
        Get the current environment state.

        Returns:
            Current State with episode_id and step_count.
        """
        return self._state
