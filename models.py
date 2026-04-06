# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Data models for the NumGuess Environment.

The NumGuess environment is a number guessing game where an agent must
guess a secret number within a given range, receiving directional feedback
(too high / too low / correct) and shaped rewards.
"""

from typing import Dict, List

from openenv.core.env_server.types import Action, Observation
from pydantic import Field


class NumguessAction(Action):
    """Action for the NumGuess environment — the agent's guess."""

    guess: int = Field(..., description="The number the agent is guessing")


class NumguessObservation(Observation):
    """Observation from the NumGuess environment — feedback on the guess."""

    feedback: str = Field(
        default="welcome",
        description="Feedback on the guess: 'too_high', 'near_high', 'near_low', 'too_low', 'correct', 'out_of_range', or 'welcome'",
    )
    guess: int = Field(default=0, description="The guess that was made (0 on reset)")
    attempts_remaining: int = Field(
        default=7, description="Number of attempts remaining in this episode"
    )
    attempt_number: int = Field(
        default=0, description="Current attempt number (0 on reset)"
    )
    min_number: int = Field(default=1, description="Lower bound of the guessing range")
    max_number: int = Field(
        default=100, description="Upper bound of the guessing range"
    )
    history: List[Dict] = Field(
        default_factory=list,
        description="List of past guesses and feedback: [{'attempt_number': int, 'guess': int, 'feedback': str}, ...]",
    )
