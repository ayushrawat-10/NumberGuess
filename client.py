# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""NumGuess Environment Client."""

from typing import Dict

from openenv.core import EnvClient
from openenv.core.client_types import StepResult
from openenv.core.env_server.types import State

from .models import NumguessAction, NumguessObservation


class NumguessEnv(
    EnvClient[NumguessAction, NumguessObservation, State]
):
    """
    Client for the NumGuess Environment.

    This client maintains a persistent WebSocket connection to the environment server,
    enabling efficient multi-step interactions with lower latency.
    Each client instance has its own dedicated environment session on the server.

    Example:
        >>> # Connect to a running server
        >>> with NumguessEnv(base_url="http://localhost:8000") as client:
        ...     result = client.reset()
        ...     print(result.observation.feedback)  # "welcome"
        ...     print(f"Guess a number between {result.observation.min_number} and {result.observation.max_number}")
        ...
        ...     result = client.step(NumguessAction(guess=50))
        ...     print(result.observation.feedback)  # "too_high", "too_low", or "correct"

    Example with Docker:
        >>> client = NumguessEnv.from_docker_image("NumGuess-env:latest")
        >>> try:
        ...     result = client.reset()
        ...     result = client.step(NumguessAction(guess=50))
        ... finally:
        ...     client.close()
    """

    def _step_payload(self, action: NumguessAction) -> Dict:
        """
        Convert NumguessAction to JSON payload for step message.

        Args:
            action: NumguessAction instance with a guess.

        Returns:
            Dictionary representation suitable for JSON encoding.
        """
        return {
            "guess": action.guess,
        }

    def _parse_result(self, payload: Dict) -> StepResult[NumguessObservation]:
        """
        Parse server response into StepResult[NumguessObservation].

        Args:
            payload: JSON response data from server.

        Returns:
            StepResult with NumguessObservation.
        """
        obs_data = payload.get("observation", {})
        observation = NumguessObservation(
            feedback=obs_data.get("feedback", "welcome"),
            guess=obs_data.get("guess", 0),
            attempts_remaining=obs_data.get("attempts_remaining", 0),
            attempt_number=obs_data.get("attempt_number", 0),
            min_number=obs_data.get("min_number", 1),
            max_number=obs_data.get("max_number", 100),
            history=obs_data.get("history", []),
            done=payload.get("done", False),
            reward=payload.get("reward"),
            metadata=obs_data.get("metadata", {}),
        )

        return StepResult(
            observation=observation,
            reward=payload.get("reward"),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: Dict) -> State:
        """
        Parse server response into State object.

        Args:
            payload: JSON response from state request.

        Returns:
            State object with episode_id and step_count.
        """
        return State(
            episode_id=payload.get("episode_id"),
            step_count=payload.get("step_count", 0),
        )
