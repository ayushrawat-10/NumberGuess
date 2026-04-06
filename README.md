---
title: NumGuess Environment Server
emoji: 🎯
colorFrom: yellow
colorTo: purple
sdk: docker
pinned: false
app_port: 8000
base_path: /web
tags:
  - openenv
---

# NumGuess — Number Guessing RL Environment

A reinforcement learning environment where an agent must guess a secret number
within a given range. The agent receives directional feedback ("too high" / "too low" / "correct")
and shaped rewards designed to encourage efficient convergence.

**Built with [OpenEnv](https://github.com/meta-pytorch/OpenEnv)** for the
[Meta PyTorch Hackathon](https://www.scaler.com/school-of-technology/meta-pytorch-hackathon/).

## Quick Start

The simplest way to use the NumGuess environment is through the `NumguessEnv` class:

```python
from NumGuess import NumguessAction, NumguessEnv

try:
    # Create environment from Docker image
    env = NumguessEnv.from_docker_image("NumGuess-env:latest")

    # Reset — the server picks a secret number
    result = env.reset()
    print(f"Guess a number between {result.observation.min_number} and {result.observation.max_number}")
    print(f"You have {result.observation.attempts_remaining} attempts")

    # Play a round using binary search
    low, high = result.observation.min_number, result.observation.max_number

    while not result.done:
        guess = (low + high) // 2
        result = env.step(NumguessAction(guess=guess))

        print(f"Guess: {guess} → {result.observation.feedback} (reward: {result.reward:.2f})")

        if result.observation.feedback == "too_high":
            high = guess - 1
        elif result.observation.feedback == "too_low":
            low = guess + 1

    if result.observation.feedback == "correct":
        print(f"🎉 Correct in {result.observation.attempt_number} attempts!")
    else:
        print(f"💥 Out of attempts! Secret was: {result.observation.metadata.get('secret_number')}")

finally:
    env.close()
```

The `NumguessEnv.from_docker_image()` method handles:
- Starting the Docker container
- Waiting for the server to be ready
- Connecting to the environment
- Container cleanup when you call `close()`

## Building the Docker Image

Before using the environment, build the Docker image:

```bash
docker build -t NumGuess-env:latest -f Dockerfile .
```

## Deploying to Hugging Face Spaces

Deploy your environment to Hugging Face Spaces:

```bash
# From the environment directory (where openenv.yaml is located)
openenv push

# Or specify options
openenv push --namespace my-org --private
```

### Options

- `--directory`, `-d`: Directory containing the OpenEnv environment (defaults to current directory)
- `--repo-id`, `-r`: Repository ID in format 'username/repo-name'
- `--base-image`, `-b`: Base Docker image to use
- `--private`: Deploy the space as private (default: public)

After deployment, your space includes:
- **Web Interface** at `/web` — Interactive UI for playing the game
- **API Documentation** at `/docs` — Full OpenAPI/Swagger interface
- **Health Check** at `/health` — Container health monitoring
- **WebSocket** at `/ws` — Persistent session endpoint

## Environment Details

### Game Rules

1. The server picks a **secret number** in `[1, 100]` (configurable)
2. The agent has **7 attempts** to guess correctly
3. Each guess receives feedback: `too_high`, `too_low`, or `correct`
4. The episode ends when the agent guesses correctly or runs out of attempts

### Action

**NumguessAction**: The agent's guess
- `guess` (int) — The number the agent is guessing

### Observation

**NumguessObservation**: Feedback and game state
- `feedback` (str) — `"too_high"`, `"too_low"`, `"correct"`, `"out_of_range"`, or `"welcome"`
- `guess` (int) — The guess that was made (0 on reset)
- `attempts_remaining` (int) — How many attempts are left
- `attempt_number` (int) — Current attempt number (0 on reset)
- `min_number` (int) — Lower bound of the range
- `max_number` (int) — Upper bound of the range
- `history` (list) — All past guesses: `[{"guess": 50, "feedback": "too_high"}, ...]`

### Reward Structure

| Outcome | Reward | Rationale |
|---|---|---|
| Correct guess | `+1.0` | Maximum positive signal |
| Closer than previous guess | `+0.5 × improvement_ratio` | Encourage convergence |
| Farther than previous guess | `-0.5` | Discourage divergence |
| Same distance as previous | `-0.1` | Mild penalty for no progress |
| Out of range guess | `-1.0` | Maximum penalty for invalid moves |
| Timeout (max attempts) | `0.0` (episode ends) | Neutral |

**Proximity bonus**: `0.5 × (1 - distance/range_size)` added on every valid guess.

### Configuration

| Parameter | Default | Description |
|---|---|---|
| `min_number` | 1 | Lower bound |
| `max_number` | 100 | Upper bound |
| `max_attempts` | 7 | Max guesses per episode |

## Advanced Usage

### Connecting to an Existing Server

```python
from NumGuess import NumguessAction, NumguessEnv

env = NumguessEnv(base_url="<ENV_HTTP_URL_HERE>")
result = env.reset()
result = env.step(NumguessAction(guess=50))
```

### Using the Context Manager

```python
from NumGuess import NumguessAction, NumguessEnv

with NumguessEnv(base_url="http://localhost:8000") as env:
    result = env.reset()
    print(f"Range: [{result.observation.min_number}, {result.observation.max_number}]")

    for guess in [50, 25, 37, 31, 28, 30, 29]:
        result = env.step(NumguessAction(guess=guess))
        print(f"Guess {guess}: {result.observation.feedback} (reward: {result.reward:.2f})")
        if result.done:
            break
```

### Concurrent WebSocket Sessions

The server supports multiple concurrent sessions:

```python
from NumGuess import NumguessAction, NumguessEnv
from concurrent.futures import ThreadPoolExecutor
import random

def run_episode(client_id: int):
    with NumguessEnv(base_url="http://localhost:8000") as env:
        result = env.reset()
        low, high = result.observation.min_number, result.observation.max_number

        while not result.done:
            guess = (low + high) // 2
            result = env.step(NumguessAction(guess=guess))
            if result.observation.feedback == "too_high":
                high = guess - 1
            elif result.observation.feedback == "too_low":
                low = guess + 1

        return client_id, result.observation.attempt_number, result.observation.feedback

# Run 4 episodes concurrently
with ThreadPoolExecutor(max_workers=4) as executor:
    results = list(executor.map(run_episode, range(4)))
    for cid, attempts, outcome in results:
        print(f"Client {cid}: {outcome} in {attempts} attempts")
```

## Development & Testing

### Direct Environment Testing

Test the environment logic without starting the HTTP server:

```bash
python -c "
from server.NumGuess_environment import NumguessEnvironment
from models import NumguessAction

env = NumguessEnvironment()
obs = env.reset()
print(f'Feedback: {obs.feedback}, Range: [{obs.min_number}, {obs.max_number}]')

obs = env.step(NumguessAction(guess=50))
print(f'Guess 50: {obs.feedback}, Reward: {obs.reward:.2f}')
"
```

### Running Locally

```bash
uvicorn server.app:app --reload
```

Then open `http://localhost:8000/web` to play interactively.

## Project Structure

```
NumGuess/
├── __init__.py            # Module exports
├── README.md              # This file
├── openenv.yaml           # OpenEnv manifest
├── pyproject.toml         # Project metadata and dependencies
├── uv.lock                # Locked dependencies
├── client.py              # NumguessEnv client
├── models.py              # Action and Observation models
├── Dockerfile             # Container image definition
└── server/
    ├── __init__.py        # Server module exports
    ├── NumGuess_environment.py  # Core game logic
    └── app.py             # FastAPI application
```
