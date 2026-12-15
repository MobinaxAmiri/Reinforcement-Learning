"""Actor-Critic implementation for Gymnasium CartPole-v1.

This script follows the algorithm and hyperparameters in the accompanying
Jupyter notebook. It trains separate Actor and Critic networks, evaluates the
learned policy greedily, and saves a training plot, model checkpoint, history,
and an animated demonstration.

Run from any working directory:
    python Code/actor_critic.py

Outputs are written to the sibling Results/ directory.
"""

from __future__ import annotations

import collections
import random
import statistics
from pathlib import Path
from typing import Tuple

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from PIL import Image


# -----------------------------------------------------------------------------
# Experiment configuration
# -----------------------------------------------------------------------------
SEED = 42
GAMMA = 0.99
LEARNING_RATE = 0.001
HIDDEN_DIM = 128
MAX_EPISODES = 10_000
MAX_STEPS_PER_EPISODE = 500
MIN_EPISODES_CRITERION = 100
REWARD_THRESHOLD = 475
EVALUATION_EPISODES = 20

PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_DIR / "Results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# -----------------------------------------------------------------------------
# Reproducibility and device selection
# -----------------------------------------------------------------------------
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -----------------------------------------------------------------------------
# Actor and Critic networks
# -----------------------------------------------------------------------------
class Actor(nn.Module):
    """Policy network; returns action logits for a given state."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = HIDDEN_DIM):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, action_dim)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(state))
        return self.fc2(x)


class Critic(nn.Module):
    """Value network; estimates the state value V(s)."""

    def __init__(self, state_dim: int, hidden_dim: int = HIDDEN_DIM):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(state))
        return self.fc2(x)


def run_episode(
    env: gym.Env,
    actor: Actor,
    critic: Critic,
    initial_state: np.ndarray,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collect log-probabilities, state values, and rewards for one episode."""
    log_probs = []
    values = []
    rewards = []
    state = np.asarray(initial_state, dtype=np.float32)

    for _ in range(MAX_STEPS_PER_EPISODE):
        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=device)
        logits = actor(state_tensor)
        distribution = Categorical(logits=logits)
        action = distribution.sample()

        log_probs.append(distribution.log_prob(action))
        values.append(critic(state_tensor).squeeze(-1))

        next_state, reward, terminated, truncated, _ = env.step(action.item())
        rewards.append(float(reward))
        state = next_state
        if terminated or truncated:
            break

    return (
        torch.stack(log_probs),
        torch.stack(values),
        torch.tensor(rewards, dtype=torch.float32, device=device),
    )


def get_expected_returns(rewards: torch.Tensor, gamma: float, standardize: bool = True) -> torch.Tensor:
    """Compute discounted returns and optionally standardize them per episode."""
    returns = torch.zeros_like(rewards)
    discounted_sum = torch.tensor(0.0, dtype=torch.float32, device=rewards.device)

    for t in reversed(range(len(rewards))):
        discounted_sum = rewards[t] + gamma * discounted_sum
        returns[t] = discounted_sum

    if standardize and len(returns) > 1:
        returns = (returns - returns.mean()) / (returns.std(unbiased=False) + 1e-8)
    return returns


def train_step(
    env: gym.Env,
    actor: Actor,
    critic: Critic,
    actor_optimizer: torch.optim.Optimizer,
    critic_optimizer: torch.optim.Optimizer,
    critic_loss_function: nn.Module,
    initial_state: np.ndarray,
) -> Tuple[float, float, float]:
    """Perform one episode of Actor-Critic optimization."""
    actor_optimizer.zero_grad(set_to_none=True)
    critic_optimizer.zero_grad(set_to_none=True)

    log_probs, values, rewards = run_episode(env, actor, critic, initial_state)
    returns = get_expected_returns(rewards, GAMMA)
    advantage = returns - values.detach()

    actor_loss = -(log_probs * advantage).sum()
    critic_loss = critic_loss_function(values, returns)
    total_loss = actor_loss + critic_loss
    total_loss.backward()

    torch.nn.utils.clip_grad_norm_(actor.parameters(), max_norm=1.0)
    torch.nn.utils.clip_grad_norm_(critic.parameters(), max_norm=1.0)
    actor_optimizer.step()
    critic_optimizer.step()

    return rewards.sum().item(), actor_loss.item(), critic_loss.item()


def evaluate_policy(actor: Actor, num_episodes: int = EVALUATION_EPISODES) -> np.ndarray:
    """Evaluate the policy using greedy (argmax) action selection."""
    evaluation_env = gym.make("CartPole-v1")
    scores = []
    actor.eval()

    for episode in range(num_episodes):
        state, _ = evaluation_env.reset(seed=SEED + 1000 + episode)
        total_reward = 0.0

        for _ in range(MAX_STEPS_PER_EPISODE):
            state_tensor = torch.as_tensor(state, dtype=torch.float32, device=device)
            with torch.no_grad():
                action = torch.argmax(actor(state_tensor)).item()

            state, reward, terminated, truncated, _ = evaluation_env.step(action)
            total_reward += float(reward)
            if terminated or truncated:
                break
        scores.append(total_reward)

    evaluation_env.close()
    actor.train()
    scores_array = np.asarray(scores, dtype=np.float32)
    return scores_array


def save_policy_gif(actor: Actor, filename: Path) -> Tuple[float, int]:
    """Render one greedy policy episode and save it as an animated GIF."""
    render_env = gym.make("CartPole-v1", render_mode="rgb_array")
    state, _ = render_env.reset(seed=123)
    frames = [render_env.render()]
    total_reward = 0.0
    actor.eval()

    for step in range(MAX_STEPS_PER_EPISODE):
        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=device)
        with torch.no_grad():
            action = torch.argmax(actor(state_tensor)).item()

        state, reward, terminated, truncated, _ = render_env.step(action)
        total_reward += float(reward)
        done = terminated or truncated
        if (step + 1) % 4 == 0 or done:
            frames.append(render_env.render())
        if done:
            break

    render_env.close()
    actor.train()
    images = [Image.fromarray(frame) for frame in frames]
    images[0].save(
        filename,
        save_all=True,
        append_images=images[1:],
        duration=40,
        loop=0,
    )
    return total_reward, len(frames)


def main() -> None:
    print(f"Device: {device}")
    env = gym.make("CartPole-v1")
    env.action_space.seed(SEED)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    actor = Actor(state_dim, action_dim).to(device)
    critic = Critic(state_dim).to(device)
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=LEARNING_RATE)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=LEARNING_RATE)
    critic_loss_function = nn.HuberLoss(reduction="sum")

    episode_rewards = collections.deque(maxlen=MIN_EPISODES_CRITERION)
    rewards_history = []
    running_avg_history = []
    solved = False
    running_reward = 0.0
    solved_episode = None

    print("\nStarting Actor-Critic training on CartPole-v1...")
    for episode in range(MAX_EPISODES):
        initial_state, _ = env.reset(seed=SEED if episode == 0 else None)
        episode_reward, actor_loss, critic_loss = train_step(
            env, actor, critic, actor_optimizer, critic_optimizer,
            critic_loss_function, initial_state,
        )
        episode_rewards.append(episode_reward)
        running_reward = statistics.mean(episode_rewards)
        rewards_history.append(episode_reward)
        running_avg_history.append(running_reward)

        if episode == 0 or (episode + 1) % 10 == 0:
            print(
                f"Episode {episode + 1:4d} | Reward: {episode_reward:6.1f} | "
                f"Average: {running_reward:6.1f}"
            )

        if len(episode_rewards) == MIN_EPISODES_CRITERION and running_reward >= REWARD_THRESHOLD:
            solved = True
            solved_episode = episode + 1
            print(
                f"\nEnvironment solved at episode {solved_episode}; "
                f"rolling average reward: {running_reward:.2f}"
            )
            break

    env.close()

    # Save training curve.
    episode_numbers = np.arange(1, len(rewards_history) + 1)
    plt.figure(figsize=(10, 5))
    plt.plot(episode_numbers, rewards_history, alpha=0.35, label="Reward per episode")
    plt.plot(
        episode_numbers, running_avg_history, linewidth=2,
        label="Running average (last 100 episodes)",
    )
    plt.axhline(
        y=REWARD_THRESHOLD, color="red", linestyle="--",
        label=f"Success threshold ({REWARD_THRESHOLD})",
    )
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("Actor-Critic on CartPole-v1 (PyTorch)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    curve_path = RESULTS_DIR / "training_curve.png"
    plt.savefig(curve_path, dpi=150, bbox_inches="tight")
    plt.close()

    # Save model weights and training history.
    torch.save(
        {
            "actor_state_dict": actor.state_dict(),
            "critic_state_dict": critic.state_dict(),
            "state_dim": state_dim,
            "action_dim": action_dim,
        },
        RESULTS_DIR / "actor_critic_cartpole.pth",
    )
    np.savez(
        RESULTS_DIR / "training_history.npz",
        rewards=np.asarray(rewards_history),
        running_avg=np.asarray(running_avg_history),
    )

    # Greedy evaluation and visual demonstration.
    evaluation_scores = evaluate_policy(actor, EVALUATION_EPISODES)
    gif_score, gif_frames = save_policy_gif(actor, RESULTS_DIR / "evaluation.gif")

    summary = [
        "Actor-Critic | CartPole-v1",
        "===========================",
        f"Device: {device}",
        f"Training episodes: {len(rewards_history)}",
        f"Solved during training: {solved}",
        f"Solved episode: {solved_episode if solved_episode is not None else 'Not reached'}",
        f"Final 100-episode rolling average: {running_reward:.2f}",
        f"Training success threshold: {REWARD_THRESHOLD}",
        f"Evaluation episodes: {len(evaluation_scores)}",
        f"Greedy evaluation mean reward: {evaluation_scores.mean():.2f}",
        f"Greedy evaluation standard deviation: {evaluation_scores.std():.2f}",
        f"GIF demonstration reward: {gif_score:.1f}",
        f"GIF frame count: {gif_frames}",
        "",
        "Configuration:",
        f"  Seed: {SEED}",
        f"  Gamma: {GAMMA}",
        f"  Actor/Critic learning rate: {LEARNING_RATE}",
        f"  Hidden units: {HIDDEN_DIM}",
        f"  Maximum steps per episode: {MAX_STEPS_PER_EPISODE}",
        f"  Solving window: {MIN_EPISODES_CRITERION} episodes",
        "",
        "Note: results above are generated by running this script. The committed results.txt",
        "in this repository records the original uploaded notebook outputs.",
    ]
    (RESULTS_DIR / "results_runtime.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")

    print("\nEvaluation")
    print(f"Mean reward: {evaluation_scores.mean():.2f} +/- {evaluation_scores.std():.2f}")
    print(f"GIF reward: {gif_score:.1f}; frames: {gif_frames}")
    print(f"Artifacts saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
