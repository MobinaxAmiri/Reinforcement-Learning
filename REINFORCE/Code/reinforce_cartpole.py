"""
REINFORCE on CartPole-v1
Standalone script consolidated from the original Jupyter notebook.

Run from any working directory:
    python reinforce_cartpole.py

The script writes plots, a model checkpoint, and an agent GIF to ../Results.
Training is not run during package preparation; execute this script to reproduce
the experiment and generate those runtime artifacts.
"""

from pathlib import Path

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "Results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


import collections
import os
import random
import statistics
from typing import List, Tuple
import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

#parameters
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[*] Running the project on device: {device}")

#Policy Network
class PolicyNetwork(nn.Module):

    def __init__(self, state_dim: int = 4, action_dim: int = 2, hidden_dim: int = 128):
        super(PolicyNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, action_dim)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(state))
        logits = self.fc2(x)
        return logits  #  Categorical Distribution

#agent
class REINFORCEAgent:
    def __init__(self, state_dim: int, action_dim: int, lr: float = 0.001, gamma: float = 0.99):
        self.gamma = gamma
        self.policy_net = PolicyNetwork(state_dim, action_dim).to(device)
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=lr)
        
        # for saving eps
        self.log_probs: List[torch.Tensor] = []
        self.rewards: List[float] = []

    def select_action(self, state: np.ndarray) -> int:
        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=device)
        logits = self.policy_net(state_tensor)
        dist = Categorical(logits=logits)
        
        action = dist.sample()
        self.log_probs.append(dist.log_prob(action))
        return action.item()

    def store_reward(self, reward: float):
        self.rewards.append(reward)

    def update_policy(self) -> float:
       
        discounted_returns = []
        G = 0.0
        
        for r in reversed(self.rewards):
            G = r + self.gamma * G
            discounted_returns.insert(0, G)
            
        returns = torch.tensor(discounted_returns, dtype=torch.float32, device=device)

        if len(returns) > 1:
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        policy_loss = []
        for log_prob, G_t in zip(self.log_probs, returns):
            policy_loss.append(-log_prob * G_t)

        total_loss = torch.stack(policy_loss).sum()

        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
        self.optimizer.step()

        self.log_probs.clear()
        self.rewards.clear()

        return total_loss.item()

#training 
env = gym.make("CartPole-v1")
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n

agent = REINFORCEAgent(state_dim=state_dim, action_dim=action_dim, lr=0.001, gamma=0.99)

max_episodes = 1200
reward_threshold = 475.0 
window_size = 100

episode_rewards_window = collections.deque(maxlen=window_size)
all_rewards = []
running_averages = []
losses = []

print("\n" + "=" * 50)
print("=" * 50)

solved = False
for episode in range(1, max_episodes + 1):
    state, _ = env.reset(seed=SEED + episode)
    episode_reward = 0.0

    while True:
        action = agent.select_action(state)
        next_state, reward, terminated, truncated, _ = env.step(action)
        agent.store_reward(reward)
        
        state = next_state
        episode_reward += reward

        if terminated or truncated:
            break

    loss_val = agent.update_policy()
    
    
    all_rewards.append(episode_reward)
    episode_rewards_window.append(episode_reward)
    current_avg = statistics.mean(episode_rewards_window)
    running_averages.append(current_avg)
    losses.append(loss_val)

    if episode % 20 == 0 or episode == 1:
        print(f"Episode: {episode:4d} | Episode reward: {episode_reward:5.1f} | Average of the last 100: {current_avg:5.1f}")

    if len(episode_rewards_window) == window_size and current_avg >= reward_threshold:
        print("\n" + "*" * 50)
        print(f"🎉 Congratulations! The task was solved at episode {episode} with an average reward of {current_avg:.2f}.")
        print("*" * 50)
        solved = True
        break

env.close()

if not solved:
    print(f"\nTraining continued up to the maximum number of episodes ({max_episodes}).")


plt.figure(figsize=(11, 5), dpi=150)
episodes_range = range(1, len(all_rewards) + 1)

plt.plot(episodes_range, all_rewards, label="Episode Reward", color="cornflowerblue", alpha=0.4)
plt.plot(episodes_range, running_averages, label=f"Running Average ({window_size} eps)", color="crimson", linewidth=2)
plt.axhline(y=reward_threshold, color="forestgreen", linestyle="--", label=f"Success Threshold ({reward_threshold})")

plt.title("REINFORCE (Policy Gradient) on CartPole-v1", fontsize=13, fontweight='bold')
plt.xlabel("Episode", fontsize=11)
plt.ylabel("Reward", fontsize=11)
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend(loc="lower right")
plt.tight_layout()

curve_path = str(OUTPUT_DIR / "reinforce_training_curve.png")
plt.savefig(curve_path)
plt.show()
print(f"[✓] Training curve saved as '{curve_path}'.")


#save model
model_path = str(OUTPUT_DIR / "reinforce_cartpole_model.pth")
torch.save({
    "policy_state_dict": agent.policy_net.state_dict(),
    "state_dim": state_dim,
    "action_dim": action_dim,
}, model_path)
print(f"[✓] Model successfully saved to '{model_path}'.")


# evaluation of the trained agent 
def evaluate_agent(policy_model: nn.Module, test_episodes: int = 20):
    eval_env = gym.make("CartPole-v1")
    policy_model.eval()
    test_scores = []

    for ep in range(test_episodes):
        s, _ = eval_env.reset(seed=SEED + 5000 + ep)
        ep_score = 0
        while True:
            s_tensor = torch.as_tensor(s, dtype=torch.float32, device=device)
            with torch.no_grad():
                logits = policy_model(s_tensor)
                # During testing, the greedy action 
                a = torch.argmax(logits).item()
                
            s, r, terminated, truncated, _ = eval_env.step(a)
            ep_score += r
            if terminated or truncated:
                break
        test_scores.append(ep_score)

    eval_env.close()
    policy_model.train()
    
    mean_score = np.mean(test_scores)
    std_score = np.std(test_scores)
    print("\n" + "=" * 50)
    print(f"📊 Independent evaluation results over {test_episodes} test episodes:")
    print(f"mean reward: {mean_score:.2f} ± {std_score:.2f}")
    print("=" * 50)

evaluate_agent(agent.policy_net, test_episodes=20)

#gif
def save_agent_gif(policy_model: nn.Module, filename: str = "reinforce_cartpole.gif"):
    render_env = gym.make("CartPole-v1", render_mode="rgb_array")
    state, _ = render_env.reset(seed=123)
    frames = [render_env.render()]
    policy_model.eval()

    total_r = 0
    for _ in range(500):
        s_tensor = torch.as_tensor(state, dtype=torch.float32, device=device)
        with torch.no_grad():
            action = torch.argmax(policy_model(s_tensor)).item()
            
        state, reward, terminated, truncated, _ = render_env.step(action)
        total_r += reward
        frames.append(render_env.render())
        
        if terminated or truncated:
            break

    render_env.close()
    policy_model.train()

    img_list = [Image.fromarray(f) for f in frames]
    img_list[0].save(
        filename,
        save_all=True,
        append_images=img_list[1:],
        duration=25,
        loop=0
    )
    print(f"[✓] Agent performance GIF with reward {total_r} saved to '{filename}'.")

save_agent_gif(agent.policy_net, filename=str(OUTPUT_DIR / "reinforce_cartpole.gif"))


rewards = np.array(all_rewards, dtype=float)   
policy = agent.policy_net                     

dev = next(policy.parameters()).device
ep = np.arange(1, len(rewards) + 1)

def greedy_action(state):
    with torch.no_grad():
        s = torch.as_tensor(state, dtype=torch.float32, device=dev)
        return torch.argmax(policy(s)).item()

def rolling(x, window, fn):
    return np.array([fn(x[max(0, i - window):i]) for i in range(1, len(x) + 1)])
window = 50
mean = rolling(rewards, window, np.mean)
std = rolling(rewards, window, np.std)

plt.figure(figsize=(10, 4))
plt.plot(ep, mean, color="crimson", label=f"Mean (last {window} episodes)")
plt.fill_between(ep, np.clip(mean - std, 0, 500), np.clip(mean + std, 0, 500),
                 color="crimson", alpha=0.2, label="± 1 std")
plt.axhline(475, color="green", linestyle="--", label="Success threshold (475)")
plt.xlabel("Episode"); plt.ylabel("Reward")
plt.title("REINFORCE on CartPole-v1: mean and spread of reward")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(OUTPUT_DIR / "plot_reward_spread.png", dpi=150)
plt.show()


plt.figure(figsize=(10, 4))
plt.plot(np.arange(1, len(losses) + 1), losses, alpha=0.7)
plt.xlabel("Episode"); plt.ylabel("Policy loss")
plt.title("REINFORCE: policy loss per episode")
plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(OUTPUT_DIR / "plot_loss.png", dpi=150)
plt.show()


traj_env = gym.make("CartPole-v1")
state, _ = traj_env.reset(seed=123)
states, done = [state], False
while not done:
    state, _, terminated, truncated, _ = traj_env.step(greedy_action(state))
    states.append(state)
    done = terminated or truncated
traj_env.close()
states = np.array(states)

fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
ax[0].plot(states[:, 0], color="steelblue")
ax[0].axhline(2.4, color="red", linestyle="--")
ax[0].axhline(-2.4, color="red", linestyle="--")
ax[0].set_ylabel("Cart position")
ax[0].set_title("One episode with the trained policy (red lines = failure limits)")
ax[1].plot(np.degrees(states[:, 2]), color="darkorange")
ax[1].axhline(12, color="red", linestyle="--")
ax[1].axhline(-12, color="red", linestyle="--")
ax[1].set_ylabel("Pole angle (deg)"); ax[1].set_xlabel("Time step")
for a in ax:
    a.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "plot_trajectory.png", dpi=150)
plt.show()


angle = np.linspace(-0.21, 0.21, 120)     # x 
ang_vel = np.linspace(-2.5, 2.5, 120)     # v 
A, W = np.meshgrid(angle, ang_vel)
grid = np.stack([np.zeros_like(A), np.zeros_like(A), A, W], axis=-1).reshape(-1, 4)

with torch.no_grad():
    logits = policy(torch.as_tensor(grid, dtype=torch.float32, device=dev))
    p_right = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy().reshape(A.shape)

plt.figure(figsize=(7, 5))
plt.pcolormesh(np.degrees(A), W, p_right, cmap="coolwarm", vmin=0, vmax=1, shading="auto")
plt.colorbar(label="P(push right)")
plt.xlabel("Pole angle (deg)"); plt.ylabel("Pole angular velocity")
plt.title("Learned policy (cart position = 0, cart velocity = 0)")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "plot_policy_map.png", dpi=150)
plt.show()
