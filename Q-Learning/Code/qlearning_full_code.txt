# Q-Learning on a Custom 6x6 GridWorld
# Consolidated from the uploaded qlearning_code(5).ipynb notebook.
# The original notebook is included unchanged in this folder.
# Plot files are written to the Results directory when this script is run.



# ================== NOTEBOOK CELL 0 ==================
import random
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path
import os
from PIL import Image, ImageDraw, ImageFont
from matplotlib.colors import ListedColormap


# ================== NOTEBOOK CELL 1 ==================
SEED = 42
ROWS, COLS = 6, 6
START = (0, 0)
GOAL = (5, 5)
OBSTACLES = [(1, 1), (1, 3), (2, 3), (3, 1), (3, 4), (4, 2)]

# Actions: 0=Up, 1=Down, 2=Left, 3=Right
ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]
ACTION_NAMES = ["Up", "Down", "Left", "Right"]
ARROWS = ["↑", "↓", "←", "→"]


def seed_all(seed=SEED):
    """Set random seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ================== NOTEBOOK CELL 2 ==================
class GridWorld:


    def __init__(
        self,
        rows=ROWS,
        cols=COLS,
        start=START,
        goal=GOAL,
        obstacles=OBSTACLES,
        step_reward=-1.0,
        wall_reward=-5.0,
        goal_reward=100.0,
        max_steps=200,
    ):
        self.rows = rows
        self.cols = cols
        self.start = start
        self.goal = goal
        self.obstacles = set(obstacles)
        self.step_reward = step_reward
        self.wall_reward = wall_reward
        self.goal_reward = goal_reward
        self.max_steps = max_steps
        self.n_states = rows * cols
        self.n_actions = len(ACTIONS)

        if self.start in self.obstacles or self.goal in self.obstacles:
            raise ValueError("Start and goal cells must not be obstacles.")
        if not (0 <= self.start[0] < rows and 0 <= self.start[1] < cols):
            raise ValueError("Start position is outside the grid.")
        if not (0 <= self.goal[0] < rows and 0 <= self.goal[1] < cols):
            raise ValueError("Goal position is outside the grid.")

    def to_state(self, pos):
        return pos[0] * self.cols + pos[1]

    def to_pos(self, state):
        return divmod(state, self.cols)

    def reset(self):
        self.pos = self.start
        self.steps = 0
        self.reached_goal = False
        return self.to_state(self.pos)

    def step(self, action):
        if not 0 <= action < self.n_actions:
            raise ValueError(f"Invalid action: {action}")

        dr, dc = ACTIONS[action]
        row, col = self.pos
        next_row, next_col = row + dr, col + dc
        self.steps += 1

        out_of_bounds = not (
            0 <= next_row < self.rows and 0 <= next_col < self.cols
        )

        if out_of_bounds or (next_row, next_col) in self.obstacles:
            reward = self.wall_reward
            # The agent remains in its current position.
        else:
            self.pos = (next_row, next_col)
            reward = self.step_reward

        done = False
        if self.pos == self.goal:
            reward = self.goal_reward
            done = True
            self.reached_goal = True
        elif self.steps >= self.max_steps:
            done = True

        return self.to_state(self.pos), reward, done

    def free_states(self):
        """Return state IDs for all non-obstacle cells."""
        return [
            state
            for state in range(self.n_states)
            if self.to_pos(state) not in self.obstacles
        ]


# ================== NOTEBOOK CELL 3 ==================
class QLearningAgent:
    def __init__(
        self,
        n_states,
        n_actions,
        alpha=0.1,
        gamma=0.95,
        eps_start=1.0,
        eps_end=0.05,
        eps_decay=0.995,
    ):
        # The Q-table is a PyTorch tensor, as required by the assignment.
        self.Q = torch.zeros((n_states, n_actions), dtype=torch.float32)
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay

    def greedy_action(self, state, random_ties=True):
        """Choose an action with the maximum Q-value."""
        q_values = self.Q[state]

        if not random_ties:
            return int(torch.argmax(q_values).item())

        max_q = torch.max(q_values)
        candidates = torch.nonzero(q_values == max_q).flatten().tolist()
        return random.choice(candidates)

    def select_action(self, state):
        """Epsilon-greedy: explore with probability epsilon."""
        if random.random() < self.epsilon:
            return random.randrange(self.n_actions)
        return self.greedy_action(state)

    def update(self, state, action, reward, next_state, done):
        """Apply the tabular Q-Learning update rule."""
        with torch.no_grad():
            if done:
                future_value = 0.0
            else:
                future_value = self.gamma * torch.max(self.Q[next_state]).item()

            target = reward + future_value
            td_error = target - self.Q[state, action].item()
            self.Q[state, action] += self.alpha * td_error

        return td_error

    def decay_epsilon(self):
        self.epsilon = max(self.eps_end, self.epsilon * self.eps_decay)


# ================== NOTEBOOK CELL 4 ==================
def train(env, agent, episodes):
    history = {"reward": [], "steps": [], "success": []}

    for _ in range(episodes):
        state = env.reset()
        done = False
        total_reward = 0.0

        while not done:
            action = agent.select_action(state)
            next_state, reward, done = env.step(action)

            agent.update(state, action, reward, next_state, done)

            state = next_state
            total_reward += reward

        agent.decay_epsilon()
        history["reward"].append(total_reward)
        history["steps"].append(env.steps)
        history["success"].append(float(env.reached_goal))

    return history


# ================== NOTEBOOK CELL 5 ==================
def evaluate_greedy(env, agent, episodes=100):
    """
    Evaluate the learned policy without epsilon exploration.
    The Q-table is not updated during evaluation.
    """
    rewards = []
    steps_list = []
    successes = []

    for _ in range(episodes):
        state = env.reset()
        done = False
        total_reward = 0.0

        while not done:
            action = agent.greedy_action(state, random_ties=False)
            state, reward, done = env.step(action)
            total_reward += reward

        rewards.append(total_reward)
        steps_list.append(env.steps)
        successes.append(float(env.reached_goal))

    return {
        "avg_reward": float(np.mean(rewards)),
        "success_rate": float(np.mean(successes) * 100.0),
        "avg_steps": float(np.mean(steps_list)),
        "rewards": rewards,
        "steps": steps_list,
        "successes": successes,
    }


# ================== NOTEBOOK CELL 6 ==================
def greedy_path(env, agent, max_len=100):
    """Extract a path using the deterministic greedy policy."""
    state = env.reset()
    path = [env.pos]
    visited = {env.pos}

    for _ in range(max_len):
        action = agent.greedy_action(state, random_ties=False)
        next_state, _, done = env.step(action)
        next_pos = env.pos
        path.append(next_pos)

        if done:
            return path, env.reached_goal

        # Stop if the agent hits a wall/obstacle or enters a previously
        # visited cell. This prevents an infinite loop during path extraction.
        if next_pos in visited:
            return path, False

        visited.add(next_pos)
        state = next_state

    return path, env.reached_goal


# ================== NOTEBOOK CELL 7 ==================
def moving_average(values, window=50):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return values
    if len(values) < window:
        return values.copy()
    return np.convolve(values, np.ones(window) / window, mode="valid")


def moving_average_episode_numbers(values, window=50):
    """Return correctly aligned 1-based episode numbers and moving averages."""
    averages = moving_average(values, window)
    if len(values) < window:
        start_episode = 1
    else:
        start_episode = window
    episode_numbers = np.arange(start_episode, start_episode + len(averages))
    return episode_numbers, averages


def summarize(history, last=100):
    """Summarize the last training episodes and the first success episode."""
    count = min(last, len(history["reward"]))
    if count == 0:
        return 0.0, 0.0, 0.0, None

    avg_reward = float(np.mean(history["reward"][-count:]))
    success_rate = float(np.mean(history["success"][-count:]) * 100.0)
    avg_steps = float(np.mean(history["steps"][-count:]))

    first_success = next(
        (i + 1 for i, success in enumerate(history["success"]) if success),
        None,
    )

    return avg_reward, success_rate, avg_steps, first_success


def first_stable_success(history, window=50, threshold=0.95):
    """Find the first episode of a window whose success rate meets threshold."""
    successes = np.asarray(history["success"], dtype=float)
    if len(successes) < window:
        return None

    for end in range(window, len(successes) + 1):
        window_rate = np.mean(successes[end - window:end])
        if window_rate >= threshold:
            return end - window + 1

    return None


def obstacle_mask(env):
    mask = np.zeros((env.rows, env.cols), dtype=bool)
    for row, col in env.obstacles:
        mask[row, col] = True
    return mask


def draw_grid(ax, env, title):
    grid = np.zeros((env.rows, env.cols))
    for row, col in env.obstacles:
        grid[row, col] = 1
    grid[env.start] = 2
    grid[env.goal] = 3

    cmap = ListedColormap(["#ffffff", "#333333", "#4caf50", "#e53935"])
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=3)
    ax.text(
        env.start[1], env.start[0], "S", ha="center", va="center",
        color="white", fontsize=14, fontweight="bold",
    )
    ax.text(
        env.goal[1], env.goal[0], "G", ha="center", va="center",
        color="white", fontsize=14, fontweight="bold",
    )
    ax.set_xticks(np.arange(-0.5, env.cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, env.rows, 1), minor=True)
    ax.grid(which="minor", color="gray", linewidth=1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title)


def draw_policy(ax, env, agent):
    for state in env.free_states():
        pos = env.to_pos(state)
        if pos == env.goal:
            continue
        action = agent.greedy_action(state, random_ties=False)
        ax.text(
            pos[1], pos[0] + 0.05, ARROWS[action],
            ha="center", va="center", fontsize=16, color="navy",
        )


def show_results(env, agent, path, reached, filename):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))

    # (a) Learned greedy policy
    draw_grid(axes[0], env, "Learned policy (greedy arrows)")
    draw_policy(axes[0], env, agent)

    # (b) Learned path from start to goal
    status = "reached goal" if reached else "did NOT reach goal"
    draw_grid(axes[1], env, f"Learned path ({status})")
    if path:
        xs = [col for row, col in path]
        ys = [row for row, col in path]
        axes[1].plot(
            xs, ys, color="orange", linewidth=3,
            marker="o", markersize=7,
        )
    axes[1].set_xlim(-0.5, env.cols - 0.5)
    axes[1].set_ylim(env.rows - 0.5, -0.5)

    # (c) Heatmap of the maximum Q-value in each state
    max_q_values = agent.Q.max(dim=1).values.reshape(env.rows, env.cols).numpy()
    mask = obstacle_mask(env)
    masked_values = np.ma.masked_where(mask, max_q_values)
    image = axes[2].imshow(masked_values, cmap="viridis")
    fig.colorbar(image, ax=axes[2], fraction=0.046, label="max Q(s,a)")

    for row in range(env.rows):
        for col in range(env.cols):
            if not mask[row, col]:
                axes[2].text(
                    col, row, f"{max_q_values[row, col]:.1f}",
                    ha="center", va="center", color="white", fontsize=8,
                )

    axes[2].set_xticks([])
    axes[2].set_yticks([])
    axes[2].set_title("Max Q-value per state")

    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.show()


def plot_learning_curve(history, title, filename, window=50):
    fig, ax = plt.subplots(figsize=(9, 4.5))

    # Raw episode rewards use 1-based episode numbers.
    episode_numbers = np.arange(1, len(history["reward"]) + 1)
    ax.plot(
        episode_numbers, history["reward"],
        alpha=0.25, label="Episode reward",
    )

    ma_episodes, averages = moving_average_episode_numbers(
        history["reward"], window
    )
    ax.plot(
        ma_episodes, averages, linewidth=2,
        label=f"Moving average ({window} episodes)",
    )

    ax.set_xlabel("Episode")
    ax.set_ylabel("Total reward")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.show()


def plot_comparison_curve(ax, history, label, window=50):
    episode_numbers, averages = moving_average_episode_numbers(
        history["reward"], window
    )
    ax.plot(episode_numbers, averages, label=label)


def plot_success_rate(history, title, filename, window=50):
    """Plot per-episode success and its moving success rate (percentage)."""
    successes = np.asarray(history["success"], dtype=float)
    episodes = np.arange(1, len(successes) + 1)

    success_rate = moving_average(successes, window) * 100.0
    if len(successes) < window:
        rate_episodes = episodes
    else:
        rate_episodes = np.arange(window, len(successes) + 1)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(
        episodes, successes * 100.0,
        alpha=0.20, label="Episode success (0 or 100%)",
    )
    ax.plot(
        rate_episodes, success_rate,
        linewidth=2, label=f"Moving success rate ({window} episodes)",
    )
    ax.set_ylim(-5, 105)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Success rate (%)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.show()


def plot_steps_per_episode(history, title, filename, window=50):
    """Plot the number of steps per episode and its moving average."""
    steps = np.asarray(history["steps"], dtype=float)
    episodes = np.arange(1, len(steps) + 1)

    ma_episodes, averages = moving_average_episode_numbers(steps, window)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(episodes, steps, alpha=0.25, label="Steps per episode")
    ax.plot(
        ma_episodes, averages, linewidth=2,
        label=f"Moving average ({window} episodes)",
    )
    ax.set_xlabel("Episode")
    ax.set_ylabel("Number of steps")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.show()


# ================== NOTEBOOK CELL 8 ==================
def run_experiment(
    alpha,
    gamma,
    episodes,
    eps_start=1.0,
    eps_end=0.05,
    eps_decay=0.995,
    seed=SEED,
):
    seed_all(seed)
    env = GridWorld()
    agent = QLearningAgent(
        env.n_states,
        env.n_actions,
        alpha=alpha,
        gamma=gamma,
        eps_start=eps_start,
        eps_end=eps_end,
        eps_decay=eps_decay,
    )
    history = train(env, agent, episodes)
    return history, agent


def make_result_row(name, alpha, gamma, history, agent):
    training_stats = summarize(history)
    evaluation_stats = evaluate_greedy(GridWorld(), agent, episodes=100)
    return (name, alpha, gamma, training_stats, evaluation_stats)


def print_table(rows):
    header = (
        f"{'param':<19}{'alpha':>7}{'gamma':>7}"
        f"{'Train R':>11}{'Train %':>10}{'Train steps':>13}"
        f"{'1st succ.':>12}{'Eval R':>11}{'Eval %':>10}{'Eval steps':>12}"
    )
    print(header)
    print("-" * len(header))

    for name, alpha, gamma, training, evaluation in rows:
        train_reward, train_success, train_steps, first_success = training
        first_success_text = "-" if first_success is None else str(first_success)
        print(
            f"{name:<19}{alpha:>7.2f}{gamma:>7.2f}"
            f"{train_reward:>11.2f}{train_success:>10.1f}"
            f"{train_steps:>13.1f}{first_success_text:>12}"
            f"{evaluation['avg_reward']:>11.2f}"
            f"{evaluation['success_rate']:>10.1f}"
            f"{evaluation['avg_steps']:>12.1f}"
        )


def compare_alpha_gamma(episodes=1500):
    alphas = [0.01, 0.1, 0.5]
    gammas = [0.5, 0.9, 0.99]
    rows = []

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # Compare alpha while gamma is fixed at 0.9.
    for alpha in alphas:
        history, agent = run_experiment(
            alpha=alpha, gamma=0.9, episodes=episodes
        )
        plot_comparison_curve(axes[0], history, label=f"alpha={alpha}")
        rows.append(
            make_result_row("alpha comparison", alpha, 0.9, history, agent)
        )

    # Compare gamma while alpha is fixed at 0.1.
    for gamma in gammas:
        history, agent = run_experiment(
            alpha=0.1, gamma=gamma, episodes=episodes
        )
        plot_comparison_curve(axes[1], history, label=f"gamma={gamma}")
        rows.append(
            make_result_row("gamma comparison", 0.1, gamma, history, agent)
        )

    axes[0].set_title("Effect of learning rate alpha (gamma=0.9)")
    axes[1].set_title("Effect of discount factor gamma (alpha=0.1)")

    for ax in axes:
        ax.set_xlabel("Episode")
        ax.set_ylabel("Moving average reward (50 episodes)")
        ax.grid(alpha=0.3)
        ax.legend()

    fig.tight_layout()
    fig.savefig("alpha_gamma_comparison.png", dpi=150)
    plt.show()

    print("\n=== Alpha and Gamma comparison ===")
    print_table(rows)


def compare_exploration(episodes=1500):
    schemes = [
        (
            "epsilon=0.05 constant",
            {"eps_start": 0.05, "eps_end": 0.05, "eps_decay": 1.0},
        ),
        (
            "epsilon=0.30 constant",
            {"eps_start": 0.30, "eps_end": 0.30, "eps_decay": 1.0},
        ),
        (
            "epsilon 1.0 to 0.05",
            {"eps_start": 1.0, "eps_end": 0.05, "eps_decay": 0.995},
        ),
    ]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    rows = []

    for name, parameters in schemes:
        history, agent = run_experiment(
            alpha=0.1,
            gamma=0.9,
            episodes=episodes,
            **parameters,
        )
        plot_comparison_curve(ax, history, label=name)
        rows.append(
            make_result_row(name, 0.1, 0.9, history, agent)
        )

    ax.set_title("Exploration strategies (alpha=0.1, gamma=0.9)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Moving average reward (50 episodes)")
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig("exploration_comparison.png", dpi=150)
    plt.show()

    print("\n=== Exploration strategy comparison ===")
    print_table(rows)


# ================== NOTEBOOK CELL 9 ==================

def save_greedy_path_gif(env, path, output_path="evaluation.gif", duration=450):
    """
    Save an animation of the greedy path as a GIF.
    This helper visualizes the path extracted by greedy_path(); it does not
    run or retrain the agent.
    """
    cell_size = 90
    margin = 36
    header = 42
    footer = 48
    width = margin * 2 + env.cols * cell_size
    height = header + margin + env.rows * cell_size + footer
    frames = []

    try:
        title_font = ImageFont.truetype("DejaVuSans.ttf", 20)
        label_font = ImageFont.truetype("DejaVuSans.ttf", 17)
        mark_font = ImageFont.truetype("DejaVuSans.ttf", 23)
    except OSError:
        title_font = label_font = mark_font = ImageFont.load_default()

    for step in range(len(path)):
        image = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(image)
        draw.text(
            (margin, 8),
            "Q-Learning: Greedy policy in GridWorld",
            fill="#172033",
            font=title_font,
        )

        for row in range(env.rows):
            for col in range(env.cols):
                x0 = margin + col * cell_size
                y0 = header + row * cell_size
                x1, y1 = x0 + cell_size, y0 + cell_size
                position = (row, col)

                color = "#F2F5F9"
                if position in env.obstacles:
                    color = "#4B5563"
                if position == env.start:
                    color = "#BDE7C8"
                if position == env.goal:
                    color = "#F8D98A"

                draw.rectangle(
                    (x0, y0, x1, y1),
                    fill=color,
                    outline="#9AA4B2",
                    width=2,
                )

                if position == env.start:
                    mark = "S"
                    mark_color = "#14532D"
                elif position == env.goal:
                    mark = "G"
                    mark_color = "#854D0E"
                elif position in env.obstacles:
                    mark = "X"
                    mark_color = "white"
                else:
                    continue

                draw.text(
                    (x0 + cell_size // 2 - 8, y0 + cell_size // 2 - 14),
                    mark,
                    fill=mark_color,
                    font=mark_font,
                )

        # Draw the path discovered up to the current frame.
        for first, second in zip(path[:step], path[1:step + 1]):
            x_a = margin + first[1] * cell_size + cell_size // 2
            y_a = header + first[0] * cell_size + cell_size // 2
            x_b = margin + second[1] * cell_size + cell_size // 2
            y_b = header + second[0] * cell_size + cell_size // 2
            draw.line((x_a, y_a, x_b, y_b), fill="#2563EB", width=6)

        row, col = path[step]
        center_x = margin + col * cell_size + cell_size // 2
        center_y = header + row * cell_size + cell_size // 2
        radius = 18
        draw.ellipse(
            (
                center_x - radius,
                center_y - radius,
                center_x + radius,
                center_y + radius,
            ),
            fill="#DC2626",
            outline="white",
            width=3,
        )

        draw.text(
            (margin, height - footer + 8),
            f"Step: {step}/{len(path) - 1}    Position: ({row}, {col})",
            fill="#172033",
            font=label_font,
        )
        frames.append(image)

    if not frames:
        raise ValueError("Cannot create a GIF from an empty path.")

    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration,
        loop=0,
        optimize=True,
    )
    print(f"Greedy path GIF saved to: {output_path}")


if __name__ == "__main__":
    from pathlib import Path
    import os
    output_dir = Path(__file__).resolve().parent.parent / "Results"
    output_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(output_dir)
    seed_all()
    torch.set_printoptions(precision=2, sci_mode=False)

    # Main training run.
    env = GridWorld()
    agent = QLearningAgent(
        env.n_states,
        env.n_actions,
        alpha=0.1,
        gamma=0.95,
        eps_start=1.0,
        eps_end=0.05,
        eps_decay=0.995,
    )

    history = train(env, agent, episodes=2000)

    # Training statistics.
    avg_reward, success_rate, avg_steps, first_success = summarize(history)
    stable_success = first_stable_success(
        history, window=50, threshold=0.95
    )

    print("\n=== Main training results ===")
    print(f"Average reward (last 100 episodes): {avg_reward:.2f}")
    print(f"Success rate (last 100 episodes):   {success_rate:.1f}%")
    print(f"Average steps (last 100 episodes):  {avg_steps:.1f}")
    print(f"First successful episode:           {first_success}")
    print(f"First stable-success window:        {stable_success}")
    print(f"Q-Table dimensions:                  {tuple(agent.Q.shape)}")
    print(f"Final epsilon:                       {agent.epsilon:.4f}")

    # Separate greedy evaluation: no exploration and no Q-table updates.
    evaluation = evaluate_greedy(GridWorld(), agent, episodes=100)
    print("\n=== Greedy evaluation (100 episodes) ===")
    print(f"Average evaluation reward: {evaluation['avg_reward']:.2f}")
    print(f"Evaluation success rate:   {evaluation['success_rate']:.1f}%")
    print(f"Average evaluation steps:  {evaluation['avg_steps']:.1f}")

    # Learning curve.
    plot_learning_curve(
        history,
        "Episode reward during Q-Learning training",
        "episode_reward.png",
        window=50,
    )

    # Additional learning diagnostics.
    plot_success_rate(
        history,
        "Success rate during Q-Learning training",
        "success_rate.png",
        window=50,
    )

    plot_steps_per_episode(
        history,
        "Number of steps per episode during Q-Learning training",
        "steps_per_episode.png",
        window=50,
    )

    # Learned greedy path.
    path, reached = greedy_path(env, agent)
    print(f"\nLearned path ({len(path) - 1} steps): {path}")
    print(f"Reached goal: {reached}")
    if not reached:
        print(
            "WARNING: The greedy policy did not reach the goal. "
            "Consider increasing training episodes or checking the parameters."
        )

    show_results(env, agent, path, reached, "learned_path.png")
    save_greedy_path_gif(env, path, "evaluation.gif")

    # Parameter and exploration experiments.
    compare_alpha_gamma(episodes=1500)
    compare_exploration(episodes=1500)
