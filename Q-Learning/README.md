# Q-Learning in a Custom GridWorld

> **Environment clarification:** The submitted notebook implements a custom **6 × 6 GridWorld**, not Gymnasium MountainCar. This README documents the implementation that is actually present in the notebook.

## Project overview

This project implements **tabular Q-Learning** for a deterministic, custom-built GridWorld navigation task. The agent learns to move from a fixed start cell to a goal cell while avoiding obstacles. The Q-table is represented as a PyTorch tensor, and action selection during training follows an epsilon-greedy policy with a decaying exploration rate.

The repository includes the original Jupyter notebook, a consolidated Python script, a plain-text copy of the complete source, saved experiment outputs, and a GIF illustrating the learned greedy path.

## Environment

| Property | Configuration |
|---|---|
| Environment | Custom GridWorld |
| Grid size | 6 × 6 |
| State representation | Integer cell index (36 states) |
| Action space | Up, Down, Left, Right |
| Start | `(0, 0)` |
| Goal | `(5, 5)` |
| Obstacles | `(1,1)`, `(1,3)`, `(2,3)`, `(3,1)`, `(3,4)`, `(4,2)` |
| Step reward | -1 |
| Wall / obstacle reward | -5 |
| Goal reward | +100 |
| Maximum episode length | 200 steps |

The agent remains in its current cell when an action would move it outside the grid or into an obstacle.

## Algorithm

The implementation uses **off-policy, one-step tabular Q-Learning**. The Q-table stores an estimated action value for every state-action pair. During training, epsilon-greedy action selection balances exploration and exploitation. Epsilon is decayed after each episode until it reaches the configured minimum.

The update target uses the maximum estimated action value in the next state, except for terminal transitions where the future-value contribution is zero.

## Main training configuration

| Hyperparameter | Value |
|---|---:|
| Training episodes | 2,000 |
| Learning rate (`alpha`) | 0.10 |
| Discount factor (`gamma`) | 0.95 |
| Initial epsilon | 1.00 |
| Minimum epsilon | 0.05 |
| Epsilon decay | 0.995 |
| Random seed | 42 |
| Q-table shape | 36 × 4 |

## Experimental results

The values below are taken from the saved outputs in the submitted notebook.

| Metric | Result |
|---|---:|
| Mean reward over last 100 training episodes | 89.68 |
| Success rate over last 100 training episodes | 100.0% |
| Mean steps over last 100 training episodes | 10.6 |
| First successful episode | 1 |
| First stable-success window | Episode 6 |
| Final epsilon | 0.05 |
| Mean greedy evaluation reward (100 episodes) | 91.00 |
| Greedy evaluation success rate | 100.0% |
| Mean greedy evaluation steps | 10.0 |

Evaluation is performed with deterministic greedy action selection. Exploration is disabled and the Q-table is not updated during evaluation.

## Results and visualizations

### Training reward

![Episode reward](Results/episode_reward.png)

### Success rate

![Success rate](Results/success_rate.png)

### Steps per episode

![Steps per episode](Results/steps_per_episode.png)

### Learned greedy policy and path

![Learned path and Q-values](Results/learned_policy_path.png)

### Learning-rate and discount-factor comparison

![Alpha and gamma comparison](Results/alpha_gamma_comparison.png)

### Exploration-strategy comparison

![Exploration comparison](Results/exploration_comparison.png)

### Greedy agent path animation

![Greedy path animation](Results/evaluation.gif)

The GIF is an animation generated from the greedy path recorded in the notebook. It is a visualization of the saved path, not a newly recorded training run.

## Repository structure

```text
Q-Learning/
├── README.md
├── requirements.txt
├── .gitignore
├── Code/
│   ├── qlearning_gridworld.ipynb
│   ├── qlearning.py
│   └── qlearning_full_code.txt
└── Results/
    ├── results.txt
    ├── episode_reward.png
    ├── success_rate.png
    ├── steps_per_episode.png
    ├── learned_policy_path.png
    ├── alpha_gamma_comparison.png
    ├── exploration_comparison.png
    └── evaluation.gif
```

## Installation

Use Python in a virtual environment, then install the listed dependencies:

```bash
pip install -r requirements.txt
```

## How to run

Run the notebook:

```bash
jupyter notebook Code/qlearning_gridworld.ipynb
```

Or execute the consolidated Python script:

```bash
python Code/qlearning.py
```

The Python script runs the main training and evaluation workflow, performs the parameter and exploration comparisons, and saves generated plots and the greedy-path GIF in the `Results/` directory.

## Reproducibility

The notebook sets the Python, NumPy, and PyTorch random seeds to `42`. The reported metrics are retained from the notebook's saved outputs. Re-running the experiments may produce small differences depending on the software versions and execution environment.

## Scope note

This implementation is a custom GridWorld experiment. It should not be described as a MountainCar implementation. A MountainCar-based Q-Learning module should be added separately only when its corresponding source code and experiment outputs are available.
