# Reinforcement Learning Portfolio

A collection of practical reinforcement-learning implementations, experiments, and visualizations. Each project is organized as a self-contained module with its own documentation, source code, original Jupyter notebook, dependencies, and recorded results.

## Project overview

| Project | Algorithm | Environment | Framework / implementation | Documentation |
|---|---|---|---|---|
| **Actor-Critic** | Actor-Critic with separate Actor and Critic networks | Gymnasium `CartPole-v1` | PyTorch | [Open project](Actor-Critic/README.md) |
| **Q-Learning** | Tabular Q-Learning with epsilon-greedy exploration | **Custom 6 × 6 GridWorld** | Python / PyTorch tensor Q-table | [Open project](Q-Learning/README.md) |
| **REINFORCE** | Monte Carlo policy-gradient (REINFORCE) | Gymnasium `CartPole-v1` | PyTorch | [Open project](REINFORCE/README.md) |

> **Important environment clarification:** The Q-Learning notebook currently included in this repository implements a custom 6 × 6 GridWorld environment. It is **not** a MountainCar implementation. MountainCar should only be listed after a separate MountainCar notebook, code, and results have been added.

## Repository structure

```text
Reinforcement-Learning/
├── README.md
│
├── Actor-Critic/
│   ├── README.md
│   ├── requirements.txt
│   ├── Code/
│   │   ├── actor_critic.ipynb
│   │   ├── actor_critic.py
│   │   └── actor_critic_full_code.txt
│   └── Results/
│       ├── results.txt
│       ├── training_curve.png
│       └── evaluation.gif
│
├── Q-Learning/
│   ├── README.md
│   ├── requirements.txt
│   ├── Code/
│   │   ├── qlearning_gridworld.ipynb
│   │   ├── qlearning.py
│   │   └── qlearning_full_code.txt
│   └── Results/
│       ├── results.txt
│       ├── evaluation.gif
│       └── experiment plots
│
└── REINFORCE/
    ├── README.md
    ├── requirements.txt
    ├── Code/
    │   ├── reinforce_cartpole.ipynb
    │   ├── reinforce_cartpole.py
    │   └── reinforce_full_code.txt
    └── Results/
        ├── results.txt
        └── experiment plots
```

## Project descriptions

### 1. Actor-Critic — CartPole-v1

An Actor-Critic implementation with separate neural networks: the Actor parameterizes the action policy, while the Critic estimates the state value. The project includes the original notebook, a standalone Python script, a plain-text copy of the complete source code, training results, a learning curve, and an evaluation visualization.

- Environment: Gymnasium `CartPole-v1`
- Main framework: PyTorch
- Project files: [Code](Actor-Critic/README.md#repository-structure) · [Results and visualizations](Actor-Critic/README.md#recorded-results)
- Full documentation: [Actor-Critic README](Actor-Critic/README.md)

### 2. Q-Learning — Custom GridWorld

A tabular Q-Learning implementation for a deterministic 6 × 6 grid navigation task. The agent learns to navigate from the start cell to the goal while avoiding obstacles. The project uses epsilon-greedy exploration and includes parameter and exploration-strategy comparisons.

- Environment: custom 6 × 6 GridWorld (36 states; four discrete movement actions)
- Main method: tabular, off-policy Q-Learning
- Project files: [Code and results](Q-Learning/README.md#repository-structure)
- Full documentation: [Q-Learning README](Q-Learning/README.md)

### 3. REINFORCE — CartPole-v1

A Monte Carlo policy-gradient implementation. The policy samples actions from a categorical distribution during training, computes discounted episode returns, and updates policy parameters using the REINFORCE objective.

- Environment: Gymnasium `CartPole-v1`
- Main framework: PyTorch
- Project files: [Code and results](REINFORCE/README.md#repository-structure)
- Full documentation: [REINFORCE README](REINFORCE/README.md)

## Getting started

Each subproject has its own `requirements.txt` and run instructions. Open the corresponding project README, install that project's dependencies, and follow its execution instructions. The original Jupyter notebooks are retained alongside standalone Python scripts and plain-text source copies.

## Results and reproducibility

Recorded metrics and figures are documented within each project's `Results/` directory and README. Unless explicitly stated otherwise, the reported results are taken from saved notebook outputs; packaging the repository does not imply that experiments were rerun. Re-execution may produce different results depending on random seeds, package versions, and hardware.

## Scope

This repository is an educational and experimental portfolio of separate algorithm implementations. The three projects use different environments and evaluation protocols, so their reported reward values should not be interpreted as a controlled head-to-head benchmark.
