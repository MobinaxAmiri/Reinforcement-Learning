# Reinforcement Learning

A portfolio collection of practical reinforcement-learning implementations, organized by algorithm and benchmark environment. Each module is maintained as a self-contained project with source code, a Jupyter notebook, experiment results, and visual demonstrations where available.

## Project modules

| Algorithm | Environment | Status |
|---|---|---|
| [Actor-Critic](Actor-Critic/README.md) | Gymnasium `CartPole-v1` | Available |
| Q-Learning | MountainCar | Planned — implementation and results will be added |
| REINFORCE | Gymnasium `CartPole-v1` | Planned — implementation and results will be added |

## Repository organization

```text
Reinforcement-Learning/
├── README.md
├── Actor-Critic/
│   ├── README.md
│   ├── requirements.txt
│   ├── Code/
│   └── Results/
├── Q-Learning/       # to be added
└── REINFORCE/        # to be added
```

Each algorithm has its own directory so that its implementation, dependencies, documentation, and experimental artifacts remain separate and easy to review.

## Actor-Critic: available now

The first module implements Actor-Critic with separate Actor and Critic neural networks in PyTorch. It is trained and evaluated in Gymnasium's `CartPole-v1` environment. The saved notebook run reached the training success criterion at episode 814 and achieved a mean greedy evaluation reward of 494.35 over 20 episodes.

See the [Actor-Critic project documentation](Actor-Critic/README.md) for the architecture, hyperparameters, reproducibility instructions, numerical results, training plot, and GIF demonstration.

## Algorithms covered

- **Actor-Critic:** combines a policy (Actor) with a value estimator (Critic).
- **Q-Learning:** a value-based temporal-difference method planned for the MountainCar environment.
- **REINFORCE:** a Monte Carlo policy-gradient method planned for CartPole-v1.

The Q-Learning and REINFORCE sections will be completed after their corresponding code and experiment outputs are added.
