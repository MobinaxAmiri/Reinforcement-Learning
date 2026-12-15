# REINFORCE on CartPole-v1

A PyTorch implementation of the **REINFORCE Monte Carlo policy-gradient algorithm** on Gymnasium's `CartPole-v1` control task.

This project is part of the broader [Reinforcement-Learning](../README.md) portfolio, alongside Actor-Critic and Q-Learning implementations.

## Overview

REINFORCE is an on-policy policy-gradient method. The agent samples actions from a categorical policy, records the log-probabilities and rewards throughout an episode, computes discounted Monte Carlo returns, and updates the policy parameters using the episode's return-weighted log-probabilities.

The policy is represented by a compact fully connected neural network:

- **Input:** 4-dimensional CartPole observation
- **Hidden layer:** 128 units with ReLU activation
- **Output:** 2 action logits, interpreted as a categorical policy

## Environment

| Property | Value |
|---|---|
| Environment | `CartPole-v1` |
| Library | Gymnasium |
| Observation space | 4 continuous values |
| Action space | 2 discrete actions |
| Episode time limit | 500 steps |

## Repository structure

```text
REINFORCE/
├── README.md
├── requirements.txt
├── .gitignore
├── Code/
│   ├── reinforce_cartpole.ipynb
│   ├── reinforce_cartpole.py
│   └── reinforce_full_code.txt
└── Results/
    ├── results.txt
    ├── reinforce_training_curve.png
    ├── plot_reward_spread.png
    ├── plot_loss.png
    ├── plot_trajectory.png
    └── plot_policy_map.png
```

The GIF and model checkpoint are runtime outputs described below. They were not embedded as binary attachments in the supplied notebook.

## Method

1. Initialize a policy network that maps observations to action logits.
2. Sample actions from a `Categorical` distribution during training.
3. Store each selected action's log-probability and the corresponding reward.
4. Compute discounted returns in reverse temporal order using the discount factor.
5. Normalize the returns within the episode when more than one return is present.
6. Minimize the negative sum of log-probability times return.
7. Apply gradient clipping and update the policy using Adam.

During evaluation, the policy uses greedy action selection (`argmax`) rather than sampling.

## Training configuration

| Parameter | Value |
|---|---:|
| Random seed | 42 |
| Maximum episodes | 1,200 |
| Learning rate | 0.001 |
| Discount factor (`gamma`) | 0.99 |
| Hidden layer width | 128 |
| Optimizer | Adam |
| Gradient clipping max norm | 1.0 |
| Training stopping threshold | 475 |
| Stopping window | 100 episodes |

## Experimental results

The figures below are extracted from the saved outputs of the supplied notebook. The experiment was **not rerun** during package preparation.

| Measure | Recorded result |
|---|---:|
| Training episodes completed | 1,200 |
| Last reported 100-episode average | 450.2 |
| Training stopping criterion | Not reached |
| Independent evaluation episodes | 20 |
| Mean evaluation reward | 500.00 |
| Evaluation reward standard deviation | 0.00 |

**Result interpretation:** the 20-episode greedy evaluation achieved a mean reward of 500.00 with a standard deviation of 0.00. Separately, the training run reached its 1,200-episode limit without satisfying the configured rolling-average stopping threshold of 475. These are distinct observations and should not be conflated.

## Training visualizations

### Training reward

![REINFORCE training curve](Results/reinforce_training_curve.png)

### Reward mean and spread

![Reward mean and spread](Results/plot_reward_spread.png)

### Policy loss

![Policy loss](Results/plot_loss.png)

### Cart and pole trajectory

![CartPole trajectory](Results/plot_trajectory.png)

### Learned policy map

![Learned policy map](Results/plot_policy_map.png)

## Installation

Python 3.9 or later is recommended.

```bash
pip install -r requirements.txt
```

## Run the project

Run the notebook interactively:

```bash
jupyter notebook Code/reinforce_cartpole.ipynb
```

Or run the standalone script:

```bash
python Code/reinforce_cartpole.py
```

The standalone script writes the training curve, analysis plots, model checkpoint, and GIF to the `Results/` directory. Running the full experiment performs training and can take time depending on the hardware.

## Reproducibility notes

- The notebook sets Python, NumPy, and PyTorch random seeds to `42`.
- Evaluation uses separate environment reset seeds derived from `42`.
- Training uses stochastic categorical action sampling; evaluation uses greedy actions.
- Exact results can vary across library versions and hardware backends.

## Runtime-generated artifacts

The saved notebook output reports that these files were generated during the original run:

- `reinforce_cartpole_model.pth`
- `reinforce_cartpole.gif`

The uploaded `.ipynb` contains the code that produces these files, but the binary files themselves were not embedded in the uploaded notebook. They are therefore not included in this repository package. Re-running the notebook or script generates them under `Results/`.

## Scope and limitations

This implementation uses episode-level Monte Carlo returns and does not include a learned value baseline. The recorded training run did not meet its configured rolling-average stopping threshold within 1,200 episodes, even though the separate greedy evaluation reached the maximum episode reward in all 20 evaluation episodes. The evaluation result should therefore be interpreted alongside the training curve and the stated evaluation protocol.

## Related projects

- [Actor-Critic](../Actor-Critic/README.md)
- [Q-Learning](../Q-Learning/README.md)
