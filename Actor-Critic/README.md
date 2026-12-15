# Actor-Critic for CartPole-v1

An implementation of the **Actor-Critic** reinforcement-learning method using **PyTorch** and **Gymnasium**. The project trains separate policy (Actor) and value-estimation (Critic) neural networks to balance the pole in the `CartPole-v1` control environment.

## Project at a glance

| Item | Description |
|---|---|
| Method | Actor-Critic |
| Environment | Gymnasium `CartPole-v1` |
| Framework | PyTorch |
| Policy network | Actor: state-to-action logits |
| Value network | Critic: state-value estimate `V(s)` |
| Training policy | Categorical sampling from Actor logits |
| Evaluation policy | Greedy action selection (`argmax`) |
| Observation space | 4 continuous state variables |
| Action space | 2 discrete actions |

## Method

The implementation uses two independent neural networks:

- **Actor:** receives the environment state and produces logits for the available actions. During training, an action is sampled from the corresponding categorical distribution.
- **Critic:** estimates the value of the current state. Its prediction is used to form an advantage estimate that guides the Actor update.

For each episode, discounted returns are computed and standardized. The advantage is calculated as the standardized return minus the detached Critic prediction. The Actor is optimized with a log-probability/advantage objective, while the Critic is optimized with Huber loss. Both networks use Adam optimizers and gradient clipping.

### Network architecture

Each network has one fully connected hidden layer with 128 units and ReLU activation.

- Actor: `4 → 128 → 2` (action logits)
- Critic: `4 → 128 → 1` (state-value estimate)

## Training configuration

| Hyperparameter | Value |
|---|---:|
| Random seed | 42 |
| Discount factor (`gamma`) | 0.99 |
| Actor learning rate | 0.001 |
| Critic learning rate | 0.001 |
| Hidden layer width | 128 |
| Maximum steps per episode | 500 |
| Moving-average window | 100 episodes |
| Solving threshold | 475 average reward |
| Critic loss | Huber loss (`reduction="sum"`) |
| Gradient clipping | Maximum norm 1.0 |
| Evaluation episodes | 20 |

The training loop stops when the mean reward over the latest 100 episodes reaches at least 475, or when the maximum episode budget is reached.

## Recorded results

The following values are taken from the saved outputs of the uploaded notebook. The package-preparation process did **not** rerun training.

| Metric | Recorded value |
|---|---:|
| Episode at which the solving criterion was reached | **814** |
| 100-episode rolling average at termination | **475.95** |
| Greedy evaluation episodes | 20 |
| Mean greedy evaluation reward | **494.35** |
| Standard deviation of evaluation reward | **24.63** |
| Reward in the recorded GIF episode | **500.0** |
| Frames in the recorded GIF | 126 |

### Training curve

The chart shows per-episode reward, the rolling average over the latest 100 episodes, and the 475-point solving threshold.

![Actor-Critic training curve](Results/training_curve.png)

### Trained-agent demonstration

The GIF is the recorded greedy-policy demonstration from the notebook output.

![CartPole trained-agent demonstration](Results/evaluation.gif)

For the full numerical summary, see [`Results/results.txt`](Results/results.txt).

## Repository structure

```text
Actor-Critic/
├── README.md
├── requirements.txt
├── Code/
│   ├── actor_critic.ipynb
│   ├── actor_critic.py
│   └── actor_critic_full_code.txt
└── Results/
    ├── results.txt
    ├── training_curve.png
    └── evaluation.gif
```

## Run the project

### 1. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS / Linux:

```bash
source .venv/bin/activate
```

### 2. Install dependencies

Run this command from the `Actor-Critic` directory:

```bash
pip install -r requirements.txt
```

### 3. Train, evaluate, and save artifacts

Run from the `Actor-Critic` directory:

```bash
python Code/actor_critic.py
```

The script writes generated artifacts to `Results/`, including the training curve, GIF demonstration, model checkpoint, training history, and a runtime summary. A new run may produce different results depending on the software stack and execution device.

Alternatively, open [`Code/actor_critic.ipynb`](Code/actor_critic.ipynb) in Jupyter Notebook or JupyterLab and execute its cells in order. The notebook is retained as supplied, including its original setup cells and recorded outputs.

## Reproducibility notes and scope

- The saved notebook output reports a CPU run, NumPy `1.26.4`, and PyTorch `2.14.1+cpu`.
- The training run uses seed 42; the evaluation episodes use fixed episode-specific seeds.
- The reported evaluation is a 20-episode assessment of one trained model. It should not be interpreted as a multi-seed statistical benchmark.
- The results in `Results/results.txt` document the uploaded notebook run. Re-executing the script creates a separate runtime summary in `Results/results_runtime.txt`.

## Contents

- [`Code/actor_critic.py`](Code/actor_critic.py) — standalone Python implementation.
- [`Code/actor_critic.ipynb`](Code/actor_critic.ipynb) — Jupyter notebook with the original code and saved outputs.
- [`Code/actor_critic_full_code.txt`](Code/actor_critic_full_code.txt) — complete source code in plain-text format for easy viewing and copying.
- [`Results/results.txt`](Results/results.txt) — recorded training and evaluation results.
- [`Results/training_curve.png`](Results/training_curve.png) — training reward plot.
- [`Results/evaluation.gif`](Results/evaluation.gif) — trained-agent visual demonstration.
