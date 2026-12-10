# Ms. Pac-Man: DQN vs PPO

Deep reinforcement learning agents for Atari **Ms. Pac-Man**, comparing **DQN** and **PPO** from Stable-Baselines3 across four environment settings, with sticky actions, reward shaping and an unseen game mode. Every trained agent is evaluated on the same fixed seeds, and individual games are replayed as annotated GIFs.

**[▶ Explore the interactive results](https://henrikck.github.io/ms-pacman-rl/)**

> Group project in **Data-Driven Software** at NTNU, autumn 2026 (assignment 4).

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-DQN_%7C_PPO-blue)
![Gymnasium](https://img.shields.io/badge/Gymnasium-ALE%2FMsPacman--v5-0081A5)
![uv](https://img.shields.io/badge/uv-managed-DE5FE9)

<p align="center">
  <img src="docs/img/dqn-best.gif" alt="DQN agent playing Ms. Pac-Man, scoring 4,570 points" height="420">
  &nbsp;&nbsp;
  <a href="https://henrikck.github.io/ms-pacman-rl/"><img src="docs/img/results-hero.jpg" alt="Results site" height="420"></a>
</p>
<p align="center"><sub>Best episode: a DQN agent scoring 4,570 points in a game mode it never trained on.</sub></p>

## Results

From the first full experiment round: 100 agents trained for 200,000 steps each (5 seeds per configuration) and 22,000 evaluation episodes.

![Mean evaluation score by setting](docs/img/scores-by-setting.jpg)

| Setting | What changes | DQN mean | PPO mean |
|---|---|---:|---:|
| **A** Deterministic + bonus | No sticky actions, +500 shaping bonus at 1,000 points | 828 | 124 |
| **B** Standard | 25 % sticky actions | 1,046 | 190 |
| **C** Step penalty | Small penalty for every step | 929 | 150 |
| **D** Unseen game mode | Evaluate the B agents on a different game mode | **1,204** | 286 |

**What we found**

- **DQN wins every setting**, by 4–7× on mean score.
- **PPO collapses onto a fixed route.** 47 of 55 PPO agents scored exactly the same in all 200 evaluation episodes. The greedy policy plays one path and the seed barely matters.
- **DQN generalizes.** Agents trained on B scored *higher* on the unseen game mode than on B itself, and survived about 2.7× longer.
- **The defaults held up.** In a one-at-a-time hyperparameter sweep, no DQN change beat the defaults. For PPO only 10 epochs per update helped (242 vs 190).

![Hyperparameter sweep](docs/img/hyperparameters.jpg)

The [results site](https://henrikck.github.io/ms-pacman-rl/) has the full breakdown, a table of all 110 evaluations and replays of the best, median and worst game for every setting.

## How it works

```mermaid
flowchart LR
    C["config.py<br/>settings A–D, seeds,<br/>budgets, hyperparameters"] --> T["train.py<br/>DQN / PPO with SB3<br/>parallel workers"]
    E["envs.py<br/>sticky actions, step penalty,<br/>maze select, success/timeout"] --> T
    T --> EV["eval.py<br/>fixed eval seeds +<br/>random baseline"]
    EV --> A["analyze.py<br/>tables, learning curves"]
    EV --> G["gifs.py<br/>annotated replays"]
```

- **Environment wrappers** (`envs.py`) add sticky actions, a per-step penalty, maze selection and success/failure/timeout signals on top of `ALE/MsPacman-v5` with 4-frame stacking.
- **Reproducible evaluation**: every agent plays the same environment seeds, and every episode's actions are recorded, so any game can be replayed frame by frame as a GIF.
- **Resumable pipeline**: each script skips finished work, and `SMOKE = True` in `config.py` runs a tiny version of everything for testing.

## Run it

```bash
git clone https://github.com/henrikck/ms-pacman-rl.git
cd ms-pacman-rl
uv sync

cd assignment4
python train.py     # all training runs     -> out/runs/<run>/
python eval.py      # all evaluations       -> out/runs/<run>/eval_*
python analyze.py   # tables and figures    -> out/figures/
```

See [`assignment4/README.md`](assignment4/README.md) for details. The code in `assignment4/` is the final, cleaned-up pipeline, which uses a larger training budget (`BUDGET` in `config.py`) than the 200,000-step round shown on the results site.

## Repository layout

```
├── assignment4/        # training, evaluation, analysis and GIF pipeline
│   ├── config.py       # settings A–D, seeds, budgets, hyperparameters, sweeps
│   ├── envs.py         # environment wrappers
│   ├── train.py · eval.py · analyze.py · gifs.py · utils.py
│   └── part4_*.ipynb   # episode-level analysis of agent decisions
└── docs/               # the results site (GitHub Pages): index.html, data and GIF replays
```

## Team

[Henrik Christoffer Kran](https://github.com/henrikck), Sigurd Wikdahl Schønfelder, Gaute Aasmo and Kristoffer Vollebæk.
