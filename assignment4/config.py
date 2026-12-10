"""Every experiment setting in one place: paths, seeds, budgets, environment settings,
hyperparameters, and the lists of training runs and evaluations.

All generated output goes to out/. SMOKE = True gives a tiny version of everything in out/runs_smoke/.
"""

from pathlib import Path
from typing import NamedTuple

import torch

SMOKE = False

ENV_ID = "ALE/MsPacman-v5"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_WORKERS = 1  # >1 runs share the hardware, which inflates the recorded runtimes

BASE_DIR = Path(__file__).parent
OUT_DIR = BASE_DIR / "out"
RUNS_DIR = OUT_DIR / ("runs_smoke" if SMOKE else "runs")
FIGURES_DIR = OUT_DIR / "figures"
GIFS_DIR = OUT_DIR / "gifs"

BUDGET = 10_000 if SMOKE else 1_000_000
TRAIN_SEEDS = [0] if SMOKE else [0, 1, 2, 3, 4]
EVAL_SEEDS = [1000, 1001, 1002, 1003]
EPISODES_PER_EVAL_SEED = 2 if SMOKE else 50

CURVE_SEED = 500
CURVE_EPISODES = 1 if SMOKE else 10
CURVE_POINTS = 20

SNAPSHOT_SEEDS = [0]
SNAPSHOT_FRACTIONS = [0, 0.1, 0.25, 0.5]

SAVE_FRAMES = False

SUCCESS_SCORE = 1000
MAX_EVAL_STEPS = 5000
N_STACK = 4

# maze: 0 = the normal first maze, 1-3 = the game's other layouts (see envs.MazeSelect)
SETTINGS = {
    "A": {"sticky": 0.00, "step_penalty": 0.00, "maze": 0},
    "B": {"sticky": 0.25, "step_penalty": 0.00, "maze": 0},
    "C": {"sticky": 0.25, "step_penalty": 0.01, "maze": 0},
    "D": {"sticky": 0.25, "step_penalty": 0.00, "maze": 1},
}

AGENTS = ["ppo", "dqn"]
N_ENVS = {"ppo": 8, "dqn": 1}
EVAL_POLICY = {"ppo": "sampled", "dqn": "greedy"}
HPARAMS = {
    "ppo": {
        "learning_rate": 0.00025,
        "n_steps": 128,
        "batch_size": 256,
        "n_epochs": 4,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.1,
        "ent_coef": 0.01,
        "vf_coef": 0.5,
    },
    "dqn": {
        "learning_rate": 0.00025,
        "buffer_size": 100_000,
        "learning_starts": 10_000,
        "batch_size": 32,
        "gamma": 0.99,
        "train_freq": 4,
        "gradient_steps": 1,
        "target_update_interval": 1_000,
        "exploration_fraction": 0.2,
        "exploration_initial_eps": 1.0,
        "exploration_final_eps": 0.05,
        "optimize_memory_usage": True,
        "replay_buffer_kwargs": {"handle_timeout_termination": False},
    },
}


class TrainRun(NamedTuple):
    algo: str
    setting: str
    seed: int
    tag: str
    overrides: dict

    @property
    def name(self):
        return f"{self.setting}_{self.algo}_seed{self.seed}_{self.tag}"


class EvalJob(NamedTuple):
    run: str
    setting: str
    policy: str  # greedy, sampled or eps<x>

    @property
    def name(self):
        return f"eval_{self.setting}_{self.policy}"


BASE_TAG = "base_1m"

PART2_RUNS = [
    TrainRun(algo, setting, seed, BASE_TAG, {})
    for setting in ["A", "B", "C"]
    for algo in AGENTS
    for seed in TRAIN_SEEDS
]

# Part 3: the default value of each sweep is the Part 2 run
SWEEP_SETTING = "A"
SWEEPS = {
    "exploration": {
        "algo": "dqn",
        "param": "exploration_fraction",
        "values": [0.05, 0.5],
    },
    "horizon": {"algo": "ppo", "param": "gamma", "values": [0.9, 0.999]},
    "entropy": {"algo": "ppo", "param": "ent_coef", "values": [0.0, 0.05]},
    "update_size": {
        "algo": "ppo",
        "param": "learning_rate",
        "values": [2.5e-5, 2.5e-3],
    },
    "data_reuse": {"algo": "ppo", "param": "n_epochs", "values": [1, 10]},
}
PART3_RUNS = [  # seed-major: an interrupted sweep stays balanced
    TrainRun(
        sweep["algo"],
        SWEEP_SETTING,
        seed,
        f"{sweep['param']}_{value}",
        {sweep["param"]: value},
    )
    for seed in TRAIN_SEEDS
    for sweep in SWEEPS.values()
    for value in sweep["values"]
]

DIAGNOSTIC_EPS = [0.01, 0.05]

TRAIN_RUNS = PART2_RUNS + PART3_RUNS
EVAL_JOBS = (
    [EvalJob(r.name, r.setting, EVAL_POLICY[r.algo]) for r in TRAIN_RUNS]
    + [
        EvalJob(r.name, "D", EVAL_POLICY[r.algo])
        for r in PART2_RUNS
        if r.setting == "B"
    ]
    + [
        EvalJob(r.name, "A", f"eps{eps}")
        for r in PART2_RUNS
        if r.setting == "A" and r.algo == "dqn"
        for eps in DIAGNOSTIC_EPS
    ]
)
RANDOM_SETTINGS = ["B", "D"]

if __name__ == "__main__":
    print(f"device {DEVICE} | smoke {SMOKE} | runs in {RUNS_DIR}")
    print(
        f"training runs: {len(TRAIN_RUNS)} (Part 2: {len(PART2_RUNS)}, Part 3: {len(PART3_RUNS)})"
    )
    print(f"evaluations: {len(EVAL_JOBS)} + random baseline on {RANDOM_SETTINGS}")
