"""Shared helpers: playing evaluation episodes, summarising them, file I/O and the worker pool."""

import contextlib
import csv
import json
import os
import platform
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import ale_py
import gymnasium as gym
import numpy as np
import stable_baselines3 as sb3
import torch
from stable_baselines3 import DQN, PPO

from config import EVAL_POLICY
from envs import make_env

ALGOS = {"ppo": PPO, "dqn": DQN}


def action_scores(model, algo, obs):
    """Q-values (DQN) or action probabilities (PPO) for a single observation."""
    with torch.no_grad():
        obs_t, _ = model.policy.obs_to_tensor(obs)
        if algo == "dqn":
            return model.q_net(obs_t)[0].cpu().numpy()
        return model.policy.get_distribution(obs_t).distribution.probs[0].cpu().numpy()


def choose_action(policy, scores, rng, n_actions):
    """greedy: argmax. sampled: draw from the PPO probabilities. eps<x>: greedy, but a uniform
    random action with probability x. random: uniform random (scores unused)."""
    if policy == "random":
        return int(rng.integers(n_actions))
    if policy == "sampled":
        return int(rng.choice(n_actions, p=scores / scores.sum()))
    if policy.startswith("eps") and rng.random() < float(policy[3:]):
        return int(rng.integers(n_actions))
    return int(np.argmax(scores))


def play_episodes(
    model,
    algo,
    setting,
    seeds,
    episodes_per_seed,
    policy,
    record=False,
    save_frames=False,
):
    """Play episodes_per_seed consecutive evaluation episodes on each seed, with frozen weights.

    Returns (episodes, trace). episodes: one dict per episode. trace (only if record): one entry per
    step, concatenated over all episodes; trace["episode"][t] is the index into episodes.
    """
    episodes = []
    trace = {k: [] for k in ("episode", "actions", "rewards", "scores", "frames")}
    for seed in seeds:
        env = make_env(setting, n_envs=1, seed=seed, training=False)
        rng = np.random.default_rng(seed)
        obs = env.reset()
        n_done = 0
        while n_done < episodes_per_seed:
            scores = action_scores(model, algo, obs) if model is not None else None
            action = choose_action(policy, scores, rng, env.action_space.n)
            if record:
                trace["episode"].append(len(episodes))
                trace["actions"].append(action)
                if scores is not None:
                    trace["scores"].append(scores)
                if save_frames:
                    trace["frames"].append(obs[0, :, :, -3:].copy())
            obs, rewards, dones, infos = env.step([action])
            if record:
                trace["rewards"].append(float(rewards[0]))
            if dones[0]:
                info = infos[0]
                episodes.append(
                    {
                        "eval_seed": seed,
                        "episode": n_done,
                        "outcome": info["outcome"],
                        "score": info["score"],
                        "length": info["length"],
                        "lives_lost": info["lives_lost"],
                    }
                )
                n_done += 1
        env.close()
    return episodes, {k: np.array(v) for k, v in trace.items() if v}


def load_trace(run_dir, eval_name, eval_seed, episode):
    """Recorded steps of one evaluation episode: actions, rewards, scores [, frames].

    Reads either <eval_name>_traces.npz (all episodes in one file) or a
    traces_<setting>_<policy>/ folder with one seed<s>_ep<k>.npz per episode.
    """
    folder = run_dir / f"traces_{eval_name.removeprefix('eval_')}"
    if folder.exists():
        with np.load(folder / f"seed{eval_seed}_ep{episode:03d}.npz") as trace:
            return dict(trace)
    rows = read_csv(run_dir / f"{eval_name}.csv")
    row = next(
        i
        for i, r in enumerate(rows)
        if int(r["eval_seed"]) == eval_seed and int(r["episode"]) == episode
    )
    with np.load(run_dir / f"{eval_name}_traces.npz") as trace:
        mask = trace["episode"] == row
        return {k: trace[k][mask] for k in trace.files if k != "episode"}


def replay_episode(run_dir, setting, eval_seed, episode):
    """Replay one evaluation episode from its recorded actions.

    Episodes on an evaluation seed are played back to back, so the earlier episodes on the
    seed are replayed first. Returns the recorded trace plus, for every step, the raw screen
    before the action (frames), the RAM (ram) and the lives left (lives). Raises if the
    replayed score or length differs from the evaluation CSV.
    """
    algo = read_json(run_dir / "config.json")["algo"]
    eval_name = f"eval_{setting}_{EVAL_POLICY[algo]}"
    env = make_env(setting, n_envs=1, seed=eval_seed, training=False)
    ale = env.venv.envs[0].unwrapped.ale
    env.reset()
    for earlier in range(episode):
        for action in load_trace(run_dir, eval_name, eval_seed, earlier)["actions"]:
            env.step([action])

    trace = load_trace(run_dir, eval_name, eval_seed, episode)
    frames, ram, lives, score = [], [], [], 0.0
    for action in trace["actions"]:
        frames.append(ale.getScreenRGB())
        ram.append(ale.getRAM())
        lives.append(ale.lives())
        _, rewards, dones, _ = env.step([action])
        score += float(rewards[0])
    env.close()

    expected = next(
        r
        for r in read_csv(run_dir / f"{eval_name}.csv")
        if int(r["eval_seed"]) == eval_seed and int(r["episode"]) == episode
    )
    if (
        not dones[0]
        or score != float(expected["score"])
        or len(trace["actions"]) != int(expected["length"])
    ):
        raise RuntimeError(
            f"replay of {run_dir.name} {eval_name} {eval_seed}/{episode} diverged"
        )
    return {
        **trace,
        "frames": np.array(frames),
        "ram": np.array(ram),
        "lives": np.array(lives),
    }


def summarize_episodes(episodes):
    def mean_len(outcome):
        lengths = [e["length"] for e in episodes if e["outcome"] == outcome]
        return float(np.mean(lengths)) if lengths else float("nan")

    n = len(episodes)
    return {
        "episodes": n,
        "success_rate": sum(e["outcome"] == "success" for e in episodes) / n,
        "failure_rate": sum(e["outcome"] == "failure" for e in episodes) / n,
        "timeout_rate": sum(e["outcome"] == "timeout" for e in episodes) / n,
        "mean_return": float(np.mean([e["score"] for e in episodes])),
        "len_success": mean_len("success"),
        "len_failure": mean_len("failure"),
        "distinct_games": len({(e["score"], e["length"]) for e in episodes}),
    }


def write_csv(path, rows, append=False):
    exists = Path(path).exists()
    with open(path, "a" if append else "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if not (append and exists):
            writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, default=str))


def env_info(device):
    """Hardware and software record, saved with every run."""
    hardware = {
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "cores": os.cpu_count(),
        "device": str(device),
    }
    if torch.cuda.is_available():
        hardware["gpu"] = torch.cuda.get_device_name(0)
    versions = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "sb3": sb3.__version__,
        "gymnasium": gym.__version__,
        "ale_py": ale_py.__version__,
    }
    return hardware, versions


def run_pool(job, items, workers):
    """Run job(item) -> (name, status) for every item. Returns the names that failed.
    workers=1 runs in this process; otherwise one process per job, one torch thread each."""
    failed = []

    def report(i, name, status):
        print(f"[{i}/{len(items)}] {name}: {status}", flush=True)
        if not status.startswith(("ok", "skipped")):
            failed.append(name)

    if workers == 1:
        for i, item in enumerate(items, 1):
            report(i, *job(item))
        return failed

    with ProcessPoolExecutor(
        max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)
    ) as pool:
        futures = {pool.submit(job, item): item for item in items}
        for i, f in enumerate(as_completed(futures), 1):
            try:
                name, status = f.result()
            except Exception as e:  # noqa: BLE001
                name, status = str(futures[f]), f"CRASHED: {type(e).__name__}: {e}"
            report(i, name, status)
    return failed


@contextlib.contextmanager
def log_to(path):
    """Send everything printed inside the block to a file."""
    with (
        open(path, "w") as f,
        contextlib.redirect_stdout(f),
        contextlib.redirect_stderr(f),
    ):
        yield
