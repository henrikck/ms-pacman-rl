"""Evaluate every job in config.EVAL_JOBS, plus the random-agent baseline.
Weights are frozen; no parameter updates. Finished evaluations (summary JSON exists) are skipped.

Policies: DQN greedy (argmax Q), PPO sampled from its action probabilities. The Part 3 diagnostic
adds eps<x>: greedy DQN with probability x of a uniform random action.

Output per evaluation, in the run's folder (name = eval_<setting>_<policy>):
    <name>.csv          one row per episode: eval_seed, episode, outcome, score, length, lives_lost
    <name>.json         summary (written last: its existence means finished)
    <name>_traces.npz   every step of every episode: episode (row in the CSV), actions,
                        rewards, scores (Q-values or probabilities) [, frames]
    <name>.log          printed output
Random baseline: out/runs/random_<setting>.csv / .json
"""

import time
import traceback

import numpy as np

from config import (
    DEVICE,
    EPISODES_PER_EVAL_SEED,
    EVAL_JOBS,
    EVAL_SEEDS,
    N_WORKERS,
    RANDOM_SETTINGS,
    RUNS_DIR,
    SAVE_FRAMES,
    SMOKE,
    EvalJob,
)
from utils import (
    ALGOS,
    log_to,
    play_episodes,
    read_json,
    run_pool,
    summarize_episodes,
    write_csv,
    write_json,
)


def evaluate(job: EvalJob):
    """Evaluate one trained agent on EVAL_SEEDS x EPISODES_PER_EVAL_SEED episodes. Returns the summary."""
    run_dir = RUNS_DIR / job.run
    cfg = read_json(run_dir / "config.json")
    model = ALGOS[cfg["algo"]].load(run_dir / "model.zip", device=DEVICE)

    t0 = time.time()
    episodes, trace = play_episodes(
        model,
        cfg["algo"],
        job.setting,
        EVAL_SEEDS,
        EPISODES_PER_EVAL_SEED,
        job.policy,
        record=True,
        save_frames=SAVE_FRAMES,
    )
    runtime = time.time() - t0

    np.savez_compressed(run_dir / f"{job.name}_traces.npz", **trace)
    write_csv(run_dir / f"{job.name}.csv", episodes)
    summary = {
        "run": job.run,
        "algo": cfg["algo"],
        "train_setting": cfg["setting"],
        "eval_setting": job.setting,
        "policy": job.policy,
        "seed": cfg["seed"],
        "tag": cfg["tag"],
        "interactions": cfg["interactions"],
        "runtime_train_s": cfg["runtime_train_s"],
        "runtime_eval_s": round(runtime, 1),
        "device": DEVICE,
        **summarize_episodes(episodes),
    }
    write_json(
        run_dir / f"{job.name}.json", summary
    )  # last: marks the evaluation finished
    print(summary)
    return summary


def eval_job(job: EvalJob):
    name = f"{job.run} {job.name}"
    run_dir = RUNS_DIR / job.run
    if (run_dir / f"{job.name}.json").exists():
        return name, "skipped"
    if not (run_dir / "model.zip").exists():
        return name, "FAILED: model not trained yet"
    with log_to(run_dir / f"{job.name}.log"):
        try:
            s = evaluate(job)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            return name, f"FAILED (see {job.name}.log)"
    return (
        name,
        f"ok | success {s['success_rate']:.2f} | failure {s['failure_rate']:.2f} | score {s['mean_return']:.0f}",
    )


def random_baseline(setting):
    """Uniform random actions under the same evaluation protocol, as a reference for a setting."""
    episodes, _ = play_episodes(
        None, None, setting, EVAL_SEEDS, EPISODES_PER_EVAL_SEED, "random"
    )
    write_csv(RUNS_DIR / f"random_{setting}.csv", episodes)
    summary = {
        "algo": "random",
        "eval_setting": setting,
        **summarize_episodes(episodes),
    }
    write_json(RUNS_DIR / f"random_{setting}.json", summary)
    print(
        f"random {setting}: success {summary['success_rate']:.2f} | score {summary['mean_return']:.0f}"
    )


def main():
    mode = " [SMOKE]" if SMOKE else ""
    print(f"Evaluating {len(EVAL_JOBS)} agents on {N_WORKERS} workers{mode}")
    failed = run_pool(eval_job, EVAL_JOBS, N_WORKERS)
    for setting in RANDOM_SETTINGS:
        if not (RUNS_DIR / f"random_{setting}.json").exists():
            random_baseline(setting)
    if failed:
        print(f"\n{len(failed)} evaluations failed:\n" + "\n".join(failed))


if __name__ == "__main__":
    main()
