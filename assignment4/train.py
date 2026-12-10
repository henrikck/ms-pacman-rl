"""Train every run in config.TRAIN_RUNS. Finished runs (model.zip exists) are skipped.

Output per run, in out/runs/<setting>_<algo>_seed<seed>_<tag>/:
    config.json              setting, hyperparameters, interactions, runtime, hardware, versions
    model.zip                final weights (written last: its existence means the run finished)
    curve.csv                learning curve: evaluation every BUDGET / CURVE_POINTS interactions
    progress.csv             SB3 training statistics (loss, KL, clip fraction, entropy, epsilon)
    train_<rank>.monitor.csv one row per training episode (one life), raw score, per parallel env
    snapshot_<N>.pt          policy weights after N interactions (SNAPSHOT_SEEDS only)
    train.log                printed output
"""

import time
import traceback

import torch
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.logger import configure

from config import (
    BUDGET,
    CURVE_EPISODES,
    CURVE_POINTS,
    CURVE_SEED,
    DEVICE,
    EVAL_POLICY,
    EVAL_SEEDS,
    HPARAMS,
    MAX_EVAL_STEPS,
    N_ENVS,
    N_STACK,
    N_WORKERS,
    RUNS_DIR,
    SETTINGS,
    SMOKE,
    SNAPSHOT_FRACTIONS,
    SNAPSHOT_SEEDS,
    SUCCESS_SCORE,
    TRAIN_RUNS,
    TrainRun,
)
from envs import make_env
from utils import (
    ALGOS,
    env_info,
    log_to,
    play_episodes,
    run_pool,
    summarize_episodes,
    write_csv,
    write_json,
)


class CurveCallback(BaseCallback):
    """Every `every` interactions: CURVE_EPISODES evaluation games on CURVE_SEED, appended to curve.csv.
    The evaluation time is tracked so it can be left out of the training runtime."""

    def __init__(self, algo, setting, path, every):
        super().__init__()
        self.algo, self.setting, self.path, self.every = algo, setting, path, every
        self.next_eval, self.eval_time = every, 0.0

    def _on_step(self):
        if self.num_timesteps >= self.next_eval:
            t0 = time.time()
            episodes, _ = play_episodes(
                self.model,
                self.algo,
                self.setting,
                [CURVE_SEED],
                CURVE_EPISODES,
                EVAL_POLICY[self.algo],
            )
            self.eval_time += time.time() - t0
            row = {"interactions": self.num_timesteps, **summarize_episodes(episodes)}
            write_csv(self.path, [row], append=True)
            self.next_eval += self.every
        return True


class SnapshotCallback(BaseCallback):
    """Save the policy weights once the interaction count reaches each value in `at`."""

    def __init__(self, run_dir, at):
        super().__init__()
        self.run_dir, self.at = run_dir, sorted(at)

    def _on_step(self):
        if self.at and self.num_timesteps >= self.at[0]:
            torch.save(
                self.model.policy.state_dict(),
                self.run_dir / f"snapshot_{self.at.pop(0)}.pt",
            )
        return True


def train(run: TrainRun):
    """Train one agent. Returns the training runtime in seconds (curve evaluations excluded)."""
    run_dir = RUNS_DIR / run.name
    hparams = {**HPARAMS[run.algo], **run.overrides}

    env = make_env(
        run.setting,
        N_ENVS[run.algo],
        run.seed,
        training=True,
        monitor_path=run_dir / "train",
    )
    model = ALGOS[run.algo](
        "CnnPolicy", env, seed=run.seed, verbose=0, device=DEVICE, **hparams
    )
    model.set_logger(configure(str(run_dir), ["csv"]))
    curve = CurveCallback(
        run.algo, run.setting, run_dir / "curve.csv", every=BUDGET // CURVE_POINTS
    )
    snapshots = (
        [int(f * BUDGET) for f in SNAPSHOT_FRACTIONS]
        if run.seed in SNAPSHOT_SEEDS
        else []
    )

    print(f"{run.name}: training for {BUDGET} interactions on {DEVICE}", flush=True)
    t0 = time.time()
    model.learn(
        total_timesteps=BUDGET,
        callback=CallbackList([curve, SnapshotCallback(run_dir, snapshots)]),
    )
    runtime = time.time() - t0 - curve.eval_time
    env.close()

    hardware, versions = env_info(model.device)
    record = {
        "algo": run.algo,
        "setting": run.setting,
        "seed": run.seed,
        "tag": run.tag,
        "budget": BUDGET,
        "interactions": int(model.num_timesteps),
        "runtime_train_s": round(runtime, 1),
        "n_envs": N_ENVS[run.algo],
        "snapshots": snapshots,
        "hparams": hparams,
        "settings": SETTINGS[run.setting],
        "success_score": SUCCESS_SCORE,
        "max_eval_steps": MAX_EVAL_STEPS,
        "eval_seeds": EVAL_SEEDS,
        "hardware": hardware,
        "versions": versions,
        "observation_mode": "rgb",
        "observation_shape": list(model.observation_space.shape),
        "frame_stack": N_STACK,
    }
    write_json(run_dir / "config.json", record)
    model.save(run_dir / "model.zip")  # last: marks the run finished
    return runtime


def train_job(run: TrainRun):
    run_dir = RUNS_DIR / run.name
    if (run_dir / "model.zip").exists():
        return run.name, "skipped"
    run_dir.mkdir(parents=True, exist_ok=True)
    with log_to(run_dir / "train.log"):
        try:
            runtime = train(run)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            return run.name, "FAILED (see train.log)"
    return run.name, f"ok ({runtime:.0f}s)"


def main():
    mode = " [SMOKE]" if SMOKE else ""
    print(
        f"Training {len(TRAIN_RUNS)} runs on {N_WORKERS} workers{mode}, budget {BUDGET}, device {DEVICE}"
    )
    failed = run_pool(train_job, TRAIN_RUNS, N_WORKERS)
    if failed:
        print(f"\n{len(failed)} runs failed:\n" + "\n".join(failed))


if __name__ == "__main__":
    main()
