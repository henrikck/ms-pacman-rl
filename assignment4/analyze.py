"""Tables and figures from finished runs. Every number is summarised across trained agents
(mean and SD over training seeds), never over pooled episodes.

    out/runs/summary.csv             Part 2: every (tag, train setting, eval setting, algo, policy) group
    out/runs/part3_summary.csv       Part 3: one row per sweep value
    out/runs/diagnostic_summary.csv  Part 3 diagnostic: greedy vs eps-greedy, per DQN agent
    out/figures/*.png                each with a .sources.txt listing the runs it was drawn from
"""

import matplotlib.pyplot as plt
import numpy as np

from config import (
    BASE_TAG,
    CURVE_EPISODES,
    CURVE_SEED,
    DIAGNOSTIC_EPS,
    EVAL_POLICY,
    FIGURES_DIR,
    HPARAMS,
    RUNS_DIR,
    SWEEP_SETTING,
    SWEEPS,
)
from utils import read_csv, read_json, write_csv

METRICS = [
    "success_rate",
    "failure_rate",
    "timeout_rate",
    "mean_return",
    "len_success",
    "len_failure",
    "interactions",
    "runtime_train_s",
]
SWEEP_COLORS = ["#2a78d6", "#8a8980", "#eb6834"]  # low / default (grey) / high value
LOG_KEYS = {
    "ppo": [
        "train/approx_kl",
        "train/clip_fraction",
        "train/entropy_loss",
        "train/value_loss",
    ],
    "dqn": ["train/loss", "rollout/exploration_rate"],
}


def mean_std(summaries, metric):
    values = np.array([s[metric] for s in summaries], dtype=float)
    if np.isnan(values).all():
        return float("nan"), float("nan")
    return round(float(np.nanmean(values)), 3), round(float(np.nanstd(values)), 3)


def save_figure(fig, name, sources):
    FIGURES_DIR.mkdir(exist_ok=True)
    out = FIGURES_DIR / f"{name}.png"
    fig.savefig(out, dpi=160)
    out.with_suffix(".sources.txt").write_text("\n".join(sorted(set(sources))))
    plt.close(fig)
    print("wrote", out)


def run_dirs(algo, setting, tag):
    return sorted(RUNS_DIR.glob(f"{setting}_{algo}_seed*_{tag}"))


def summarize():
    groups = {}
    for path in sorted(RUNS_DIR.glob("*/eval_*.json")):
        s = read_json(path)
        key = (s["tag"], s["train_setting"], s["eval_setting"], s["algo"], s["policy"])
        groups.setdefault(key, []).append(s)
    rows = []
    for (tag, train_s, eval_s, algo, policy), runs in groups.items():
        row = {
            "tag": tag,
            "train": train_s,
            "eval": eval_s,
            "algo": algo,
            "policy": policy,
            "agents": len(runs),
        }
        for m in METRICS:
            row[f"{m}_mean"], row[f"{m}_std"] = mean_std(runs, m)
        row["source_runs"] = " ".join(r["run"] for r in runs)
        rows.append(row)
    if not rows:
        print("no evaluated runs found in", RUNS_DIR)
        return
    write_csv(RUNS_DIR / "summary.csv", rows)
    for r in rows:
        print(
            f"{r['tag']:>8} train={r['train']} eval={r['eval']} {r['algo']:>3} {r['policy']:>8} n={r['agents']} | "
            f"success {r['success_rate_mean']:.2f}+-{r['success_rate_std']:.2f}  "
            f"failure {r['failure_rate_mean']:.2f}+-{r['failure_rate_std']:.2f}  "
            f"return {r['mean_return_mean']:.0f}+-{r['mean_return_std']:.0f}"
        )


def plot_curves(metric="mean_return"):
    """Learning curves for settings A-C: thin = one seed, thick = mean of the seeds."""
    for setting in ["A", "B", "C"]:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sources = []
        for algo, color in [("dqn", "tab:blue"), ("ppo", "tab:orange")]:
            curves = [
                read_csv(r / "curve.csv")
                for r in run_dirs(algo, setting, BASE_TAG)
                if (r / "curve.csv").exists()
            ]
            sources += [
                r.name
                for r in run_dirs(algo, setting, BASE_TAG)
                if (r / "curve.csv").exists()
            ]
            if not curves:
                continue
            n = min(len(c) for c in curves)
            x = [int(row["interactions"]) for row in curves[0][:n]]
            ys = np.array([[float(row[metric]) for row in c[:n]] for c in curves])
            for y in ys:
                ax.plot(x, y, color=color, alpha=0.3, linewidth=1)
            ax.plot(
                x,
                ys.mean(0),
                color=color,
                linewidth=2.5,
                label=f"{algo.upper()} (mean of {len(curves)} seeds)",
            )
        if not sources:
            plt.close(fig)
            continue
        ax.set_xlabel("Environment interactions (agent decisions)")
        ax.set_ylabel(
            f"{metric} ({CURVE_EPISODES} evaluation episodes per point, unsmoothed)"
        )
        ax.set_title(f"Setting {setting}")
        ax.legend()
        fig.tight_layout()
        save_figure(fig, f"curve_{setting}_{metric}", sources)


def sweep_values(sweep):
    return sorted(sweep["values"] + [HPARAMS[sweep["algo"]][sweep["param"]]])


def sweep_runs(sweep, value):
    """Run folders for one sweep value. The default value is the Part 2 baseline."""
    is_default = value == HPARAMS[sweep["algo"]][sweep["param"]]
    tag = BASE_TAG if is_default else f"{sweep['param']}_{value}"
    return run_dirs(sweep["algo"], SWEEP_SETTING, tag)


def sweep_table(name):
    sweep = SWEEPS[name]
    eval_file = f"eval_{SWEEP_SETTING}_{EVAL_POLICY[sweep['algo']]}.json"
    rows = []
    for value in sweep_values(sweep):
        evals = [
            read_json(r / eval_file)
            for r in sweep_runs(sweep, value)
            if (r / eval_file).exists()
        ]
        if not evals:
            continue
        row = {
            "sweep": name,
            "algo": sweep["algo"],
            "param": sweep["param"],
            "value": value,
            "agents": len(evals),
        }
        for m in [
            "success_rate",
            "failure_rate",
            "mean_return",
            "len_success",
            "len_failure",
            "runtime_train_s",
        ]:
            row[f"{m}_mean"], row[f"{m}_std"] = mean_std(evals, m)
        row["success_per_seed"] = " ".join(
            f"{e['success_rate']:.2f}" for e in sorted(evals, key=lambda e: e["seed"])
        )
        row["source_runs"] = " ".join(e["run"] for e in evals)
        rows.append(row)
        print(
            f"{name:>12} {sweep['param']}={value:<8} n={row['agents']} | success {row['success_rate_mean']:.2f}"
            f"+-{row['success_rate_std']:.2f} [{row['success_per_seed']}]  failure {row['failure_rate_mean']:.2f}  "
            f"score {row['mean_return_mean']:.0f}+-{row['mean_return_std']:.0f}  "
            f"len S/F {row['len_success_mean']:.0f}/{row['len_failure_mean']:.0f}  "
            f"runtime {row['runtime_train_s_mean']:.0f}s"
        )
    return rows


def plot_sweep(name):
    """Learning curves for one sweep: success rate and raw score, thin = seeds, thick = mean."""
    sweep = SWEEPS[name]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True)
    sources = []
    for value, color in zip(sweep_values(sweep), SWEEP_COLORS):
        runs = [r for r in sweep_runs(sweep, value) if (r / "curve.csv").exists()]
        if not runs:
            continue
        sources += [r.name for r in runs]
        curves = [read_csv(r / "curve.csv") for r in runs]
        n = min(len(c) for c in curves)
        x = np.array([int(row["interactions"]) for row in curves[0][:n]]) / 1e6
        for ax, metric in zip(axes, ["success_rate", "mean_return"]):
            ys = np.array([[float(row[metric]) for row in c[:n]] for c in curves])
            for y in ys:
                ax.plot(x, y, color=color, alpha=0.2, lw=1)
            ax.plot(
                x,
                ys.mean(0),
                color=color,
                lw=2,
                label=f"{sweep['param']} = {value} (n={len(curves)})",
            )
    for ax, label in zip(
        axes, ["Success rate (score ≥ 1000)", "Mean evaluation score"]
    ):
        ax.set_xlabel("Environment interactions (millions)")
        ax.set_ylabel(label)
        ax.grid(axis="y", color="#e1e0d9", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(-0.02, 1.02)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(
        f"{name}: {sweep['algo'].upper()}, setting {SWEEP_SETTING}. Evaluated every 50k interactions, "
        f"{CURVE_EPISODES} games on seed {CURVE_SEED}, unsmoothed",
        fontsize=9,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    save_figure(fig, f"part3_{name}", sources)


def plot_training_logs(name):
    """SB3 training statistics (progress.csv) for one sweep, one line per seed."""
    sweep = SWEEPS[name]
    keys = LOG_KEYS[sweep["algo"]]
    fig, axes = plt.subplots(1, len(keys), figsize=(3.2 * len(keys), 3.2), sharex=True)
    sources = []
    for value, color in zip(sweep_values(sweep), SWEEP_COLORS):
        runs = [r for r in sweep_runs(sweep, value) if (r / "progress.csv").exists()]
        sources += [r.name for r in runs]
        for i, run in enumerate(runs):
            rows = [
                r
                for r in read_csv(run / "progress.csv")
                if r.get("time/total_timesteps")
            ]
            for ax, key in zip(axes, keys):
                pts = [
                    (int(r["time/total_timesteps"]) / 1e6, float(r[key]))
                    for r in rows
                    if r.get(key)
                ]
                if pts:
                    ax.plot(
                        *zip(*pts),
                        color=color,
                        alpha=0.5,
                        lw=1,
                        label=f"{sweep['param']} = {value}" if i == 0 else None,
                    )
    for ax, key in zip(axes, keys):
        ax.set_title(key, fontsize=9, loc="left")
        ax.set_xlabel("Interactions (millions)")
        ax.grid(axis="y", color="#e1e0d9", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle(
        f"{name}: training statistics (one line per seed)",
        fontsize=9,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    save_figure(fig, f"part3_{name}_training", sources)


def diagnostic_table():
    """Per DQN agent in A: greedy evaluation vs the same agent with eps-greedy action noise."""
    rows = []
    for run in run_dirs("dqn", SWEEP_SETTING, BASE_TAG):
        greedy_file = run / f"eval_{SWEEP_SETTING}_greedy.json"
        if not greedy_file.exists():
            continue
        g = read_json(greedy_file)
        row = {
            "run": run.name,
            "greedy_success": g["success_rate"],
            "greedy_score": g["mean_return"],
            "greedy_distinct": g["distinct_games"],
        }
        for eps in DIAGNOSTIC_EPS:
            path = run / f"eval_{SWEEP_SETTING}_eps{eps}.json"
            if path.exists():
                s = read_json(path)
                row.update(
                    {
                        f"eps{eps}_success": s["success_rate"],
                        f"eps{eps}_score": s["mean_return"],
                        f"eps{eps}_distinct": s["distinct_games"],
                    }
                )
        rows.append(row)
        print(row)
    if not rows:
        return
    for key in ["greedy_success"] + [f"eps{eps}_success" for eps in DIAGNOSTIC_EPS]:
        values = [r[key] for r in rows if key in r]
        if values:
            print(
                f"{key:>18}: mean {np.mean(values):.2f}  SD across seeds {np.std(values):.2f}  "
                f"range {min(values):.2f}-{max(values):.2f}"
            )
    write_csv(RUNS_DIR / "diagnostic_summary.csv", rows)


def main():
    summarize()
    plot_curves("mean_return")
    plot_curves("success_rate")
    rows = [row for name in SWEEPS for row in sweep_table(name)]
    if rows:
        write_csv(RUNS_DIR / "part3_summary.csv", rows)
    for name in SWEEPS:
        plot_sweep(name)
        plot_training_logs(name)
    diagnostic_table()


if __name__ == "__main__":
    main()
