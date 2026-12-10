"""Annotated GIFs of full games: the screen plus one bar per action (PPO probability,
min-max scaled DQN Q-value, or uniform for the random agent), the chosen action highlighted.
"""

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from config import EVAL_POLICY, EVAL_SEEDS, GIFS_DIR
from envs import make_env
from utils import ALGOS, action_scores, choose_action, read_json, replay_episode

ACTION_NAMES = ["NOOP", "UP", "RIGHT", "LEFT", "DOWN", "UR", "UL", "DR", "DL"]


def _gif_frame(rgb, scores, action, algo, step, score, lives, title, scale):
    img = Image.fromarray(rgb).resize(
        (rgb.shape[1] * scale, rgb.shape[0] * scale), Image.NEAREST
    )
    w, panel_h = img.width, 46 * scale
    canvas = Image.new("RGB", (w, img.height + panel_h), (20, 20, 28))
    canvas.paste(img, (0, 0))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=6 * scale)
    y0 = img.height + 3 * scale
    draw.text((4 * scale, y0), title, fill=(230, 230, 230), font=font)
    draw.text(
        (4 * scale, y0 + 8 * scale),
        f"step {step}   score {score:.0f}   lives {lives}",
        fill=(230, 230, 230),
        font=font,
    )

    if scores is None:
        heights = np.full(len(ACTION_NAMES), 1 / len(ACTION_NAMES))
    elif algo == "dqn":
        heights = (scores - scores.min()) / (np.ptp(scores) + 1e-8)
    else:
        heights = scores
    bar_w = w / len(ACTION_NAMES)
    base, max_h = canvas.height - 7 * scale, 18 * scale
    for i, (name, h) in enumerate(zip(ACTION_NAMES, heights)):
        x0 = i * bar_w + 2 * scale
        color = (255, 200, 40) if i == action else (90, 110, 160)
        draw.rectangle(
            [x0, base - max(1, h * max_h), x0 + bar_w - 4 * scale, base], fill=color
        )
        draw.text(
            (x0, base + scale),
            name,
            fill=color,
            font=ImageFont.load_default(size=5 * scale),
        )
    return canvas


def record_gif(
    run_dir=None,
    setting="A",
    seed=EVAL_SEEDS[0],
    policy=None,
    snapshot=None,
    max_steps=1500,
    fps=15,
    scale=2,
):
    """Play one full game (all lives, raw score) and save it as an annotated GIF in out/gifs/.
    run_dir=None: random agent. snapshot=N: the policy saved after N interactions instead of the final model."""
    if run_dir is None:
        algo, model, policy = "random", None, "random"
        title = f"random agent, setting {setting}"
        out = GIFS_DIR / f"play_{setting}_random_seed{seed}.gif"
    else:
        cfg = read_json(run_dir / "config.json")
        algo = cfg["algo"]
        policy = policy or EVAL_POLICY[algo]
        model = ALGOS[algo].load(run_dir / "model.zip")
        when = cfg["interactions"]
        if snapshot is not None:
            model.policy.load_state_dict(
                torch.load(
                    run_dir / f"snapshot_{snapshot}.pt", map_location=model.device
                )
            )
            when = snapshot
        title = f"{algo.upper()} {cfg['setting']}, {when:,} interactions, played in {setting}"
        out = (
            GIFS_DIR
            / f"{run_dir.name}_play_{setting}_{policy}_seed{seed}_{when:07d}.gif"
        )

    GIFS_DIR.mkdir(parents=True, exist_ok=True)
    env = make_env(setting, n_envs=1, seed=seed, training=False, goal=False)
    ale = env.venv.envs[0].unwrapped.ale
    rng = np.random.default_rng(seed)
    obs = env.reset()
    frames, score = [], 0.0
    for step in range(max_steps):
        scores = action_scores(model, algo, obs) if model is not None else None
        action = choose_action(policy, scores, rng, len(ACTION_NAMES))
        frames.append(
            _gif_frame(
                ale.getScreenRGB(),
                scores,
                action,
                algo,
                step,
                score,
                ale.lives(),
                title,
                scale,
            )
        )
        obs, rewards, dones, _ = env.step([action])
        score += float(rewards[0])
        if dones[0]:
            break
    env.close()

    frames += [frames[-1]] * fps * 2
    frames[0].save(
        out,
        save_all=True,
        append_images=frames[1:],
        duration=int(1000 / fps),
        loop=0,
        optimize=True,
    )
    print(f"wrote {out}  ({len(frames)} frames, score {score:.0f})")
    return out


def record_episode(
    run_dir, setting, eval_seed, episode, out, title="", fps=15, scale=2
):
    """Replay one evaluation episode (see utils.replay_episode) and save it as an annotated GIF.
    The bars show the Q-values or probabilities recorded during evaluation."""
    algo = read_json(run_dir / "config.json")["algo"]
    ep = replay_episode(run_dir, setting, eval_seed, episode)
    score = np.concatenate([[0.0], np.cumsum(ep["rewards"])])
    frames = [
        _gif_frame(
            ep["frames"][t],
            ep["scores"][t],
            ep["actions"][t],
            algo,
            t,
            score[t],
            ep["lives"][t],
            title,
            scale,
        )
        for t in range(len(ep["actions"]))
    ]
    frames += [frames[-1]] * fps * 2
    frames[0].save(
        out,
        save_all=True,
        append_images=frames[1:],
        duration=int(1000 / fps),
        loop=0,
        optimize=True,
    )
    print(f"wrote {out}  ({len(ep['actions'])} steps, score {score[-1]:.0f})")
    return out


def record_progress(run_dir, setting=None, **kwargs):
    """One GIF per saved snapshot plus the final model, all on the same seed so the games are comparable."""
    setting = setting or read_json(run_dir / "config.json")["setting"]
    snapshots = sorted(int(p.stem.split("_")[1]) for p in run_dir.glob("snapshot_*.pt"))
    return [record_gif(run_dir, setting, snapshot=n, **kwargs) for n in snapshots] + [
        record_gif(run_dir, setting, **kwargs)
    ]
