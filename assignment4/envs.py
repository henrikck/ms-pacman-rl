"""Environment wrappers and construction for every setting.

Wrapper order (innermost first):
    raw ALE env -> MazeSelect -> AtariPreprocessing -> Monitor
    training:   -> ClipRewardEnv -> StepPenalty
    evaluation: -> GoalEpisode
then DummyVecEnv -> VecFrameStack.

During training, AtariPreprocessing fully resets the game after every lost life, so a training
episode is one life. Monitor sits above it so it logs one row per such episode: raw game score r
and length l in agent steps.
"""

import ale_py
import gymnasium as gym
from gymnasium.wrappers import AtariPreprocessing
from stable_baselines3.common.atari_wrappers import ClipRewardEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

from config import ENV_ID, MAX_EVAL_STEPS, N_STACK, SETTINGS, SUCCESS_SCORE

ale_py.ALEInterface.setLoggerMode(ale_py.LoggerMode.Error)
gym.register_envs(ale_py)


class MazeSelect(gym.Wrapper):
    """Start the game on another maze layout (RAM address 0: 0 = maze 1 ... 3 = maze 4).
    Must wrap the raw ALE env (inside AtariPreprocessing), so the RAM write happens before the no-op starts."""

    def __init__(self, env, maze):
        super().__init__(env)
        self.maze = maze

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.env.unwrapped.ale.setRAM(0, self.maze)
        return obs, info


class StepPenalty(gym.RewardWrapper):
    def __init__(self, env, penalty):
        super().__init__(env)
        self.penalty = penalty

    def reward(self, reward):
        return reward - self.penalty


class GoalEpisode(gym.Wrapper):
    """Evaluation episodes: success at the goal score, failure at game over, timeout after max_steps.
    At episode end, info holds outcome, score (raw game score), length and lives_lost."""

    def __init__(self, env, goal, max_steps):
        super().__init__(env)
        self.goal = goal
        self.max_steps = max_steps

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.score = 0.0
        self.steps = 0
        self.lives_lost = 0
        self.previous_lives = self.env.unwrapped.ale.lives()
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.score += reward
        self.steps += 1

        lives = self.env.unwrapped.ale.lives()
        self.lives_lost += max(0, self.previous_lives - lives)
        self.previous_lives = lives

        if self.goal is not None and self.score >= self.goal:
            outcome, terminated = "success", True
        elif terminated:
            outcome = "failure"
        elif truncated or self.steps >= self.max_steps:
            outcome, truncated = "timeout", True
        else:
            outcome = None

        if outcome:
            info = dict(info)
            info.update(
                outcome=outcome,
                score=self.score,
                length=self.steps,
                lives_lost=self.lives_lost,
            )
        return obs, reward, terminated, truncated, info


def wrap(env, setting, training, goal=True, monitor_file=None):
    s = SETTINGS[setting]
    if s["maze"]:
        env = MazeSelect(env, s["maze"])
    env = AtariPreprocessing(
        env,
        noop_max=30,
        frame_skip=4,
        screen_size=84,
        terminal_on_life_loss=training,
        grayscale_obs=False,
        scale_obs=False,
    )
    env = Monitor(env, monitor_file)
    if training:
        env = ClipRewardEnv(env)
        if s["step_penalty"] > 0:
            env = StepPenalty(env, s["step_penalty"])
    elif goal:
        env = GoalEpisode(env, SUCCESS_SCORE, MAX_EVAL_STEPS)
    return env


def make_env(setting, n_envs, seed, training, monitor_path=None, goal=True):
    """Vectorised, frame-stacked env for one setting.

    training=True: life loss ends the episode, rewards are clipped, step penalty applied.
    training=False: full games with the raw score, ended by GoalEpisode (unless goal=False).
    monitor_path: if given, writes <monitor_path>_<rank>.monitor.csv (one row per episode).
    """

    def make(rank):
        def init():
            env = gym.make(
                ENV_ID,
                render_mode="rgb_array",
                frameskip=1,
                repeat_action_probability=SETTINGS[setting]["sticky"],
                full_action_space=False,
            )
            env.action_space.seed(seed + rank)
            return wrap(
                env,
                setting,
                training,
                goal,
                f"{monitor_path}_{rank}" if monitor_path else None,
            )

        return init

    vec = DummyVecEnv([make(rank) for rank in range(n_envs)])
    vec.seed(seed)
    return VecFrameStack(vec, n_stack=N_STACK)
