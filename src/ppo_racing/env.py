import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box
from PIL import Image
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack, VecTransposeImage

ENV_ID = "CarRacing-v3"


class RacingControls(gym.ActionWrapper):
    """Use one signed pedal so throttle and brakes cannot fight each other."""

    def __init__(self, env):
        super().__init__(env)
        self.action_space = Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

    def action(self, action):
        steering, pedal = action
        return np.array([steering, max(pedal, 0), max(-pedal, 0)], dtype=np.float32)


def policy_pixels(observation):
    image = Image.fromarray(observation).convert("L")
    image = image.resize((84, 84), Image.Resampling.BILINEAR)
    return np.asarray(image)[..., None]


def make_env(*, render_mode=None, video_dir=None):
    env = gym.make(ENV_ID, render_mode=render_mode, continuous=True)
    if video_dir is not None:
        env = gym.wrappers.RecordVideo(
            env,
            video_folder=str(video_dir),
            episode_trigger=lambda episode: episode == 0,
            disable_logger=True,
        )
    env = RacingControls(env)
    env = gym.wrappers.TransformObservation(
        env, policy_pixels, Box(0, 255, shape=(84, 84, 1), dtype=np.uint8)
    )
    return Monitor(env)


def make_vector_env(count, **kwargs):
    env = DummyVecEnv([lambda: make_env(**kwargs) for _ in range(count)])
    return VecFrameStack(VecTransposeImage(env), n_stack=4)
