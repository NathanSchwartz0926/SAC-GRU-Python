"""Create training/eval environments from agent_options.yaml (env.name)."""

from pathlib import Path

import gymnasium as gym
import numpy as np

from quad_nav import QuadNavEnv

def make_env(agent_opts):
    """Return (env, observation_space, action_space, action_range)."""

    env_name = str(getattr(agent_opts, 'env_name', 'pendulum')).lower()

    if env_name == 'pendulum':
        from environment import PendulumEnv
        env = PendulumEnv()
        return env, env.observation_space, env.action_space, None

    env = QuadNavEnv()
    return env, env.observation_space, env.action_space, 1.0
