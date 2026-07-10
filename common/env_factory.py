"""Create training/eval environments from agent_options.yaml (env.name)."""

import importlib


def make_env(agent_opts):
    """Return (env, observation_space, action_space, action_range).

    Looks up environment.<env_name>.<env_name> and instantiates class <env_name>,
    where <env_name> is the value of env.name in the YAML config.
    """
    env_name = agent_opts.env_name
    module = importlib.import_module(f'environment.{env_name}.{env_name}')
    env_class = getattr(module, env_name)
    env = env_class()
    return env, env.observation_space, env.action_space, 1.0
