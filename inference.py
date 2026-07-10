"""Run policy inference with a checkpoint or an ONNX file.

Supports both MLP (sac_v2) and GRU (sac_v2_gru) policies.
The network type is detected automatically from the YAML config.

Usage:
  # checkpoint backend
  python inference.py --config agent_options_gru.yaml \\
                      --checkpoint ./model/Quad_Nav_checkpoint.pt \\
                      --episodes 10

  # ONNX backend  (requires onnxruntime)
  python inference.py --config agent_options_gru.yaml \\
                      --onnx ./model/Quad_Nav_checkpoint_policy.onnx \\
                      --episodes 10

  # stochastic policy (checkpoint only)
  python inference.py --config agent_options_gru.yaml \\
                      --checkpoint ./model/Quad_Nav_checkpoint.pt \\
                      --episodes 20 --no-deterministic
"""

import argparse
import os
import sys
from abc import ABC, abstractmethod

import numpy as np
import torch

from common.agent_opts import load_agent_opts
from common.env_factory import make_env
from common.network_factory import build_actor


# ---------------------------------------------------------------------------
# Environment helpers (compatible with gym ≤0.25 and ≥0.26)
# ---------------------------------------------------------------------------

def _env_reset(env):
    result = env.reset()
    obs = result[0] if isinstance(result, tuple) else result
    return np.asarray(obs, dtype=np.float64)


def _env_step(env, action):
    action = np.asarray(action, dtype=np.float64).reshape(-1)
    result = env.step(action)
    if len(result) == 5:
        next_obs, reward, terminated, truncated, _ = result
        done = terminated or truncated
    else:
        next_obs, reward, done, _ = result
    return np.asarray(next_obs, dtype=np.float64), float(reward), bool(done)


# ---------------------------------------------------------------------------
# Policy backends
# ---------------------------------------------------------------------------

class PolicyBackend(ABC):
    """Common interface for all backend × architecture combinations."""

    @abstractmethod
    def reset(self):
        """Called once at the start of every episode."""

    @abstractmethod
    def act(self, state: np.ndarray) -> np.ndarray:
        """Return a flat action array given the current observation."""


# ---- MLP + checkpoint ----

class MLPCheckpointBackend(PolicyBackend):
    def __init__(self, agent_opts, checkpoint_path, deterministic):
        _, state_space, action_space, action_range = make_env(agent_opts)
        self._policy = build_actor(state_space, action_space, action_range,
                                   agent_opts.actor_network)
        ckpt = torch.load(checkpoint_path, map_location='cpu')
        sd = ckpt['policy_net'] if isinstance(ckpt, dict) and 'policy_net' in ckpt else ckpt
        self._policy.load_state_dict(sd)
        self._policy.eval()
        self._deterministic = deterministic

    def reset(self):
        pass

    def act(self, state):
        return self._policy.get_action(state, deterministic=self._deterministic,
                                       device=torch.device('cpu'))


# ---- GRU + checkpoint ----

class GRUCheckpointBackend(PolicyBackend):
    def __init__(self, agent_opts, checkpoint_path, deterministic):
        _, state_space, action_space, action_range = make_env(agent_opts)
        self._policy = build_actor(state_space, action_space, action_range,
                                   agent_opts.actor_network)
        ckpt = torch.load(checkpoint_path, map_location='cpu')
        sd = ckpt['policy_net'] if isinstance(ckpt, dict) and 'policy_net' in ckpt else ckpt
        self._policy.load_state_dict(sd)
        self._policy.eval()
        self._deterministic = deterministic
        self._gru_dim = agent_opts.actor_network.gru_hidden_size
        self._hidden = None

    def reset(self):
        self._hidden = torch.zeros(1, 1, self._gru_dim, dtype=torch.float32)

    def act(self, state):
        action, self._hidden = self._policy.get_action(
            state, self._hidden,
            deterministic=self._deterministic,
            device=torch.device('cpu'),
        )
        return action


# ---- MLP + ONNX ----

class MLPOnnxBackend(PolicyBackend):
    def __init__(self, onnx_path):
        try:
            import onnxruntime as ort
        except ImportError:
            sys.exit('ERROR: onnxruntime is required for ONNX inference.\n'
                     '       pip install onnxruntime')
        self._sess = ort.InferenceSession(onnx_path,
                                          providers=['CPUExecutionProvider'])
        inp = self._sess.get_inputs()[0]
        self._input_name = inp.name
        self._dtype = np.float32 if inp.type == 'tensor(float)' else np.float64

    def reset(self):
        pass

    def act(self, state):
        x = state.astype(self._dtype).reshape(1, -1)
        return self._sess.run(None, {self._input_name: x})[0][0]


# ---- GRU + ONNX ----

class GRUOnnxBackend(PolicyBackend):
    def __init__(self, agent_opts, onnx_path):
        try:
            import onnxruntime as ort
        except ImportError:
            sys.exit('ERROR: onnxruntime is required for ONNX inference.\n'
                     '       pip install onnxruntime')
        self._sess = ort.InferenceSession(onnx_path,
                                          providers=['CPUExecutionProvider'])
        self._gru_dim = agent_opts.actor_network.gru_hidden_size
        self._hidden = None

    def reset(self):
        self._hidden = np.zeros((1, 1, self._gru_dim), dtype=np.float32)

    def act(self, state):
        x = state.astype(np.float32).reshape(1, 1, -1)
        action, self._hidden = self._sess.run(
            None, {'state': x, 'hidden_in': self._hidden}
        )
        return action[0]


# ---------------------------------------------------------------------------
# Backend factory
# ---------------------------------------------------------------------------

def build_backend(agent_opts, checkpoint_path, onnx_path, deterministic):
    net_type = agent_opts.actor_network.type
    is_gru = net_type == 'matlab_gru_sac'

    if onnx_path:
        if not os.path.isfile(onnx_path):
            sys.exit(f'ERROR: ONNX file not found: {onnx_path}')
        return GRUOnnxBackend(agent_opts, onnx_path) if is_gru else MLPOnnxBackend(onnx_path)

    if checkpoint_path:
        if not os.path.isfile(checkpoint_path):
            sys.exit(f'ERROR: checkpoint not found: {checkpoint_path}')
        if is_gru:
            return GRUCheckpointBackend(agent_opts, checkpoint_path, deterministic)
        return MLPCheckpointBackend(agent_opts, checkpoint_path, deterministic)

    sys.exit('ERROR: provide --checkpoint or --onnx')


# ---------------------------------------------------------------------------
# Episode runner
# ---------------------------------------------------------------------------

def run_episodes(env, backend, max_steps, n_episodes):
    rewards = []
    steps_list = []

    for ep in range(n_episodes):
        state = _env_reset(env)
        backend.reset()
        ep_reward = 0.0
        ep_steps = 0

        for _ in range(max_steps):
            action = backend.act(state)
            state, reward, done = _env_step(env, action)
            ep_reward += reward
            ep_steps += 1
            if done:
                break

        rewards.append(ep_reward)
        steps_list.append(ep_steps)
        print(f'  Episode {ep + 1:>4d}/{n_episodes} | '
              f'reward {ep_reward:9.3f} | steps {ep_steps}')

    return np.array(rewards), np.array(steps_list)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Run SAC policy inference from checkpoint or ONNX.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument('--config', default="./config/agent_options_gru.yaml",
                        help='agent_options YAML (e.g. agent_options_gru.yaml)')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--checkpoint',
                       help='Path to _checkpoint.pt file')
    group.add_argument('--onnx',
                       help='Path to .onnx policy file')
    parser.add_argument('--episodes', type=int, default=20,
                        help='Number of episodes to run (default: test_episodes from YAML)')
    parser.add_argument('--max-steps', type=int, default=3000,
                        help='Max steps per episode (default: max_steps_per_episode from YAML)')
    parser.add_argument('--no-deterministic', dest='deterministic',
                        action='store_false', default=True,
                        help='Use stochastic policy (checkpoint backend only)')
    args = parser.parse_args()

    agent_opts = load_agent_opts(args.config)

    n_episodes = args.episodes if args.episodes is not None else agent_opts.test_episodes
    max_steps  = args.max_steps if args.max_steps is not None else agent_opts.max_steps

    backend_label = f'onnx:{args.onnx}' if args.onnx else f'checkpoint:{args.checkpoint}'
    policy_mode   = 'stochastic' if (args.checkpoint and not args.deterministic) else 'deterministic'

    print(f'Backend  : {backend_label}')
    print(f'Network  : {agent_opts.actor_network.type}')
    print(f'Policy   : {policy_mode}')
    print(f'Episodes : {n_episodes}')
    print(f'Max steps: {max_steps}')
    print()

    backend = build_backend(agent_opts, args.checkpoint, args.onnx, args.deterministic)

    env, _, _, _ = make_env(agent_opts)
    try:
        rewards, steps = run_episodes(env, backend, max_steps, n_episodes)
    finally:
        env.close()

    print()
    print('--- Summary ---')
    print(f'  Episodes : {n_episodes}')
    print(f'  Reward   mean : {rewards.mean():.3f}')
    print(f'           std  : {rewards.std():.3f}')
    print(f'           min  : {rewards.min():.3f}')
    print(f'           max  : {rewards.max():.3f}')
    print(f'  Steps    mean : {steps.mean():.1f}')


if __name__ == '__main__':
    main()
