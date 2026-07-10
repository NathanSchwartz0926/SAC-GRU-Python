"""Export a SAC policy network from a checkpoint to ONNX.

MLP (sac_v2):
  Inputs:  state      float64  [batch, obs_dim]
  Outputs: action     float64  [batch, act_dim]   (batch axis is dynamic)

GRU (sac_v2_gru) -- step-by-step inference, fixed shapes:
  Inputs:  state      float32  [1, 1, obs_dim]
           hidden_in  float32  [1, 1, gru_dim]
  Outputs: action     float32  [1, act_dim]
           hidden_out float32  [1, 1, gru_dim]

Usage:
  python export_onnx.py --config agent_options_gru.yaml \\
                        --checkpoint ./model/Quad_Nav_checkpoint.pt

  python export_onnx.py --config agent_options_gru.yaml \\
                        --checkpoint ./model/Quad_Nav_checkpoint.pt \\
                        --output ./model/policy.onnx
"""

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn

from common.agent_opts import load_agent_opts
from common.env_factory import make_env
from common.network_factory import build_actor


# ---------------------------------------------------------------------------
# Wrapper modules — expose a clean deterministic forward for ONNX tracing
# ---------------------------------------------------------------------------

class _MLPWrapper(nn.Module):
    """state → action  (deterministic: action_range * tanh(mean))"""
    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, state):
        mean, _ = self.policy.forward(state)
        return self.policy.action_range * torch.tanh(mean)


class _GRUWrapper(nn.Module):
    """(state, hidden_in) → (action, hidden_out)  one step at a time"""
    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, state, hidden_in):
        # state: (1, 1, obs_dim)  hidden_in: (1, 1, gru_dim)
        mean, _, hidden_out = self.policy.forward(state, hidden_in)
        action = self.policy.action_range * torch.tanh(mean[:, 0, :])
        return action, hidden_out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_policy_weights(checkpoint_path, policy):
    ckpt = torch.load(checkpoint_path, map_location='cpu')
    if isinstance(ckpt, dict) and 'policy_net' in ckpt:
        policy.load_state_dict(ckpt['policy_net'])
    else:
        policy.load_state_dict(ckpt)


def _export_mlp(policy, obs_dim, act_dim, output_path):
    dtype = torch.float64
    wrapper = _MLPWrapper(policy).eval()
    dummy_state = torch.zeros(1, obs_dim, dtype=dtype)

    torch.onnx.export(
        wrapper,
        (dummy_state,),
        output_path,
        input_names=['state'],
        output_names=['action'],
        dynamic_axes={'state': {0: 'batch'}, 'action': {0: 'batch'}},
        opset_version=17,
        do_constant_folding=True,
    )
    return dtype


def _export_gru(policy, obs_dim, gru_dim, output_path):
    dtype = torch.float32
    wrapper = _GRUWrapper(policy).eval()
    dummy_state  = torch.zeros(1, 1, obs_dim, dtype=dtype)
    dummy_hidden = torch.zeros(1, 1, gru_dim,  dtype=dtype)

    torch.onnx.export(
        wrapper,
        (dummy_state, dummy_hidden),
        output_path,
        input_names=['state', 'hidden_in'],
        output_names=['action', 'hidden_out'],
        opset_version=17,
        do_constant_folding=True,
    )
    return dtype


def _verify_onnx(output_path):
    """Check graph integrity with onnx, then run a forward pass with onnxruntime."""
    try:
        import onnx
        model_proto = onnx.load(output_path)
        onnx.checker.check_model(model_proto)
        print('  onnx graph check  : passed')
    except ImportError:
        print('  onnx package not installed — skipping graph check')
        return
    except Exception as exc:
        print(f'  onnx graph check  : FAILED — {exc}')
        return

    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(output_path, providers=['CPUExecutionProvider'])
        inputs = {inp.name: np.zeros([d if isinstance(d, int) else 1 for d in inp.shape],
                                     dtype=np.float32 if inp.type == 'tensor(float)' else np.float64)
                  for inp in sess.get_inputs()}
        sess.run(None, inputs)
        print('  onnxruntime check : passed')
    except ImportError:
        print('  onnxruntime not installed — skipping inference check')
    except Exception as exc:
        print(f'  onnxruntime check : FAILED — {exc}')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Export a SAC policy checkpoint to ONNX.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument('--config', default="./config/agent_options_gru.yaml",
                        help='agent_options YAML (e.g. agent_options_gru.yaml)')
    parser.add_argument('--checkpoint', default="./model/Quad_Nav_ep000250_checkpoint.pt",
                        help='Path to _checkpoint.pt file')
    parser.add_argument('--output', default="./onnx/actor250.onnx",
                        help='Output .onnx path (default: <checkpoint_stem>_policy.onnx)')
    args = parser.parse_args()

    if not os.path.isfile(args.checkpoint):
        sys.exit(f'ERROR: checkpoint not found: {args.checkpoint}')

    # --- load config and build network skeleton ---
    agent_opts = load_agent_opts(args.config)
    probe_env, state_space, action_space, action_range = make_env(agent_opts)
    try:
        probe_env.close()
    except Exception:
        pass

    obs_dim  = state_space.shape[0]
    act_dim  = action_space.shape[0]
    net_type = agent_opts.actor_network.type

    policy = build_actor(state_space, action_space, action_range, agent_opts.actor_network)
    _load_policy_weights(args.checkpoint, policy)
    policy.eval()

    # --- resolve output path ---
    stem = os.path.splitext(args.checkpoint)[0]
    output_path = args.output or f'{stem}_policy.onnx'
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    # --- export ---
    print(f'Exporting {net_type} policy ...')
    if net_type == 'matlab_mlp_sac':
        dtype = _export_mlp(policy, obs_dim, act_dim, output_path)
        print(f'  output            : {output_path}')
        print(f'  input  state      : {dtype} [batch, {obs_dim}]  (batch dynamic)')
        print(f'  output action     : {dtype} [batch, {act_dim}]')

    elif net_type == 'matlab_gru_sac':
        gru_dim = agent_opts.actor_network.gru_hidden_size
        dtype = _export_gru(policy, obs_dim, gru_dim, output_path)
        print(f'  output            : {output_path}')
        print(f'  input  state      : {dtype} [1, 1, {obs_dim}]')
        print(f'  input  hidden_in  : {dtype} [1, 1, {gru_dim}]')
        print(f'  output action     : {dtype} [1, {act_dim}]')
        print(f'  output hidden_out : {dtype} [1, 1, {gru_dim}]')

    else:
        sys.exit(f'ERROR: unsupported network type: {net_type}')

    _verify_onnx(output_path)
    print('Done.')


if __name__ == '__main__':
    main()
