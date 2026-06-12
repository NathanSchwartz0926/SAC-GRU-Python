"""Export SAC policy checkpoints to ONNX for deployment (e.g. Simulink)."""

import argparse
import json
import os

import torch
import torch.nn as nn

from common.agent_opts import load_agent_opts
from common.checkpoint_io import load_policy_state_dict, resolve_checkpoint_prefix
from common.env_factory import make_env
from common.network_factory import build_actor

TORCH_DTYPE = torch.float32
_DEFAULT_GRU_CONFIG = os.path.join(os.path.dirname(__file__), 'agent_options_gru.yaml')
_DEFAULT_MLP_CONFIG = os.path.join(os.path.dirname(__file__), 'agent_options.yaml')


class PolicyOnnxWrapperGRU(nn.Module):
    """Deterministic GRU policy: tanh(mean) * action_range with recurrent hidden state."""

    def __init__(self, policy):
        super().__init__()
        self.policy = policy
        self.register_buffer(
            'action_range',
            torch.tensor(float(policy.action_range), dtype=TORCH_DTYPE),
        )

    def forward(self, observation, hidden_in):
        mean, _std, hidden_out = self.policy.forward(observation, hidden_in)
        action = self.action_range * torch.tanh(mean)
        return action, hidden_out


class PolicyOnnxWrapperMLP(nn.Module):
    """Deterministic MLP policy: tanh(mean) * action_range."""

    def __init__(self, policy):
        super().__init__()
        self.policy = policy
        self.register_buffer(
            'action_range',
            torch.tensor(float(policy.action_range), dtype=TORCH_DTYPE),
        )

    def forward(self, observation):
        mean, _log_std = self.policy.forward(observation)
        return self.action_range * torch.tanh(mean)


def _default_output_path(path_prefix, network_type):
    base = path_prefix + '_policy.onnx'
    if network_type == 'matlab_gru_sac':
        return path_prefix + '_policy_gru.onnx'
    return base


def _verify_onnx(onnx_path, sample_inputs, output_names):
    try:
        import onnx
        import onnxruntime as ort
    except ImportError:
        print('Skipping ONNX verification (install onnx and onnxruntime to enable).')
        return

    model = onnx.load(onnx_path)
    onnx.checker.check_model(model)
    session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    ort_inputs = {
        name: value.detach().cpu().numpy()
        for name, value in zip(
            [inp.name for inp in session.get_inputs()],
            sample_inputs,
        )
    }
    outputs = session.run(output_names, ort_inputs)
    print(f'ONNX verification passed ({len(outputs)} output tensor(s)).')


def export_policy_onnx(
    agent_opts,
    path_prefix,
    output_path,
    opset_version=17,
    verify=True,
):
    env, state_space, action_space, action_range = make_env(agent_opts)
    env.close()

    policy = build_actor(
        state_space, action_space, action_range, agent_opts.actor_network,
    ).to(TORCH_DTYPE)
    policy.eval()

    state_dict, meta = load_policy_state_dict(path_prefix, map_location='cpu')
    mapped = {key: value.to(dtype=TORCH_DTYPE) for key, value in state_dict.items()}
    policy.load_state_dict(mapped)

    network_type = getattr(agent_opts.actor_network, 'type', 'matlab_mlp_sac')
    state_dim = int(state_space.shape[0])
    action_dim = int(action_space.shape[0])
    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or '.', exist_ok=True)

    if network_type == 'matlab_gru_sac':
        wrapper = PolicyOnnxWrapperGRU(policy).eval()
        gru_hidden = int(agent_opts.actor_network.gru_hidden_size)
        dummy_obs = torch.zeros(1, 1, state_dim, dtype=TORCH_DTYPE)
        dummy_hidden = torch.zeros(1, 1, gru_hidden, dtype=TORCH_DTYPE)
        input_names = ['observation', 'hidden_in']
        output_names = ['action', 'hidden_out']
        dynamic_axes = {
            'observation': {0: 'batch'},
            'hidden_in': {1: 'batch'},
            'action': {0: 'batch'},
            'hidden_out': {1: 'batch'},
        }
        torch.onnx.export(
            wrapper,
            (dummy_obs, dummy_hidden),
            output_path,
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
        )
        sample_inputs = (dummy_obs, dummy_hidden)
        io_spec = {
            'network_type': network_type,
            'observation': {'name': 'observation', 'shape': [1, 1, state_dim], 'dtype': 'float32'},
            'hidden_in': {'name': 'hidden_in', 'shape': [1, 1, gru_hidden], 'dtype': 'float32'},
            'action': {'name': 'action', 'shape': [1, 1, action_dim], 'dtype': 'float32'},
            'hidden_out': {'name': 'hidden_out', 'shape': [1, 1, gru_hidden], 'dtype': 'float32'},
            'notes': (
                'Recurrent policy. Reset hidden_in to zeros at episode start. '
                'observation is a single timestep with shape [batch, 1, state_dim].'
            ),
        }
    elif network_type == 'matlab_mlp_sac':
        wrapper = PolicyOnnxWrapperMLP(policy).eval()
        dummy_obs = torch.zeros(1, state_dim, dtype=TORCH_DTYPE)
        input_names = ['observation']
        output_names = ['action']
        dynamic_axes = {
            'observation': {0: 'batch'},
            'action': {0: 'batch'},
        }
        torch.onnx.export(
            wrapper,
            dummy_obs,
            output_path,
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
        )
        sample_inputs = (dummy_obs,)
        io_spec = {
            'network_type': network_type,
            'observation': {'name': 'observation', 'shape': [1, state_dim], 'dtype': 'float32'},
            'action': {'name': 'action', 'shape': [1, action_dim], 'dtype': 'float32'},
        }
    else:
        raise ValueError(f'Unsupported actor network type for ONNX export: {network_type}')

    meta_path = output_path + '.json'
    export_meta = {
        'source_checkpoint_prefix': path_prefix,
        'source_checkpoint': meta.get('checkpoint_path'),
        'episode_idx': meta.get('episode_idx'),
        'update_count': meta.get('update_count'),
        'action_range': float(action_range),
        'state_dim': state_dim,
        'action_dim': action_dim,
        'opset_version': opset_version,
        'deterministic': True,
        'io': io_spec,
    }
    with open(meta_path, 'w', encoding='utf-8') as handle:
        json.dump(export_meta, handle, indent=2)

    print(f'Exported ONNX policy -> {output_path}')
    print(f'Export metadata -> {meta_path}')
    if meta.get('episode_idx') is not None:
        print(f'  source episode_idx={meta.get("episode_idx")}')

    if verify:
        _verify_onnx(output_path, sample_inputs, output_names)

    return output_path, meta_path


def main():
    parser = argparse.ArgumentParser(
        description='Export SAC policy checkpoint to ONNX (deterministic actor).',
    )
    parser.add_argument(
        '--config',
        default=_DEFAULT_GRU_CONFIG,
        help='Path to agent_options YAML (default: agent_options_gru.yaml).',
    )
    parser.add_argument(
        '--checkpoint',
        default=None,
        help='Checkpoint path prefix or *_checkpoint.pt file. Default: latest under model_path.',
    )
    parser.add_argument(
        '--output',
        default=None,
        help='Output .onnx path. Default: <checkpoint_prefix>_policy_gru.onnx or _policy.onnx.',
    )
    parser.add_argument('--opset', type=int, default=17, help='ONNX opset version (default: 17).')
    parser.add_argument('--no-verify', action='store_true', help='Skip onnx/onnxruntime verification.')
    args = parser.parse_args()

    agent_opts = load_agent_opts(args.config)
    path_prefix = resolve_checkpoint_prefix(
        agent_opts.model_path,
        checkpoint_prefix=args.checkpoint,
    )
    network_type = getattr(agent_opts.actor_network, 'type', 'matlab_mlp_sac')
    output_path = args.output or _default_output_path(path_prefix, network_type)

    export_policy_onnx(
        agent_opts,
        path_prefix,
        output_path,
        opset_version=args.opset,
        verify=not args.no_verify,
    )


if __name__ == '__main__':
    main()
