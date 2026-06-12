"""Load SAC checkpoints saved by sac_v2 / sac_v2_gru training."""

import io
import os
import re

import torch


def torch_load_buffer(buffer, map_location='cpu'):
    """torch.load compatible with PyTorch 1.x and 2.6+ (weights_only default)."""
    try:
        return torch.load(buffer, map_location=map_location, weights_only=False)
    except TypeError:
        buffer.seek(0)
        return torch.load(buffer, map_location=map_location)


def torch_load_file(path, map_location='cpu'):
    with open(path, 'rb') as handle:
        return torch_load_buffer(io.BytesIO(handle.read()), map_location=map_location)


def checkpoint_path_from_prefix(path_prefix):
    return path_prefix + '_checkpoint.pt'


def episode_idx_from_checkpoint_path(checkpoint_path):
    match = re.search(r'_eval_ep(\d+)_checkpoint\.pt$', os.path.basename(checkpoint_path))
    if match:
        return int(match.group(1))
    return None


def read_checkpoint_meta(checkpoint_path):
    return torch_load_file(checkpoint_path, map_location='cpu')


def find_latest_checkpoint(model_path):
    """Return (path_prefix, episode_idx) for the newest checkpoint under model_path."""
    model_path = os.path.normpath(model_path)
    model_dir = os.path.dirname(os.path.abspath(model_path)) or '.'
    base_name = os.path.basename(model_path)

    candidates = []
    main_checkpoint = os.path.join(model_dir, base_name + '_checkpoint.pt')
    if os.path.isfile(main_checkpoint):
        candidates.append((os.path.join(model_dir, base_name), main_checkpoint))

    for entry in os.listdir(model_dir):
        if not entry.startswith(base_name + '_eval_ep') or not entry.endswith('_checkpoint.pt'):
            continue
        checkpoint_path = os.path.join(model_dir, entry)
        prefix = checkpoint_path[:-len('_checkpoint.pt')]
        candidates.append((prefix, checkpoint_path))

    if not candidates:
        return None, 0

    best_prefix = None
    best_episode = -1
    for prefix, checkpoint_path in candidates:
        episode_idx = episode_idx_from_checkpoint_path(checkpoint_path)
        if episode_idx is None:
            try:
                episode_idx = int(read_checkpoint_meta(checkpoint_path).get('episode_idx') or 0)
            except Exception:
                episode_idx = 0
        if episode_idx >= best_episode:
            best_episode = episode_idx
            best_prefix = prefix
    return best_prefix, best_episode


def resolve_checkpoint_prefix(model_path, checkpoint_prefix=None):
    """Resolve a checkpoint path prefix from explicit path or latest under model_path."""
    if checkpoint_prefix:
        prefix = os.path.normpath(checkpoint_prefix)
        if prefix.endswith('_checkpoint.pt'):
            prefix = prefix[:-len('_checkpoint.pt')]
        if os.path.isfile(checkpoint_path_from_prefix(prefix)):
            return prefix
        if os.path.isfile(prefix + '_policy') or os.path.isfile(prefix + '_q1'):
            return prefix
        raise FileNotFoundError(f'Checkpoint not found for prefix: {checkpoint_prefix}')

    prefix, _ = find_latest_checkpoint(model_path)
    if prefix is not None:
        return prefix

    default_prefix = os.path.normpath(model_path)
    if os.path.isfile(checkpoint_path_from_prefix(default_prefix)):
        return default_prefix
    if os.path.isfile(default_prefix + '_policy'):
        return default_prefix
    raise FileNotFoundError(
        f'No checkpoint found for model path: {model_path} '
        f'(expected {model_path}_checkpoint.pt or {model_path}_eval_ep*_checkpoint.pt)',
    )


def load_policy_state_dict(path_prefix, map_location='cpu'):
    """Load policy weights and checkpoint metadata from a saved model prefix."""
    checkpoint_path = checkpoint_path_from_prefix(path_prefix)
    meta = {}
    if os.path.isfile(checkpoint_path):
        checkpoint = torch_load_file(checkpoint_path, map_location=map_location)
        state_dict = checkpoint['policy_net']
        meta = {
            'episode_idx': int(checkpoint.get('episode_idx') or 0),
            'update_count': int(checkpoint.get('update_count') or 0),
            'env_step_count': int(checkpoint.get('env_step_count') or 0),
            'checkpoint_path': checkpoint_path,
        }
        return state_dict, meta

    policy_path = path_prefix + '_policy'
    if not os.path.isfile(policy_path):
        raise FileNotFoundError(f'Policy weights not found: {policy_path}')
    state_dict = torch_load_file(policy_path, map_location=map_location)
    meta = {'checkpoint_path': policy_path}
    return state_dict, meta
