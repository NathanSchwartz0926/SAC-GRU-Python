"""SAC checkpoint utilities — find/load numbered checkpoint files."""

import io
import os
import re

import torch


def torch_load_buffer(buffer, map_location='cpu'):
    try:
        return torch.load(buffer, map_location=map_location, weights_only=False)
    except TypeError:
        buffer.seek(0)
        return torch.load(buffer, map_location=map_location)


def torch_load_file(path, map_location='cpu'):
    with open(path, 'rb') as handle:
        return torch_load_buffer(io.BytesIO(handle.read()), map_location=map_location)


def episode_idx_from_checkpoint_path(checkpoint_path):
    match = re.search(r'_ep(\d+)_checkpoint\.pt$', os.path.basename(checkpoint_path))
    if match:
        return int(match.group(1))
    return None


def find_latest_checkpoint(model_path):
    """Return (path_prefix, episode_idx) for the newest checkpoint under model_path.

    Scans for files matching ``<basename>_ep<N>_checkpoint.pt`` in the same
    directory as *model_path*.  Returns ``(None, 0)`` when nothing is found.
    """
    model_path = os.path.normpath(model_path)
    model_dir  = os.path.dirname(os.path.abspath(model_path)) or '.'
    base_name  = os.path.basename(model_path)

    candidates = []
    if os.path.isdir(model_dir):
        for entry in os.listdir(model_dir):
            if not entry.startswith(base_name + '_ep') or not entry.endswith('_checkpoint.pt'):
                continue
            checkpoint_path = os.path.join(model_dir, entry)
            prefix = checkpoint_path[:-len('_checkpoint.pt')]
            candidates.append((prefix, checkpoint_path))

    if not candidates:
        return None, 0

    best_prefix, best_episode = None, -1
    for prefix, checkpoint_path in candidates:
        episode_idx = episode_idx_from_checkpoint_path(checkpoint_path)
        if episode_idx is None:
            try:
                episode_idx = int(torch_load_file(checkpoint_path).get('episode_idx') or 0)
            except Exception:
                episode_idx = 0
        if episode_idx >= best_episode:
            best_episode, best_prefix = episode_idx, prefix
    return best_prefix, best_episode
