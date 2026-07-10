"""Load SAC agent options and network architecture from YAML (MLP or GRU)."""

import math
import os
from types import SimpleNamespace

import torch
import torch.optim as optim
import yaml

_DEFAULT_CONFIG = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'config', 'agent_options.yaml')

_MLP_LEGACY_KEYS = {
    'hidden_size': 'hidden_dim',
    'fc_hidden_size': 'hidden_dim',
    'body_fc_dim': 'hidden_dim',
}

_GRU_LEGACY_KEYS = {
    'obs_fc_dim': 'fc_hidden_size',
    'body_fc_dim': 'fc_hidden_size',
    'obs_out_dim': 'fc_hidden_size',
    'act_fc_dim': 'fc_hidden_size',
    'head_dim': None,
    'gru_dim': 'gru_hidden_size',
    'hidden_dim': 'fc_hidden_size',
    'hidden_size': 'fc_hidden_size',
}


def _load_yaml(path):
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f) or {}


def _parse_inf(value):
    if value is None:
        return float('inf')
    if isinstance(value, str) and value.lower() in ('inf', '+inf', 'infinity', '.inf'):
        return float('inf')
    if isinstance(value, (int, float)) and math.isinf(value):
        return float('inf')
    return float(value)


def _optimizer_config(opt_cfg, adam_defaults):
    adam = opt_cfg.get('adam', adam_defaults)
    return SimpleNamespace(
        lr=float(opt_cfg['learn_rate']),
        weight_decay=float(opt_cfg.get('l2_regularization', 0.0)),
        eps=float(adam.get('epsilon', adam_defaults['epsilon'])),
        betas=(
            float(adam.get('beta1', adam_defaults['beta1'])),
            float(adam.get('beta2', adam_defaults['beta2'])),
        ),
        gradient_threshold=_parse_inf(opt_cfg.get('gradient_threshold', float('inf'))),
        gradient_threshold_method=str(opt_cfg.get('gradient_threshold_method', 'l2norm')).lower(),
        algorithm=str(opt_cfg.get('algorithm', 'adam')).lower(),
    )


def _network_type(actor_net):
    return str((actor_net or {}).get('type', 'matlab_mlp_sac')).lower()


def _build_mlp_defaults(actor_net, critic_net):
    actor_net = actor_net or {}
    critic_net = critic_net or {}
    return {
        'actor': {
            'hidden_dim':        int(actor_net.get('hidden_dim',        512)),
            'num_hidden_layers': int(actor_net.get('num_hidden_layers', 2)),
        },
        'critic': {
            'hidden_dim':        int(critic_net.get('hidden_dim',        512)),
            'num_hidden_layers': int(critic_net.get('num_hidden_layers', 2)),
        },
    }


def _build_gru_defaults(actor_net, critic_net):
    actor_net = actor_net or {}
    critic_net = critic_net or {}
    return {
        'actor': {
            'fc_hidden_size': int(actor_net.get('fc_hidden_size', 64)),
            'gru_hidden_size': int(actor_net.get('gru_hidden_size', 64)),
        },
        'critic': {
            'fc_hidden_size': int(critic_net.get('fc_hidden_size', 64)),
            'gru_hidden_size': int(critic_net.get('gru_hidden_size', 64)),
        },
    }


def _normalize_mlp_cfg(net_cfg, role, arch_defaults):
    cfg = dict(net_cfg or {})
    defaults = arch_defaults[role]
    for legacy_key, canonical in _MLP_LEGACY_KEYS.items():
        if legacy_key in cfg and canonical not in cfg:
            cfg[canonical] = cfg[legacy_key]
    resolved = {**defaults, **{k: v for k, v in cfg.items() if k not in ('type', 'init_w')}}
    resolved['type'] = str(cfg.get('type', 'matlab_mlp_sac'))
    if 'init_w' in cfg:
        resolved['init_w'] = cfg['init_w']
    return resolved


def _normalize_gru_cfg(net_cfg, role, arch_defaults):
    cfg = dict(net_cfg or {})
    defaults = arch_defaults[role]
    for legacy_key, canonical in _GRU_LEGACY_KEYS.items():
        if legacy_key in cfg and canonical and canonical not in cfg:
            cfg[canonical] = cfg[legacy_key]
    resolved = {**defaults, **{k: v for k, v in cfg.items() if k not in ('type', 'init_w')}}
    resolved['type'] = str(cfg.get('type', 'matlab_gru_sac'))
    if 'init_w' in cfg:
        resolved['init_w'] = cfg['init_w']
    return resolved


def _resolve_mlp_cfg(net_cfg, role, hidden_units, arch_defaults):
    resolved = _normalize_mlp_cfg(net_cfg, role, arch_defaults)
    if hidden_units is None:
        return resolved
    base_dim = float(arch_defaults[role]['hidden_dim'])
    scale = float(hidden_units) / base_dim
    if 'hidden_dim' not in (net_cfg or {}):
        resolved['hidden_dim'] = max(1, int(round(base_dim * scale)))
    return resolved


def _resolve_gru_cfg(net_cfg, role, hidden_units, arch_defaults):
    resolved = _normalize_gru_cfg(net_cfg, role, arch_defaults)
    if hidden_units is None:
        return resolved
    base_fc = float(arch_defaults[role]['fc_hidden_size'])
    base_gru = float(arch_defaults[role]['gru_hidden_size'])
    scale = float(hidden_units) / base_fc
    if 'fc_hidden_size' not in (net_cfg or {}):
        resolved['fc_hidden_size'] = max(1, int(round(base_fc * scale)))
    if 'gru_hidden_size' not in (net_cfg or {}):
        resolved['gru_hidden_size'] = max(1, int(round(base_gru * scale)))
    return resolved


def make_optimizer(params, config):
    if config.algorithm != 'adam':
        raise ValueError(f'Unsupported optimizer algorithm: {config.algorithm}')
    return optim.Adam(
        params,
        lr=config.lr,
        betas=config.betas,
        eps=config.eps,
        weight_decay=config.weight_decay,
    )


def clip_gradients(params, config):
    threshold = config.gradient_threshold
    if not math.isfinite(threshold):
        return
    torch.nn.utils.clip_grad_norm_(params, threshold)


def load_agent_opts(config_path=None):
    """Load agent options from YAML."""
    path = config_path or _DEFAULT_CONFIG
    if not os.path.isfile(path):
        raise FileNotFoundError(f'Agent config not found: {path}')

    cfg = _load_yaml(path)
    env_cfg = cfg.get('env', {})
    runtime = cfg.get('runtime', {})
    logging_cfg = cfg.get('logging', {})
    evaluation = cfg.get('evaluation', {})
    training = cfg.get('training', {})
    entropy = cfg.get('entropy', {})
    actor = cfg.get('actor', {})
    critic = cfg.get('critic', {})
    alpha = cfg.get('alpha', {})
    hidden_units = cfg.get('hidden_units')

    net_type = _network_type(actor.get('network', {}))
    is_gru = net_type == 'matlab_gru_sac'
    arch_defaults = (
        _build_gru_defaults(actor.get('network', {}), critic.get('network', {}))
        if is_gru else _build_mlp_defaults(actor.get('network', {}), critic.get('network', {}))
    )
    resolve_fn = _resolve_gru_cfg if is_gru else _resolve_mlp_cfg

    metrics_cfg = logging_cfg.get('metrics', {}) or {}
    log_metrics = SimpleNamespace(
        episode_reward=bool(metrics_cfg.get('episode_reward', True)),
        average_reward=bool(metrics_cfg.get('average_reward', True)),
        episode_steps=bool(metrics_cfg.get('episode_steps', True)),
        total_agent_steps=bool(metrics_cfg.get('total_agent_steps', True)),
        episode_q0=bool(metrics_cfg.get('episode_q0', True)),
        evaluation_statistic=bool(metrics_cfg.get('evaluation_statistic', True)),
        buffer_size=bool(metrics_cfg.get('buffer_size', True)),
        critic_loss=bool(metrics_cfg.get('critic_loss', True)),
        critic_loss1=bool(metrics_cfg.get('critic_loss1', False)),
        critic_loss2=bool(metrics_cfg.get('critic_loss2', False)),
        actor_loss=bool(metrics_cfg.get('actor_loss', True)),
        alpha_loss=bool(metrics_cfg.get('alpha_loss', True)),
        entropy_weight=bool(metrics_cfg.get('entropy_weight', True)),
        log_alpha=bool(metrics_cfg.get('log_alpha', False)),
        q_value=bool(metrics_cfg.get('q_value', True)),
    )

    mode = str(runtime.get('mode', 'train')).lower()
    if mode not in ('train', 'test'):
        raise ValueError(f'runtime.mode must be train or test, got: {mode}')

    actor_network = resolve_fn(actor.get('network', {}), 'actor', hidden_units, arch_defaults)
    critic_network = resolve_fn(critic.get('network', {}), 'critic', hidden_units, arch_defaults)

    adam_defaults = {'epsilon': 1e-8, 'beta1': 0.9, 'beta2': 0.999}
    actor_optimizer = _optimizer_config(actor.get('optimizer', {}), adam_defaults)
    critic_optimizer = _optimizer_config(critic.get('optimizer', {}), adam_defaults)
    alpha_optimizer = _optimizer_config(alpha.get('optimizer', {}), adam_defaults)

    update_itr = int(training.get('num_epoch', 1)) * int(training.get('max_mini_batch_per_epoch', 1))
    target_entropy = entropy.get('target_entropy')
    if target_entropy in (None, 'null', ''):
        target_entropy = None
    else:
        target_entropy = float(target_entropy)

    print(f'Loaded agent options from {path}')

    env_name = str(env_cfg.get('name', 'ball_balance'))
    bb_cfg = env_cfg.get('ball_balance', {}) or {}
    bb_max_episode_steps = bb_cfg.get('max_episode_steps')
    if bb_max_episode_steps in (None, 'null', ''):
        bb_max_episode_steps = None
    else:
        bb_max_episode_steps = int(bb_max_episode_steps)

    default_model_path = './model/sac_v2_gru' if is_gru else './model/sac_v2'
    default_log_dir = './logs/sac_v2_gru' if is_gru else './logs/sac_v2'

    opts = SimpleNamespace(
        config_path=path,
        network_type=net_type,
        env_name=env_name,
        normalize_actions=bool(env_cfg.get('normalize_actions', True)),
        action_range=float(env_cfg.get('action_range', 1.0)),
        env_ball_balance=SimpleNamespace(
            dll_path=bb_cfg.get('dll_path'),
            rl_dt=float(bb_cfg.get('rl_dt', 0.01)),
            max_episode_steps=bb_max_episode_steps,
        ),
        num_workers=int(env_cfg.get('num_workers', 1)),
        worker_use_gpu=bool(env_cfg.get('worker_use_gpu', False)),
        mode=mode,
        use_gpu=bool(runtime.get('use_gpu', True)),
        device=int(runtime.get('device', 0)),
        model_path=str(runtime.get('model_path', default_model_path)),
        save_frequency=int(runtime.get('save_frequency', 100)),
        deterministic=bool(runtime.get('deterministic', False)),
        test_episodes=int(runtime.get('test_episodes', 10)),
        tensorboard_dir=str(logging_cfg.get('tensorboard_dir', default_log_dir)),
        reward_window=int(logging_cfg.get('reward_window', 100)),
        log_metrics=log_metrics,
        resume_checkpoint=str(runtime.get('resume_checkpoint')) if runtime.get('resume_checkpoint') not in (None, 'null', '') else None,
        eval_frequency=int(evaluation.get('eval_frequency', evaluation.get('frequency', 100))),
        eval_num_episodes=int(evaluation.get('eval_num_episodes', evaluation.get('num_episodes', 3))),
        eval_statistic=str(evaluation.get('eval_statistic', evaluation.get('statistic', 'mean'))).lower(),
        eval_deterministic=bool(evaluation.get('eval_deterministic', evaluation.get('deterministic', True))),
        experience_buffer_length=int(training.get('experience_buffer_length', 1e6)),
        mini_batch_size=int(training.get('mini_batch_size', 256)),
        learning_frequency=int(training.get('learning_frequency', -1)),
        learn_every_n_episodes=int(training.get('learn_every_n_episodes', 1)),
        log_per_gradient_step=bool(training.get('log_per_gradient_step', True)),
        num_warm_start_steps=int(training.get('num_warm_start_steps', 256)),
        num_random_action_steps=int(training.get('num_random_action_steps', 0)),
        num_epoch=int(training.get('num_epoch', 1)),
        max_mini_batch_per_epoch=int(training.get('max_mini_batch_per_epoch', 1)),
        sample_retry_multiplier=int(
            training.get(
                'sample_retry_multiplier',
                training.get('max_mini_batch_per_epoch', 100),
            )
        ),
        update_itr=update_itr,
        gamma=float(training.get('discount_factor', 0.99)),
        soft_tau=float(training.get('target_smooth_factor', 0.01)),
        sequence_length=int(training.get('sequence_length', 32)),
        max_episodes=int(training.get('max_episodes', 1000)),
        max_steps=int(training.get('max_steps_per_episode', 1000)),
        reward_scale=float(training.get('reward_scale', 1.0)),
        policy_update_frequency=int(training.get('policy_update_frequency', 1)),
        target_update_frequency=int(training.get('target_update_frequency', 1)),
        entropy_weight=float(entropy.get('weight', 1.0)),
        target_entropy=target_entropy,
        auto_entropy=bool(entropy.get('auto_tune', True)),
        min_entropy_weight=float(entropy.get('min_weight', 0.05)),
        hidden_units=hidden_units,
        actor_network=SimpleNamespace(**actor_network),
        critic_network=SimpleNamespace(**critic_network),
        actor_optimizer=actor_optimizer,
        critic_optimizer=critic_optimizer,
        alpha_optimizer=alpha_optimizer,
        policy_lr=actor_optimizer.lr,
        critic_lr=critic_optimizer.lr,
        alpha_lr=alpha_optimizer.lr,
        raw=cfg,
    )
    if is_gru:
        opts.actor_gru_units = int(actor_network['gru_hidden_size'])
        opts.critic_gru_units = int(critic_network['gru_hidden_size'])
    return opts


def resolve_multiprocess_learn_stride(agent_opts, num_workers):
    training_episode_stride = max(1, int(agent_opts.learn_every_n_episodes))
    if num_workers > 1:
        return training_episode_stride * int(num_workers)
    return training_episode_stride


def should_learn(buffer_length, learning_frequency, num_warm_start_steps, env_step=0):
    if buffer_length < num_warm_start_steps:
        return False
    if learning_frequency == -1:
        return True
    if env_step < num_warm_start_steps:
        return False
    return (env_step - num_warm_start_steps) % learning_frequency == 0
