"""Build SAC actor/critic networks from resolved YAML config."""

from common.matlab_gru_networks import SAC_PolicyNetworkGRU, QNetworkGRU
from common.sac_networks import PolicyNetwork, SoftQNetwork


def build_actor(state_space, action_space, action_range, net_cfg):
    net_type = getattr(net_cfg, 'type', 'matlab_mlp_sac')
    if net_type == 'matlab_mlp_sac':
        return PolicyNetwork(
            state_space.shape[0],
            action_space.shape[0],
            hidden_dim=int(net_cfg.hidden_dim),
            action_range=action_range,
            num_hidden_layers=int(getattr(net_cfg, 'num_hidden_layers', 2)),
            init_w=float(getattr(net_cfg, 'init_w', 3e-3)),
        )
    if net_type == 'matlab_gru_sac':
        return SAC_PolicyNetworkGRU(
            state_space,
            action_space,
            fc_hidden_size=int(net_cfg.fc_hidden_size),
            gru_hidden_size=int(net_cfg.gru_hidden_size),
            action_range=action_range,
            init_w=float(getattr(net_cfg, 'init_w', 3e-3)),
        )
    raise ValueError(f'Unsupported actor network type: {net_type}')


def build_critic(state_space, action_space, net_cfg):
    net_type = getattr(net_cfg, 'type', 'matlab_mlp_sac')
    if net_type == 'matlab_mlp_sac':
        return SoftQNetwork(
            state_space.shape[0],
            action_space.shape[0],
            hidden_dim=int(net_cfg.hidden_dim),
            num_hidden_layers=int(getattr(net_cfg, 'num_hidden_layers', 2)),
            init_w=float(getattr(net_cfg, 'init_w', 3e-3)),
        )
    if net_type == 'matlab_gru_sac':
        return QNetworkGRU(
            state_space,
            action_space,
            fc_hidden_size=int(net_cfg.fc_hidden_size),
            gru_hidden_size=int(net_cfg.gru_hidden_size),
        )
    raise ValueError(f'Unsupported critic network type: {net_type}')
