"""MATLAB-style GRU actor/critic networks for SAC."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal


class PolicyNetworkBase(nn.Module):
    def __init__(self, state_space, action_space, action_range):
        super().__init__()
        self._state_dim = state_space.shape[0]
        self._action_dim = action_space.shape[0]
        self.action_range = action_range


class SAC_PolicyNetworkGRU(PolicyNetworkBase):
    """MATLAB actor: obs -> fc -> GRU -> mean/std heads."""

    def __init__(self, state_space, action_space, fc_hidden_size, gru_hidden_size,
                 action_range=1.0, init_w=3e-3):
        super().__init__(state_space, action_space, action_range=action_range)
        self.gru_hidden_size = gru_hidden_size
        self.fc_1 = nn.Linear(self._state_dim, fc_hidden_size)
        self.fc_body = nn.Linear(fc_hidden_size, fc_hidden_size)
        self.gru = nn.GRU(fc_hidden_size, gru_hidden_size)
        self.fc_mean = nn.Linear(gru_hidden_size, self._action_dim)
        self.fc_std = nn.Linear(gru_hidden_size, self._action_dim)
        self.fc_mean.weight.data.uniform_(-init_w, init_w)
        self.fc_mean.bias.data.uniform_(-init_w, init_w)
        self.fc_std.weight.data.uniform_(-init_w, init_w)
        self.fc_std.bias.data.uniform_(-init_w, init_w)

    def forward(self, state, hidden_in):
        state = state.permute(1, 0, 2)
        x = F.relu(self.fc_1(state))
        x = F.relu(self.fc_body(x))
        x, hidden_out = self.gru(x, hidden_in)
        x = x.permute(1, 0, 2)
        mean = self.fc_mean(x)
        std = F.softplus(self.fc_std(x)).clamp(min=1e-4)
        return mean, std, hidden_out

    def evaluate(self, state, hidden_in, epsilon=1e-6):
        param_dtype = next(self.parameters()).dtype
        param_device = next(self.parameters()).device
        hidden_in = hidden_in.detach().to(device=param_device, dtype=param_dtype)
        mean, std, hidden_out = self.forward(state, hidden_in)
        z = torch.randn_like(mean)
        action_0 = torch.tanh(mean + std * z)
        action = self.action_range * action_0
        log_prob = (
            Normal(mean, std).log_prob(mean + std * z)
            - torch.log(1.0 - action_0.pow(2) + epsilon)
            - np.log(self.action_range)
        )
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        return action, log_prob, z, mean, std, hidden_out

    def get_action(self, state, hidden_in, deterministic=False, device=None):
        dev = device or hidden_in.device
        param_dtype = next(self.parameters()).dtype
        hidden_in = hidden_in.detach().to(device=dev, dtype=param_dtype)
        state_t = torch.as_tensor(state, dtype=param_dtype, device=dev).unsqueeze(0).unsqueeze(0)
        mean, std, hidden_out = self.forward(state_t, hidden_in)
        if deterministic:
            action = self.action_range * torch.tanh(mean)
            return action.detach().cpu().numpy()[0, 0], hidden_out.detach()
        z = torch.randn_like(mean)
        action = self.action_range * torch.tanh(mean + std * z)
        return action.detach().cpu().numpy()[0, 0], hidden_out.detach()


class QNetworkGRU(nn.Module):
    """MATLAB critic: obs/act fc branches -> concat -> GRU -> Q."""

    def __init__(self, state_space, action_space, fc_hidden_size, gru_hidden_size):
        super().__init__()
        self._state_dim = state_space.shape[0]
        self._action_dim = action_space.shape[0]
        self.gru_hidden_size = gru_hidden_size
        self.fc_1 = nn.Linear(self._state_dim, fc_hidden_size)
        self.fc_2 = nn.Linear(self._action_dim, fc_hidden_size)
        self.fc_body = nn.Linear(2 * fc_hidden_size, fc_hidden_size)
        self.gru = nn.GRU(fc_hidden_size, gru_hidden_size)
        self.output = nn.Linear(gru_hidden_size, 1)
        nn.init.uniform_(self.output.weight, -3e-3, 3e-3)
        nn.init.uniform_(self.output.bias, -3e-3, 3e-3)

    def forward(self, state, action, hidden_in):
        param_dtype = next(self.parameters()).dtype
        param_device = next(self.parameters()).device
        hidden_in = hidden_in.detach().to(device=param_device, dtype=param_dtype)
        state = state.permute(1, 0, 2)
        action = action.permute(1, 0, 2)
        obs = self.fc_1(state)
        act = self.fc_2(action)
        x = torch.cat([obs, act], -1)
        x = F.relu(x)
        x = F.relu(self.fc_body(x))
        x, hidden_out = self.gru(x, hidden_in)
        q = self.output(x).permute(1, 0, 2)
        return q, hidden_out
