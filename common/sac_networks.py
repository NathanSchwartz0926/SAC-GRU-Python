"""MATLAB-style feedforward SAC networks (MLP, no GRU).

Architecture mirrors matlab_gru_networks.py with the GRU layer removed:
- SoftQNetwork  : separate state/action branches -> body layers -> Q
- PolicyNetwork : obs -> hidden layers -> mean / softplus(std) heads

num_hidden_layers counts total hidden depth:
  actor  : 1 input-encoding layer + (N-1) body layers before heads  (default N=2)
  critic : 1 branch-encoding layer (parallel state/action) + (N-1) body layers before output (default N=2)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal


class SoftQNetwork(nn.Module):
    """MATLAB critic without GRU: parallel state/action branches -> body -> Q value."""

    def __init__(self, num_inputs, num_actions, hidden_dim,
                 num_hidden_layers=2, init_w=3e-3):
        super().__init__()
        # branch encoding (counts as hidden layer 1)
        self.fc_state  = nn.Linear(num_inputs,  hidden_dim)
        self.fc_action = nn.Linear(num_actions, hidden_dim)
        # body layers (num_hidden_layers - 1 layers; first maps 2*h -> h)
        body = []
        in_dim = 2 * hidden_dim
        for _ in range(max(1, num_hidden_layers - 1)):
            body += [nn.Linear(in_dim, hidden_dim), nn.ReLU()]
            in_dim = hidden_dim
        self.fc_body = nn.Sequential(*body)
        self.output  = nn.Linear(hidden_dim, 1)
        nn.init.uniform_(self.output.weight, -init_w, init_w)
        nn.init.uniform_(self.output.bias,   -init_w, init_w)

    def forward(self, state, action):
        obs = self.fc_state(state)
        act = self.fc_action(action)
        x = F.relu(torch.cat([obs, act], dim=-1))
        x = self.fc_body(x)
        return self.output(x)


class PolicyNetwork(nn.Module):
    """MATLAB actor without GRU: hidden layers -> mean / softplus(std) heads."""

    def __init__(self, num_inputs, num_actions, hidden_dim,
                 action_range=1.0, num_hidden_layers=2, init_w=3e-3):
        super().__init__()
        self.action_range = action_range
        self.num_actions  = num_actions
        # hidden layers (first maps num_inputs -> hidden_dim, rest are hidden_dim -> hidden_dim)
        layers = [nn.Linear(num_inputs, hidden_dim), nn.ReLU()]
        for _ in range(num_hidden_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
        self.fc = nn.Sequential(*layers)
        self.fc_mean = nn.Linear(hidden_dim, num_actions)
        self.fc_std  = nn.Linear(hidden_dim, num_actions)
        nn.init.uniform_(self.fc_mean.weight, -init_w, init_w)
        nn.init.uniform_(self.fc_mean.bias,   -init_w, init_w)
        nn.init.uniform_(self.fc_std.weight,  -init_w, init_w)
        nn.init.uniform_(self.fc_std.bias,    -init_w, init_w)

    def forward(self, state):
        x    = self.fc(state)
        mean = self.fc_mean(x)
        std  = F.softplus(self.fc_std(x))
        return mean, std

    def evaluate(self, state, epsilon=1e-6):
        mean, std = self.forward(state)
        normal = Normal(0, 1)
        z = normal.sample(mean.shape).to(mean.device)
        action_0 = torch.tanh(mean + std * z)
        action = self.action_range * action_0
        log_prob = (
            Normal(mean, std).log_prob(mean + std * z)
            - torch.log(1.0 - action_0.pow(2) + epsilon)
            - np.log(self.action_range)
        )
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        return action, log_prob, z, mean, std

    def get_action(self, state, deterministic=False, device=None):
        dev = device or next(self.parameters()).device
        param_dtype = next(self.parameters()).dtype
        state_t = torch.as_tensor(state, dtype=param_dtype, device=dev).unsqueeze(0)
        mean, std = self.forward(state_t)
        if deterministic:
            action = self.action_range * torch.tanh(mean)
            return action.detach().cpu().numpy()[0]
        normal = Normal(0, 1)
        z = normal.sample(mean.shape).to(dev)
        action = self.action_range * torch.tanh(mean + std * z)
        return action.detach().cpu().numpy()[0]

    def sample_action(self):
        action = torch.empty(self.num_actions).uniform_(-1, 1)
        return (self.action_range * action).numpy()
