# Copyright (c) 2024, The Isaac Lab Project Developers.
#
# SPDX-License-Identifier: Apache-2.0

"""A simple 2D point-mass reaching env used as a Eureka demo."""

from __future__ import annotations

    
import gymnasium as gym
import math
import numpy as np
from gymnasium import spaces
from sim_model import SimulinkModel
from utils import *
from reward_fcn import *

class PendulumEnv(gym.Env):
    """A 2D point-mass that must reach a randomly placed goal.

    Eureka contract:
        - The reward used by ``step`` is computed by ``self._compute_reward(action)``.
          Eureka swaps this out per candidate the original implementation acts as the
          "oracle" reward for correlation analysis.
        - ``info["success_metric"]`` is the scalar Eureka ranks candidates by
          (lower distance is better).
    """

    def __init__(self):
        super().__init__()
        self.sim_model = SimulinkModel()
        
        self.obs_num = 3
        self.act_num = 1
        self.Ts = 0.05
        self.Tf = 20
        
        self.Total_step = int(self.Tf / self.Ts)
        
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.obs_num,), dtype=np.float64)
        self.action_space = spaces.Discrete(3)      # 0 → -2 N·m, 1 → 0 N·m, 2 → +2 N·m
        self._torque_map = np.array([-2.0, 0.0, 2.0], dtype=np.float64)
        self.reset()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.sim_model.terminate()
        self.sim_model.initialize()
        
        _, theta, theta_dot = self.sim_model.get_state()
        self.obs = [
            sin(theta), cos(theta),
            theta_dot,
        ]
        self.elapsed_steps = 0
        self.log = {}
                
        return self._get_observations(), {}

    def step(self, action):
        torque = self._torque_map[int(action)]
        ftime, theta, theta_dot = self.sim_model.step(torque, self.Ts)
        dt = self.Ts
        
        self.obs = [
            sin(theta), cos(theta),
            theta_dot,
        ]
                
        self.elapsed_steps += 1

        # print("ftime: ", ftime, "theta: ", theta, "theta_dot: ", theta_dot)

        reward, is_done, reward_components = reward_fcn(theta, theta_dot, action)
        terminated = is_done
        truncated = self.elapsed_steps >= self.Total_step
        
        info = {
            "reward_components": reward_components
        }
        if "reward" not in self.log:
            self.log["reward"] = reward
        else:
            self.log["reward"] += reward
        for item in reward_components:
            if item not in self.log:
                self.log[item] = reward_components[item]
            else:
                self.log[item] += reward_components[item]
        if terminated or truncated:
            self.log["steps"] = self.elapsed_steps
            export_csv("experiments/targeting_direct/log.csv", self.log)
        return self._get_observations(), float(reward), terminated, truncated, info

    def _get_observations(self) -> np.ndarray:
        """Pose, velocity, and goal stacked into a flat observation vector."""
        return np.array(self.obs).astype(np.float64)

    def _compute_reward(self):
        return 0, {}
