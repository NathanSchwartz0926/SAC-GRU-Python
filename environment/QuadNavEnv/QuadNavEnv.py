# Copyright (c) 2024, The Isaac Lab Project Developers.
#
# SPDX-License-Identifier: Apache-2.0

"""A simple 2D point-mass reaching env used as a Eureka demo."""

from __future__ import annotations

    
import gymnasium as gym
import math
import numpy as np
from gymnasium import spaces
from .sim_model import SimulinkModel
from .utils import *
from .reward_fcn import reward_fcn

class QuadNavEnv(gym.Env):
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
        
        self.obs_num = 29
        self.Ts = 0.01
        self.Tf = 30
        
        self.Total_step = self.Tf / self.Ts
        
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.obs_num,), dtype=np.float64)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float64)

        self.reset()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.sim_model.terminate()
        self.sim_model.initialize()

        self.vbx_error_integ = 0
        self.vby_error_integ = 0
        self.vup_error_integ = 0
        self.update_waypoint = False
        self.prev_PQR = [0] * 3
        self.prev_action = np.array([0] * 4)
        
        self.obs = [0] * self.obs_num
        self.elapsed_steps = 0
        self.log = {}
        return self._get_observations(), {}

    def calc_target_vel(self, delta, desired_V):
        return sign(delta) * min(abs(delta) * 0.3, desired_V)

    def step(self, action):
        raw_action = np.asarray(action, dtype=np.float64).reshape(-1)
        Wm, Am, Pn, Vn, Eul, init_alt, dest, desired_V, desired_yaw = self.sim_model.step(
            raw_action, self.Ts,
        )
        action = mix_motor_action(raw_action)

        dt = 0.01
        origin_north = 0
        origin_east = 0
        origin_alt = init_alt
        
        target_north = dest[0]
        target_east = dest[1]
        target_alt = dest[2]
        
        current_north = Pn[0]
        current_east = Pn[1]
        current_alt = -Pn[2] + init_alt   

        roll = Eul[0]
        pitch = Eul[1]
        yaw = Eul[2]
        
        roll_deg = (mod((rad2deg(roll) + 180), 360) - 180)
        pitch_deg = (mod((rad2deg(pitch) + 180), 360) - 180)
        yaw_deg = (mod((rad2deg(yaw) + 180), 360) - 180)
        yaw_error = mod((desired_yaw - yaw_deg + 180), 360) - 180
        
        V_north = Vn[0]
        V_east = Vn[1]
        V_up = -Vn[2]

        P = Wm[0]
        Q = Wm[1]
        R = Wm[2]
        
        P_input = max(min(P / (3.14 * 2), 1), -1)
        Q_input = max(min(Q / (3.14 * 2), 1), -1)
        R_input = max(min(R / (3.14 * 2), 1), -1)

        prev_P = self.prev_PQR[0]
        prev_Q = self.prev_PQR[1]
        prev_R = self.prev_PQR[2]
        p_deg_rate = rad2deg(P - prev_P) / dt
        q_deg_rate = rad2deg(Q - prev_Q) / dt
        r_deg_rate = rad2deg(R - prev_R) / dt

        p_deg_rate_input = max(min(p_deg_rate / 200, 1), -1)
        q_deg_rate_input = max(min(q_deg_rate / 200, 1), -1)
        r_deg_rate_input = max(min(r_deg_rate / 200, 1), -1)
        
        abx = Am[0]
        aby = Am[1]
        aup = - Am[2]

        abx_input = min(max(abx / 10, -1), 1)
        aby_input = min(max(aby / 10, -1), 1)
        aup_input = min(max(aup / 10, -1), 1)
        
        vec_cur_tar = np.array([target_north - current_north, target_east - current_east, target_alt - current_alt])
        vec_ori_cur = np.array([current_north - origin_north, current_east - origin_east, current_alt - origin_alt])
        vec_ori_tar = np.array([target_north - origin_north, target_east - origin_east, target_alt - origin_alt])
        
        point_forward = np.array([origin_north, origin_east, origin_alt]) + vec_ori_tar / norm(vec_ori_tar) * (sum(vec_ori_tar / norm(vec_ori_tar) * vec_ori_cur) + 50)
        if sum(vec_ori_tar * vec_cur_tar) < 0:
            point_forward = np.array([origin_north, origin_east, origin_alt]) + vec_ori_tar / norm(vec_ori_tar) * (sum(vec_ori_tar / norm(vec_ori_tar) * vec_ori_cur) - 50)
        vec_ori_for = point_forward - np.array([origin_north, origin_east, origin_alt])
        
        if norm(vec_ori_for) >= norm(vec_ori_tar):
            self.update_waypoint = True

        if self.update_waypoint == True:
            point_forward = np.array([target_north, target_east, target_alt])

        delta_north = point_forward[0] - current_north
        delta_east = point_forward[1] - current_east
        delta_alt = point_forward[2] -  current_alt

        delta_norm = max(norm([delta_north, delta_east, delta_alt]), 1e-8)
        
        desired_v_north = abs(delta_north / delta_norm * desired_V)
        desired_v_east = abs(delta_east / delta_norm * desired_V)
        desired_v_up = abs(delta_alt / delta_norm * desired_V)

        target_v_north = self.calc_target_vel(delta_north, desired_v_north)
        target_v_east = self.calc_target_vel(delta_east, desired_v_east)
        target_v_up = self.calc_target_vel(delta_alt, desired_v_up)    

        target_vbx = target_v_north * cos(yaw) + target_v_east * sin(yaw)
        target_vby = -target_v_north * sin(yaw) + target_v_east * cos(yaw)

        vbx = V_north * cos(yaw) + V_east * sin(yaw)
        vby = -V_north * sin(yaw) + V_east * cos(yaw)

        vbx_error = target_vbx - vbx
        vby_error = target_vby - vby
        vup_error = target_v_up - V_up

        vbx_error_input = min(max(vbx_error / 100, -1), 1)
        vby_error_input = min(max(vby_error / 100, -1), 1)
        vup_error_input = min(max(vup_error / 100, -1), 1)

        self.vbx_error_integ = self.vbx_error_integ + vbx_error * dt
        self.vby_error_integ = self.vby_error_integ + vby_error * dt
        self.vup_error_integ = self.vup_error_integ + vup_error * dt

        vbx_error_integ_limit = 10
        vby_error_integ_limit = 10
        vup_error_integ_limit = 10

        self.vbx_error_integ = min(max(self.vbx_error_integ, -vbx_error_integ_limit), vbx_error_integ_limit)
        self.vby_error_integ = min(max(self.vby_error_integ, -vby_error_integ_limit), vby_error_integ_limit)
        self.vup_error_integ = min(max(self.vup_error_integ, -vup_error_integ_limit), vup_error_integ_limit)

        delta_x = (current_north - target_north) * cos(yaw) + (current_east - target_east) * sin(yaw)
        delta_y = - (current_north - target_north) * sin(yaw) + (current_east - target_east) * cos(yaw)
        delta_z = current_alt - target_alt

        action_rate = (action - self.prev_action) / dt
        action_rate_in = np.clip(action_rate / 1000, -1, 1)
        self.obs = [vbx_error_input, vby_error_input, vup_error_input,
            self.vbx_error_integ / vbx_error_integ_limit, self.vby_error_integ / vby_error_integ_limit, self.vup_error_integ / vup_error_integ_limit,
            abx_input, aby_input, aup_input,
            sin(roll), cos(roll), sin(pitch), cos(pitch), sind(yaw_error), cosd(yaw_error),
            P_input, Q_input, R_input, 
            p_deg_rate_input, q_deg_rate_input, r_deg_rate_input,
            action[0], action[1], action[2], action[3],
            action_rate_in[0], action_rate_in[1], action_rate_in[2], action_rate_in[3],
            ]
        
        self.prev_PQR = Wm[:]
        self.prev_action = action[:]
        
        self.elapsed_steps += 1

        reward, self.flag, reward_components = reward_fcn(
            P, Q, R,
            roll_deg, pitch_deg, yaw_error,
            vbx_error, vby_error, vup_error,
            delta_x, delta_y, delta_z, abx, aby, aup,
            action, action_rate
        )
        terminated = False
        truncated = self.elapsed_steps >= self.Total_step
        info = {
            "reward_components": reward_components,
            "stored_action": action.copy(),
        }
        if "reward" not in self.log:
            self.log["reward"] = reward
        for item in reward_components:
            if item not in self.log:
                self.log[item] = reward_components[item]
            else:
                self.log[item] += reward_components[item]
        if terminated or truncated:
            self.log["steps"] = self.elapsed_steps
            export_csv("log.csv", self.log)
        return self._get_observations(), float(reward), terminated, truncated, info

    def _get_observations(self) -> np.ndarray:
        """Pose, velocity, and goal stacked into a flat observation vector."""
        return np.array(self.obs).astype(np.float64)
