from .utils import *

def reward_fcn(P, Q, R, roll, pitch, yaw_error, vbx_error, vby_error, vup_error,
     delta_x, delta_y, delta_z, abx, aby, aup, action, action_rate):
    # Set done
    done = False   

    p_deg = rad2deg(P)
    q_deg = rad2deg(Q)
    r_deg = rad2deg(R)

    if abs(p_deg) < 10:
        P_penalty = 0
    elif abs(p_deg) < 40:
        P_penalty = - (abs(p_deg) - 10) / 30
    else:
        P_penalty = -1 - tanh((abs(p_deg) - 40) / 160)

    if abs(q_deg) < 10:
        Q_penalty = 0
    elif abs(q_deg) < 40:
        Q_penalty = - (abs(q_deg) - 10) / 30
    else:
        Q_penalty = -1 - tanh((abs(q_deg) - 40) / 160)

    if abs(r_deg) < 10:
        R_penalty = 0
    elif abs(r_deg) < 40:
        R_penalty = - (abs(r_deg) - 10) / 30
    else:
        R_penalty = -1 - tanh((abs(r_deg) - 40) / 160)

    wm_penalty = (P_penalty + Q_penalty + R_penalty) / 3

    if abs(roll) < 20:
        roll_penalty = 0
    else:
        roll_penalty = -tanh((abs(roll) - 20) / 35)
    
    if abs(pitch) < 20:
        pitch_penalty = 0
    else:
        pitch_penalty = -tanh((abs(pitch) - 20) / 35)

    if abs(yaw_error) < 5:
        yaw_penalty = 0
    elif abs(yaw_error) < 20:
        yaw_penalty = -(abs(yaw_error) - 5) / 15
    else:
        yaw_penalty = -1 - tanh((abs(yaw_error) - 20) / 80)

    att_penalty = (roll_penalty + pitch_penalty + yaw_penalty) / 3

    ab_norm = norm([abx, aby, aup])
    if ab_norm < 1:
        ab_penalty = 0
    else:
        ab_penalty = - tanh((ab_norm - 1) / 4.5)

    action_sum = action[0] * 4
    action_sum_penalty = 0
    if action_sum < -0.8:
        action_sum_penalty = - tanh((-0.8 - action_sum) / 1.6)
    if action_sum > 2.4:
        action_sum_penalty = - tanh((action_sum - 2.4) / 0.8)

    action_rate_norm = norm(action_rate)
    if action_rate_norm < 20:
        action_rate_penalty = 0
    else:
        action_rate_penalty = - tanh((action_rate_norm - 20) / 90)

    v_error = norm([vbx_error, vby_error, vup_error])
    v_reward = np.exp(-(v_error / 20) ** 2)

    path_error = norm([delta_x, delta_y, delta_z])
    path_reward = np.exp(-(path_error / 5) ** 2)

    v_bonus_coeff = min(1 - tanh((abs(yaw_error) - 5) / 5), 1) \
        * min(1 - tanh((abs(p_deg) - 10) / 2.5), 1) \
        * min(1 - tanh((abs(q_deg) - 10) / 2.5), 1) \
        * min(1 - tanh((abs(r_deg) - 10) / 2.5), 1) \
        * min(1 - tanh((abs(action_rate_norm) - 10) / 2.5), 1)
    v_bonus_reward = np.exp(-(v_error / 5) ** 2) + np.exp(-(v_error / 2) ** 2) + np.exp(-(v_error / 0.5) ** 2)
    v_bonus_reward = v_bonus_coeff * v_bonus_reward
    v_reward = v_bonus_coeff * v_reward

    path_bonus_coeff = v_bonus_coeff * min(1 - tanh((v_error - 0.5) / 0.25), 1)
    path_bonus_reward = np.exp(-(path_error / 2) ** 2) + np.exp(-(path_error / 0.5) ** 2)
    path_bonus_reward = path_bonus_coeff * path_bonus_reward
    path_reward = path_bonus_coeff * path_reward
   
    reward = v_reward + v_bonus_reward + path_reward + path_bonus_reward + ab_penalty +  \
        wm_penalty + att_penalty + action_sum_penalty + action_rate_penalty

    
    # Log Data for Visualization
    reward_components = {
        "reward":reward,
        "v_reward":v_reward,
        "v_bonus_reward":v_bonus_reward,
        "path_reward":path_reward,
        "path_bonus_reward":path_bonus_reward,
        "ab_penalty":ab_penalty,
        "wm_penalty":wm_penalty,
        "att_penalty":att_penalty,
        "action_sum_penalty":action_sum_penalty,
        "action_rate_penalty":action_rate_penalty
    }

    return reward, done, reward_components