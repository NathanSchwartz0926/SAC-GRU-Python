def reward_fcn(theta, theta_dot, action):
    theta_reward = - theta ** 2
    theta_dot_reward = - 0.1 * theta_dot ** 2
    action_reward = - 0.001 * action ** 2 

    reward = theta_reward + theta_dot_reward + action_reward

    reward_components = {
        "theta_reward" : theta_reward,
        "theta_dot_reward" : theta_dot_reward,
        "action_reward" : action_reward,
    }
    
    is_done = False
    
    return reward, is_done, reward_components