'''
Soft Actor-Critic version 2 (feedforward MLP)
MATLAB-style sync parallel episode learning with hyperparameters from agent_options.yaml.
paper: https://arxiv.org/pdf/1812.05905.pdf
'''

import argparse
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.multiprocessing as mp
from multiprocessing import Process
from queue import Empty

from common.agent_opts import (
    clip_gradients,
    load_agent_opts,
    make_optimizer,
    resolve_multiprocess_learn_stride,
    should_learn,
)
from common.buffers import ReplayBuffer
from common.checkpoint_io import find_latest_checkpoint
from common.env_factory import make_env
from common.network_factory import build_actor, build_critic
from common.training_logger import TrainingLogger

device = torch.device('cpu')
NP_DTYPE = np.float64
TORCH_DTYPE = torch.float64


def resolve_device(agent_opts):
    if agent_opts.use_gpu and torch.cuda.is_available():
        return torch.device('cuda:' + str(agent_opts.device))
    return torch.device('cpu')


def to_observation(obs):
    return np.asarray(obs, dtype=NP_DTYPE).reshape(-1)


def to_tensor(array):
    return torch.as_tensor(array, dtype=TORCH_DTYPE, device=device)


def env_reset(env):
    result = env.reset()
    if isinstance(result, tuple):
        return to_observation(result[0])
    return to_observation(result)


def env_step(env, action):
    action = np.asarray(action, dtype=NP_DTYPE).reshape(-1)
    result = env.step(action)
    if len(result) == 5:
        next_state, reward, terminated, truncated, info = result
        done = terminated or truncated
    else:
        next_state, reward, done, info = result
    return to_observation(next_state), float(reward), bool(done), info


class SAC_Trainer():
    def __init__(self, replay_buffer, state_space, action_space, action_range, opts):
        self.replay_buffer = replay_buffer
        self.opts = opts
        self.update_count = 0

        self.soft_q_net1 = build_critic(state_space, action_space, opts.critic_network).to(device, TORCH_DTYPE)
        self.soft_q_net2 = build_critic(state_space, action_space, opts.critic_network).to(device, TORCH_DTYPE)
        self.target_soft_q_net1 = build_critic(state_space, action_space, opts.critic_network).to(device, TORCH_DTYPE)
        self.target_soft_q_net2 = build_critic(state_space, action_space, opts.critic_network).to(device, TORCH_DTYPE)
        self.policy_net = build_actor(
            state_space, action_space, action_range, opts.actor_network,
        ).to(device, TORCH_DTYPE)
        self.log_alpha = torch.tensor(
            [math.log(opts.entropy_weight)], dtype=TORCH_DTYPE, requires_grad=True, device=device,
        )
        print('Soft Q Network (1,2): ', self.soft_q_net1)
        print('Policy Network: ', self.policy_net)

        for target_param, param in zip(self.target_soft_q_net1.parameters(), self.soft_q_net1.parameters()):
            target_param.data.copy_(param.data)
        for target_param, param in zip(self.target_soft_q_net2.parameters(), self.soft_q_net2.parameters()):
            target_param.data.copy_(param.data)

        self.soft_q_criterion1 = nn.MSELoss()
        self.soft_q_criterion2 = nn.MSELoss()
        self.soft_q_optimizer1 = make_optimizer(self.soft_q_net1.parameters(), opts.critic_optimizer)
        self.soft_q_optimizer2 = make_optimizer(self.soft_q_net2.parameters(), opts.critic_optimizer)
        self.policy_optimizer = make_optimizer(self.policy_net.parameters(), opts.actor_optimizer)
        self.alpha_optimizer = make_optimizer([self.log_alpha], opts.alpha_optimizer)
        self.alpha = self.log_alpha.exp().detach()
        self.env_step_count = 0

    def update(self, batch_size, reward_scale=10.0, auto_entropy=True, target_entropy=-2,
               gamma=0.99, soft_tau=1e-2):
        self.update_count += 1
        update_policy = (self.update_count % self.opts.policy_update_frequency) == 0
        update_target = (self.update_count % self.opts.target_update_frequency) == 0

        state, action, reward, next_state, done = self.replay_buffer.sample(batch_size)
        state = to_tensor(state)
        next_state = to_tensor(next_state)
        action = to_tensor(action)
        reward = to_tensor(reward).unsqueeze(1)
        done = to_tensor(done).unsqueeze(1)

        predicted_q_value1 = self.soft_q_net1(state, action)
        predicted_q_value2 = self.soft_q_net2(state, action)
        new_action, log_prob, z, mean, log_std = self.policy_net.evaluate(state)
        new_next_action, next_log_prob, _, _, _ = self.policy_net.evaluate(next_state)
        reward = reward_scale * reward

        alpha = (
            self.log_alpha.exp().detach()
            if auto_entropy
            else torch.as_tensor(self.opts.entropy_weight, dtype=TORCH_DTYPE, device=device)
        )
        self.alpha = alpha
        alpha_loss = None

        if auto_entropy:
            alpha_loss = -(self.log_alpha * (log_prob + target_entropy).detach()).mean()
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            clip_gradients([self.log_alpha], self.opts.alpha_optimizer)
            self.alpha_optimizer.step()
            min_alpha = getattr(self.opts, 'min_entropy_weight', 0.05)
            if min_alpha > 0:
                with torch.no_grad():
                    self.log_alpha.clamp_(min=math.log(min_alpha))
            self.alpha = self.log_alpha.exp().detach()

        target_q_min = (
            torch.min(
                self.target_soft_q_net1(next_state, new_next_action),
                self.target_soft_q_net2(next_state, new_next_action),
            )
            - self.alpha * next_log_prob
        )
        target_q_value = reward + (1 - done) * gamma * target_q_min
        q_value_loss1 = self.soft_q_criterion1(predicted_q_value1, target_q_value.detach())
        q_value_loss2 = self.soft_q_criterion2(predicted_q_value2, target_q_value.detach())

        self.soft_q_optimizer1.zero_grad()
        q_value_loss1.backward()
        clip_gradients(self.soft_q_net1.parameters(), self.opts.critic_optimizer)
        self.soft_q_optimizer1.step()
        self.soft_q_optimizer2.zero_grad()
        q_value_loss2.backward()
        clip_gradients(self.soft_q_net2.parameters(), self.opts.critic_optimizer)
        self.soft_q_optimizer2.step()

        predicted_new_q_value = torch.min(
            self.soft_q_net1(state, new_action),
            self.soft_q_net2(state, new_action),
        )
        policy_loss = None
        if update_policy:
            policy_loss = (self.alpha * log_prob - predicted_new_q_value).mean()
            self.policy_optimizer.zero_grad()
            policy_loss.backward()
            clip_gradients(self.policy_net.parameters(), self.opts.actor_optimizer)
            self.policy_optimizer.step()

        if update_target:
            for target_param, param in zip(self.target_soft_q_net1.parameters(), self.soft_q_net1.parameters()):
                target_param.data.copy_(target_param.data * (1.0 - soft_tau) + param.data * soft_tau)
            for target_param, param in zip(self.target_soft_q_net2.parameters(), self.soft_q_net2.parameters()):
                target_param.data.copy_(target_param.data * (1.0 - soft_tau) + param.data * soft_tau)

        alpha_val = float(self.alpha.detach().cpu().item())
        return {
            'critic_loss1': float(q_value_loss1.detach().cpu().item()),
            'critic_loss2': float(q_value_loss2.detach().cpu().item()),
            'critic_loss': float(((q_value_loss1 + q_value_loss2) * 0.5).detach().cpu().item()),
            'policy_loss': float(policy_loss.detach().cpu().item()) if policy_loss is not None else None,
            'alpha_loss': float(alpha_loss.detach().cpu().item()) if alpha_loss is not None else None,
            'alpha': alpha_val,
            'log_alpha': float(self.log_alpha.detach().cpu().item()),
            'q_value': float(predicted_new_q_value.mean().detach().cpu().item()),
        }

    def _checkpoint_payload(self, episode_idx=None, evaluation_statistic=None):
        return {
            'soft_q_net1': self.soft_q_net1.state_dict(),
            'soft_q_net2': self.soft_q_net2.state_dict(),
            'target_soft_q_net1': self.target_soft_q_net1.state_dict(),
            'target_soft_q_net2': self.target_soft_q_net2.state_dict(),
            'policy_net': self.policy_net.state_dict(),
            'log_alpha': self.log_alpha.detach(),
            'alpha': self.alpha.detach(),
            'soft_q_optimizer1': self.soft_q_optimizer1.state_dict(),
            'soft_q_optimizer2': self.soft_q_optimizer2.state_dict(),
            'policy_optimizer': self.policy_optimizer.state_dict(),
            'alpha_optimizer': self.alpha_optimizer.state_dict(),
            'update_count': self.update_count,
            'env_step_count': self.env_step_count,
            'episode_idx': episode_idx,
            'evaluation_statistic': evaluation_statistic,
        }

    def save_model(self, path, episode_idx=None, evaluation_statistic=None):
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        torch.save(
            self._checkpoint_payload(
                episode_idx=episode_idx,
                evaluation_statistic=evaluation_statistic,
            ),
            path + '_checkpoint.pt',
        )

    def load_model(self, path):
        checkpoint_path = path + '_checkpoint.pt'
        if os.path.isfile(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=device)
            self.soft_q_net1.load_state_dict(checkpoint['soft_q_net1'])
            self.soft_q_net2.load_state_dict(checkpoint['soft_q_net2'])
            self.target_soft_q_net1.load_state_dict(checkpoint['target_soft_q_net1'])
            self.target_soft_q_net2.load_state_dict(checkpoint['target_soft_q_net2'])
            self.policy_net.load_state_dict(checkpoint['policy_net'])
            self.log_alpha.data.copy_(checkpoint['log_alpha'].to(device))
            self.alpha = checkpoint.get('alpha', self.log_alpha.exp()).to(device).detach()
            if 'soft_q_optimizer1' in checkpoint:
                self.soft_q_optimizer1.load_state_dict(checkpoint['soft_q_optimizer1'])
            if 'soft_q_optimizer2' in checkpoint:
                self.soft_q_optimizer2.load_state_dict(checkpoint['soft_q_optimizer2'])
            if 'policy_optimizer' in checkpoint:
                self.policy_optimizer.load_state_dict(checkpoint['policy_optimizer'])
            if 'alpha_optimizer' in checkpoint:
                self.alpha_optimizer.load_state_dict(checkpoint['alpha_optimizer'])
            self.update_count = int(checkpoint.get('update_count', self.update_count))
            self.env_step_count = int(checkpoint.get('env_step_count', self.env_step_count))
        else:
            self.soft_q_net1.load_state_dict(torch.load(path + '_q1', map_location=device))
            self.soft_q_net2.load_state_dict(torch.load(path + '_q2', map_location=device))
            self.policy_net.load_state_dict(torch.load(path + '_policy', map_location=device))
            target_q1_path = path + '_target_q1'
            target_q2_path = path + '_target_q2'
            if os.path.isfile(target_q1_path) and os.path.isfile(target_q2_path):
                self.target_soft_q_net1.load_state_dict(torch.load(target_q1_path, map_location=device))
                self.target_soft_q_net2.load_state_dict(torch.load(target_q2_path, map_location=device))
            else:
                self.target_soft_q_net1.load_state_dict(self.soft_q_net1.state_dict())
                self.target_soft_q_net2.load_state_dict(self.soft_q_net2.state_dict())
        self.soft_q_net1.to(device=device, dtype=TORCH_DTYPE)
        self.soft_q_net2.to(device=device, dtype=TORCH_DTYPE)
        self.target_soft_q_net1.to(device=device, dtype=TORCH_DTYPE)
        self.target_soft_q_net2.to(device=device, dtype=TORCH_DTYPE)
        self.policy_net.to(device=device, dtype=TORCH_DTYPE)
        self.log_alpha = self.log_alpha.to(device=device, dtype=TORCH_DTYPE)
        self.alpha = self.log_alpha.exp().detach()
        self.soft_q_net1.eval()
        self.soft_q_net2.eval()
        self.policy_net.eval()

    def _load_policy_from_onnx(self, onnx_path):
        try:
            import onnx
            from onnx import numpy_helper
        except ImportError:
            raise ImportError('pip install onnx  (required to resume from a .onnx file)')
        proto = onnx.load(onnx_path)
        raw = {init.name: torch.from_numpy(numpy_helper.to_array(init).copy())
               for init in proto.graph.initializer}
        # export_onnx.py wraps the policy as self.policy, so names carry 'policy.' prefix
        prefix = 'policy.'
        state_dict = {k[len(prefix):]: v for k, v in raw.items() if k.startswith(prefix)}
        if not state_dict:
            state_dict = raw  # fallback: exported without wrapper prefix
        self.policy_net.load_state_dict(state_dict)
        self.policy_net.to(device=device, dtype=TORCH_DTYPE)

    def load_policy(self, path):
        """Load actor + policy optimizer + entropy terms from a .pt checkpoint or .onnx file.
        Critics and critic optimizers are always left fresh."""
        if path.lower().endswith('.onnx'):
            self._load_policy_from_onnx(path)
            print(f'Actor loaded from ONNX: {path}  (critics, optimizers, entropy start fresh)')
            return

        ckpt = torch.load(path, map_location=device)
        sd = ckpt['policy_net'] if isinstance(ckpt, dict) and 'policy_net' in ckpt else ckpt
        self.policy_net.load_state_dict(sd)
        self.policy_net.to(device=device, dtype=TORCH_DTYPE)

        loaded = ['actor']
        if isinstance(ckpt, dict):
            if 'policy_optimizer' in ckpt:
                self.policy_optimizer.load_state_dict(ckpt['policy_optimizer'])
                loaded.append('policy_optimizer')
            if 'log_alpha' in ckpt:
                self.log_alpha.data.copy_(ckpt['log_alpha'].to(device))
                self.alpha = self.log_alpha.exp().detach()
                loaded.append('entropy')
            if 'alpha_optimizer' in ckpt:
                self.alpha_optimizer.load_state_dict(ckpt['alpha_optimizer'])
                loaded.append('entropy_optimizer')
        print(f'Loaded from {path}: {", ".join(loaded)}  (critics start fresh)')

    def compute_episode_q0(self, state):
        modes = (
            self.soft_q_net1.training,
            self.soft_q_net2.training,
            self.policy_net.training,
        )
        self.soft_q_net1.eval()
        self.soft_q_net2.eval()
        self.policy_net.eval()
        try:
            with torch.no_grad():
                state_t = torch.as_tensor(state, dtype=TORCH_DTYPE, device=device).unsqueeze(0)
                mean, log_std = self.policy_net.forward(state_t)
                action = self.policy_net.action_range * torch.tanh(mean)
                q1 = self.soft_q_net1(state_t, action)
                q2 = self.soft_q_net2(state_t, action)
                q0 = float(torch.min(q1, q2)[0, 0].cpu().item())
        finally:
            self.soft_q_net1.train(modes[0])
            self.soft_q_net2.train(modes[1])
            self.policy_net.train(modes[2])
        return q0


def policy_state_dict_cpu(policy_net):
    return {k: v.detach().cpu() for k, v in policy_net.state_dict().items()}


def sync_policy_to_workers(policy_net, policy_sync_queue, num_workers):
    state = policy_state_dict_cpu(policy_net)
    while True:
        try:
            policy_sync_queue.get_nowait()
        except Empty:
            break
    for _ in range(num_workers):
        policy_sync_queue.put(state)


def apply_latest_policy_sync(policy_net, policy_sync_queue):
    try:
        state = policy_sync_queue.get_nowait()
    except Empty:
        return
    policy_net.load_state_dict(state)


def maybe_reload_worker_policy(policy_net, policy_sync_queue, policy_version, local_version):
    with policy_version.get_lock():
        current = policy_version.value
    if current != local_version:
        apply_latest_policy_sync(policy_net, policy_sync_queue)
        return current
    return local_version


def ingest_worker_episode(replay_buffer, payload):
    states = payload['states']
    actions = payload['actions']
    rewards = payload['rewards']
    next_states = payload['next_states']
    dones = payload['dones']
    for idx in range(len(states)):
        replay_buffer.push(
            states[idx], actions[idx], float(rewards[idx]),
            next_states[idx], float(dones[idx]),
        )


def aggregate_eval_statistic(rewards, statistic_type):
    if not rewards:
        return float('nan')
    arr = np.asarray(rewards, dtype=np.float64)
    stat = statistic_type.lower()
    if stat in ('mean', 'meanepisodereward'):
        return float(np.mean(arr))
    if stat in ('median', 'medianepisodereward'):
        return float(np.median(arr))
    if stat in ('max', 'maxepisodereward'):
        return float(np.max(arr))
    if stat in ('min', 'minepisodereward'):
        return float(np.min(arr))
    raise ValueError(f'Unknown evaluation statistic: {statistic_type}')


def rollout_eval_episode(env, sac_trainer, agent_opts, max_steps, deterministic):
    state = env_reset(env)
    episode_reward = 0.0
    for _ in range(max_steps):
        action = sac_trainer.policy_net.get_action(state, deterministic=deterministic, device=device)
        next_state, reward, done, _ = env_step(env, action)
        episode_reward += reward
        state = next_state
        if done:
            break
    return episode_reward


def eval_worker(worker_id, n_episodes, state_space, action_space, action_range,
                policy_state_dict, agent_opts, result_queue):
    worker_device = torch.device('cpu')
    env, _, _, _ = make_env(agent_opts)
    policy = build_actor(state_space, action_space, action_range, agent_opts.actor_network)
    policy.load_state_dict(policy_state_dict)
    policy.to(worker_device, TORCH_DTYPE)
    policy.eval()
    for _ in range(n_episodes):
        state = env_reset(env)
        episode_reward = 0.0
        for _ in range(agent_opts.max_steps):
            action = policy.get_action(state, deterministic=agent_opts.eval_deterministic, device=worker_device)
            next_state, reward, done, _ = env_step(env, action)
            episode_reward += reward
            state = next_state
            if done:
                break
        result_queue.put(episode_reward)
    env.close()


def run_evaluation(sac_trainer, agent_opts, env=None):
    n_eps = agent_opts.eval_num_episodes
    n_workers = min(n_eps, agent_opts.num_workers)
    _, state_space, action_space, action_range = make_env(agent_opts)
    policy_state_dict = {k: v.cpu() for k, v in sac_trainer.policy_net.state_dict().items()}
    result_queue = mp.Queue()
    processes = []
    base, remainder = divmod(n_eps, n_workers)
    for i in range(n_workers):
        worker_eps = base + (1 if i < remainder else 0)
        p = Process(
            target=eval_worker,
            args=(i, worker_eps, state_space, action_space, action_range,
                  policy_state_dict, agent_opts, result_queue),
        )
        p.daemon = True
        p.start()
        processes.append(p)
    rewards = []
    for _ in range(n_eps):
        try:
            rewards.append(result_queue.get(timeout=600))
        except Empty:
            rewards.append(float('nan'))
    for p in processes:
        p.join(timeout=5)
    return aggregate_eval_statistic(rewards, agent_opts.eval_statistic)


def maybe_run_evaluation(sac_trainer, agent_opts, episode_idx, model_path=None, env=None):
    if agent_opts.eval_frequency <= 0:
        return None
    if episode_idx % agent_opts.eval_frequency != 0:
        return None
    stat = run_evaluation(sac_trainer, agent_opts, env=env)
    print(f'Evaluation at episode {episode_idx} | {agent_opts.eval_statistic}: {stat:.2f}')
    return stat


def maybe_save_checkpoint(sac_trainer, model_path, episode_idx, save_frequency):
    if save_frequency <= 0 or episode_idx <= 0 or episode_idx % save_frequency != 0:
        return
    numbered_path = f'{model_path}_ep{episode_idx:06d}'
    sac_trainer.save_model(numbered_path, episode_idx=episode_idx)
    print(f'Saved checkpoint at episode {episode_idx} -> {numbered_path}_checkpoint.pt')


def log_episode_metrics(logger, sac_trainer, agent_opts,
                        episode_reward, episode_steps, episode_q0,
                        total_agent_steps, replay_buffer, model_path=None,
                        eval_env=None):
    next_episode = logger.episode_idx + 1
    eval_stat = maybe_run_evaluation(
        sac_trainer, agent_opts, next_episode,
        model_path=model_path, env=eval_env,
    )
    buffer_size = replay_buffer.get_length()
    logger.log_episode(
        episode_reward,
        episode_steps=episode_steps,
        total_agent_steps=total_agent_steps,
        episode_q0=episode_q0,
        evaluation_statistic=eval_stat,
        buffer_size=buffer_size,
    )


def run_learning_updates(sac_trainer, replay_buffer, agent_opts, action_dim, batch_size, update_itr,
                         auto_entropy, logger=None, training_episode_idx=None):
    if not replay_buffer.can_sample(batch_size):
        return 0
    target_entropy = agent_opts.target_entropy
    if target_entropy is None:
        target_entropy = -1.0 * action_dim
    log_per_step = getattr(agent_opts, 'log_per_gradient_step', True)
    applied = 0
    iteration_metrics = []
    for _ in range(update_itr):
        metrics = sac_trainer.update(
            batch_size,
            reward_scale=agent_opts.reward_scale,
            auto_entropy=auto_entropy,
            target_entropy=target_entropy,
            gamma=agent_opts.gamma,
            soft_tau=agent_opts.soft_tau,
        )
        if metrics is None:
            continue
        applied += 1
        iteration_metrics.append(metrics)
        if logger is not None and log_per_step:
            logger.log_training(metrics)
    if logger is not None and not log_per_step and iteration_metrics:
        logger.log_learning_iteration(iteration_metrics, episode_idx=training_episode_idx)
    return applied


def select_action(policy_net, state, agent_opts, sac_trainer, deterministic, worker_device):
    if sac_trainer.env_step_count < agent_opts.num_random_action_steps:
        return policy_net.sample_action()
    return policy_net.get_action(state, deterministic=deterministic, device=worker_device)


def collect_episode(env, sac_trainer, replay_buffer, agent_opts, action_dim,
                    max_steps, deterministic, logger=None):
    state = env_reset(env)
    episode_q0 = sac_trainer.compute_episode_q0(state)
    episode_reward = 0.0
    episode_steps = 0

    for _ in range(max_steps):
        action = select_action(
            sac_trainer.policy_net, state, agent_opts, sac_trainer, deterministic, device,
        )
        next_state, reward, done, _ = env_step(env, action)
        episode_steps += 1
        replay_buffer.push(state, action, reward, next_state, float(done))
        episode_reward += reward
        state = next_state
        sac_trainer.env_step_count += 1

        if agent_opts.learning_frequency > 0 and should_learn(
            replay_buffer.get_length(), agent_opts.learning_frequency,
            agent_opts.num_warm_start_steps, sac_trainer.env_step_count,
        ):
            run_learning_updates(
                sac_trainer, replay_buffer, agent_opts, action_dim,
                agent_opts.mini_batch_size, agent_opts.update_itr, agent_opts.auto_entropy,
                logger=logger,
            )
        if done:
            break

    if agent_opts.learning_frequency == -1 and should_learn(
        replay_buffer.get_length(), agent_opts.learning_frequency,
        agent_opts.num_warm_start_steps,
    ):
        run_learning_updates(
            sac_trainer, replay_buffer, agent_opts, action_dim,
            agent_opts.mini_batch_size, agent_opts.update_itr, agent_opts.auto_entropy,
            logger=logger,
        )
    return episode_reward, episode_q0, episode_steps


def collect_episode_worker(policy, env, agent_opts, max_steps, deterministic, worker_device, env_step_counter):
    state = env_reset(env)
    episode_reward = 0.0
    episode_steps = 0
    states, actions, rewards, next_states, dones = [], [], [], [], []

    for _ in range(max_steps):
        if env_step_counter.value < agent_opts.num_random_action_steps:
            action = policy.sample_action()
        else:
            action = policy.get_action(state, deterministic=deterministic, device=worker_device)
        with env_step_counter.get_lock():
            env_step_counter.value += 1

        next_state, reward, done, _ = env_step(env, action)
        episode_steps += 1
        states.append(to_observation(state))
        actions.append(np.asarray(action, dtype=NP_DTYPE).reshape(-1))
        rewards.append(float(reward))
        next_states.append(to_observation(next_state))
        dones.append(float(done))
        episode_reward += reward
        state = next_state
        if done:
            break

    return episode_reward, {
        'episode_steps': episode_steps,
        'states': states,
        'actions': actions,
        'rewards': rewards,
        'next_states': next_states,
        'dones': dones,
    }


def worker(worker_id, state_space, action_space, action_range, initial_policy_state,
           event_queue, policy_sync_queue, ack_queue, policy_version, agent_opts, max_episodes,
           deterministic, env_step_counter):
    worker_device = resolve_device(agent_opts) if agent_opts.worker_use_gpu else torch.device('cpu')
    env, _, _, _ = make_env(agent_opts)
    policy = build_actor(
        state_space, action_space, action_range, agent_opts.actor_network,
    ).to(worker_device, TORCH_DTYPE)
    policy.load_state_dict(initial_policy_state)
    local_policy_version = 0
    max_steps = agent_opts.max_steps

    print(f'Worker {worker_id} started on {worker_device}')
    for eps in range(max_episodes):
        local_policy_version = maybe_reload_worker_policy(
            policy, policy_sync_queue, policy_version, local_policy_version,
        )
        try:
            episode_reward, transitions = collect_episode_worker(
                policy, env, agent_opts, max_steps, deterministic, worker_device, env_step_counter,
            )
        except KeyboardInterrupt:
            break

        print(f'Worker {worker_id} | Episode {eps} | Reward {episode_reward:.2f}')
        event_queue.put((
            'episode',
            {
                'worker_id': worker_id,
                'reward': episode_reward,
                'episode_steps': int(transitions['episode_steps']),
                'states': np.asarray(transitions['states'], dtype=NP_DTYPE),
                'actions': np.asarray(transitions['actions'], dtype=NP_DTYPE),
                'rewards': np.asarray(transitions['rewards'], dtype=NP_DTYPE),
                'next_states': np.asarray(transitions['next_states'], dtype=NP_DTYPE),
                'dones': np.asarray(transitions['dones'], dtype=NP_DTYPE),
            },
        ))
        ack_queue.get()

    env.close()
    event_queue.put(('done', worker_id))


def train_single_process(sac_trainer, replay_buffer, agent_opts, model_path,
                         max_episodes, deterministic, logger):
    env, _, action_space, _ = make_env(agent_opts)
    action_dim = action_space.shape[0]
    max_steps = agent_opts.max_steps
    rewards = []
    render = getattr(env, 'render', lambda: None)

    try:
        for eps in range(max_episodes):
            episode_reward, episode_q0, episode_steps = collect_episode(
                env, sac_trainer, replay_buffer, agent_opts, action_dim,
                max_steps, deterministic, logger=logger,
            )
            rewards.append(episode_reward)
            log_episode_metrics(
                logger, sac_trainer, agent_opts,
                episode_reward, episode_steps, episode_q0,
                sac_trainer.env_step_count, replay_buffer,
                model_path=model_path, eval_env=env,
            )
            maybe_save_checkpoint(
                sac_trainer, model_path, logger.episode_idx, agent_opts.save_frequency,
            )
            print(
                'Episode:', eps,
                '| Episode Reward:', episode_reward,
                '| Steps:', episode_steps,
                '| Q0:', episode_q0,
            )
            render()
    except KeyboardInterrupt:
        print('Training interrupted; saving checkpoint...')
        numbered_path = f'{model_path}_ep{logger.episode_idx:06d}'
        sac_trainer.save_model(numbered_path, episode_idx=logger.episode_idx)
        print(f'Saved checkpoint at episode {logger.episode_idx} -> {numbered_path}_checkpoint.pt')
    else:
        numbered_path = f'{model_path}_ep{logger.episode_idx:06d}'
        sac_trainer.save_model(numbered_path, episode_idx=logger.episode_idx)
        print(f'Saved final checkpoint at episode {logger.episode_idx} -> {numbered_path}_checkpoint.pt')
    finally:
        env.close()
        logger.close()
    return rewards


def train_multiprocess(sac_trainer, replay_buffer, agent_opts, model_path,
                       max_episodes, num_workers, deterministic, logger):
    event_queue = mp.Queue()
    policy_sync_queue = mp.Queue()
    ack_queue = mp.Queue()
    policy_version = mp.Value('i', 0)
    env_step_counter = mp.Value('i', 0)
    processes = []
    rewards = []
    finished_workers = 0
    _, state_space, action_space, action_range = make_env(agent_opts)
    action_dim = action_space.shape[0]
    initial_policy_state = policy_state_dict_cpu(sac_trainer.policy_net)

    learn_stride_preview = resolve_multiprocess_learn_stride(agent_opts, num_workers)
    print(
        f'MATLAB parallel: {agent_opts.learn_every_n_episodes} training episode(s) '
        f'-> learn every {learn_stride_preview} worker episode(s) '
        f'({num_workers} workers).',
    )

    for worker_id in range(num_workers):
        p = Process(
            target=worker,
            args=(
                worker_id, state_space, action_space, action_range,
                initial_policy_state, event_queue, policy_sync_queue, ack_queue,
                policy_version, agent_opts, max_episodes, deterministic, env_step_counter,
            ),
        )
        p.daemon = True
        p.start()
        processes.append(p)

    worker_episode_count = 0
    training_episode_idx = 0
    learn_stride = resolve_multiprocess_learn_stride(agent_opts, num_workers)
    pending_rewards = []

    try:
        while finished_workers < num_workers:
            try:
                kind, payload = event_queue.get(timeout=0.5)
            except Empty:
                continue

            if kind == 'done':
                finished_workers += 1
            elif kind == 'episode':
                ingest_worker_episode(replay_buffer, payload)
                ack_queue.put(payload['worker_id'])
                rewards.append(payload['reward'])
                episode_steps = int(payload.get('episode_steps', len(payload['rewards'])))
                sac_trainer.env_step_count += episode_steps
                worker_episode_count += 1
                pending_rewards.append(float(payload['reward']))

                if (
                    agent_opts.learning_frequency == -1
                    and worker_episode_count % learn_stride == 0
                    and should_learn(
                        replay_buffer.get_length(), agent_opts.learning_frequency,
                        agent_opts.num_warm_start_steps,
                    )
                ):
                    training_episode_idx += 1
                    applied = run_learning_updates(
                        sac_trainer, replay_buffer, agent_opts, action_dim,
                        agent_opts.mini_batch_size, agent_opts.update_itr,
                        agent_opts.auto_entropy, logger=logger,
                        training_episode_idx=training_episode_idx,
                    )
                    if applied > 0:
                        sync_policy_to_workers(
                            sac_trainer.policy_net, policy_sync_queue, num_workers,
                        )
                        with policy_version.get_lock():
                            policy_version.value += 1

                log_training_episode = (
                    num_workers <= 1
                    or worker_episode_count % num_workers == 0
                )
                if log_training_episode:
                    round_rewards = pending_rewards[-num_workers:]
                    episode_reward = float(np.mean(round_rewards))
                    episode_q0 = sac_trainer.compute_episode_q0(payload['states'][0])
                    log_episode_metrics(
                        logger, sac_trainer, agent_opts,
                        episode_reward, episode_steps, episode_q0,
                        sac_trainer.env_step_count, replay_buffer,
                        model_path=model_path,
                    )
                maybe_save_checkpoint(
                    sac_trainer, model_path, logger.episode_idx, agent_opts.save_frequency,
                )
                if logger.episode_idx % 50 == 0:
                    print(
                        f'Main | Episode {logger.episode_idx} | '
                        f'Reward {payload["reward"]:.2f} | Buffer {replay_buffer.get_length()} | '
                        f'Policy v{policy_version.value}',
                        flush=True,
                    )
    except KeyboardInterrupt:
        print('Training interrupted; saving checkpoint...')
        numbered_path = f'{model_path}_ep{logger.episode_idx:06d}'
        sac_trainer.save_model(numbered_path, episode_idx=logger.episode_idx)
        print(f'Saved checkpoint at episode {logger.episode_idx} -> {numbered_path}_checkpoint.pt')
    else:
        numbered_path = f'{model_path}_ep{logger.episode_idx:06d}'
        sac_trainer.save_model(numbered_path, episode_idx=logger.episode_idx)
        print(f'Saved final checkpoint at episode {logger.episode_idx} -> {numbered_path}_checkpoint.pt')
    finally:
        for p in processes:
            if p.is_alive():
                p.terminate()
            p.join(timeout=5)
        logger.close()
    return rewards


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='SAC v2 with MATLAB-style parallel training.')
    parser.add_argument(
        '--config', default=None,
        help='Path to agent_options.yaml (default: ./agent_options.yaml)',
    )
    parser.add_argument(
        '--continue-train', action='store_true',
        help='Resume training from the latest numbered checkpoint under model_path',
    )
    parser.add_argument(
        '--checkpoint', default=None,
        help='Full path to a specific .pt checkpoint file to resume from',
    )
    args = parser.parse_args()

    try:
        mp.set_start_method('spawn')
    except RuntimeError:
        pass

    agent_opts = load_agent_opts(args.config)
    device = resolve_device(agent_opts)
    print(device)
    print(f'Environment: {agent_opts.env_name}')

    model_path = agent_opts.model_path
    probe_env, state_space, action_space, action_range = make_env(agent_opts)
    print(
        f'Observation dim: {state_space.shape[0]}, '
        f'Action dim: {action_space.shape[0]}',
    )
    probe_env.close()

    if agent_opts.mode == 'train':
        replay_buffer = ReplayBuffer(agent_opts.experience_buffer_length)
        sac_trainer = SAC_Trainer(
            replay_buffer, state_space, action_space,
            action_range=action_range, opts=agent_opts,
        )
        if args.checkpoint:
            checkpoint_path = args.checkpoint
            prefix = (checkpoint_path[:-len('_checkpoint.pt')]
                      if checkpoint_path.endswith('_checkpoint.pt')
                      else checkpoint_path)
            sac_trainer.load_model(prefix)
            print(f'Resumed from checkpoint: {checkpoint_path}')
        elif args.continue_train:
            prefix, latest_ep = find_latest_checkpoint(model_path)
            if prefix is None:
                raise FileNotFoundError(
                    f'No checkpoint found under model_path: {model_path} '
                    f'(expected files matching {model_path}_ep<N>_checkpoint.pt)'
                )
            sac_trainer.load_model(prefix)
            print(f'Auto-resumed from episode {latest_ep}: {prefix}_checkpoint.pt')
        elif agent_opts.resume_checkpoint:
            _rc = agent_opts.resume_checkpoint
            if _rc.endswith('_checkpoint.pt'):
                sac_trainer.load_model(_rc[:-len('_checkpoint.pt')])
                print(f'Resumed full training state from: {_rc}')
            else:
                sac_trainer.load_policy(_rc)
        logger = TrainingLogger(
            log_dir=agent_opts.tensorboard_dir,
            reward_window=agent_opts.reward_window,
            log_metrics=agent_opts.log_metrics,
        )

        if agent_opts.num_workers > 1:
            print(f'Training with {agent_opts.num_workers} workers on {device}')
            print('Workers roll out on CPU; replay buffer and learning stay in the main process.')
            train_multiprocess(
                sac_trainer, replay_buffer, agent_opts, model_path,
                agent_opts.max_episodes, agent_opts.num_workers,
                deterministic=agent_opts.deterministic, logger=logger,
            )
        else:
            print(f'Training single-process on {device}')
            train_single_process(
                sac_trainer, replay_buffer, agent_opts, model_path,
                agent_opts.max_episodes, deterministic=agent_opts.deterministic,
                logger=logger,
            )

    elif agent_opts.mode == 'test':
        replay_buffer = ReplayBuffer(agent_opts.experience_buffer_length)
        sac_trainer = SAC_Trainer(
            replay_buffer, state_space, action_space,
            action_range=action_range, opts=agent_opts,
        )
        sac_trainer.load_model(model_path)
        env, _, _, _ = make_env(agent_opts)
        max_steps = agent_opts.max_steps
        render = getattr(env, 'render', lambda: None)

        for eps in range(agent_opts.test_episodes):
            state = env_reset(env)
            episode_reward = 0.0
            for _ in range(max_steps):
                action = sac_trainer.policy_net.get_action(
                    state, deterministic=agent_opts.deterministic, device=device,
                )
                next_state, reward, done, _ = env_step(env, action)
                render()
                episode_reward += reward
                state = next_state
                if done:
                    break
            print('Episode:', eps, '| Episode Reward:', episode_reward)
        env.close()
    else:
        raise ValueError(f'Unsupported runtime.mode: {agent_opts.mode}')
