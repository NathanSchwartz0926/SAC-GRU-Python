'''
Soft Actor-Critic version 2 with GRU (MATLAB-style recurrent SAC)
Supports single-process or sync parallel episode learning with ball_balance env.
paper: https://arxiv.org/pdf/1812.05905.pdf
'''

import argparse
import io
import math
import os

import numpy as np
import torch
import torch.multiprocessing as mp
from queue import Empty

from common.agent_opts import (
    clip_gradients,
    load_agent_opts,
    make_optimizer,
    should_learn,
)
from common.buffers import ReplayBufferGRU
from common.checkpoint_io import find_latest_checkpoint, torch_load_buffer
from common.env_factory import make_env
from common.network_factory import build_actor, build_critic
from common.training_logger import TrainingLogger

device = torch.device('cpu')
OBS_DTYPE = np.float64
TORCH_DTYPE = torch.float32
_DEFAULT_GRU_CONFIG = os.path.join(os.path.dirname(__file__), 'agent_options_gru.yaml')


def resolve_device(agent_opts):
    if agent_opts.use_gpu and torch.cuda.is_available():
        return torch.device('cuda:' + str(agent_opts.device))
    return torch.device('cpu')


def configure_training_device(agent_opts):
    """Set module-level training device before constructing SAC_Trainer."""
    global device
    device = resolve_device(agent_opts)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    return device


def to_observation(obs):
    return np.asarray(obs, dtype=OBS_DTYPE)


def env_reset(env):
    result = env.reset()
    if isinstance(result, tuple):
        return to_observation(result[0])
    return to_observation(result)


def env_step(env, action):
    action = np.asarray(action, dtype=OBS_DTYPE).reshape(-1)
    result = env.step(action)
    if len(result) == 5:
        next_state, reward, terminated, truncated, info = result
        done = terminated or truncated
    else:
        next_state, reward, done, info = result
    return to_observation(next_state), float(reward), bool(done), info


class SAC_Trainer():
    def __init__(self, replay_buffer, state_space, action_space, action_range, opts,
                 train_device=None):
        self.replay_buffer = replay_buffer
        self.opts = opts
        self.update_count = 0
        self.device = train_device if train_device is not None else device

        self.soft_q_net1 = build_critic(state_space, action_space, opts.critic_network).to(
            self.device, TORCH_DTYPE,
        )
        self.soft_q_net2 = build_critic(state_space, action_space, opts.critic_network).to(
            self.device, TORCH_DTYPE,
        )
        self.target_soft_q_net1 = build_critic(state_space, action_space, opts.critic_network).to(
            self.device, TORCH_DTYPE,
        )
        self.target_soft_q_net2 = build_critic(state_space, action_space, opts.critic_network).to(
            self.device, TORCH_DTYPE,
        )
        self.policy_net = build_actor(
            state_space, action_space, action_range, opts.actor_network,
        ).to(self.device, TORCH_DTYPE)
        self.log_alpha = torch.tensor(
            [math.log(opts.entropy_weight)], dtype=TORCH_DTYPE,
            requires_grad=True, device=self.device,
        )
        print('Soft Q Network (1,2): ', self.soft_q_net1)
        print('Policy Network: ', self.policy_net)

        for target_param, param in zip(self.target_soft_q_net1.parameters(), self.soft_q_net1.parameters()):
            target_param.data.copy_(param.data)
        for target_param, param in zip(self.target_soft_q_net2.parameters(), self.soft_q_net2.parameters()):
            target_param.data.copy_(param.data)

        self.soft_q_optimizer1 = make_optimizer(self.soft_q_net1.parameters(), opts.critic_optimizer)
        self.soft_q_optimizer2 = make_optimizer(self.soft_q_net2.parameters(), opts.critic_optimizer)
        self.policy_optimizer = make_optimizer(self.policy_net.parameters(), opts.actor_optimizer)
        self.alpha_optimizer = make_optimizer([self.log_alpha], opts.alpha_optimizer)
        self.alpha = self.log_alpha.exp().detach()
        self.env_step_count = 0
        self.policy_net.train()
        self.soft_q_net1.train()
        self.soft_q_net2.train()

    def _zero_hidden(self, gru_dim, batch_size):
        return torch.zeros(1, batch_size, gru_dim, dtype=TORCH_DTYPE, device=self.device)

    @staticmethod
    def _masked_mean(tensor, mask):
        while mask.dim() < tensor.dim():
            mask = mask.unsqueeze(-1)
        mask = mask.to(dtype=tensor.dtype, device=tensor.device)
        denom = mask.sum().clamp(min=1.0)
        return (tensor * mask).sum() / denom

    def update(self, batch_size, reward_scale=1.0, auto_entropy=True, target_entropy=-2,
               gamma=0.99, soft_tau=1e-2, batch=None):
        self.update_count += 1
        update_policy = (self.update_count % self.opts.policy_update_frequency) == 0
        update_target = (self.update_count % self.opts.target_update_frequency) == 0

        self.soft_q_net1.train()
        self.soft_q_net2.train()
        self.policy_net.train()

        if batch is None:
            batch = self.replay_buffer.sample(batch_size)
        if batch is None:
            if self.update_count <= 3 or self.update_count % 200 == 0:
                print(
                    f'Update skipped: replay sample returned None '
                    f'(buffer={self.replay_buffer.get_length()}, batch={batch_size})',
                    flush=True,
                )
            return None

        state_sequence, action, reward, done, mask = batch
        if state_sequence.shape[0] != batch_size:
            return None

        state_sequence = torch.as_tensor(state_sequence, dtype=TORCH_DTYPE, device=self.device)
        action = torch.as_tensor(action, dtype=TORCH_DTYPE, device=self.device)
        reward = torch.as_tensor(reward, dtype=TORCH_DTYPE, device=self.device).unsqueeze(-1)
        done = torch.as_tensor(done, dtype=TORCH_DTYPE, device=self.device).unsqueeze(-1)
        mask = torch.as_tensor(mask, dtype=torch.bool, device=self.device)
        transition_mask = mask.unsqueeze(-1)
        state = state_sequence[:, :-1, :]

        alpha = (
            self.log_alpha.exp().detach()
            if auto_entropy
            else torch.as_tensor(self.opts.entropy_weight, dtype=TORCH_DTYPE, device=self.device)
        )
        self.alpha = alpha

        critic_hidden = self._zero_hidden(self.soft_q_net1.gru_hidden_size, batch_size)
        actor_hidden = self._zero_hidden(self.policy_net.gru_hidden_size, batch_size)

        predicted_q_value1, _ = self.soft_q_net1(state, action, critic_hidden)
        predicted_q_value2, _ = self.soft_q_net2(state, action, critic_hidden)
        new_action, log_prob, z, mean, std, _ = self.policy_net.evaluate(state, actor_hidden)
        reward = reward_scale * reward
        alpha_loss = None

        with torch.no_grad():
            target_actor_hidden = self._zero_hidden(self.policy_net.gru_hidden_size, batch_size)
            target_critic_hidden = self._zero_hidden(self.soft_q_net1.gru_hidden_size, batch_size)
            next_action_sequence, next_log_prob_sequence, *_ = self.policy_net.evaluate(
                state_sequence, target_actor_hidden,
            )
            target_q1, _ = self.target_soft_q_net1(
                state_sequence, next_action_sequence, target_critic_hidden,
            )
            target_q2, _ = self.target_soft_q_net2(
                state_sequence, next_action_sequence, target_critic_hidden,
            )
            target_q_min = torch.min(target_q1, target_q2)[:, 1:, :]
            next_log_prob = next_log_prob_sequence[:, 1:, :]

        target_soft_value = gamma * target_q_min - alpha * next_log_prob
        target_q_value = reward + (1 - done) * target_soft_value
        q_value_loss1 = 0.5 * self._masked_mean(
            (predicted_q_value1 - target_q_value.detach()) ** 2, transition_mask,
        )
        q_value_loss2 = 0.5 * self._masked_mean(
            (predicted_q_value2 - target_q_value.detach()) ** 2, transition_mask,
        )

        self.soft_q_optimizer1.zero_grad()
        q_value_loss1.backward()
        clip_gradients(self.soft_q_net1.parameters(), self.opts.critic_optimizer)
        self.soft_q_optimizer1.step()
        self.soft_q_optimizer2.zero_grad()
        q_value_loss2.backward()
        clip_gradients(self.soft_q_net2.parameters(), self.opts.critic_optimizer)
        self.soft_q_optimizer2.step()

        predict_q1, _ = self.soft_q_net1(state, new_action, critic_hidden)
        predict_q2, _ = self.soft_q_net2(state, new_action, critic_hidden)
        predicted_new_q_value = torch.min(predict_q1, predict_q2)

        policy_loss = None
        if update_policy:
            policy_loss = self._masked_mean(
                self.alpha * log_prob - predicted_new_q_value,
                transition_mask,
            )
            self.policy_optimizer.zero_grad()
            policy_loss.backward()
            clip_gradients(self.policy_net.parameters(), self.opts.actor_optimizer)
            self.policy_optimizer.step()

            if auto_entropy:
                alpha_for_loss = self.log_alpha.exp()
                alpha_loss = -self._masked_mean(
                    alpha_for_loss * (log_prob + target_entropy).detach(),
                    transition_mask,
                )
                self.alpha_optimizer.zero_grad()
                alpha_loss.backward()
                clip_gradients([self.log_alpha], self.opts.alpha_optimizer)
                self.alpha_optimizer.step()
                min_alpha = getattr(self.opts, 'min_entropy_weight', 0.05)
                if min_alpha > 0:
                    with torch.no_grad():
                        self.log_alpha.clamp_(min=math.log(min_alpha))
                self.alpha = self.log_alpha.exp().detach()

        if update_target:
            for target_param, param in zip(self.target_soft_q_net1.parameters(), self.soft_q_net1.parameters()):
                target_param.data.copy_(target_param.data * (1.0 - soft_tau) + param.data * soft_tau)
            for target_param, param in zip(self.target_soft_q_net2.parameters(), self.soft_q_net2.parameters()):
                target_param.data.copy_(target_param.data * (1.0 - soft_tau) + param.data * soft_tau)

        alpha_val = float(self.alpha.detach().cpu().item())
        metrics = {
            'critic_loss1': float(q_value_loss1.detach().cpu().item()),
            'critic_loss2': float(q_value_loss2.detach().cpu().item()),
            'critic_loss': float(((q_value_loss1 + q_value_loss2) * 0.5).detach().cpu().item()),
            'policy_loss': float(policy_loss.detach().cpu().item()) if policy_loss is not None else None,
            'alpha_loss': float(alpha_loss.detach().cpu().item()) if alpha_loss is not None else None,
            'alpha': alpha_val,
            'log_alpha': float(self.log_alpha.detach().cpu().item()),
            'q_value': float(self._masked_mean(
                predicted_new_q_value, transition_mask,
            ).detach().cpu().item()),
        }
        for key, value in metrics.items():
            if value is not None and not np.isfinite(value):
                return None
        return metrics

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
        torch.save(self.soft_q_net1.state_dict(), path + '_q1')
        torch.save(self.soft_q_net2.state_dict(), path + '_q2')
        torch.save(self.target_soft_q_net1.state_dict(), path + '_target_q1')
        torch.save(self.target_soft_q_net2.state_dict(), path + '_target_q2')
        torch.save(self.policy_net.state_dict(), path + '_policy')
        torch.save(
            self._checkpoint_payload(episode_idx=episode_idx, evaluation_statistic=evaluation_statistic),
            path + '_checkpoint.pt',
        )

    def load_model(self, path, training_mode=False):
        episode_idx = 0
        checkpoint_path = path + '_checkpoint.pt'
        if os.path.isfile(checkpoint_path):
            checkpoint = torch_load_buffer(
                io.BytesIO(open(checkpoint_path, 'rb').read()),
                map_location=self.device,
            )
            self.soft_q_net1.load_state_dict(checkpoint['soft_q_net1'])
            self.soft_q_net2.load_state_dict(checkpoint['soft_q_net2'])
            self.target_soft_q_net1.load_state_dict(checkpoint['target_soft_q_net1'])
            self.target_soft_q_net2.load_state_dict(checkpoint['target_soft_q_net2'])
            self.policy_net.load_state_dict(checkpoint['policy_net'])
            self.log_alpha.data.copy_(checkpoint['log_alpha'].to(self.device))
            self.alpha = checkpoint.get('alpha', self.log_alpha.exp()).to(self.device).detach()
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
            episode_idx = int(checkpoint.get('episode_idx') or 0)
        else:
            self.soft_q_net1.load_state_dict(torch_load_buffer(
                io.BytesIO(open(path + '_q1', 'rb').read()), map_location=self.device,
            ))
            self.soft_q_net2.load_state_dict(torch_load_buffer(
                io.BytesIO(open(path + '_q2', 'rb').read()), map_location=self.device,
            ))
            self.policy_net.load_state_dict(torch_load_buffer(
                io.BytesIO(open(path + '_policy', 'rb').read()), map_location=self.device,
            ))
            target_q1_path = path + '_target_q1'
            target_q2_path = path + '_target_q2'
            if os.path.isfile(target_q1_path) and os.path.isfile(target_q2_path):
                self.target_soft_q_net1.load_state_dict(torch_load_buffer(
                    io.BytesIO(open(target_q1_path, 'rb').read()), map_location=self.device,
                ))
                self.target_soft_q_net2.load_state_dict(torch_load_buffer(
                    io.BytesIO(open(target_q2_path, 'rb').read()), map_location=self.device,
                ))
            else:
                self.target_soft_q_net1.load_state_dict(self.soft_q_net1.state_dict())
                self.target_soft_q_net2.load_state_dict(self.soft_q_net2.state_dict())

        self.soft_q_net1.to(device=self.device, dtype=TORCH_DTYPE)
        self.soft_q_net2.to(device=self.device, dtype=TORCH_DTYPE)
        self.target_soft_q_net1.to(device=self.device, dtype=TORCH_DTYPE)
        self.target_soft_q_net2.to(device=self.device, dtype=TORCH_DTYPE)
        self.policy_net.to(device=self.device, dtype=TORCH_DTYPE)
        self.log_alpha = self.log_alpha.to(device=self.device, dtype=TORCH_DTYPE)
        self.alpha = self.log_alpha.exp().detach()
        if training_mode:
            self.soft_q_net1.train()
            self.soft_q_net2.train()
            self.policy_net.train()
        else:
            self.soft_q_net1.eval()
            self.soft_q_net2.eval()
            self.policy_net.eval()

        return {
            'path_prefix': path,
            'checkpoint_path': checkpoint_path if os.path.isfile(checkpoint_path) else None,
            'episode_idx': episode_idx,
            'update_count': self.update_count,
            'env_step_count': self.env_step_count,
        }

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
                state_t = torch.as_tensor(
                    state, dtype=TORCH_DTYPE, device=self.device,
                ).unsqueeze(0).unsqueeze(0)
                critic_hidden = self._zero_hidden(self.soft_q_net1.gru_hidden_size, 1)
                actor_hidden = self._zero_hidden(self.policy_net.gru_hidden_size, 1)
                mean, std, _ = self.policy_net.forward(state_t, actor_hidden)
                action = self.policy_net.action_range * torch.tanh(mean)
                q1, _ = self.soft_q_net1(state_t, action, critic_hidden)
                q2, _ = self.soft_q_net2(state_t, action, critic_hidden)
                q0 = float(torch.min(q1, q2)[0, 0, 0].cpu().item())
        finally:
            self.soft_q_net1.train(modes[0])
            self.soft_q_net2.train(modes[1])
            self.policy_net.train(modes[2])
        return q0


def policy_state_dict_cpu(policy_net):
    return {k: v.detach().cpu() for k, v in policy_net.state_dict().items()}


def serialize_policy_bytes(policy_net):
    """Serialize policy weights to bytes (safe across processes / torch versions)."""
    buffer = io.BytesIO()
    torch.save(policy_state_dict_cpu(policy_net), buffer)
    return buffer.getvalue()


def deserialize_policy_state(policy_bytes):
    if not policy_bytes:
        return None
    return torch_load_buffer(io.BytesIO(policy_bytes), map_location='cpu')


def _load_policy_state_dict(policy_net, state_source):
    if isinstance(state_source, (bytes, bytearray)):
        state_dict = deserialize_policy_state(state_source)
    else:
        state_dict = state_source
    if state_dict is None:
        raise ValueError('policy state is empty')

    target_device = next(policy_net.parameters()).device
    target_dtype = next(policy_net.parameters()).dtype
    mapped = {
        key: value.to(device=target_device, dtype=target_dtype)
        for key, value in state_dict.items()
    }
    try:
        policy_net.load_state_dict(mapped, assign=True)
    except TypeError:
        policy_net.load_state_dict(mapped)
    policy_net.eval()


def publish_worker_policy(policy_net, shared_policy, policy_version, policy_lock):
    """Atomically publish policy bytes + version for all workers."""
    payload = serialize_policy_bytes(policy_net)
    with policy_lock:
        shared_policy['state'] = payload
        policy_version.value += 1
        version = int(policy_version.value)
        shared_policy['version'] = version
    return version


def sync_policy_to_workers_queue(policy_net, policy_sync_queue):
    """Publish latest policy weights for async workers (queue-based)."""
    state = policy_state_dict_cpu(policy_net)
    while True:
        try:
            policy_sync_queue.get_nowait()
        except Empty:
            break
    policy_sync_queue.put(state)


def apply_latest_policy_sync(policy_net, policy_sync_queue):
    latest = None
    while True:
        try:
            latest = policy_sync_queue.get_nowait()
        except Empty:
            break
    if latest is not None:
        _load_policy_state_dict(policy_net, latest)


def maybe_reload_worker_policy_queue(policy_net, policy_sync_queue, policy_version,
                                     local_version, worker_id=None):
    with policy_version.get_lock():
        current = int(policy_version.value)
    if current == local_version:
        return local_version
    apply_latest_policy_sync(policy_net, policy_sync_queue)
    policy_net.eval()
    if worker_id is not None and local_version < current:
        print(f'Async worker {worker_id} | loaded policy v{current}', flush=True)
    return current


def maybe_reload_worker_policy(policy_net, shared_policy, policy_version, policy_lock,
                               local_version, worker_id=None):
    with policy_lock:
        current = int(policy_version.value)
        if current == local_version:
            return local_version
        payload = shared_policy.get('state')
        shared_ver = int(shared_policy.get('version', -1))

    if payload is None or shared_ver != current:
        prefix = f'Worker {worker_id} | ' if worker_id is not None else ''
        print(
            f'{prefix}WARNING: policy v{current} not ready '
            f'(shared v{shared_ver}, local v{local_version}). Retrying next episode.',
            flush=True,
        )
        return local_version

    try:
        _load_policy_state_dict(policy_net, payload)
    except Exception as exc:
        prefix = f'Worker {worker_id} | ' if worker_id is not None else ''
        print(f'{prefix}WARNING: failed to load policy v{current}: {exc}', flush=True)
        return local_version

    if worker_id is not None and local_version < current:
        print(f'Worker {worker_id} | loaded policy v{current}', flush=True)
    return current


def ingest_worker_episode(replay_buffer, payload):
    replay_buffer.push_episode(
        payload['states'],
        payload['actions'],
        payload['rewards'],
        payload['next_states'],
        payload['dones'],
        episode_id=payload['episode_id'],
    )


def aggregate_eval_statistic(rewards, statistic_type):
    if not rewards:
        return float('nan')
    arr = np.asarray(rewards, dtype=OBS_DTYPE)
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


def rollout_eval_episode(env, sac_trainer, max_steps, deterministic):
    state = env_reset(env)
    episode_reward = 0.0
    hidden_out = sac_trainer._zero_hidden(sac_trainer.policy_net.gru_hidden_size, 1)
    with torch.no_grad():
        for _ in range(max_steps):
            hidden_in = hidden_out.detach()
            action, hidden_out = sac_trainer.policy_net.get_action(
                state, hidden_in, deterministic=deterministic, device=sac_trainer.device,
            )
            next_state, reward, done, _ = env_step(env, action)
            episode_reward += reward
            state = next_state
            if done:
                break
    return episode_reward


def run_evaluation(sac_trainer, agent_opts, env=None):
    close_env = env is None
    if env is None:
        env, _, _, _ = make_env(agent_opts)
    max_steps = agent_opts.max_steps
    rewards = []
    modes = (
        sac_trainer.soft_q_net1.training,
        sac_trainer.soft_q_net2.training,
        sac_trainer.policy_net.training,
    )
    sac_trainer.soft_q_net1.eval()
    sac_trainer.soft_q_net2.eval()
    sac_trainer.policy_net.eval()
    try:
        for _ in range(agent_opts.eval_num_episodes):
            rewards.append(rollout_eval_episode(
                env, sac_trainer, max_steps, agent_opts.eval_deterministic,
            ))
    finally:
        sac_trainer.soft_q_net1.train(modes[0])
        sac_trainer.soft_q_net2.train(modes[1])
        sac_trainer.policy_net.train(modes[2])
        if close_env:
            env.close()
    return aggregate_eval_statistic(rewards, agent_opts.eval_statistic)


def maybe_run_evaluation(sac_trainer, agent_opts, episode_idx, model_path=None, env=None):
    if agent_opts.eval_frequency <= 0:
        return None
    if episode_idx % agent_opts.eval_frequency != 0:
        return None
    stat = run_evaluation(sac_trainer, agent_opts, env=env)
    print(f'Evaluation at episode {episode_idx} | {agent_opts.eval_statistic}: {stat:.2f}')
    if model_path is not None:
        eval_model_path = f'{model_path}_eval_ep{episode_idx:06d}'
        sac_trainer.save_model(
            eval_model_path,
            episode_idx=episode_idx,
            evaluation_statistic=stat,
        )
        print(f'Saved evaluation checkpoint at episode {episode_idx} -> {eval_model_path}')
    return stat


def continue_training_from_checkpoint(sac_trainer, logger, model_path, num_warm_start_steps):
    prefix, _ = find_latest_checkpoint(model_path)
    if prefix is None:
        raise FileNotFoundError(
            f'No checkpoint found for model path: {model_path} '
            f'(expected {model_path}_checkpoint.pt or {model_path}_eval_ep*_checkpoint.pt)',
        )

    resume = sac_trainer.load_model(prefix, training_mode=True)
    logger.resume(resume['episode_idx'], resume['update_count'])
    sac_trainer.env_step_count = 0

    print(
        f'Continue training from {resume.get("checkpoint_path") or prefix}',
        flush=True,
    )
    print(
        f'  episode_idx={resume["episode_idx"]} | '
        f'gradient_steps={resume["update_count"]} | '
        f'replay_buffer=0 (new reward transitions only)',
        flush=True,
    )
    print(
        f'  env_step_count reset to 0; learning resumes after '
        f'{num_warm_start_steps} warm-start transitions',
        flush=True,
    )
    return resume


def maybe_save_checkpoint(sac_trainer, model_path, episode_idx, save_frequency):
    if save_frequency <= 0 or episode_idx <= 0 or episode_idx % save_frequency != 0:
        return
    sac_trainer.save_model(model_path, episode_idx=episode_idx)
    print(f'Saved checkpoint at episode {episode_idx} -> {model_path}')


def log_episode_metrics(logger, sac_trainer, agent_opts,
                        episode_reward, episode_steps, episode_q0,
                        total_agent_steps, replay_buffer, model_path=None,
                        eval_env=None, episode_index=None):
    next_episode = (
        int(episode_index) if episode_index is not None else logger.episode_idx + 1
    )
    eval_stat = maybe_run_evaluation(
        sac_trainer, agent_opts, next_episode,
        model_path=model_path, env=eval_env,
    )
    logger.log_episode(
        episode_reward,
        episode_steps=episode_steps,
        total_agent_steps=total_agent_steps,
        episode_q0=episode_q0,
        evaluation_statistic=eval_stat,
        buffer_size=replay_buffer.get_length(),
        episode_index=episode_index,
    )


def run_learning_updates(sac_trainer, replay_buffer, agent_opts, action_dim, batch_size, update_itr,
                         auto_entropy, logger=None, training_episode_idx=None):
    if not replay_buffer.can_sample(batch_size):
        print(
            f'Learning skipped: buffer size {replay_buffer.get_length()} '
            f'< required {max(2, int(batch_size))}',
            flush=True,
        )
        return 0
    target_entropy = agent_opts.target_entropy
    if target_entropy is None:
        target_entropy = -1.0 * action_dim
    log_per_step = getattr(agent_opts, 'log_per_gradient_step', True)
    applied = 0
    skipped = 0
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
            skipped += 1
            continue
        applied += 1
        iteration_metrics.append(metrics)
        if logger is not None and log_per_step:
            logger.log_training(metrics)
    if applied == 0:
        print(
            f'Learning produced 0/{update_itr} updates '
            f'(skipped={skipped}, buffer={replay_buffer.get_length()}, '
            f'batch={batch_size}, seq={agent_opts.sequence_length})',
            flush=True,
        )
    if logger is not None and not log_per_step and iteration_metrics:
        logger.log_learning_iteration(iteration_metrics, episode_idx=training_episode_idx)
    return applied


def collect_episode(env, sac_trainer, replay_buffer, agent_opts, action_dim,
                    max_steps, deterministic, episode_id=0, logger=None):
    state = env_reset(env)
    episode_q0 = sac_trainer.compute_episode_q0(state)
    episode_reward = 0.0
    episode_steps = 0
    hidden_out = sac_trainer._zero_hidden(sac_trainer.policy_net.gru_hidden_size, 1)

    with torch.no_grad():
        for _ in range(max_steps):
            hidden_in = hidden_out.detach()
            action, hidden_out = sac_trainer.policy_net.get_action(
                state, hidden_in, deterministic=deterministic, device=sac_trainer.device,
            )
            next_state, reward, done, _ = env_step(env, action)
            episode_steps += 1
            replay_buffer.push(
                state, action, reward, next_state, float(done), episode_id=episode_id,
            )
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


def collect_episode_worker(policy, env, agent_opts, max_steps, deterministic, worker_device):
    state = env_reset(env)
    episode_reward = 0.0
    episode_steps = 0
    hidden_out = torch.zeros(
        1, 1, policy.gru_hidden_size, dtype=TORCH_DTYPE, device=worker_device,
    )
    states, actions, rewards, next_states, dones = [], [], [], [], []

    policy.eval()
    with torch.no_grad():
        for _ in range(max_steps):
            hidden_in = hidden_out.detach()
            action, hidden_out = policy.get_action(
                state, hidden_in, deterministic=deterministic, device=worker_device,
            )
            next_state, reward, done, _ = env_step(env, action)
            episode_steps += 1
            states.append(to_observation(state))
            actions.append(np.asarray(action, dtype=OBS_DTYPE))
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


def worker(worker_id, state_space, action_space, action_range, event_queue, shared_policy,
           ack_queue, policy_version, policy_lock, agent_opts, max_episodes, deterministic):
    worker_device = resolve_device(agent_opts) if agent_opts.worker_use_gpu else torch.device('cpu')
    if worker_device.type == 'cuda':
        torch.cuda.set_device(worker_device)
    env, _, _, _ = make_env(agent_opts)
    policy = build_actor(
        state_space, action_space, action_range, agent_opts.actor_network,
    ).to(worker_device, TORCH_DTYPE)
    policy.eval()
    local_policy_version = -1
    local_policy_version = maybe_reload_worker_policy(
        policy, shared_policy, policy_version, policy_lock,
        local_policy_version, worker_id=worker_id,
    )
    max_steps = agent_opts.max_steps

    print(f'Worker {worker_id} started on {worker_device}')
    for eps in range(max_episodes):
        local_policy_version = maybe_reload_worker_policy(
            policy, shared_policy, policy_version, policy_lock,
            local_policy_version, worker_id=worker_id,
        )
        episode_id = worker_id * 1_000_000_000 + eps
        try:
            episode_reward, transitions = collect_episode_worker(
                policy, env, agent_opts, max_steps, deterministic, worker_device,
            )
        except KeyboardInterrupt:
            break

        print(f'Worker {worker_id} | Episode {eps} | Reward {episode_reward:.2f}')
        event_queue.put((
            'episode',
            {
                'worker_id': worker_id,
                'episode_id': episode_id,
                'reward': episode_reward,
                'episode_steps': int(transitions['episode_steps']),
                'states': np.asarray(transitions['states'], dtype=OBS_DTYPE),
                'actions': np.asarray(transitions['actions'], dtype=OBS_DTYPE),
                'rewards': np.asarray(transitions['rewards'], dtype=OBS_DTYPE),
                'next_states': np.asarray(transitions['next_states'], dtype=OBS_DTYPE),
                'dones': np.asarray(transitions['dones'], dtype=OBS_DTYPE),
            },
        ))
        ack_queue.get()
        local_policy_version = maybe_reload_worker_policy(
            policy, shared_policy, policy_version, policy_lock,
            local_policy_version, worker_id=worker_id,
        )

    env.close()
    event_queue.put(('done', worker_id))


def _persistent_worker(worker_id, state_space, action_space, action_range,
                       event_queue, policy_sync_queue, ack_queue, policy_version,
                       agent_opts, max_episodes, deterministic):
    """Long-lived async worker: independent episodes, policy reload per episode."""
    worker_device = resolve_device(agent_opts) if agent_opts.worker_use_gpu else torch.device('cpu')
    if worker_device.type == 'cuda':
        torch.cuda.set_device(worker_device)
    env, _, _, _ = make_env(agent_opts)
    policy = build_actor(
        state_space, action_space, action_range, agent_opts.actor_network,
    ).to(worker_device, TORCH_DTYPE)
    policy.eval()
    local_policy_version = -1
    local_policy_version = maybe_reload_worker_policy_queue(
        policy, policy_sync_queue, policy_version, local_policy_version, worker_id=worker_id,
    )
    max_steps = agent_opts.max_steps

    print(f'Async worker {worker_id} started on {worker_device}', flush=True)
    for eps in range(max_episodes):
        local_policy_version = maybe_reload_worker_policy_queue(
            policy, policy_sync_queue, policy_version, local_policy_version, worker_id=worker_id,
        )
        episode_id = worker_id * 1_000_000_000 + eps
        try:
            episode_reward, transitions = collect_episode_worker(
                policy, env, agent_opts, max_steps, deterministic, worker_device,
            )
        except KeyboardInterrupt:
            break

        event_queue.put((
            'episode',
            {
                'worker_id': worker_id,
                'episode_id': episode_id,
                'reward': episode_reward,
                'episode_steps': int(transitions['episode_steps']),
                'states': np.asarray(transitions['states'], dtype=OBS_DTYPE),
                'actions': np.asarray(transitions['actions'], dtype=OBS_DTYPE),
                'rewards': np.asarray(transitions['rewards'], dtype=OBS_DTYPE),
                'next_states': np.asarray(transitions['next_states'], dtype=OBS_DTYPE),
                'dones': np.asarray(transitions['dones'], dtype=OBS_DTYPE),
            },
        ))
        ack_queue.get()

    env.close()
    event_queue.put(('done', worker_id))


def _process_async_episode(payload, sac_trainer, replay_buffer, agent_opts, model_path,
                           logger, rewards, episode_counter, total_agent_steps):
    worker_id = int(payload['worker_id'])
    ep_steps = int(payload.get('episode_steps', len(payload['rewards'])))
    total_agent_steps[0] += ep_steps

    ingest_worker_episode(replay_buffer, payload)
    ep_reward = float(payload['reward'])
    rewards.append(ep_reward)
    episode_counter[0] += 1

    episode_q0 = sac_trainer.compute_episode_q0(payload['states'][0])
    log_episode_metrics(
        logger, sac_trainer, agent_opts,
        ep_reward, ep_steps, episode_q0,
        total_agent_steps[0], replay_buffer,
        model_path=model_path,
        episode_index=episode_counter[0],
    )
    maybe_save_checkpoint(
        sac_trainer, model_path, logger.episode_idx, agent_opts.save_frequency,
    )
    print(
        f'Worker {worker_id} | Episode {episode_counter[0]} '
        f'| Reward {ep_reward:.2f} | Steps {ep_steps}',
        flush=True,
    )
    return ep_steps


def train_async(sac_trainer, replay_buffer, agent_opts, model_path,
                max_episodes, num_workers, deterministic, logger):
    """MATLAB OffPolicyTrainer-style async parallel training."""
    ctx = mp.get_context('spawn')
    event_queue = ctx.Queue()
    policy_sync_queue = ctx.Queue()
    ack_queue = ctx.Queue()
    policy_version = ctx.Value('i', 0)
    processes = []
    rewards = []
    finished_workers = 0
    _, state_space, action_space, action_range = make_env(agent_opts)
    action_dim = action_space.shape[0]

    num_epoch = agent_opts.num_epoch
    max_mb_per_epoch = agent_opts.max_mini_batch_per_epoch
    mbsz = agent_opts.mini_batch_size
    warm_start_samples = agent_opts.num_warm_start_steps
    learn_freq = agent_opts.learning_frequency

    print(
        f'MATLAB async parallel: {num_workers} workers, '
        f'num_epoch={num_epoch}, max_mb_per_epoch={max_mb_per_epoch}, '
        f'mini_batch_size={mbsz}, sequence_length={agent_opts.sequence_length}',
        flush=True,
    )

    sync_policy_to_workers_queue(sac_trainer.policy_net, policy_sync_queue)

    for worker_id in range(num_workers):
        p = ctx.Process(
            target=_persistent_worker,
            args=(
                worker_id, state_space, action_space, action_range,
                event_queue, policy_sync_queue, ack_queue, policy_version,
                agent_opts, max_episodes, deterministic,
            ),
        )
        p.daemon = True
        p.start()
        processes.append(p)

    outer_epochs_attempted_to_run = 0
    experiences_received = 0
    total_agent_steps = [int(sac_trainer.env_step_count)]
    episode_counter = [int(logger.episode_idx)]
    if episode_counter[0] > 0:
        print(
            f'Resuming episode logging from index {episode_counter[0]} '
            f'(next logged episode will be {episode_counter[0] + 1})',
            flush=True,
        )

    def nested_learn():
        nonlocal outer_epochs_attempted_to_run

        finished_sims = len(rewards)
        if learn_freq < 0:
            outer_num_epoch = max(finished_sims - outer_epochs_attempted_to_run, 1)
        else:
            outer_num_epoch = max(
                experiences_received // learn_freq - outer_epochs_attempted_to_run,
                1,
            )
        outer_epochs_attempted_to_run += outer_num_epoch

        rlen = replay_buffer.get_length()
        num_mb = min(rlen // mbsz, max_mb_per_epoch)
        if rlen < warm_start_samples or num_mb < 1:
            return 0

        target_entropy = (
            agent_opts.target_entropy
            if agent_opts.target_entropy is not None
            else -1.0 * action_dim
        )
        update_kw = dict(
            reward_scale=agent_opts.reward_scale,
            auto_entropy=agent_opts.auto_entropy,
            target_entropy=target_entropy,
            gamma=agent_opts.gamma,
            soft_tau=agent_opts.soft_tau,
        )

        for _ in range(outer_num_epoch):
            for _ in range(num_epoch):
                actual_num_mb = min(num_mb, max_mb_per_epoch)
                for _ in range(actual_num_mb):
                    super_batch = replay_buffer.sample(mbsz)
                    if super_batch is None:
                        continue
                    metrics = sac_trainer.update(mbsz, batch=super_batch, **update_kw)
                    if metrics is not None and logger is not None:
                        logger.log_training(metrics)

        return outer_num_epoch

    def handle_event(kind, payload):
        nonlocal finished_workers, experiences_received
        if kind == 'done':
            finished_workers += 1
        elif kind == 'episode':
            ep_steps = _process_async_episode(
                payload, sac_trainer, replay_buffer, agent_opts, model_path,
                logger, rewards, episode_counter, total_agent_steps,
            )
            experiences_received += ep_steps
            ack_queue.put(1)

    try:
        while finished_workers < num_workers:
            drained = False
            while True:
                try:
                    kind, payload = event_queue.get_nowait()
                except Empty:
                    break
                drained = True
                handle_event(kind, payload)

            if not drained:
                try:
                    kind, payload = event_queue.get(timeout=0.05)
                    handle_event(kind, payload)
                except Empty:
                    pass

            outer_num_epoch = nested_learn()
            if outer_num_epoch >= 1:
                sync_policy_to_workers_queue(sac_trainer.policy_net, policy_sync_queue)
                with policy_version.get_lock():
                    policy_version.value += 1

    except KeyboardInterrupt:
        print('Training interrupted; saving checkpoint...')
        sac_trainer.save_model(model_path, episode_idx=logger.episode_idx)
    else:
        sac_trainer.save_model(model_path, episode_idx=logger.episode_idx)
    finally:
        for p in processes:
            if p.is_alive():
                p.terminate()
            p.join(timeout=5)
        logger.close()
    return rewards


def train_single_process(sac_trainer, replay_buffer, agent_opts, model_path,
                         max_episodes, deterministic, logger):
    env, _, action_space, _ = make_env(agent_opts)
    action_dim = action_space.shape[0]
    max_steps = agent_opts.max_steps
    rewards = []

    if max_steps < agent_opts.sequence_length:
        print(
            f'Warning: max_steps ({max_steps}) < sequence_length ({agent_opts.sequence_length}). '
            'Some sampled subsequences will be shorter than sequence_length.'
        )

    try:
        for eps in range(max_episodes):
            episode_reward, episode_q0, episode_steps = collect_episode(
                env, sac_trainer, replay_buffer, agent_opts, action_dim,
                max_steps, deterministic, episode_id=eps, logger=logger,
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
    except KeyboardInterrupt:
        print('Training interrupted; saving checkpoint...')
        sac_trainer.save_model(model_path, episode_idx=logger.episode_idx)
    else:
        sac_trainer.save_model(model_path, episode_idx=logger.episode_idx)
    finally:
        env.close()
        logger.close()
    return rewards


def train_multiprocess(sac_trainer, replay_buffer, agent_opts, model_path,
                       max_episodes, num_workers, deterministic, logger):
    ctx = mp.get_context('spawn')
    manager = ctx.Manager()
    policy_lock = manager.Lock()
    shared_policy = manager.dict()
    policy_version = ctx.Value('i', 0)
    with policy_lock:
        shared_policy['state'] = serialize_policy_bytes(sac_trainer.policy_net)
        shared_policy['version'] = 0

    event_queue = ctx.Queue()
    ack_queue = ctx.Queue()
    processes = []
    rewards = []
    finished_workers = 0
    _, state_space, action_space, action_range = make_env(agent_opts)
    action_dim = action_space.shape[0]

    learn_updates_per_round = agent_opts.update_itr * num_workers
    print(
        f'MATLAB parallel: learn every {agent_opts.learn_every_n_episodes} sync round(s) '
        f'with {learn_updates_per_round} gradient step(s) '
        f'({agent_opts.update_itr} x {num_workers} workers). '
        f'sequence_length={agent_opts.sequence_length}',
        flush=True,
    )
    for worker_id in range(num_workers):
        p = ctx.Process(
            target=worker,
            args=(
                worker_id, state_space, action_space, action_range,
                event_queue, shared_policy, ack_queue, policy_version, policy_lock,
                agent_opts, max_episodes, deterministic,
            ),
        )
        p.daemon = True
        p.start()
        processes.append(p)

    worker_episode_count = int(logger.episode_idx)
    training_episode_idx = 0
    sync_round = 0
    workers_in_sync_round = set()
    if worker_episode_count > 0:
        print(
            f'Resuming episode logging from index {worker_episode_count} '
            f'(next logged episode will be {worker_episode_count + 1})',
            flush=True,
        )

    try:
        while finished_workers < num_workers:
            try:
                kind, payload = event_queue.get(timeout=0.5)
            except Empty:
                continue

            if kind == 'done':
                finished_workers += 1
            elif kind == 'episode':
                worker_id = int(payload['worker_id'])
                ingest_worker_episode(replay_buffer, payload)
                rewards.append(payload['reward'])
                episode_steps = int(payload.get('episode_steps', len(payload['rewards'])))
                sac_trainer.env_step_count += episode_steps
                worker_episode_count += 1

                episode_reward = float(payload['reward'])
                episode_q0 = sac_trainer.compute_episode_q0(payload['states'][0])
                log_episode_metrics(
                    logger, sac_trainer, agent_opts,
                    episode_reward, episode_steps, episode_q0,
                    sac_trainer.env_step_count, replay_buffer,
                    model_path=model_path,
                    episode_index=worker_episode_count,
                )
                maybe_save_checkpoint(
                    sac_trainer, model_path, logger.episode_idx, agent_opts.save_frequency,
                )

                workers_in_sync_round.add(worker_id)
                if len(workers_in_sync_round) < num_workers:
                    continue

                workers_in_sync_round.clear()
                sync_round += 1

                applied = 0
                if (
                    agent_opts.learning_frequency == -1
                    and sync_round % agent_opts.learn_every_n_episodes == 0
                    and should_learn(
                        replay_buffer.get_length(), agent_opts.learning_frequency,
                        agent_opts.num_warm_start_steps,
                    )
                ):
                    training_episode_idx += 1
                    applied = run_learning_updates(
                        sac_trainer, replay_buffer, agent_opts, action_dim,
                        agent_opts.mini_batch_size,
                        learn_updates_per_round,
                        agent_opts.auto_entropy, logger=logger,
                        training_episode_idx=training_episode_idx,
                    )

                if applied > 0:
                    version = publish_worker_policy(
                        sac_trainer.policy_net, shared_policy, policy_version, policy_lock,
                    )
                    print(
                        f'Main | sync round {sync_round} | worker episodes {worker_episode_count} '
                        f'| policy v{version} | {applied} gradient steps '
                        f'| total loss steps {logger.train_step} '
                        f'| buffer {replay_buffer.get_length()}',
                        flush=True,
                    )
                elif sync_round <= 3 or sync_round % 10 == 0:
                    print(
                        f'Main | sync round {sync_round} | worker episodes {worker_episode_count} '
                        f'| no gradient steps (buffer {replay_buffer.get_length()}, '
                        f'warm_start {agent_opts.num_warm_start_steps})',
                        flush=True,
                    )

                for _ in range(num_workers):
                    ack_queue.put(1)
    except KeyboardInterrupt:
        print('Training interrupted; saving checkpoint...')
        sac_trainer.save_model(model_path, episode_idx=logger.episode_idx)
    else:
        sac_trainer.save_model(model_path, episode_idx=logger.episode_idx)
    finally:
        for p in processes:
            if p.is_alive():
                p.terminate()
            p.join(timeout=5)
        manager.shutdown()
        logger.close()
    return rewards


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='SAC-GRU with MATLAB-style parallel training.')
    parser.add_argument(
        '--config', default=_DEFAULT_GRU_CONFIG,
        help='Path to agent_options_gru.yaml',
    )
    parser.add_argument(
        '--continue-train',
        action='store_true',
        help=(
            'Resume from the latest checkpoint (network + optimizer state). '
            'Replay buffer starts empty so new reward transitions replace old data.'
        ),
    )
    args = parser.parse_args()

    try:
        mp.set_start_method('spawn')
    except RuntimeError:
        pass

    agent_opts = load_agent_opts(args.config)
    train_device = configure_training_device(agent_opts)
    print(f'PyTorch {torch.__version__} | CUDA available: {torch.cuda.is_available()}')
    if torch.cuda.is_available():
        print(f'CUDA {torch.version.cuda} | Device: {torch.cuda.get_device_name(train_device)}')
    print(f'Training device: {train_device} (dtype={TORCH_DTYPE})')
    print(f'Observation storage dtype: {OBS_DTYPE}')
    print(f'Environment: {agent_opts.env_name}')
    print(f'Network: {agent_opts.network_type}, sequence_length: {agent_opts.sequence_length}')

    model_path = agent_opts.model_path
    probe_env, state_space, action_space, action_range = make_env(agent_opts)
    print(
        f'Observation dim: {state_space.shape[0]}, '
        f'Action dim: {action_space.shape[0]}',
    )
    probe_env.close()

    if agent_opts.mode == 'train':
        replay_buffer = ReplayBufferGRU(
            agent_opts.experience_buffer_length,
            agent_opts.sequence_length,
            agent_opts.sample_retry_multiplier,
        )
        sac_trainer = SAC_Trainer(
            replay_buffer, state_space, action_space,
            action_range=action_range, opts=agent_opts, train_device=train_device,
        )
        logger = TrainingLogger(
            log_dir=agent_opts.tensorboard_dir,
            reward_window=agent_opts.reward_window,
        )

        if args.continue_train:
            continue_training_from_checkpoint(
                sac_trainer, logger, model_path, agent_opts.num_warm_start_steps,
            )

        if agent_opts.num_workers > 1:
            parallel_mode = getattr(agent_opts, 'parallel_mode', 'sync')
            if parallel_mode == 'async':
                print(
                    f'Training async parallel with {agent_opts.num_workers} workers '
                    f'on {train_device}',
                )
                train_async(
                    sac_trainer, replay_buffer, agent_opts, model_path,
                    agent_opts.max_episodes, agent_opts.num_workers,
                    deterministic=agent_opts.deterministic, logger=logger,
                )
            else:
                print(
                    f'Training sync parallel with {agent_opts.num_workers} workers '
                    f'on {train_device}',
                )
                train_multiprocess(
                    sac_trainer, replay_buffer, agent_opts, model_path,
                    agent_opts.max_episodes, agent_opts.num_workers,
                    deterministic=agent_opts.deterministic, logger=logger,
                )
        else:
            print(f'Training single-process on {train_device}')
            train_single_process(
                sac_trainer, replay_buffer, agent_opts, model_path,
                agent_opts.max_episodes, deterministic=agent_opts.deterministic,
                logger=logger,
            )

    elif agent_opts.mode == 'test':
        replay_buffer = ReplayBufferGRU(
            agent_opts.experience_buffer_length,
            agent_opts.sequence_length,
            agent_opts.sample_retry_multiplier,
        )
        sac_trainer = SAC_Trainer(
            replay_buffer, state_space, action_space,
            action_range=action_range, opts=agent_opts, train_device=train_device,
        )
        sac_trainer.load_model(model_path)
        env, _, _, _ = make_env(agent_opts)

        sac_trainer.policy_net.eval()
        for eps in range(agent_opts.test_episodes):
            state = env_reset(env)
            episode_reward = 0.0
            hidden_out = sac_trainer._zero_hidden(sac_trainer.policy_net.gru_hidden_size, 1)
            with torch.no_grad():
                for _ in range(agent_opts.max_steps):
                    hidden_in = hidden_out.detach()
                    action, hidden_out = sac_trainer.policy_net.get_action(
                        state, hidden_in, deterministic=agent_opts.deterministic,
                        device=sac_trainer.device,
                    )
                    next_state, reward, done, _ = env_step(env, action)
                    episode_reward += reward
                    state = next_state
                    if done:
                        break
            print('Episode:', eps, '| Episode Reward:', episode_reward)
        env.close()
    else:
        raise ValueError(f'Unsupported runtime.mode: {agent_opts.mode}')
