'''
Deep Q-Network (DQN) with PendulumEnv (Simulink DLL)
MATLAB-style training pipeline — single-process and sync parallel (mirrors sac_v2.py).
'''

import argparse
import math
import os
from multiprocessing import Process
from queue import Empty
from types import SimpleNamespace

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
import yaml

from common.buffers import ReplayBuffer
from common.env_factory import make_env
from common.training_logger import TrainingLogger

NP_DTYPE = np.float64
TORCH_DTYPE = torch.float64
device = torch.device('cpu')

_DEFAULT_CONFIG = os.path.join(os.path.dirname(__file__), 'dqn_options.yaml')


# ─── Config ──────────────────────────────────────────────────────────────────

def _parse_inf(value):
    if value is None:
        return float('inf')
    if isinstance(value, str) and value.lower() in ('inf', '+inf', 'infinity', '.inf'):
        return float('inf')
    if isinstance(value, (int, float)) and math.isinf(value):
        return float('inf')
    return float(value)


def load_dqn_opts(config_path=None):
    path = config_path or _DEFAULT_CONFIG
    if not os.path.isfile(path):
        raise FileNotFoundError(f'DQN config not found: {path}')
    with open(path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f) or {}

    runtime  = cfg.get('runtime',  {})
    logging_cfg = cfg.get('logging', {})
    training = cfg.get('training', {})
    epsilon  = cfg.get('epsilon',  {})
    network  = cfg.get('network',  {})

    mode = str(runtime.get('mode', 'train')).lower()
    if mode not in ('train', 'test'):
        raise ValueError(f'runtime.mode must be train or test, got: {mode}')

    print(f'Loaded DQN options from {path}')
    return SimpleNamespace(
        config_path=path,
        mode=mode,
        model_path=str(runtime.get('model_path', './model/dqn')),
        save_frequency=int(runtime.get('save_frequency', 100)),
        test_episodes=int(runtime.get('test_episodes', 10)),
        num_workers=int(runtime.get('num_workers', 1)),
        parallel_mode=str(runtime.get('parallel_mode', 'sync')).lower(),
        tensorboard_dir=str(logging_cfg.get('tensorboard_dir', './logs/dqn')),
        reward_window=int(logging_cfg.get('reward_window', 100)),
        experience_buffer_length=int(training.get('experience_buffer_length', 100000)),
        batch_size=int(training.get('batch_size', 128)),
        num_warm_start_steps=int(training.get('num_warm_start_steps', 256)),
        num_epoch=int(training.get('num_epoch', 1)),
        max_mini_batch_per_epoch=int(training.get('max_mini_batch_per_epoch', 1)),
        update_itr=int(training.get('num_epoch', 1)) * int(training.get('max_mini_batch_per_epoch', 1)),
        learn_every_n_episodes=int(training.get('learn_every_n_episodes', 1)),
        gamma=float(training.get('discount_factor', 0.99)),
        target_update_frequency=int(training.get('target_update_frequency', 1)),
        target_smooth_factor=float(training.get('target_smooth_factor', 1.0)),
        gradient_threshold=_parse_inf(training.get('gradient_threshold', float('inf'))),
        max_episodes=int(training.get('max_episodes', 3000)),
        max_steps=int(training.get('max_steps_per_episode', 400)),
        eps_start=float(epsilon.get('start', 1.0)),
        eps_end=float(epsilon.get('end', 0.1)),
        eps_decay=float(epsilon.get('decay', 5e-5)),
        env_name=str(cfg.get('env', {}).get('name', 'pendulum')),
        hidden_dim=int(network.get('hidden_dim', 256)),
        num_hidden_layers=int(network.get('num_hidden_layers', 3)),
        lr=float(network.get('learn_rate', 5e-3)),
    )


# ─── Epsilon Scheduler ───────────────────────────────────────────────────────

class EpsilonScheduler:
    """Multiplicative epsilon decay — MATLAB rlEpsilonGreedyPolicy formula:
        ε = ε × (1 − EpsilonDecay)   each step, floored at EpsilonMin.
    """

    def __init__(self, eps_start, eps_final, eps_decay):
        self.eps_final = eps_final
        self.epsilon = eps_start
        self._decay_rate = float(eps_decay)

    def step(self):
        self.epsilon = max(self.eps_final, self.epsilon * (1.0 - self._decay_rate))

    def step_n(self, n):
        self.epsilon = max(self.eps_final, self.epsilon * ((1.0 - self._decay_rate) ** int(n)))

    def get_epsilon(self):
        return self.epsilon


# ─── Q-Network ───────────────────────────────────────────────────────────────

class QNetwork(nn.Module):
    def __init__(self, obs_dim, num_actions, hidden_dim=256, num_hidden_layers=3):
        super().__init__()
        layers = [nn.Linear(obs_dim, hidden_dim), nn.ReLU()]
        for _ in range(num_hidden_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
        layers.append(nn.Linear(hidden_dim, num_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ─── DQN Trainer ─────────────────────────────────────────────────────────────

class DQNTrainer:
    def __init__(self, obs_dim, num_actions, opts):
        self.num_actions = num_actions
        self.opts = opts
        self.update_count = 0
        self.env_step_count = 0

        self.eval_net   = QNetwork(obs_dim, num_actions, opts.hidden_dim, opts.num_hidden_layers).to(device, TORCH_DTYPE)
        self.target_net = QNetwork(obs_dim, num_actions, opts.hidden_dim, opts.num_hidden_layers).to(device, TORCH_DTYPE)
        self.target_net.load_state_dict(self.eval_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.eval_net.parameters(), lr=opts.lr)
        self.epsilon_scheduler = EpsilonScheduler(opts.eps_start, opts.eps_end, opts.eps_decay)

        print('QNetwork (eval + target):', self.eval_net)

    def choose_action(self, state):
        if np.random.uniform() > self.epsilon_scheduler.get_epsilon():
            state_t = torch.as_tensor(state, dtype=TORCH_DTYPE, device=device).unsqueeze(0)
            with torch.no_grad():
                return int(self.eval_net(state_t).argmax(dim=1).item())
        return np.random.randint(self.num_actions)

    def compute_episode_q0(self, state):
        self.eval_net.eval()
        try:
            with torch.no_grad():
                state_t = torch.as_tensor(state, dtype=TORCH_DTYPE, device=device).unsqueeze(0)
                return float(self.eval_net(state_t).max(dim=1)[0].item())
        finally:
            self.eval_net.train()

    def update(self, replay_buffer):
        if not replay_buffer.can_sample(self.opts.batch_size):
            return None

        state, action, reward, next_state, done = replay_buffer.sample(self.opts.batch_size)
        state_t      = torch.as_tensor(state,      dtype=TORCH_DTYPE, device=device)
        next_state_t = torch.as_tensor(next_state, dtype=TORCH_DTYPE, device=device)
        action_t     = torch.as_tensor(action, dtype=torch.long,    device=device).squeeze(-1)
        reward_t     = torch.as_tensor(reward, dtype=TORCH_DTYPE,   device=device).unsqueeze(1)
        done_t       = torch.as_tensor(done,   dtype=TORCH_DTYPE,   device=device).unsqueeze(1)

        q_sa = self.eval_net(state_t).gather(1, action_t.unsqueeze(1))

        with torch.no_grad():
            # Double DQN: eval_net selects action, target_net evaluates it
            best_actions = self.eval_net(next_state_t).argmax(1, keepdim=True)
            q_next = self.target_net(next_state_t).gather(1, best_actions)
            target = reward_t + (1.0 - done_t) * self.opts.gamma * q_next

        loss = F.smooth_l1_loss(q_sa, target)
        self.optimizer.zero_grad()
        loss.backward()
        if math.isfinite(self.opts.gradient_threshold):
            nn.utils.clip_grad_norm_(self.eval_net.parameters(), self.opts.gradient_threshold)
        self.optimizer.step()

        self.update_count += 1
        if self.update_count % self.opts.target_update_frequency == 0:
            # Soft update — MATLAB TargetSmoothFactor (tau=1.0 → hard copy)
            tau = self.opts.target_smooth_factor
            for tp, p in zip(self.target_net.parameters(), self.eval_net.parameters()):
                tp.data.copy_(tp.data * (1.0 - tau) + p.data * tau)

        return {
            'critic_loss':  float(loss.item()),
            'critic_loss1': float(loss.item()),
            'q_value':      float(q_sa.mean().item()),
        }

    def _checkpoint_payload(self, episode_idx=None):
        return {
            'eval_net':    self.eval_net.state_dict(),
            'target_net':  self.target_net.state_dict(),
            'optimizer':   self.optimizer.state_dict(),
            'update_count':    self.update_count,
            'env_step_count':  self.env_step_count,
            'episode_idx':     episode_idx,
            'epsilon':         self.epsilon_scheduler.epsilon,
        }

    def save_model(self, path, episode_idx=None):
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        torch.save(self.eval_net.state_dict(),   path + '_eval')
        torch.save(self.target_net.state_dict(), path + '_target')
        torch.save(self._checkpoint_payload(episode_idx=episode_idx), path + '_checkpoint.pt')

    def load_model(self, path):
        checkpoint_path = path + '_checkpoint.pt'
        if os.path.isfile(checkpoint_path):
            ckpt = torch.load(checkpoint_path, map_location=device)
            self.eval_net.load_state_dict(ckpt['eval_net'])
            self.target_net.load_state_dict(ckpt['target_net'])
            self.optimizer.load_state_dict(ckpt['optimizer'])
            self.update_count   = int(ckpt.get('update_count',   0))
            self.env_step_count = int(ckpt.get('env_step_count', 0))
            self.epsilon_scheduler.epsilon = float(ckpt.get('epsilon', self.opts.eps_end))
        else:
            self.eval_net.load_state_dict(  torch.load(path + '_eval',   map_location=device))
            self.target_net.load_state_dict(torch.load(path + '_target', map_location=device))
        self.eval_net.to(device=device,   dtype=TORCH_DTYPE)
        self.target_net.to(device=device, dtype=TORCH_DTYPE)
        self.eval_net.eval()
        self.target_net.eval()


# ─── Env helpers ─────────────────────────────────────────────────────────────

def env_reset(env):
    result = env.reset()
    obs = result[0] if isinstance(result, tuple) else result
    return np.asarray(obs, dtype=NP_DTYPE)


def env_step(env, action):
    result = env.step(action)
    if len(result) == 5:
        next_state, reward, terminated, truncated, info = result
        done = terminated or truncated
    else:
        next_state, reward, done, info = result
    return np.asarray(next_state, dtype=NP_DTYPE), float(reward), bool(done), info


# ─── Eval-net → workers sync (mirrors sac_v2 policy sync) ───────────────────

def _eval_net_state_dict_cpu(eval_net):
    return {k: v.detach().cpu() for k, v in eval_net.state_dict().items()}


def _load_eval_net_state_dict(eval_net, state_dict):
    target_device = next(eval_net.parameters()).device
    target_dtype  = next(eval_net.parameters()).dtype
    mapped = {k: v.to(device=target_device, dtype=target_dtype) for k, v in state_dict.items()}
    eval_net.load_state_dict(mapped)


def sync_eval_net_to_workers(eval_net, sync_queue, num_workers):
    state = _eval_net_state_dict_cpu(eval_net)
    while True:
        try:
            sync_queue.get_nowait()
        except Empty:
            break
    for _ in range(int(num_workers)):
        sync_queue.put(state)


def apply_latest_eval_net_sync(eval_net, sync_queue):
    try:
        latest = sync_queue.get_nowait()
    except Empty:
        return False
    _load_eval_net_state_dict(eval_net, latest)
    return True


def maybe_reload_worker_eval_net(eval_net, sync_queue, version, local_version, worker_id=None):
    with version.get_lock():
        current = version.value
    if current != local_version:
        loaded = apply_latest_eval_net_sync(eval_net, sync_queue)
        if not loaded:
            prefix = f'Worker {worker_id} | ' if worker_id is not None else ''
            print(
                f'{prefix}WARNING: eval_net v{current} sync missing '
                f'(local v{local_version}). Using stale weights.',
                flush=True,
            )
        return current
    return local_version


# ─── Training helpers ─────────────────────────────────────────────────────────

def maybe_save_checkpoint(trainer, model_path, episode_idx, save_frequency):
    if save_frequency <= 0 or episode_idx <= 0 or episode_idx % save_frequency != 0:
        return
    trainer.save_model(model_path, episode_idx=episode_idx)
    print(f'Saved checkpoint at episode {episode_idx} -> {model_path}')


def run_learning_updates(trainer, replay_buffer, update_itr, logger=None):
    if not replay_buffer.can_sample(trainer.opts.batch_size):
        return 0
    applied = 0
    for _ in range(update_itr):
        metrics = trainer.update(replay_buffer)
        if metrics is None:
            continue
        applied += 1
        if logger is not None:
            logger.log_training(metrics)
    return applied


def ingest_worker_episode(replay_buffer, payload):
    for idx in range(len(payload['states'])):
        replay_buffer.push(
            payload['states'][idx],
            payload['actions'][idx],
            float(payload['rewards'][idx]),
            payload['next_states'][idx],
            float(payload['dones'][idx]),
        )


# ─── Single-process episode collection ───────────────────────────────────────

def collect_episode(env, trainer, replay_buffer, opts, logger=None):
    state = env_reset(env)
    episode_q0 = trainer.compute_episode_q0(state)
    episode_reward = 0.0
    episode_steps = 0

    for _ in range(opts.max_steps):
        action = trainer.choose_action(state)
        next_state, reward, done, _ = env_step(env, action)
        episode_steps += 1

        replay_buffer.push(
            state,
            np.array([action], dtype=NP_DTYPE),
            reward,
            next_state,
            float(done),
        )
        episode_reward += reward
        state = next_state
        trainer.env_step_count += 1
        trainer.epsilon_scheduler.step()

        if trainer.env_step_count >= opts.num_warm_start_steps:
            run_learning_updates(trainer, replay_buffer, opts.update_itr, logger=logger)

        if done:
            break

    return episode_reward, episode_q0, episode_steps


# ─── Single-process training ─────────────────────────────────────────────────

def train_single_process(trainer, replay_buffer, opts, model_path, max_episodes, logger):
    env, _, _, _ = make_env(opts)
    try:
        for eps in range(max_episodes):
            episode_reward, episode_q0, episode_steps = collect_episode(
                env, trainer, replay_buffer, opts, logger=logger,
            )
            logger.log_episode(
                episode_reward,
                episode_steps=episode_steps,
                total_agent_steps=trainer.env_step_count,
                episode_q0=episode_q0,
                buffer_size=replay_buffer.get_length(),
            )
            epsilon = trainer.epsilon_scheduler.get_epsilon()
            logger.writer.add_scalar('Epsilon', epsilon, logger.episode_idx)
            maybe_save_checkpoint(trainer, model_path, logger.episode_idx, opts.save_frequency)
            print(
                'Episode:', eps,
                '| Reward:', round(episode_reward, 4),
                '| Steps:', episode_steps,
                '| Epsilon:', f'{epsilon:.6f}',
                '| Q0:', f'{episode_q0:.4f}',
            )
    except KeyboardInterrupt:
        print('Training interrupted; saving checkpoint...')
        trainer.save_model(model_path, episode_idx=logger.episode_idx)
        print(f'Saved checkpoint at episode {logger.episode_idx} -> {model_path}')
    else:
        trainer.save_model(model_path, episode_idx=logger.episode_idx)
        print(f'Saved final checkpoint at episode {logger.episode_idx} -> {model_path}')
    finally:
        env.close()
        logger.close()


# ─── Worker (parallel) ───────────────────────────────────────────────────────

def _collect_episode_worker(eval_net, eps_scheduler, env, opts, num_actions, env_step_counter):
    state = env_reset(env)
    episode_reward = 0.0
    episode_steps = 0
    states, actions, rewards, next_states, dones = [], [], [], [], []

    for _ in range(opts.max_steps):
        if np.random.uniform() > eps_scheduler.get_epsilon():
            state_t = torch.as_tensor(state, dtype=TORCH_DTYPE, device=torch.device('cpu')).unsqueeze(0)
            with torch.no_grad():
                action = int(eval_net(state_t).argmax(dim=1).item())
        else:
            action = np.random.randint(num_actions)

        with env_step_counter.get_lock():
            env_step_counter.value += 1
        eps_scheduler.step()

        next_state, reward, done, _ = env_step(env, action)
        episode_steps += 1
        states.append(state.copy())
        actions.append(np.array([action], dtype=NP_DTYPE))
        rewards.append(float(reward))
        next_states.append(next_state.copy())
        dones.append(float(done))
        episode_reward += reward
        state = next_state
        if done:
            break

    return episode_reward, {
        'episode_steps': episode_steps,
        'states':      states,
        'actions':     actions,
        'rewards':     rewards,
        'next_states': next_states,
        'dones':       dones,
    }


# ─── Sync worker — blocks after each episode until main acks ─────────────────

def _worker_sync(worker_id, obs_dim, num_actions,
                 event_queue, sync_queue, ack_queue,
                 policy_version, agent_opts, max_episodes, env_step_counter):
    env, _, _, _ = make_env(agent_opts)
    eval_net = QNetwork(obs_dim, num_actions, agent_opts.hidden_dim, agent_opts.num_hidden_layers).to(torch.device('cpu'), TORCH_DTYPE)
    eps_scheduler = EpsilonScheduler(agent_opts.eps_start, agent_opts.eps_end, agent_opts.eps_decay)

    local_version = -1
    local_version = maybe_reload_worker_eval_net(
        eval_net, sync_queue, policy_version, local_version, worker_id=worker_id,
    )

    print(f'Worker {worker_id} started [sync]', flush=True)
    for eps in range(max_episodes):
        local_version = maybe_reload_worker_eval_net(
            eval_net, sync_queue, policy_version, local_version, worker_id=worker_id,
        )
        try:
            episode_reward, transitions = _collect_episode_worker(
                eval_net, eps_scheduler, env, agent_opts, num_actions, env_step_counter,
            )
        except KeyboardInterrupt:
            break

        print(f'Worker {worker_id} | Episode {eps} | Reward {episode_reward:.2f}', flush=True)
        event_queue.put(('episode', {
            'worker_id':     worker_id,
            'reward':        episode_reward,
            'episode_steps': int(transitions['episode_steps']),
            'states':        np.asarray(transitions['states'],      dtype=NP_DTYPE),
            'actions':       np.asarray(transitions['actions'],     dtype=NP_DTYPE),
            'rewards':       np.asarray(transitions['rewards'],     dtype=NP_DTYPE),
            'next_states':   np.asarray(transitions['next_states'], dtype=NP_DTYPE),
            'dones':         np.asarray(transitions['dones'],       dtype=NP_DTYPE),
        }))
        ack_queue.get()  # block until main process acknowledges

    env.close()
    event_queue.put(('done', worker_id))


# ─── Async worker — runs freely, polls policy queue non-blocking ──────────────

def _worker_async(worker_id, obs_dim, num_actions,
                  event_queue, sync_queue, stop_event,
                  agent_opts, max_episodes, env_step_counter):
    env, _, _, _ = make_env(agent_opts)
    eval_net = QNetwork(obs_dim, num_actions, agent_opts.hidden_dim, agent_opts.num_hidden_layers).to(torch.device('cpu'), TORCH_DTYPE)
    eps_scheduler = EpsilonScheduler(agent_opts.eps_start, agent_opts.eps_end, agent_opts.eps_decay)

    apply_latest_eval_net_sync(eval_net, sync_queue)  # initial load

    print(f'Worker {worker_id} started [async]', flush=True)
    for eps in range(max_episodes):
        if stop_event.is_set():
            break
        # Non-blocking poll: take the latest weights if available, otherwise keep current
        apply_latest_eval_net_sync(eval_net, sync_queue)

        try:
            episode_reward, transitions = _collect_episode_worker(
                eval_net, eps_scheduler, env, agent_opts, num_actions, env_step_counter,
            )
        except KeyboardInterrupt:
            break

        print(f'Worker {worker_id} | Episode {eps} | Reward {episode_reward:.2f}', flush=True)
        event_queue.put(('episode', {
            'worker_id':     worker_id,
            'reward':        episode_reward,
            'episode_steps': int(transitions['episode_steps']),
            'states':        np.asarray(transitions['states'],      dtype=NP_DTYPE),
            'actions':       np.asarray(transitions['actions'],     dtype=NP_DTYPE),
            'rewards':       np.asarray(transitions['rewards'],     dtype=NP_DTYPE),
            'next_states':   np.asarray(transitions['next_states'], dtype=NP_DTYPE),
            'dones':         np.asarray(transitions['dones'],       dtype=NP_DTYPE),
        }))
        # No ack_queue.get() — worker continues immediately

    env.close()
    event_queue.put(('done', worker_id))


# ─── Sync training loop ───────────────────────────────────────────────────────

def _train_sync(trainer, replay_buffer, opts, model_path,
                obs_dim, num_actions, max_episodes, logger):
    event_queue      = mp.Queue()
    sync_queue       = mp.Queue()
    ack_queue        = mp.Queue()
    policy_version   = mp.Value('i', 0)
    env_step_counter = mp.Value('i', 0)

    num_workers  = opts.num_workers
    learn_stride = max(1, opts.learn_every_n_episodes) * num_workers

    sync_eval_net_to_workers(trainer.eval_net, sync_queue, num_workers)
    print(
        f'MATLAB sync parallel: {opts.learn_every_n_episodes} training episode(s) '
        f'-> learn every {learn_stride} worker episode(s) ({num_workers} workers).',
    )

    processes = []
    for wid in range(num_workers):
        p = Process(
            target=_worker_sync,
            args=(wid, obs_dim, num_actions,
                  event_queue, sync_queue, ack_queue,
                  policy_version, opts, max_episodes, env_step_counter),
        )
        p.daemon = True
        p.start()
        processes.append(p)

    worker_episode_count = 0
    finished_workers = 0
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
                ack_queue.put(payload['worker_id'])  # unblock worker
                episode_steps = int(payload.get('episode_steps', len(payload['rewards'])))
                trainer.env_step_count += episode_steps
                worker_episode_count += 1
                pending_rewards.append(float(payload['reward']))
                trainer.epsilon_scheduler.step_n(episode_steps)

                if (
                    worker_episode_count % learn_stride == 0
                    and replay_buffer.get_length() >= opts.num_warm_start_steps
                ):
                    applied = run_learning_updates(
                        trainer, replay_buffer, opts.update_itr, logger=logger,
                    )
                    if applied > 0:
                        sync_eval_net_to_workers(trainer.eval_net, sync_queue, num_workers)
                        with policy_version.get_lock():
                            policy_version.value += 1

                if worker_episode_count % num_workers == 0:
                    episode_reward = float(np.mean(pending_rewards[-num_workers:]))
                    episode_q0 = trainer.compute_episode_q0(payload['states'][0])
                    logger.log_episode(
                        episode_reward,
                        episode_steps=episode_steps,
                        total_agent_steps=trainer.env_step_count,
                        episode_q0=episode_q0,
                        buffer_size=replay_buffer.get_length(),
                    )
                    epsilon = trainer.epsilon_scheduler.get_epsilon()
                    logger.writer.add_scalar('Epsilon', epsilon, logger.episode_idx)
                    maybe_save_checkpoint(trainer, model_path, logger.episode_idx, opts.save_frequency)
                    if logger.episode_idx % 50 == 0:
                        print(
                            f'Main | Episode {logger.episode_idx} | '
                            f'Reward {episode_reward:.2f} | '
                            f'Buffer {replay_buffer.get_length()} | '
                            f'EvalNet v{policy_version.value}',
                            flush=True,
                        )
    except KeyboardInterrupt:
        print('Training interrupted; saving checkpoint...')
        trainer.save_model(model_path, episode_idx=logger.episode_idx)
        print(f'Saved checkpoint at episode {logger.episode_idx} -> {model_path}')
    else:
        trainer.save_model(model_path, episode_idx=logger.episode_idx)
        print(f'Saved final checkpoint at episode {logger.episode_idx} -> {model_path}')
    finally:
        for p in processes:
            if p.is_alive():
                p.terminate()
            p.join(timeout=5)
        logger.close()


# ─── Async training loop ──────────────────────────────────────────────────────

def _train_async(trainer, replay_buffer, opts, model_path,
                 obs_dim, num_actions, max_episodes, logger):
    event_queue      = mp.Queue()
    sync_queue       = mp.Queue()
    stop_event       = mp.Event()
    policy_version   = mp.Value('i', 0)
    env_step_counter = mp.Value('i', 0)

    num_workers = opts.num_workers
    sync_eval_net_to_workers(trainer.eval_net, sync_queue, num_workers)
    print(f'MATLAB async parallel: {num_workers} workers running freely, main learns per episode.')

    processes = []
    for wid in range(num_workers):
        p = Process(
            target=_worker_async,
            args=(wid, obs_dim, num_actions,
                  event_queue, sync_queue, stop_event,
                  opts, max_episodes, env_step_counter),
        )
        p.daemon = True
        p.start()
        processes.append(p)

    worker_episode_count = 0
    finished_workers = 0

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
                # No ack — worker already moved on
                episode_steps = int(payload.get('episode_steps', len(payload['rewards'])))
                trainer.env_step_count += episode_steps
                worker_episode_count += 1
                trainer.epsilon_scheduler.step_n(episode_steps)

                if replay_buffer.get_length() >= opts.num_warm_start_steps:
                    applied = run_learning_updates(
                        trainer, replay_buffer, opts.update_itr, logger=logger,
                    )
                    if applied > 0:
                        sync_eval_net_to_workers(trainer.eval_net, sync_queue, num_workers)
                        with policy_version.get_lock():
                            policy_version.value += 1

                # Log every episode (no round grouping needed in async)
                episode_reward = float(payload['reward'])
                episode_q0 = trainer.compute_episode_q0(payload['states'][0])
                logger.log_episode(
                    episode_reward,
                    episode_steps=episode_steps,
                    total_agent_steps=trainer.env_step_count,
                    episode_q0=episode_q0,
                    buffer_size=replay_buffer.get_length(),
                )
                epsilon = trainer.epsilon_scheduler.get_epsilon()
                logger.writer.add_scalar('Epsilon', epsilon, logger.episode_idx)
                maybe_save_checkpoint(trainer, model_path, logger.episode_idx, opts.save_frequency)
                if logger.episode_idx % 50 == 0:
                    print(
                        f'Main | Episode {logger.episode_idx} | '
                        f'Reward {episode_reward:.2f} | '
                        f'Buffer {replay_buffer.get_length()} | '
                        f'EvalNet v{policy_version.value}',
                        flush=True,
                    )
    except KeyboardInterrupt:
        print('Training interrupted; saving checkpoint...')
        trainer.save_model(model_path, episode_idx=logger.episode_idx)
        print(f'Saved checkpoint at episode {logger.episode_idx} -> {model_path}')
    else:
        trainer.save_model(model_path, episode_idx=logger.episode_idx)
        print(f'Saved final checkpoint at episode {logger.episode_idx} -> {model_path}')
    finally:
        stop_event.set()
        for p in processes:
            if p.is_alive():
                p.terminate()
            p.join(timeout=5)
        logger.close()


# ─── Dispatcher ───────────────────────────────────────────────────────────────

def train_multiprocess(trainer, replay_buffer, opts, model_path,
                       obs_dim, num_actions, max_episodes, logger):
    if opts.parallel_mode == 'async':
        _train_async(trainer, replay_buffer, opts, model_path,
                     obs_dim, num_actions, max_episodes, logger)
    else:
        _train_sync(trainer, replay_buffer, opts, model_path,
                    obs_dim, num_actions, max_episodes, logger)


# ─── Entry point ─────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='DQN with MATLAB-style training pipeline.')
    parser.add_argument('--config', default=None,
                        help='Path to dqn_options.yaml (default: ./dqn_options.yaml)')
    args = parser.parse_args()

    try:
        mp.set_start_method('spawn')
    except RuntimeError:
        pass

    opts = load_dqn_opts(args.config)

    probe_env, obs_space, act_space, _ = make_env(opts)
    obs_dim     = obs_space.shape[0]
    num_actions = act_space.n
    probe_env.close()
    print(f'Observation dim: {obs_dim}, Num actions: {num_actions}')

    model_path    = opts.model_path
    replay_buffer = ReplayBuffer(opts.experience_buffer_length)
    trainer       = DQNTrainer(obs_dim, num_actions, opts)

    if opts.mode == 'train':
        logger = TrainingLogger(log_dir=opts.tensorboard_dir, reward_window=opts.reward_window)

        if opts.num_workers > 1:
            print(f'Training with {opts.num_workers} workers [{opts.parallel_mode}] on {device}')
            print('Workers roll out on CPU; replay buffer and learning stay in the main process.')
            train_multiprocess(
                trainer, replay_buffer, opts, model_path,
                obs_dim, num_actions, opts.max_episodes, logger,
            )
        else:
            print(f'Training single-process on {device}')
            train_single_process(trainer, replay_buffer, opts, model_path, opts.max_episodes, logger)

    elif opts.mode == 'test':
        trainer.load_model(model_path)
        env, _, _, _ = make_env(opts)
        for eps in range(opts.test_episodes):
            state = env_reset(env)
            episode_reward = 0.0
            for _ in range(opts.max_steps):
                state_t = torch.as_tensor(state, dtype=TORCH_DTYPE, device=device).unsqueeze(0)
                with torch.no_grad():
                    action = int(trainer.eval_net(state_t).argmax(dim=1).item())
                next_state, reward, done, _ = env_step(env, action)
                episode_reward += reward
                state = next_state
                if done:
                    break
            print('Episode:', eps, '| Reward:', round(episode_reward, 4))
        env.close()
    else:
        raise ValueError(f'Unsupported mode: {opts.mode}')
