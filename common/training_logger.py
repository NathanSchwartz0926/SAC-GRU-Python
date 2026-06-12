"""TensorBoard and CSV logging for MATLAB rlTrainingMonitor-style training stats."""

import csv
import os
from datetime import datetime

import numpy as np
from torch.utils.tensorboard import SummaryWriter


class TrainingLogger:
    """Logs episode rewards and SAC training metrics to TensorBoard."""

    EPISODE_FIELDS = [
        'EpisodeIndex',
        'EpisodeReward',
        'EpisodeSteps',
        'AverageReward',
        'TotalAgentSteps',
        'EpisodeQ0',
        'EvaluationStatistic',
        'BufferSize',
        'CriticLoss',
        'ActorLoss',
        'AlphaLoss',
        'EntropyWeight',
        'QValue',
    ]

    TRAINING_FIELDS = [
        'TrainingUpdate',
        'CriticLoss',
        'CriticLoss1',
        'CriticLoss2',
        'ActorLoss',
        'AlphaLoss',
        'EntropyWeight',
        'LogAlpha',
        'QValue',
    ]

    def __init__(self, log_dir, reward_window=100):
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.log_dir = os.path.join(log_dir, timestamp)
        os.makedirs(self.log_dir, exist_ok=True)
        self.writer = SummaryWriter(self.log_dir)
        self.reward_window = max(1, int(reward_window))
        self.episode_idx = 0
        self.train_step = 0
        self.reward_history = []
        self.last_training_metrics = {}
        self.training_stats_path = os.path.join(self.log_dir, 'training_stats.csv')
        self.training_metrics_path = os.path.join(self.log_dir, 'training_metrics.csv')
        self._episode_csv = open(self.training_stats_path, 'w', newline='', encoding='utf-8')
        self._training_csv = open(self.training_metrics_path, 'w', newline='', encoding='utf-8')
        self._episode_writer = csv.DictWriter(self._episode_csv, fieldnames=self.EPISODE_FIELDS)
        self._training_writer = csv.DictWriter(self._training_csv, fieldnames=self.TRAINING_FIELDS)
        self._episode_writer.writeheader()
        self._training_writer.writeheader()
        print(f'TensorBoard logs: {self.log_dir}')
        print(f'View with: tensorboard --logdir {log_dir}')
        print(f'MATLAB-style episode stats: {self.training_stats_path}')

    @staticmethod
    def _csv_value(value):
        if value is None:
            return ''
        if isinstance(value, (float, np.floating)) and not np.isfinite(value):
            return ''
        return value

    def resume(self, episode_idx, train_step=0):
        """Restore logging counters when continuing from a checkpoint."""
        self.episode_idx = int(episode_idx)
        self.train_step = int(train_step)
        self.reward_history = []

    def log_episode(self, episode_reward, episode_steps=None, total_agent_steps=None,
                    episode_q0=None, evaluation_statistic=None, buffer_size=None,
                    episode_index=None):
        if episode_index is not None:
            self.episode_idx = int(episode_index)
        else:
            self.episode_idx += 1
        self.reward_history.append(float(episode_reward))
        self.writer.add_scalar('episode_reward', episode_reward, self.episode_idx)
        self.writer.add_scalar('EpisodeReward', episode_reward, self.episode_idx)

        window = self.reward_history[-self.reward_window:]
        average_reward = float(np.mean(window))
        self.writer.add_scalar('average_reward', average_reward, self.episode_idx)
        self.writer.add_scalar('AverageReward', average_reward, self.episode_idx)

        if episode_steps is not None:
            self.writer.add_scalar('episode_steps', episode_steps, self.episode_idx)
            self.writer.add_scalar('EpisodeSteps', episode_steps, self.episode_idx)
        if total_agent_steps is not None:
            self.writer.add_scalar('total_agent_steps', total_agent_steps, self.episode_idx)
            self.writer.add_scalar('TotalAgentSteps', total_agent_steps, self.episode_idx)
        if episode_q0 is not None:
            self.writer.add_scalar('episode_q0', episode_q0, self.episode_idx)
            self.writer.add_scalar('EpisodeQ0', episode_q0, self.episode_idx)
        if evaluation_statistic is not None and np.isfinite(evaluation_statistic):
            self.writer.add_scalar('evaluation_statistic', evaluation_statistic, self.episode_idx)
            self.writer.add_scalar('EvaluationStatistic', evaluation_statistic, self.episode_idx)
        if buffer_size is not None:
            self.writer.add_scalar('buffer_size', buffer_size, self.episode_idx)
            self.writer.add_scalar('BufferSize', buffer_size, self.episode_idx)

        metrics = self.last_training_metrics
        row = {
            'EpisodeIndex': self.episode_idx,
            'EpisodeReward': float(episode_reward),
            'EpisodeSteps': episode_steps,
            'AverageReward': average_reward,
            'TotalAgentSteps': total_agent_steps,
            'EpisodeQ0': episode_q0,
            'EvaluationStatistic': evaluation_statistic,
            'BufferSize': buffer_size,
            'CriticLoss': metrics.get('critic_loss'),
            'ActorLoss': metrics.get('policy_loss'),
            'AlphaLoss': metrics.get('alpha_loss'),
            'EntropyWeight': metrics.get('alpha'),
            'QValue': metrics.get('q_value'),
        }
        self._episode_writer.writerow({k: self._csv_value(v) for k, v in row.items()})
        self._episode_csv.flush()
        self.writer.flush()

    @staticmethod
    def _aggregate_training_metrics(metrics_list):
        if not metrics_list:
            return {}
        keys = (
            'critic_loss', 'critic_loss1', 'critic_loss2',
            'policy_loss', 'alpha_loss', 'alpha', 'log_alpha', 'q_value',
        )
        out = {}
        for key in keys:
            values = [m[key] for m in metrics_list if m.get(key) is not None]
            if values:
                out[key] = float(sum(values) / len(values))
        if metrics_list:
            out['gradient_steps'] = len(metrics_list)
        return out

    def log_training(self, metrics):
        self.train_step += 1
        step = self.train_step
        self.last_training_metrics = dict(metrics)

        if metrics.get('critic_loss') is not None:
            self.writer.add_scalar('critic_loss', metrics['critic_loss'], step)
            self.writer.add_scalar('CriticLoss', metrics['critic_loss'], step)
        if metrics.get('critic_loss1') is not None:
            self.writer.add_scalar('critic_loss1', metrics['critic_loss1'], step)
        if metrics.get('critic_loss2') is not None:
            self.writer.add_scalar('critic_loss2', metrics['critic_loss2'], step)
        if metrics.get('policy_loss') is not None:
            self.writer.add_scalar('policy_loss', metrics['policy_loss'], step)
            self.writer.add_scalar('ActorLoss', metrics['policy_loss'], step)
        if metrics.get('alpha_loss') is not None:
            self.writer.add_scalar('alpha_loss', metrics['alpha_loss'], step)
            self.writer.add_scalar('AlphaLoss', metrics['alpha_loss'], step)
        if metrics.get('alpha') is not None:
            self.writer.add_scalar('alpha', metrics['alpha'], step)
            self.writer.add_scalar('EntropyWeight', metrics['alpha'], step)
        if metrics.get('log_alpha') is not None:
            self.writer.add_scalar('log_alpha', metrics['log_alpha'], step)
        if metrics.get('q_value') is not None:
            self.writer.add_scalar('q_value', metrics['q_value'], step)
            self.writer.add_scalar('QValue', metrics['q_value'], step)

        row = {
            'TrainingUpdate': step,
            'CriticLoss': metrics.get('critic_loss'),
            'CriticLoss1': metrics.get('critic_loss1'),
            'CriticLoss2': metrics.get('critic_loss2'),
            'ActorLoss': metrics.get('policy_loss'),
            'AlphaLoss': metrics.get('alpha_loss'),
            'EntropyWeight': metrics.get('alpha'),
            'LogAlpha': metrics.get('log_alpha'),
            'QValue': metrics.get('q_value'),
        }
        self._training_writer.writerow({k: self._csv_value(v) for k, v in row.items()})
        self._training_csv.flush()
        self.writer.flush()

    def log_learning_iteration(self, metrics_list, episode_idx=None):
        metrics = self._aggregate_training_metrics(metrics_list)
        if not metrics:
            return
        self.log_training(metrics)
        if episode_idx is not None:
            self.writer.add_scalar('LearningIteration/CriticLoss', metrics.get('critic_loss'), episode_idx)
            if metrics.get('policy_loss') is not None:
                self.writer.add_scalar('LearningIteration/ActorLoss', metrics['policy_loss'], episode_idx)

    def close(self):
        self._episode_csv.close()
        self._training_csv.close()
        self.writer.close()
