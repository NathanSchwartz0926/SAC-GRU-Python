import math
import random
import numpy as np
import torch



class ReplayBuffer:
    def __init__(self, capacity):
        self.capacity = capacity
        self.buffer = []
        self.position = 0

    def push(self, state, action, reward, next_state, done):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (state, action, reward, next_state, done)
        self.position = int((self.position + 1) % self.capacity)  # as a ring buffer

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = map(np.stack,
                                                      zip(*batch))  # stack for each element
        ''' 
        the * serves as unpack: sum(a,b) <=> batch=(a,b), sum(*batch) ;
        zip: a=[1,2], b=[2,3], zip(a,b) => [(1, 2), (2, 3)] ;
        the map serves as mapping the function on each list element: map(square, [2,3]) => [4,9] ;
        np.stack((1,2)) => array([1, 2])
        '''
        return state, action, reward, next_state, done

    def __len__(
            self):  # cannot work in multiprocessing case, len(replay_buffer) is not available in proxy of manager!
        return len(self.buffer)

    def get_length(self):
        return len(self.buffer)

    def can_sample(self, batch_size):
        return self.get_length() >= batch_size

class ReplayBufferPER:
    """ 
    Replay buffer with Prioritized Experience Replay (PER),
    TD error as sampling weights. This is a simple version without sumtree.

    Reference:
    https://github.com/Felhof/DiscreteSAC/blob/main/utilities/ReplayBuffer.py
    """
    def __init__(self, capacity):
        self.capacity = capacity
        self.buffer = []
        self.position = 0
        self.weights = np.zeros(int(capacity))
        self.max_weight = 10**-2
        self.delta = 10**-4

    def push(self, state, action, reward, next_state, done):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (state, action, reward, next_state, done)
        self.weights[self.position] = self.max_weight  # new sample has max weights

        self.position = int((self.position + 1) % self.capacity)  # as a ring buffer

    def sample(self, batch_size):
        set_weights = self.weights[:self.position] + self.delta
        probabilities = set_weights / sum(set_weights)
        self.indices = np.random.choice(range(self.position), batch_size, p=probabilities, replace=False)
        batch = np.array(self.buffer)[list(self.indices)]
        state, action, reward, next_state, done = map(np.stack,
                                                      zip(*batch))  # stack for each element
        ''' 
        the * serves as unpack: sum(a,b) <=> batch=(a,b), sum(*batch) ;
        zip: a=[1,2], b=[2,3], zip(a,b) => [(1, 2), (2, 3)] ;
        the map serves as mapping the function on each list element: map(square, [2,3]) => [4,9] ;
        np.stack((1,2)) => array([1, 2])
        '''
        return state, action, reward, next_state, done

    def update_weights(self, prediction_errors):
        max_error = max(prediction_errors)
        self.max_weight = max(self.max_weight, max_error)
        self.weights[self.indices] = prediction_errors

    def __len__(
            self):  # this is a stupid func! cannot work in multiprocessing case, len(replay_buffer) is not available in proxy of manager!
        return len(self.buffer)

    def get_length(self):
        return len(self.buffer)

class ReplayBufferLSTM:
    """ 
    Replay buffer for agent with LSTM network additionally using previous action, can be used 
    if the hidden states are not stored (arbitrary initialization of lstm for training).
    And each sample contains the whole episode instead of a single step.
    """
    def __init__(self, capacity):
        self.capacity = capacity
        self.buffer = []
        self.position = 0

    def push(self, state, action, last_action, reward, next_state, done):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (state, action, last_action, reward, next_state, done)
        self.position = int((self.position + 1) % self.capacity)  # as a ring buffer

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, last_action, reward, next_state, done = map(np.stack,
                                                      zip(*batch))  # stack for each element
        ''' 
        the * serves as unpack: sum(a,b) <=> batch=(a,b), sum(*batch) ;
        zip: a=[1,2], b=[2,3], zip(a,b) => [(1, 2), (2, 3)] ;
        the map serves as mapping the function on each list element: map(square, [2,3]) => [4,9] ;
        np.stack((1,2)) => array([1, 2])
        '''
        return state, action, last_action, reward, next_state, done

    def __len__(
            self):  # cannot work in multiprocessing case, len(replay_buffer) is not available in proxy of manager!
        return len(self.buffer)

    def get_length(self):
        return len(self.buffer)

class ReplayBufferLSTM2:
    """ 
    Replay buffer for agent with LSTM network additionally storing previous action, 
    initial input hidden state and output hidden state of LSTM.
    And each sample contains the whole episode instead of a single step.
    'hidden_in' and 'hidden_out' are only the initial hidden state for each episode, for LSTM initialization.

    """
    def __init__(self, capacity):
        self.capacity = capacity
        self.buffer = []
        self.position = 0

    def push(self, hidden_in, hidden_out, state, action, last_action, reward, next_state, done):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (hidden_in, hidden_out, state, action, last_action, reward, next_state, done)
        self.position = int((self.position + 1) % self.capacity)  # as a ring buffer

    def sample(self, batch_size):
        s_lst, a_lst, la_lst, r_lst, ns_lst, hi_lst, ci_lst, ho_lst, co_lst, d_lst=[],[],[],[],[],[],[],[],[],[]
        batch = random.sample(self.buffer, batch_size)
        for sample in batch:
            (h_in, c_in), (h_out, c_out), state, action, last_action, reward, next_state, done = sample
            s_lst.append(state) 
            a_lst.append(action)
            la_lst.append(last_action)
            r_lst.append(reward)
            ns_lst.append(next_state)
            d_lst.append(done)
            hi_lst.append(h_in)  # h_in: (1, batch_size=1, hidden_size)
            ci_lst.append(c_in)
            ho_lst.append(h_out)
            co_lst.append(c_out)
        hi_lst = torch.cat(hi_lst, dim=-2).detach() # cat along the batch dim
        ho_lst = torch.cat(ho_lst, dim=-2).detach()
        ci_lst = torch.cat(ci_lst, dim=-2).detach()
        co_lst = torch.cat(co_lst, dim=-2).detach()

        hidden_in = (hi_lst, ci_lst)
        hidden_out = (ho_lst, co_lst)

        return hidden_in, hidden_out, s_lst, a_lst, la_lst, r_lst, ns_lst, d_lst

    def __len__(
            self):  # cannot work in multiprocessing case, len(replay_buffer) is not available in proxy of manager!
        return len(self.buffer)

    def get_length(self):
        return len(self.buffer)


class ReplayBufferGRU:
    """
    MATLAB rlReplayMemory-style buffer for recurrent agents.

    Stores plain transitions (obs, action, reward, next_obs, done). sample() draws up to
    sequence_length consecutive transitions and returns sequence_length + 1 states so
    losses cover exactly sequence_length transition slots. Sequences stop at done;
    shorter sequences are zero-padded with a logical transition mask.
  """
    NP_DTYPE = np.float64

    def __init__(self, capacity, sequence_length=32, sample_retry_multiplier=100):
        if sequence_length < 1:
            raise ValueError('sequence_length must be >= 1')
        self.capacity = int(capacity)
        self.sequence_length = int(sequence_length)
        self.sample_retry_multiplier = max(1, int(sample_retry_multiplier))
        self.buffer = [None] * self.capacity
        self.position = 0
        self.size = 0

    def _entry(self, logical_idx):
        if logical_idx < 0 or logical_idx >= self.size:
            raise IndexError(logical_idx)
        if self.size < self.capacity:
            return self.buffer[logical_idx]
        return self.buffer[(self.position + logical_idx) % self.capacity]

    def push(self, state, action, reward, next_state, done, episode_id=0):
        self.buffer[self.position] = (
            np.asarray(state, dtype=self.NP_DTYPE),
            np.asarray(action, dtype=self.NP_DTYPE),
            float(reward),
            np.asarray(next_state, dtype=self.NP_DTYPE),
            float(done),
            int(episode_id),
        )
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def push_episode(self, states, actions, rewards, next_states, dones, episode_id=0):
        for state, action, reward, next_state, done in zip(
            states, actions, rewards, next_states, dones,
        ):
            self.push(state, action, reward, next_state, done, episode_id=episode_id)

    def can_sample(self, batch_size):
        min_required = max(int(batch_size), self.sequence_length + 1, 2)
        return self.size >= min_required

    def sample(self, batch_size):
        n = self.size
        if n < 1:
            return None

        k = self.sequence_length
        states, actions, rewards, dones, masks = [], [], [], [], []
        max_attempts = batch_size * self.sample_retry_multiplier * 4
        attempts = 0

        while len(states) < batch_size and attempts < max_attempts:
            attempts += 1
            start = random.randint(0, n - 1)
            seq_s, seq_a, seq_r, seq_d = [], [], [], []
            episode_id = self._entry(start)[5]
            last_next_state = None
            for t in range(k):
                idx = start + t
                if idx >= n:
                    break
                s, a, r, ns, d, ep = self._entry(idx)
                if ep != episode_id:
                    break
                seq_s.append(s)
                seq_a.append(a)
                seq_r.append(r)
                seq_d.append(d)
                last_next_state = ns
                if d:
                    break
            if len(seq_a) < 1:
                continue

            seq_len = len(seq_a)
            seq_s.append(last_next_state)
            pad = k - seq_len
            if pad:
                state_dim = seq_s[0].shape
                action_dim = seq_a[0].shape
                seq_s.extend([np.zeros(state_dim, dtype=self.NP_DTYPE) for _ in range(pad)])
                seq_a.extend([np.zeros(action_dim, dtype=self.NP_DTYPE) for _ in range(pad)])
                seq_r.extend([0.0] * pad)
                seq_d.extend([1.0] * pad)

            states.append(seq_s)
            actions.append(seq_a)
            rewards.append(seq_r)
            dones.append(seq_d)
            masks.append([True] * seq_len + [False] * pad)

        if len(states) != batch_size:
            return None

        return (
            np.stack(states, axis=0),
            np.stack(actions, axis=0),
            np.asarray(rewards, dtype=self.NP_DTYPE),
            np.asarray(dones, dtype=self.NP_DTYPE),
            np.asarray(masks, dtype=bool),
        )

    def __len__(self):
        return self.size

    def get_length(self):
        return self.size
