"""
DQN Agent — Deep Q-Network implemented with scikit-learn MLPRegressor.

Architecture mirrors real DQN (Mnih et al., 2015):
  - Neural network Q-function: state → [Q(s,0), Q(s,1), Q(s,2)]
  - Experience replay buffer
  - Epsilon-greedy exploration with exponential decay
  - Target network (periodic copy of online network)
  - Bellman update: Q(s,a) = r + gamma * max_a' Q_target(s', a')

In production: replace MLPRegressor with PyTorch nn.Module for:
  - GPU acceleration
  - Gradient clipping
  - Huber loss (smoother than MSE for outliers)
  - Proper target network soft updates (Polyak averaging)
"""

import numpy as np
import joblib
import os
from typing import Dict, List, Optional, Tuple

from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from .replay_buffer import ReplayBuffer


class DQNAgent:
    """
    DQN agent with:
      - Online Q-network  (updated every `learn_every` steps)
      - Target Q-network  (copied from online every `target_update` steps)
      - Epsilon-greedy exploration (decays from eps_start → eps_end)
      - Experience replay

    Parameters
    ----------
    state_dim      : dimensionality of the state vector
    n_actions      : number of discrete actions
    lr             : learning rate for the neural network
    gamma          : discount factor
    eps_start      : initial exploration rate
    eps_end        : minimum exploration rate
    eps_decay      : multiplicative decay per episode
    batch_size     : mini-batch size for learning
    buffer_size    : experience replay capacity
    target_update  : steps between target network syncs
    learn_every    : steps between online network updates
    """

    def __init__(
        self,
        state_dim:     int   = 8,
        n_actions:     int   = 3,
        lr:            float = 1e-3,
        gamma:         float = 0.99,
        eps_start:     float = 1.0,
        eps_end:       float = 0.05,
        eps_decay:     float = 0.97,
        batch_size:    int   = 64,
        buffer_size:   int   = 10_000,
        target_update: int   = 200,
        learn_every:   int   = 4,
    ):
        self.state_dim     = state_dim
        self.n_actions     = n_actions
        self.gamma         = gamma
        self.eps           = eps_start
        self.eps_end       = eps_end
        self.eps_decay     = eps_decay
        self.batch_size    = batch_size
        self.target_update = target_update
        self.learn_every   = learn_every

        # ── Networks ─────────────────────────────────────────────
        self.online_net = self._build_network(lr)
        self.target_net = self._build_network(lr)

        # Warm-up both networks with a dummy sample so sklearn initialises
        dummy_X = np.zeros((10, state_dim), dtype=np.float32)
        dummy_y = np.zeros((10, n_actions), dtype=np.float32)
        self.online_net.fit(dummy_X, dummy_y)
        self.target_net.fit(dummy_X, dummy_y)
        self._sync_target()

        # ── Replay buffer ─────────────────────────────────────────
        self.buffer = ReplayBuffer(capacity=buffer_size)

        # ── Counters & history ────────────────────────────────────
        self.step_count    = 0
        self.episode_count = 0
        self.loss_history: List[float] = []
        self.eps_history:  List[float] = []
        self.reward_history: List[float] = []

    # ── Public API ────────────────────────────────────────────────────────────

    def act(self, state: np.ndarray, greedy: bool = False) -> int:
        """
        Epsilon-greedy action selection.
        greedy=True → always exploit (used at test/backtest time).
        """
        if not greedy and np.random.rand() < self.eps:
            return np.random.randint(self.n_actions)
        q_values = self.online_net.predict(state.reshape(1, -1))[0]
        return int(np.argmax(q_values))

    def push(self, state, action, reward, next_state, done) -> None:
        """Store transition in replay buffer."""
        self.buffer.push(state, action, reward, next_state, done)

    def learn(self) -> Optional[float]:
        """
        Sample a mini-batch and perform one Bellman update.
        Returns the MSE loss, or None if buffer not ready.
        """
        self.step_count += 1

        if not self.buffer.is_ready(self.batch_size):
            return None
        if self.step_count % self.learn_every != 0:
            return None

        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)

        # Current Q predictions for all actions
        q_pred = self.online_net.predict(states).copy()   # (batch, n_actions)

        # Target Q: r + gamma * max Q_target(s', a')
        q_next = self.target_net.predict(next_states)     # (batch, n_actions)
        max_q_next = q_next.max(axis=1)                   # (batch,)

        # Bellman targets — only update the taken action
        q_targets = q_pred.copy()
        for i in range(len(states)):
            if dones[i]:
                q_targets[i, actions[i]] = rewards[i]
            else:
                q_targets[i, actions[i]] = rewards[i] + self.gamma * max_q_next[i]

        # Update online network
        self.online_net.partial_fit(states, q_targets)

        # Compute MSE loss
        q_new = self.online_net.predict(states)
        loss = float(np.mean((q_new - q_targets) ** 2))
        self.loss_history.append(loss)

        # Sync target network periodically
        if self.step_count % self.target_update == 0:
            self._sync_target()

        return loss

    def decay_epsilon(self) -> None:
        """Call once per episode to decay exploration rate."""
        self.eps = max(self.eps_end, self.eps * self.eps_decay)
        self.eps_history.append(self.eps)
        self.episode_count += 1

    def q_values(self, state: np.ndarray) -> np.ndarray:
        """Return Q-values for all actions given a state."""
        return self.online_net.predict(state.reshape(1, -1))[0]

    def save(self, directory: str) -> None:
        """Persist agent to disk."""
        os.makedirs(directory, exist_ok=True)
        joblib.dump(self.online_net, os.path.join(directory, "online_net.joblib"))
        joblib.dump(self.target_net, os.path.join(directory, "target_net.joblib"))
        np.save(os.path.join(directory, "eps.npy"), np.array([self.eps]))

    @classmethod
    def load(cls, directory: str, **kwargs) -> "DQNAgent":
        """Load a saved agent."""
        agent = cls(**kwargs)
        agent.online_net = joblib.load(os.path.join(directory, "online_net.joblib"))
        agent.target_net = joblib.load(os.path.join(directory, "target_net.joblib"))
        eps_arr = np.load(os.path.join(directory, "eps.npy"))
        agent.eps = float(eps_arr[0])
        return agent

    # ── Private ───────────────────────────────────────────────────────────────

    def _build_network(self, lr: float) -> MLPRegressor:
        """
        Build a 3-layer MLP: [state_dim → 128 → 64 → n_actions].
        MLPRegressor supports multi-output regression (one Q-value per action).
        """
        return MLPRegressor(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            solver="adam",
            learning_rate_init=lr,
            max_iter=1,           # 1 iteration per partial_fit call
            warm_start=True,      # accumulate fit across calls
            random_state=42,
        )

    def _sync_target(self) -> None:
        """Copy online network weights → target network (hard update)."""
        import copy
        self.target_net = copy.deepcopy(self.online_net)
