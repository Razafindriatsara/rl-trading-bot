"""
Test suite for Project 10: RL Trading Bot

Groups:
  TestPriceGenerator   (3 tests) — synthetic price series validity
  TestEnvironment      (6 tests) — TradingEnvironment mechanics
  TestReplayBuffer     (3 tests) — buffer push/sample behaviour
  TestDQNAgent         (5 tests) — agent act/learn/save/load
  TestBacktest         (3 tests) — end-to-end greedy rollout
"""

import sys, os, json, tempfile
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env import TradingEnvironment, generate_price_series
from agent import ReplayBuffer, DQNAgent


# ═══════════════════════════════════════════════════════════════════════════
#  Fixtures
# ═══════════════════════════════════════════════════════════════════════════

@pytest.fixture(scope="module")
def prices():
    return generate_price_series(n_days=300, seed=42)

@pytest.fixture(scope="module")
def env(prices):
    return TradingEnvironment(prices, episode_len=100)

@pytest.fixture(scope="module")
def agent():
    return DQNAgent(state_dim=8, n_actions=3, batch_size=16, buffer_size=200)


# ═══════════════════════════════════════════════════════════════════════════
#  TestPriceGenerator
# ═══════════════════════════════════════════════════════════════════════════

class TestPriceGenerator:
    def test_returns_correct_length(self):
        p = generate_price_series(n_days=500, seed=0)
        assert len(p) == 500

    def test_prices_positive(self):
        p = generate_price_series(n_days=200, seed=1)
        assert np.all(p > 0)

    def test_reproducible_with_seed(self):
        p1 = generate_price_series(n_days=100, seed=99)
        p2 = generate_price_series(n_days=100, seed=99)
        np.testing.assert_array_equal(p1, p2)


# ═══════════════════════════════════════════════════════════════════════════
#  TestEnvironment
# ═══════════════════════════════════════════════════════════════════════════

class TestEnvironment:
    def test_reset_returns_state_shape(self, env):
        state = env.reset()
        assert state.shape == (8,)

    def test_step_returns_correct_types(self, env):
        env.reset()
        next_state, reward, done, info = env.step(0)  # HOLD
        assert isinstance(next_state, np.ndarray)
        assert isinstance(reward, float)
        assert isinstance(done, bool)
        assert isinstance(info, dict)

    def test_episode_terminates(self, env):
        env.reset()
        for _ in range(200):
            _, _, done, _ = env.step(0)
            if done:
                break
        assert done

    def test_buy_increases_shares(self, env):
        env.reset()
        env.step(1)  # BUY
        assert env.shares > 0 or env.cash < env.initial_cash

    def test_sell_after_buy_clears_shares(self, env):
        env.reset()
        env.step(1)   # BUY
        shares_after_buy = env.shares
        if shares_after_buy > 0:
            env.step(2)  # SELL
            assert env.shares == 0

    def test_portfolio_history_grows(self, env):
        env.reset()
        for _ in range(10):
            env.step(0)
        assert len(env.portfolio_history) == 11  # reset + 10 steps

    def test_metrics_return_floats(self, env):
        env.reset()
        for _ in range(20):
            env.step(1)
        assert isinstance(env.portfolio_return(), float)
        assert isinstance(env.sharpe_ratio(), float)
        assert isinstance(env.max_drawdown(), float)
        assert env.max_drawdown() <= 0  # drawdown is negative


# ═══════════════════════════════════════════════════════════════════════════
#  TestReplayBuffer
# ═══════════════════════════════════════════════════════════════════════════

class TestReplayBuffer:
    def test_push_and_len(self):
        buf = ReplayBuffer(capacity=100)
        s = np.zeros(8, dtype=np.float32)
        for _ in range(10):
            buf.push(s, 0, 1.0, s, False)
        assert len(buf) == 10

    def test_capacity_limit(self):
        buf = ReplayBuffer(capacity=5)
        s = np.zeros(8, dtype=np.float32)
        for _ in range(10):
            buf.push(s, 0, 0.0, s, False)
        assert len(buf) == 5

    def test_sample_shapes(self):
        buf = ReplayBuffer(capacity=100)
        s = np.random.randn(8).astype(np.float32)
        for _ in range(50):
            buf.push(s, np.random.randint(3), float(np.random.randn()), s, False)
        states, actions, rewards, next_states, dones = buf.sample(16)
        assert states.shape      == (16, 8)
        assert actions.shape     == (16,)
        assert rewards.shape     == (16,)
        assert next_states.shape == (16, 8)
        assert dones.shape       == (16,)


# ═══════════════════════════════════════════════════════════════════════════
#  TestDQNAgent
# ═══════════════════════════════════════════════════════════════════════════

class TestDQNAgent:
    def test_act_returns_valid_action(self, agent):
        state = np.random.randn(8).astype(np.float32)
        action = agent.act(state)
        assert action in (0, 1, 2)

    def test_act_greedy_deterministic(self, agent):
        state = np.ones(8, dtype=np.float32)
        a1 = agent.act(state, greedy=True)
        a2 = agent.act(state, greedy=True)
        assert a1 == a2

    def test_learn_after_enough_samples(self, agent):
        s = np.random.randn(8).astype(np.float32)
        # Fill buffer past batch_size
        for _ in range(30):
            agent.push(s, np.random.randint(3), float(np.random.randn()), s, False)
        # Force step count to trigger learning
        agent.step_count = 3  # next call at step 4 (multiple of 4)
        loss = None
        for _ in range(10):
            loss = agent.learn()
            if loss is not None:
                break
        assert loss is not None
        assert loss >= 0.0

    def test_epsilon_decays(self, agent):
        eps_before = agent.eps
        agent.decay_epsilon()
        assert agent.eps <= eps_before

    def test_save_and_load(self, agent):
        state = np.ones(8, dtype=np.float32)
        action_before = agent.act(state, greedy=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            agent.save(tmpdir)
            loaded = DQNAgent.load(tmpdir, state_dim=8, n_actions=3, batch_size=16, buffer_size=200)
            action_after = loaded.act(state, greedy=True)
        assert action_before == action_after


# ═══════════════════════════════════════════════════════════════════════════
#  TestBacktest
# ═══════════════════════════════════════════════════════════════════════════

class TestBacktest:
    def test_greedy_rollout_completes(self, prices):
        env = TradingEnvironment(prices, episode_len=50)
        agent = DQNAgent(state_dim=8, n_actions=3)
        state = env.reset(start_t=20)
        total_reward = 0.0
        for _ in range(60):
            action = agent.act(state, greedy=True)
            state, reward, done, _ = env.step(action)
            total_reward += reward
            if done:
                break
        assert isinstance(total_reward, float)

    def test_result_serializable(self, prices):
        env = TradingEnvironment(prices, episode_len=30)
        agent = DQNAgent(state_dim=8, n_actions=3)
        state = env.reset(start_t=20)
        for _ in range(35):
            action = agent.act(state, greedy=True)
            state, _, done, _ = env.step(action)
            if done:
                break
        result = {
            "portfolio_return": env.portfolio_return(),
            "sharpe_ratio":     env.sharpe_ratio(),
            "max_drawdown":     env.max_drawdown(),
            "n_trades":         len(env.trade_log),
        }
        json.dumps(result)  # must not raise

    def test_buy_hold_benchmark_computable(self, prices):
        env = TradingEnvironment(prices, episode_len=50)
        env.reset(start_t=20)
        bh = env.buy_and_hold_return()
        assert isinstance(bh, float)


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
