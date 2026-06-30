# RL Trading Bot — Deep Q-Network (DQN)

> **Portfolio Project 10/10** | Nomenjanahary Jean Martin Razafindriatsara

Autonomous stock trading agent trained with **Deep Q-Learning (DQN)** from scratch — no RL frameworks, pure NumPy + scikit-learn.

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![Tests](https://img.shields.io/badge/Tests-21%2F21%20PASSED-brightgreen)
![RL](https://img.shields.io/badge/Algorithm-DQN-orange)
![Return](https://img.shields.io/badge/DQN%20Return--0.38%25%20vs%20BH%20-1.16%25-brightgreen)

---

## Algorithm: Deep Q-Network (DQN)

Implements all key DQN components (Mnih et al., 2015):

| Component | Description |
|---|---|
| **Q-Network** | MLP 8 → 128 → 64 → 3 (one Q-value per action) |
| **Experience Replay** | 5,000-transition circular buffer; breaks temporal correlation |
| **Target Network** | Hard copy every 100 steps; stabilises learning |
| **Epsilon-Greedy** | Decay 1.0 → 0.05 over 60 episodes (factor 0.97/ep) |
| **Bellman Update** | `Q(s,a) ← r + γ·max_a' Q_target(s', a')` |

---

## Environment

OpenAI Gym-style `TradingEnvironment`:

- **Prices**: Synthetic GBM + regime switching + mean reversion + weekly seasonality
- **State** (8-dim): return_1d, return_5d, MA5 ratio, MA20 ratio, RSI-14, volatility, position, days_held
- **Actions**: `0=HOLD  1=BUY  2=SELL`
- **Reward**: daily PnL% − transaction cost + Sharpe bonus at episode end
- **Transaction cost**: 0.1% per trade

---

## Results

| Metric | Value |
|---|---|
| **DQN Portfolio Return** | **-0.38%** |
| Buy-and-Hold Return | -1.16% |
| **Outperformance** | **+0.78 pp** |
| Sharpe Ratio | 0.093 |
| Max Drawdown | -20.78% |
| Trades executed | 23 |
| Training episodes | 60 (120 days each) |

---

## Quick Start

```bash
cd 10_rl-trading-bot

# Run tests
python -m pytest tests/test_trading.py -v

# Train and backtest
python -c "
from env import TradingEnvironment, generate_price_series
from agent import DQNAgent
import numpy as np

prices = generate_price_series(n_days=756, seed=42)
env = TradingEnvironment(prices[:504], episode_len=120)
agent = DQNAgent(state_dim=8, n_actions=3)

for ep in range(30):
    state = env.reset()
    while True:
        action = agent.act(state)
        state, reward, done, _ = env.step(action)
        agent.push(state, action, reward, state, done)
        agent.learn()
        if done: break
    agent.decay_epsilon()

print('Done. Final eps:', round(agent.eps, 3))
"
```

---

## Project Structure

```
10_rl-trading-bot/
├── env/
│   ├── __init__.py
│   └── trading_env.py      ← Gym-style environment + price generator
├── agent/
│   ├── __init__.py
│   ├── replay_buffer.py    ← Experience replay (deque, O(1) push)
│   └── dqn_agent.py        ← DQN: online/target nets, epsilon-greedy
├── tests/
│   └── test_trading.py     ← 21 pytest tests
├── trading_bot.ipynb
├── model_weights/          ← Saved Q-networks (joblib)
├── chart1_price_signals.html
├── chart2_training_curves.html
├── chart3_backtest.html
├── chart4_dashboard.html
├── trading_results.json
└── README.md
```

---

## Production Extension

Replace MLPRegressor with PyTorch for full DQN capabilities:

```python
import torch
import torch.nn as nn

class QNetwork(nn.Module):
    def __init__(self, state_dim=8, n_actions=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128), nn.ReLU(),
            nn.Linear(128, 64),        nn.ReLU(),
            nn.Linear(64, n_actions),
        )
    def forward(self, x):
        return self.net(x)

# + Huber loss, gradient clipping, Polyak target update,
# + Real market data via yfinance / Alpaca API
# + Multi-asset portfolio management
# + PPO / SAC for continuous action spaces
```
