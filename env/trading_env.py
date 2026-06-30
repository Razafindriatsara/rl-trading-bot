"""
TradingEnvironment — OpenAI Gym-style trading simulator.

State  : 8 features  [return_1d, return_5d, ma5_ratio, ma20_ratio,
                       rsi_14, volatility_10d, position, days_held]
Actions: 0=HOLD  1=BUY  2=SELL
Reward : daily PnL change (%) minus transaction costs; Sharpe bonus at episode end
"""

import numpy as np
from typing import Dict, List, Optional, Tuple


# ─────────────────────────────────────────────────────────────────────────────
#  Synthetic price generator (GBM + trend + mean reversion + seasonality)
# ─────────────────────────────────────────────────────────────────────────────

def generate_price_series(
    n_days: int = 756,
    initial_price: float = 100.0,
    mu: float = 0.0003,          # daily drift (~7.5 % annual)
    sigma: float = 0.015,        # daily volatility (~24 % annual)
    trend_strength: float = 0.2,
    seed: Optional[int] = 42,
) -> np.ndarray:
    """
    Generate realistic synthetic stock price series combining:
      - Geometric Brownian Motion (GBM)
      - Regime switches (bull/bear)
      - Mild mean reversion
      - Weekly seasonality
    """
    rng = np.random.RandomState(seed)
    prices = np.zeros(n_days)
    prices[0] = initial_price

    # Regime: alternating bull (+drift) / bear (-drift) every ~60 days
    regime_len = 60
    regime = 1  # +1 bull, -1 bear

    for t in range(1, n_days):
        if t % regime_len == 0:
            regime = rng.choice([-1, 1], p=[0.35, 0.65])

        # GBM
        shock = rng.normal(0, sigma)
        drift = mu * regime * trend_strength

        # Mean reversion toward 100-day SMA
        if t >= 100:
            sma100 = prices[t - 100:t].mean()
            reversion = 0.001 * (sma100 - prices[t - 1]) / prices[t - 1]
        else:
            reversion = 0.0

        # Weekly pattern: Mondays slightly negative, Fridays positive
        weekday_effect = 0.001 * np.sin(2 * np.pi * (t % 5) / 5)

        daily_return = drift + shock + reversion + weekday_effect
        prices[t] = prices[t - 1] * np.exp(daily_return)

    return prices


# ─────────────────────────────────────────────────────────────────────────────
#  Feature Engineering
# ─────────────────────────────────────────────────────────────────────────────

def _compute_rsi(prices: np.ndarray, period: int = 14) -> float:
    """Relative Strength Index for the last `period` days."""
    if len(prices) < period + 1:
        return 50.0
    deltas = np.diff(prices[-(period + 1):])
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    avg_gain = gains.mean() + 1e-9
    avg_loss = losses.mean() + 1e-9
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def _compute_features(prices: np.ndarray, t: int, position: int, days_held: int) -> np.ndarray:
    """
    Build the 8-dimensional state vector at time t.
    All price-based features are normalised to [-1, 1] range.
    """
    p = prices[:t + 1]
    cur = p[-1]

    # 1. 1-day return
    ret_1d = (p[-1] / p[-2] - 1) if len(p) >= 2 else 0.0

    # 2. 5-day return
    ret_5d = (p[-1] / p[-6] - 1) if len(p) >= 6 else 0.0

    # 3. Price / MA5 ratio (normalised)
    ma5 = p[-5:].mean() if len(p) >= 5 else cur
    ma5_ratio = cur / ma5 - 1

    # 4. Price / MA20 ratio
    ma20 = p[-20:].mean() if len(p) >= 20 else cur
    ma20_ratio = cur / ma20 - 1

    # 5. RSI (normalised to [-1, 1])
    rsi = (_compute_rsi(p) - 50) / 50

    # 6. 10-day realised volatility
    if len(p) >= 11:
        daily_rets = np.diff(np.log(p[-11:]))
        vol = daily_rets.std()
    else:
        vol = 0.015
    vol_norm = np.clip(vol / 0.05, -1, 1)  # 5 % daily vol = 1.0

    # 7. Current position: -1=short, 0=flat, 1=long
    pos_norm = float(position)

    # 8. Days held (normalised; cap at 30)
    days_norm = np.clip(days_held / 30.0, 0, 1)

    state = np.array([ret_1d, ret_5d, ma5_ratio, ma20_ratio,
                      rsi, vol_norm, pos_norm, days_norm], dtype=np.float32)
    return np.clip(state, -3, 3)


# ─────────────────────────────────────────────────────────────────────────────
#  Trading Environment
# ─────────────────────────────────────────────────────────────────────────────

ACTIONS = {0: "HOLD", 1: "BUY", 2: "SELL"}

class TradingEnvironment:
    """
    Single-stock discrete-action trading environment.

    Parameters
    ----------
    prices       : full price series (train or test)
    initial_cash : starting portfolio cash
    tx_cost      : transaction cost as fraction of trade value
    episode_len  : number of steps per episode (None = full series)
    """

    STATE_DIM  = 8
    ACTION_DIM = 3   # HOLD, BUY, SELL

    def __init__(
        self,
        prices: np.ndarray,
        initial_cash: float = 10_000.0,
        tx_cost: float = 0.001,
        episode_len: Optional[int] = 252,
    ):
        self.prices       = prices
        self.initial_cash = initial_cash
        self.tx_cost      = tx_cost
        self.episode_len  = episode_len or len(prices) - 21

        # set in reset()
        self.t          = 0
        self.start_t    = 20
        self.cash       = initial_cash
        self.shares     = 0
        self.position   = 0   # -1, 0, 1
        self.days_held  = 0
        self.portfolio_history: List[float] = []
        self.trade_log: List[Dict] = []

    # ── Gym API ──────────────────────────────────────────────────────────────

    def reset(self, start_t: Optional[int] = None) -> np.ndarray:
        """Reset environment; returns initial state."""
        max_start = max(21, len(self.prices) - self.episode_len - 1)
        if start_t is not None:
            self.start_t = start_t
        else:
            self.start_t = np.random.randint(20, max(21, max_start))
        self.t         = self.start_t
        self.cash      = self.initial_cash
        self.shares    = 0
        self.position  = 0
        self.days_held = 0
        self.portfolio_history = [self.initial_cash]
        self.trade_log = []
        return self._get_state()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Apply action; return (next_state, reward, done, info).
        """
        price_now  = self.prices[self.t]
        price_prev = self.prices[self.t - 1]

        reward = 0.0
        info   = {"action": ACTIONS[action], "price": price_now}

        # ── Execute trade ─────────────────────────────────────────
        if action == 1 and self.position <= 0:   # BUY
            shares_to_buy = int(self.cash / (price_now * (1 + self.tx_cost)))
            if shares_to_buy > 0:
                cost = shares_to_buy * price_now * (1 + self.tx_cost)
                self.cash   -= cost
                self.shares += shares_to_buy
                self.position = 1
                self.days_held = 0
                reward -= self.tx_cost * 100   # tx cost penalty
                self.trade_log.append({"t": self.t, "action": "BUY", "price": price_now, "shares": shares_to_buy})

        elif action == 2 and self.position >= 0 and self.shares > 0:   # SELL
            proceeds = self.shares * price_now * (1 - self.tx_cost)
            self.cash   += proceeds
            self.shares  = 0
            self.position = 0
            self.days_held = 0
            reward -= self.tx_cost * 100
            self.trade_log.append({"t": self.t, "action": "SELL", "price": price_now, "shares": 0})

        # ── Daily PnL reward ──────────────────────────────────────
        portfolio_value = self.cash + self.shares * price_now
        prev_portfolio  = self.portfolio_history[-1]
        pnl_pct = (portfolio_value - prev_portfolio) / prev_portfolio * 100
        reward += pnl_pct

        # Holding reward: small bonus for holding profitable position
        if self.position == 1 and price_now > price_prev:
            reward += 0.01

        self.portfolio_history.append(portfolio_value)
        self.days_held += 1 if self.position != 0 else 0

        # ── Advance time ──────────────────────────────────────────
        self.t += 1
        done = (self.t - self.start_t) >= self.episode_len or self.t >= len(self.prices) - 1

        # Episode-end Sharpe bonus
        if done and len(self.portfolio_history) > 10:
            rets = np.diff(self.portfolio_history) / np.array(self.portfolio_history[:-1])
            sharpe = rets.mean() / (rets.std() + 1e-9) * np.sqrt(252)
            reward += np.clip(sharpe, -2, 2)

        next_state = self._get_state()
        info.update({
            "portfolio_value": portfolio_value,
            "position": self.position,
            "n_trades": len(self.trade_log),
        })
        return next_state, reward, done, info

    # ── Metrics ──────────────────────────────────────────────────────────────

    def portfolio_return(self) -> float:
        if not self.portfolio_history:
            return 0.0
        return (self.portfolio_history[-1] / self.portfolio_history[0] - 1) * 100

    def sharpe_ratio(self) -> float:
        if len(self.portfolio_history) < 2:
            return 0.0
        rets = np.diff(self.portfolio_history) / np.array(self.portfolio_history[:-1])
        return float(rets.mean() / (rets.std() + 1e-9) * np.sqrt(252))

    def max_drawdown(self) -> float:
        if not self.portfolio_history:
            return 0.0
        arr = np.array(self.portfolio_history)
        peak = np.maximum.accumulate(arr)
        dd = (arr - peak) / (peak + 1e-9)
        return float(dd.min() * 100)

    def _get_state(self) -> np.ndarray:
        return _compute_features(self.prices, self.t, self.position, self.days_held)

    # ── Buy-and-hold benchmark ────────────────────────────────────────────────

    def buy_and_hold_return(self) -> float:
        """Return (%) of simply buying at start and holding."""
        p0 = self.prices[self.start_t]
        p1 = self.prices[min(self.t, len(self.prices) - 1)]
        return (p1 / p0 - 1) * 100
