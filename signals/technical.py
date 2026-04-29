"""
signals/technical.py
====================
Filtros técnicos individuales (CAPA 2).

Filosofía: cuantos menos parámetros, más robustez.
Solo SMA200 + EMA20/50 + RSI(14).
"""

from __future__ import annotations
import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class TechnicalSignal:
    """Resultado de los filtros técnicos para un ticker."""
    ticker: str
    passes: bool
    above_sma200: bool
    ema_bullish: bool
    rsi_in_range: bool
    rsi_value: Optional[float]
    atr_value: Optional[float]
    last_close: Optional[float]

    def reason(self) -> str:
        """String legible del por qué pasa o no."""
        if self.passes:
            return "All filters passed"
        reasons = []
        if not self.above_sma200:
            reasons.append("below SMA200")
        if not self.ema_bullish:
            reasons.append("EMA20 < EMA50")
        if not self.rsi_in_range:
            reasons.append(f"RSI={self.rsi_value:.1f} out of range")
        return "; ".join(reasons)


def compute_sma(prices: pd.Series, period: int) -> pd.Series:
    return prices.rolling(period).mean()


def compute_ema(prices: pd.Series, period: int) -> pd.Series:
    return prices.ewm(span=period, adjust=False).mean()


def compute_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    """
    RSI clásico de Wilder.
    """
    delta = prices.diff()
    gains = delta.where(delta > 0, 0.0)
    losses = -delta.where(delta < 0, 0.0)

    # Smoothing de Wilder (EMA con alpha = 1/period)
    avg_gain = gains.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1 / period, adjust=False).mean()

    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def compute_atr(high: pd.Series, low: pd.Series, close: pd.Series,
                period: int = 14) -> pd.Series:
    """Average True Range."""
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()

    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def evaluate_technicals(
        df: pd.DataFrame,
        ticker: str,
        sma_period: int = 200,
        ema_fast: int = 20,
        ema_slow: int = 50,
        rsi_period: int = 14,
        rsi_min: float = 40.0,
        rsi_max: float = 70.0,
        atr_period: int = 14,
) -> TechnicalSignal:
    """
    Evalúa los 3 filtros técnicos sobre un activo.

    Filtros:
    1. Precio > SMA200 (no tradear contra tendencia secular)
    2. EMA20 > EMA50 (momentum medio plazo activo)
    3. RSI(14) entre 40-70 (no entrar en techos parabólicos)
    """
    if df.empty or len(df) < sma_period:
        return TechnicalSignal(
            ticker=ticker, passes=False,
            above_sma200=False, ema_bullish=False, rsi_in_range=False,
            rsi_value=None, atr_value=None, last_close=None,
        )

    close = df["Close"]
    high = df["High"]
    low = df["Low"]

    sma = compute_sma(close, sma_period)
    ema_f = compute_ema(close, ema_fast)
    ema_s = compute_ema(close, ema_slow)
    rsi = compute_rsi(close, rsi_period)
    atr = compute_atr(high, low, close, atr_period)

    last_close = float(close.iloc[-1])
    last_sma = float(sma.iloc[-1])
    last_ema_f = float(ema_f.iloc[-1])
    last_ema_s = float(ema_s.iloc[-1])
    last_rsi = float(rsi.iloc[-1])
    last_atr = float(atr.iloc[-1])

    above_sma = last_close > last_sma
    ema_bull = last_ema_f > last_ema_s
    rsi_ok = rsi_min <= last_rsi <= rsi_max

    return TechnicalSignal(
        ticker=ticker,
        passes=above_sma and ema_bull and rsi_ok,
        above_sma200=above_sma,
        ema_bullish=ema_bull,
        rsi_in_range=rsi_ok,
        rsi_value=last_rsi,
        atr_value=last_atr,
        last_close=last_close,
    )


def filter_by_technicals(
        candidates: list[str],
        stock_data: dict[str, pd.DataFrame],
        **technical_params,
) -> dict[str, TechnicalSignal]:
    """
    Aplica filtros técnicos a una lista de candidatos.

    Returns:
        Dict ticker -> TechnicalSignal SOLO de los que pasan
    """
    passed = {}
    for ticker in candidates:
        if ticker not in stock_data:
            continue
        signal = evaluate_technicals(stock_data[ticker], ticker, **technical_params)
        if signal.passes:
            passed[ticker] = signal
        else:
            logger.debug(f"{ticker} filtered out: {signal.reason()}")

    return passed