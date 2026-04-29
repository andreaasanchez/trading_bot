"""
factors/momentum.py
===================
Alpha Momentum: retorno residual tras quitar la beta del mercado.

Por qué no momentum 12-1 puro: produjo Sharpe -0.23 en S&P 500 (2006-2024).
El alpha momentum corrige el "beta effect" donde momentum se carga de
high-beta stocks justo en picos de mercado.
"""

from __future__ import annotations
import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def compute_returns(prices: pd.Series, periods: int = 1) -> pd.Series:
    """Retornos simples."""
    return prices.pct_change(periods=periods)


def compute_log_returns(prices: pd.Series) -> pd.Series:
    """Retornos logarítmicos para análisis estadístico."""
    return np.log(prices / prices.shift(1))


def compute_beta(stock_returns: pd.Series, market_returns: pd.Series,
                 min_periods: int = 60) -> Optional[float]:
    """
    Beta = Cov(stock, market) / Var(market)

    Calculada sobre la ventana completa pasada (60 días mínimo).
    """
    aligned = pd.concat([stock_returns, market_returns], axis=1).dropna()
    if len(aligned) < min_periods:
        return None

    cov = aligned.cov().iloc[0, 1]
    var = aligned.iloc[:, 1].var()

    if var == 0 or pd.isna(var):
        return None

    return float(cov / var)


def compute_alpha_momentum(
        stock_prices: pd.Series,
        market_prices: pd.Series,
        lookback_months: int = 6,
        skip_months: int = 1,
) -> Optional[float]:
    """
    Alpha momentum sobre los últimos N meses, saltando el último mes
    (para evitar reversión a corto plazo).

    Pasos:
    1. Calcular retorno total del activo en la ventana
    2. Calcular retorno total del mercado en la misma ventana
    3. Calcular beta del activo (sobre el período más amplio)
    4. Alpha = retorno_activo - beta × retorno_mercado
    """
    if stock_prices.empty or market_prices.empty:
        return None

    days_lookback = lookback_months * 21  # ~21 días hábiles por mes
    days_skip = skip_months * 21

    if len(stock_prices) < days_lookback + days_skip:
        return None

    # Ventana de cálculo: desde -lookback hasta -skip
    start_idx = -(days_lookback + days_skip)
    end_idx = -days_skip if days_skip > 0 else None

    stock_window = stock_prices.iloc[start_idx:end_idx]
    market_window = market_prices.iloc[start_idx:end_idx]

    if len(stock_window) < 20 or len(market_window) < 20:
        return None

    # Retornos totales en la ventana
    stock_return = (stock_window.iloc[-1] / stock_window.iloc[0]) - 1
    market_return = (market_window.iloc[-1] / market_window.iloc[0]) - 1

    # Beta sobre el período entero (más estable)
    stock_daily = compute_returns(stock_prices)
    market_daily = compute_returns(market_prices)
    beta = compute_beta(stock_daily, market_daily)

    if beta is None:
        return None

    alpha = stock_return - beta * market_return
    return float(alpha)


def compute_momentum_factor(
        stock_data: dict[str, pd.DataFrame],
        market_data: pd.DataFrame,
        lookback_months: int = 6,
        skip_months: int = 1,
) -> pd.Series:
    """
    Calcula alpha momentum para todo un universo.

    Args:
        stock_data: dict {ticker: DataFrame OHLCV}
        market_data: DataFrame OHLCV del mercado (SPY)

    Returns:
        Series con alpha momentum por ticker
    """
    if market_data.empty:
        logger.error("Market data empty, cannot compute alpha momentum")
        return pd.Series(dtype=float)

    market_prices = market_data["Close"]
    results = {}

    for ticker, df in stock_data.items():
        if df.empty:
            continue
        try:
            alpha = compute_alpha_momentum(
                df["Close"],
                market_prices,
                lookback_months=lookback_months,
                skip_months=skip_months,
            )
            if alpha is not None:
                results[ticker] = alpha
        except Exception as e:
            logger.debug(f"Momentum calc failed for {ticker}: {e}")

    return pd.Series(results, name="alpha_momentum").sort_values(ascending=False)


def z_score(series: pd.Series, robust: bool = True) -> pd.Series:
    """
    Convierte serie a z-scores. Si robust=True, usa mediana y MAD
    en lugar de media y std (resistente a outliers).
    """
    s = series.dropna()
    if len(s) < 2:
        return pd.Series(0.0, index=series.index)

    if robust:
        median = s.median()
        mad = (s - median).abs().median()
        # MAD ≈ 0.6745 * std en distribución normal
        scale = mad * 1.4826 if mad > 0 else s.std()
    else:
        median = s.mean()
        scale = s.std()

    if scale == 0 or pd.isna(scale):
        return pd.Series(0.0, index=series.index)

    return (series - median) / scale