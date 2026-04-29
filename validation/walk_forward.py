"""
validation/walk_forward.py
==========================
Walk-Forward Analysis: la única forma honesta de validar.

Sin esto, cualquier backtest es una ilusión.

Ventana de entrenamiento (rolling) → ventana de test → repetir.
"""

from __future__ import annotations
import logging
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class WalkForwardWindow:
    """Una ventana del walk-forward."""
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    in_sample_metrics: Optional[dict] = None
    out_of_sample_metrics: Optional[dict] = None


@dataclass
class BacktestMetrics:
    total_return: float
    annualized_return: float
    annualized_vol: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    calmar_ratio: float
    win_rate: float
    profit_factor: float
    n_trades: int

    def passes_thresholds(
            self,
            min_sharpe: float = 1.0,
            min_sortino: float = 1.5,
            max_dd: float = 0.25,
            min_win_rate: float = 0.50,
            min_profit_factor: float = 1.4,
    ) -> tuple[bool, List[str]]:
        """Verifica si pasa los umbrales mínimos."""
        failures = []
        if self.sharpe_ratio < min_sharpe:
            failures.append(f"Sharpe {self.sharpe_ratio:.2f} < {min_sharpe}")
        if self.sortino_ratio < min_sortino:
            failures.append(f"Sortino {self.sortino_ratio:.2f} < {min_sortino}")
        if abs(self.max_drawdown) > max_dd:
            failures.append(f"MaxDD {self.max_drawdown:.2%} > {max_dd:.2%}")
        if self.win_rate < min_win_rate:
            failures.append(f"Win rate {self.win_rate:.2%} < {min_win_rate:.2%}")
        if self.profit_factor < min_profit_factor:
            failures.append(f"PF {self.profit_factor:.2f} < {min_profit_factor}")

        return len(failures) == 0, failures


def compute_metrics(
        returns: pd.Series,
        trades: Optional[pd.DataFrame] = None,
        risk_free_rate: float = 0.04,
) -> BacktestMetrics:
    """
    Métricas estándar de performance.

    Args:
        returns: Series de retornos diarios del portfolio
        trades: DataFrame opcional con columnas pnl, side
    """
    if returns.empty or len(returns) < 20:
        return BacktestMetrics(
            total_return=0, annualized_return=0, annualized_vol=0,
            sharpe_ratio=0, sortino_ratio=0, max_drawdown=0,
            calmar_ratio=0, win_rate=0, profit_factor=0, n_trades=0,
        )

    # Equity curve
    equity = (1 + returns).cumprod()

    total_ret = float(equity.iloc[-1] - 1)
    n_days = len(returns)
    n_years = n_days / 252

    ann_ret = (equity.iloc[-1]) ** (1 / n_years) - 1 if n_years > 0 else 0
    ann_vol = returns.std() * np.sqrt(252)

    # Sharpe
    excess = returns.mean() * 252 - risk_free_rate
    sharpe = excess / ann_vol if ann_vol > 0 else 0

    # Sortino
    downside = returns[returns < 0]
    downside_dev = downside.std() * np.sqrt(252) if len(downside) > 0 else 0
    sortino = excess / downside_dev if downside_dev > 0 else 0

    # Max DD
    rolling_max = equity.expanding().max()
    drawdown = (equity - rolling_max) / rolling_max
    max_dd = float(drawdown.min())

    calmar = ann_ret / abs(max_dd) if max_dd != 0 else 0

    # Trade-level metrics
    win_rate = 0.5
    profit_factor = 1.0
    n_trades = 0

    if trades is not None and not trades.empty and "pnl" in trades.columns:
        n_trades = len(trades)
        wins = trades[trades["pnl"] > 0]
        losses = trades[trades["pnl"] < 0]

        if n_trades > 0:
            win_rate = len(wins) / n_trades

        gross_profit = wins["pnl"].sum() if len(wins) > 0 else 0
        gross_loss = abs(losses["pnl"].sum()) if len(losses) > 0 else 0

        if gross_loss > 0:
            profit_factor = gross_profit / gross_loss

    return BacktestMetrics(
        total_return=total_ret,
        annualized_return=float(ann_ret),
        annualized_vol=float(ann_vol),
        sharpe_ratio=float(sharpe),
        sortino_ratio=float(sortino),
        max_drawdown=max_dd,
        calmar_ratio=float(calmar),
        win_rate=float(win_rate),
        profit_factor=float(profit_factor),
        n_trades=int(n_trades),
    )


def generate_walk_forward_windows(
        start: pd.Timestamp,
        end: pd.Timestamp,
        train_years: float = 3.0,
        test_months: float = 6.0,
        step_months: float = 6.0,
) -> List[WalkForwardWindow]:
    """
    Genera ventanas de walk-forward.

    Args:
        start: fecha inicial de los datos disponibles
        end: fecha final
        train_years: tamaño de ventana de entrenamiento
        test_months: tamaño de ventana de test
        step_months: cuánto avanza la ventana entre iteraciones
    """
    windows = []

    train_offset = pd.DateOffset(years=int(train_years))
    test_offset = pd.DateOffset(months=int(test_months))
    step_offset = pd.DateOffset(months=int(step_months))

    current_train_start = start

    while True:
        train_end = current_train_start + train_offset
        test_end = train_end + test_offset

        if test_end > end:
            break

        windows.append(WalkForwardWindow(
            train_start=current_train_start,
            train_end=train_end,
            test_start=train_end,
            test_end=test_end,
        ))

        current_train_start = current_train_start + step_offset

    return windows


def run_walk_forward(
        backtest_fn: Callable,
        windows: List[WalkForwardWindow],
        *args,
        **kwargs,
) -> List[WalkForwardWindow]:
    """
    Ejecuta el backtest sobre cada ventana.

    backtest_fn debe aceptar (start, end, *args, **kwargs) y retornar
    (returns_series, trades_df).
    """
    for i, window in enumerate(windows):
        logger.info(f"Walk-forward window {i + 1}/{len(windows)}: "
                    f"train {window.train_start.date()} - {window.train_end.date()}, "
                    f"test {window.test_start.date()} - {window.test_end.date()}")

        try:
            # In-sample (entrenamiento - aquí se calibrarían parámetros)
            is_returns, is_trades = backtest_fn(
                window.train_start, window.train_end, *args, **kwargs
            )
            window.in_sample_metrics = compute_metrics(is_returns, is_trades).__dict__

            # Out-of-sample (verdad)
            oos_returns, oos_trades = backtest_fn(
                window.test_start, window.test_end, *args, **kwargs
            )
            window.out_of_sample_metrics = compute_metrics(oos_returns, oos_trades).__dict__

        except Exception as e:
            logger.error(f"Window {i + 1} failed: {e}")

    return windows


def aggregate_oos_results(windows: List[WalkForwardWindow]) -> BacktestMetrics:
    """
    Agrega los resultados out-of-sample de todas las ventanas.
    Esta es la métrica REAL de la estrategia.
    """
    valid = [w for w in windows if w.out_of_sample_metrics is not None]
    if not valid:
        logger.error("No valid windows in walk-forward")
        return compute_metrics(pd.Series(dtype=float))

    # Promedio simple de métricas (alternativa: concatenar series y recalcular)
    keys = valid[0].out_of_sample_metrics.keys()
    avg = {k: np.mean([w.out_of_sample_metrics[k] for w in valid]) for k in keys}

    return BacktestMetrics(**avg)


def generalization_ratio(windows: List[WalkForwardWindow]) -> float:
    """
    Generalization ratio = OOS return / IS return.

    > 0.8 = excelente
    0.5 - 0.8 = aceptable
    < 0.5 = posible overfitting
    """
    is_returns = [w.in_sample_metrics["annualized_return"]
                  for w in windows if w.in_sample_metrics]
    oos_returns = [w.out_of_sample_metrics["annualized_return"]
                   for w in windows if w.out_of_sample_metrics]

    if not is_returns or not oos_returns:
        return 0.0

    avg_is = np.mean(is_returns)
    avg_oos = np.mean(oos_returns)

    if avg_is == 0:
        return 0.0

    return float(avg_oos / avg_is)