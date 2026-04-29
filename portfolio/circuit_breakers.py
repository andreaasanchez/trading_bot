"""
portfolio/circuit_breakers.py
=============================
Sistema de seguridad. Si algo está mal, el sistema se apaga solo.
"""

from __future__ import annotations
import logging
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class BreakerLevel(Enum):
    OK = "ok"
    WARNING = "warning"  # reducir tamaño
    PAUSE = "pause"  # pausar operativa
    HALT = "halt"  # parar todo, auditoría


@dataclass
class BreakerStatus:
    level: BreakerLevel
    triggered: List[str]  # qué breakers se activaron
    reasons: dict

    def can_open_new(self) -> bool:
        return self.level == BreakerLevel.OK

    def size_multiplier(self) -> float:
        return {
            BreakerLevel.OK: 1.0,
            BreakerLevel.WARNING: 0.5,
            BreakerLevel.PAUSE: 0.0,
            BreakerLevel.HALT: 0.0,
        }[self.level]


def compute_drawdown(equity_curve: pd.Series) -> pd.Series:
    """Drawdown desde el máximo histórico."""
    rolling_max = equity_curve.expanding().max()
    return (equity_curve - rolling_max) / rolling_max


def monthly_drawdown(equity_curve: pd.Series) -> float:
    """Drawdown del último mes (21 días hábiles)."""
    if len(equity_curve) < 21:
        return 0.0
    last_month = equity_curve.iloc[-21:]
    if last_month.iloc[0] == 0:
        return 0.0
    return (last_month.iloc[-1] - last_month.max()) / last_month.max()


def compute_cvar(returns: pd.Series, alpha: float = 0.05) -> float:
    """
    Conditional Value-at-Risk al nivel alpha.
    Promedio de las pérdidas en el peor alpha% de los días.
    """
    if len(returns) < 20:
        return 0.0
    threshold = returns.quantile(alpha)
    worst = returns[returns <= threshold]
    if len(worst) == 0:
        return 0.0
    return float(worst.mean())


def detect_correlation_crisis(
        daily_returns: pd.DataFrame,
        threshold_drop: float = -0.05,
        min_uncorrelated_pairs: int = 2,
) -> bool:
    """
    Detecta si activos teóricamente no correlacionados están cayendo
    juntos -> señal de evento sistémico.
    """
    if daily_returns.empty or len(daily_returns) < 60:
        return False

    # Última fila = retornos del día actual
    today = daily_returns.iloc[-1]
    big_drops = today[today < threshold_drop]

    if len(big_drops) < min_uncorrelated_pairs:
        return False

    # Calcular correlación histórica entre los que cayeron
    drop_tickers = big_drops.index.tolist()[:5]  # máx 5 para eficiencia
    historical = daily_returns[drop_tickers].iloc[-60:].corr()

    # Si hay al menos 2 pares con correlación histórica < 0.3 que caen juntos
    uncorrelated_pairs = 0
    for i, t1 in enumerate(drop_tickers):
        for t2 in drop_tickers[i + 1:]:
            if abs(historical.loc[t1, t2]) < 0.3:
                uncorrelated_pairs += 1

    return uncorrelated_pairs >= 1


def evaluate_circuit_breakers(
        equity_curve: pd.Series,
        daily_returns: pd.DataFrame,
        vix_current: Optional[float],
        vix_history: pd.Series,
        cvar_history: List[float],
        monthly_dd_warning: float = 0.10,
        monthly_dd_pause: float = 0.20,
        peak_dd_audit: float = 0.25,
        vix_crisis: float = 30.0,
        vix_crisis_days: int = 5,
        cvar_multiplier: float = 2.0,
) -> BreakerStatus:
    """
    Evalúa todos los circuit breakers.

    Returns el nivel más restrictivo de los activados.
    """
    triggered = []
    reasons = {}
    levels = []

    # 1. Drawdown mensual
    monthly_dd = abs(monthly_drawdown(equity_curve))
    if monthly_dd >= monthly_dd_pause:
        triggered.append("monthly_dd_pause")
        reasons["monthly_dd_pause"] = f"Monthly DD {monthly_dd:.2%} >= {monthly_dd_pause:.2%}"
        levels.append(BreakerLevel.PAUSE)
    elif monthly_dd >= monthly_dd_warning:
        triggered.append("monthly_dd_warning")
        reasons["monthly_dd_warning"] = f"Monthly DD {monthly_dd:.2%} >= {monthly_dd_warning:.2%}"
        levels.append(BreakerLevel.WARNING)

    # 2. Drawdown desde pico
    peak_dd = abs(compute_drawdown(equity_curve).iloc[-1]) if len(equity_curve) > 0 else 0
    if peak_dd >= peak_dd_audit:
        triggered.append("peak_dd_audit")
        reasons["peak_dd_audit"] = f"Peak DD {peak_dd:.2%} >= {peak_dd_audit:.2%}"
        levels.append(BreakerLevel.HALT)

    # 3. VIX crisis sostenido
    if vix_current is not None and not vix_history.empty:
        recent_vix = vix_history.iloc[-vix_crisis_days:]
        if len(recent_vix) >= vix_crisis_days and (recent_vix > vix_crisis).all():
            triggered.append("vix_crisis_sustained")
            reasons["vix_crisis_sustained"] = f"VIX > {vix_crisis} for {vix_crisis_days}d"
            levels.append(BreakerLevel.PAUSE)

    # 4. CVaR explosivo
    if cvar_history and len(cvar_history) >= 60:
        current_cvar = abs(cvar_history[-1])
        historical_avg = abs(np.mean(cvar_history[:-1]))
        if historical_avg > 0 and current_cvar > historical_avg * cvar_multiplier:
            triggered.append("cvar_explosion")
            reasons["cvar_explosion"] = f"CVaR {current_cvar:.4f} > {cvar_multiplier}x historical {historical_avg:.4f}"
            levels.append(BreakerLevel.PAUSE)

    # 5. Correlation crisis
    if detect_correlation_crisis(daily_returns):
        triggered.append("correlation_crisis")
        reasons["correlation_crisis"] = "Uncorrelated assets dropping together"
        levels.append(BreakerLevel.WARNING)

    if not levels:
        return BreakerStatus(level=BreakerLevel.OK, triggered=[], reasons={})

    # Tomar el nivel más restrictivo
    severity = {
        BreakerLevel.OK: 0,
        BreakerLevel.WARNING: 1,
        BreakerLevel.PAUSE: 2,
        BreakerLevel.HALT: 3,
    }
    worst = max(levels, key=lambda l: severity[l])

    logger.warning(f"Circuit breakers triggered: {triggered}, level: {worst.value}")
    return BreakerStatus(level=worst, triggered=triggered, reasons=reasons)


def check_gap_violation(
        entry_price: float,
        current_price: float,
        atr: float,
        gap_multiplier: float = 3.0,
) -> bool:
    """
    Detecta gap overnight contra la posición > N x ATR.
    Si es contra ti, cierre inmediato sin esperar otra señal.
    """
    if atr <= 0:
        return False
    move = entry_price - current_price  # positivo = en contra
    return move > (atr * gap_multiplier)