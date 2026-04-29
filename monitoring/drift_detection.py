"""
monitoring/drift_detection.py
=============================
Detecta cuándo la performance live se desvía significativamente
de la esperada del backtest. Si pasa, pausar el sistema.
"""

from __future__ import annotations
import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class DriftStatus:
    is_drifting: bool
    z_score: float
    weeks_drifting: int
    reason: str


def detect_drift(
        live_returns: pd.Series,
        expected_mean: float,
        expected_std: float,
        z_threshold: float = 2.0,
        consecutive_weeks_threshold: int = 4,
) -> DriftStatus:
    """
    Compara los retornos live con la distribución esperada del backtest.

    Si durante N semanas consecutivas la diferencia supera Z desviaciones,
    el sistema se considera "drifting" y debe pausarse.
    """
    if live_returns.empty or len(live_returns) < 5:
        return DriftStatus(
            is_drifting=False, z_score=0.0,
            weeks_drifting=0, reason="Insufficient data",
        )

    # Agrupar por semana
    weekly = live_returns.resample("W").apply(
        lambda x: (1 + x).prod() - 1
    )

    if expected_std <= 0:
        return DriftStatus(
            is_drifting=False, z_score=0.0,
            weeks_drifting=0, reason="Invalid expected_std",
        )

    z_scores = (weekly - expected_mean) / expected_std

    # Contar semanas consecutivas de drift desde el final
    consecutive = 0
    for z in reversed(z_scores.values):
        if abs(z) > z_threshold:
            consecutive += 1
        else:
            break

    is_drifting = consecutive >= consecutive_weeks_threshold
    last_z = float(z_scores.iloc[-1]) if len(z_scores) > 0 else 0.0

    reason = (
        f"{consecutive} consecutive weeks > {z_threshold}σ"
        if is_drifting else "Within expected bounds"
    )

    return DriftStatus(
        is_drifting=is_drifting,
        z_score=last_z,
        weeks_drifting=consecutive,
        reason=reason,
    )
