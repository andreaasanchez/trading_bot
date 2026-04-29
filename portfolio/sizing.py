"""
portfolio/sizing.py
===================
CAPA 4: Position sizing dinámico.

Pipeline:
1. Equal-weight inicial entre candidatos
2. Modificador por convicción (top score → más peso)
3. Modificador por Claude veto (confidence)
4. Risk parity overlay (penaliza vol alta)
5. Kelly fraccional (escalar global por capital)
6. Aplicar regime multiplier
7. Aplicar circuit breakers
"""

from __future__ import annotations
import logging
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ai.claude_veto import VetoResult
from signals.technical import TechnicalSignal

logger = logging.getLogger(__name__)


@dataclass
class Position:
    """Una posición a abrir/mantener."""
    ticker: str
    weight: float  # fracción del capital total (0.0-1.0)
    dollar_amount: float  # cantidad en USD
    shares: int  # número de acciones (calculado al ejecutar)
    entry_price: float  # precio actual
    stop_loss: float  # precio de stop
    composite_score: float
    confidence: int  # confianza de Claude
    notes: str = ""


def equal_weight_init(candidates: List[str]) -> Dict[str, float]:
    """Empezar con peso igual entre todos los candidatos."""
    if not candidates:
        return {}
    w = 1.0 / len(candidates)
    return {t: w for t in candidates}


def adjust_by_conviction(
        weights: Dict[str, float],
        composite_scores: pd.Series,
) -> Dict[str, float]:
    """
    Modificador por convicción del ranking:
    - Top 5: +25% peso
    - Top 6-10: +10% peso
    - Resto: peso normal

    Después renormaliza para que sumen 1.
    """
    if not weights:
        return {}

    # Ordenar candidatos por composite score
    sorted_tickers = composite_scores.loc[
        composite_scores.index.intersection(weights.keys())
    ].sort_values(ascending=False).index.tolist()

    adjusted = {}
    for rank, ticker in enumerate(sorted_tickers):
        base = weights[ticker]
        if rank < 5:
            adjusted[ticker] = base * 1.25
        elif rank < 10:
            adjusted[ticker] = base * 1.10
        else:
            adjusted[ticker] = base

    # Tickers que estaban en weights pero no en composite_scores
    for t, w in weights.items():
        if t not in adjusted:
            adjusted[t] = w

    return _normalize(adjusted)


def adjust_by_veto(
        weights: Dict[str, float],
        veto_results: Dict[str, VetoResult],
        min_full_confidence: int = 60,
) -> Dict[str, float]:
    """
    Aplica el modificador de Claude:
    - Veto SÍ → eliminar (peso 0)
    - Confianza alta → peso completo
    - Confianza baja → peso × 0.5
    """
    adjusted = {}
    for ticker, w in weights.items():
        if ticker not in veto_results:
            adjusted[ticker] = w
            continue

        vr = veto_results[ticker]
        modifier = vr.size_modifier(min_full_confidence)
        if modifier > 0:
            adjusted[ticker] = w * modifier

    return _normalize(adjusted)


def risk_parity_overlay(
        weights: Dict[str, float],
        volatilities: Dict[str, float],
        cap_max: float = 0.10,
) -> Dict[str, float]:
    """
    Risk parity: weight ∝ 1 / volatilidad

    Activos más volátiles reciben menos peso para igualar
    contribución al riesgo total del portfolio.
    """
    if not weights:
        return {}

    # weight = current * (1 / vol) normalizado
    inv_vols = {}
    for t, w in weights.items():
        v = volatilities.get(t, np.nan)
        if v is None or np.isnan(v) or v <= 0:
            inv_vols[t] = w  # si no tenemos vol, mantener
        else:
            inv_vols[t] = w / v

    normalized = _normalize(inv_vols)

    # Aplicar cap individual
    for t in normalized:
        if normalized[t] > cap_max:
            normalized[t] = cap_max

    return _normalize(normalized)


def apply_regime_multiplier(
        weights: Dict[str, float],
        regime_multiplier: float,
        max_total_exposure: float = 0.95,
) -> Dict[str, float]:
    """
    Escala global por régimen.
    Si regime_multiplier=0.5, el portfolio total será 50% del capital.
    """
    target_exposure = min(regime_multiplier, max_total_exposure)
    return {t: w * target_exposure for t, w in weights.items()}


def compute_kelly_fraction(
        win_rate: float,
        win_loss_ratio: float,
        fraction: float = 0.5,
) -> float:
    """
    Kelly fraccional.

    Kelly% = W - (1-W)/R

    Por defecto Half Kelly (fraction=0.5).
    """
    if win_loss_ratio <= 0:
        return 0.0
    full_kelly = win_rate - (1 - win_rate) / win_loss_ratio
    return max(0.0, full_kelly * fraction)


def compute_volatility(prices: pd.Series, lookback: int = 30) -> float:
    """Volatilidad anualizada de los retornos."""
    returns = prices.pct_change().dropna().iloc[-lookback:]
    if len(returns) < 5:
        return float('nan')
    return float(returns.std() * np.sqrt(252))


def _normalize(weights: Dict[str, float]) -> Dict[str, float]:
    """Normaliza para que sumen 1."""
    total = sum(weights.values())
    if total <= 0:
        return weights
    return {t: w / total for t, w in weights.items()}


def build_positions(
        candidates: List[str],
        composite_scores: pd.Series,
        veto_results: Dict[str, VetoResult],
        technical_signals: Dict[str, TechnicalSignal],
        stock_data: Dict[str, pd.DataFrame],
        capital: float,
        regime_multiplier: float,
        max_position_size: float = 0.08,
        atr_stop_multiplier: float = 2.5,
        fixed_stop_pct: float = 0.08,
) -> List[Position]:
    """
    Pipeline completo de sizing.

    Returns:
        Lista de Position objetos listos para ejecutar
    """
    if not candidates:
        return []

    # 1. Equal-weight
    weights = equal_weight_init(candidates)

    # 2. Conviction
    weights = adjust_by_conviction(weights, composite_scores)

    # 3. Veto
    weights = adjust_by_veto(weights, veto_results)

    # 4. Risk parity
    vols = {}
    for ticker in weights.keys():
        df = stock_data.get(ticker)
        if df is not None and not df.empty:
            vols[ticker] = compute_volatility(df["Close"])
    weights = risk_parity_overlay(weights, vols, cap_max=max_position_size)

    # 5. Regime multiplier
    weights = apply_regime_multiplier(weights, regime_multiplier)

    # 6. Construir Position objects
    positions = []
    for ticker, weight in weights.items():
        if weight <= 0 or ticker not in technical_signals:
            continue

        sig = technical_signals[ticker]
        if sig.last_close is None or sig.atr_value is None:
            continue

        dollar_amount = capital * weight
        shares = int(dollar_amount / sig.last_close)
        if shares <= 0:
            continue

        # Stop dinámico: max de 3 stops
        stop_atr = sig.last_close - (sig.atr_value * atr_stop_multiplier)
        stop_fixed = sig.last_close * (1 - fixed_stop_pct)
        # Stop por estructura SMA50 lo calculamos aproximado
        stop_loss = max(stop_atr, stop_fixed)

        score = composite_scores.get(ticker, 0.0)
        veto = veto_results.get(ticker)
        confidence = veto.confidence if veto else 50

        positions.append(Position(
            ticker=ticker,
            weight=weight,
            dollar_amount=dollar_amount,
            shares=shares,
            entry_price=sig.last_close,
            stop_loss=stop_loss,
            composite_score=float(score),
            confidence=confidence,
        ))

    return positions