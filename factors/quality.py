"""
factors/quality.py
==================
Quality factor: filtra value traps y empresas con balance débil.

Score = z(ROE) + z(ROIC) + z(-Debt/Equity) + z(Gross Margin)
"""

from __future__ import annotations
import logging
from typing import Dict, List

import pandas as pd

from data.fundamentals import (
    QualityMetrics, get_fundamentals_client
)
from factors.momentum import z_score

logger = logging.getLogger(__name__)


def fetch_quality_universe(tickers: List[str]) -> Dict[str, QualityMetrics]:
    """Descarga métricas de quality para todo el universo."""
    client = get_fundamentals_client()
    results = {}

    for i, ticker in enumerate(tickers):
        if i % 50 == 0:
            logger.info(f"Quality progress: {i}/{len(tickers)}")
        try:
            results[ticker] = client.get_quality_metrics(ticker)
        except Exception as e:
            logger.debug(f"Quality failed for {ticker}: {e}")

    return results


def compute_quality_factor(
        quality_dict: Dict[str, QualityMetrics],
) -> pd.Series:
    """
    Combina las 4 métricas en un score único z-scored.
    """
    if not quality_dict:
        return pd.Series(dtype=float)

    rows = []
    for ticker, m in quality_dict.items():
        rows.append({
            "ticker": ticker,
            "roe": m.roe,
            "roic": m.roic,
            "debt_eq": m.debt_to_equity,
            "gross_margin": m.gross_margin,
        })

    df = pd.DataFrame(rows).set_index("ticker")

    # Z-scores. Debt/Equity invertimos signo (menos es mejor)
    roe_z = z_score(df["roe"])
    roic_z = z_score(df["roic"])
    leverage_z = -z_score(df["debt_eq"])
    margin_z = z_score(df["gross_margin"])

    composite = pd.DataFrame({
        "roe": roe_z,
        "roic": roic_z,
        "leverage": leverage_z,
        "margin": margin_z,
    }).mean(axis=1)

    return composite.sort_values(ascending=False)
