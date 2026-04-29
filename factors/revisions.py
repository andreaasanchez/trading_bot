"""
factors/revisions.py
====================
EPS Revisions: el factor más infravalorado del retail.

Tres sub-señales combinadas:
1. Revision % (cambio en consenso EPS últimos 90 días)
2. Breadth (analistas subiendo - bajando) / total
3. Dispersion inversa (1 / std de estimaciones)

Score = z_score(revision_pct) + z_score(breadth) + z_score(-dispersion)
"""

from __future__ import annotations
import logging
from typing import Dict, List

import numpy as np
import pandas as pd

from data.fundamentals import (
    FundamentalsClient, RevisionsMetrics, get_fundamentals_client
)
from factors.momentum import z_score

logger = logging.getLogger(__name__)


def fetch_revisions_universe(tickers: List[str]) -> Dict[str, RevisionsMetrics]:
    """Descarga revisiones para todo el universo."""
    client = get_fundamentals_client()
    results = {}

    for i, ticker in enumerate(tickers):
        if i % 50 == 0:
            logger.info(f"Revisions progress: {i}/{len(tickers)}")
        try:
            results[ticker] = client.get_revisions_metrics(ticker)
        except Exception as e:
            logger.debug(f"Revisions failed for {ticker}: {e}")

    return results


def compute_revisions_factor(
        revisions_dict: Dict[str, RevisionsMetrics],
) -> pd.Series:
    """
    Combina las 3 sub-señales en un score único z-scored.

    Returns:
        Series con composite revisions score por ticker
    """
    if not revisions_dict:
        return pd.Series(dtype=float)

    # Construir DataFrame
    rows = []
    for ticker, m in revisions_dict.items():
        rows.append({
            "ticker": ticker,
            "revision_pct": m.eps_revision_pct_90d,
            "breadth": m.revisions_breadth,
            "dispersion": m.estimate_dispersion,
        })

    df = pd.DataFrame(rows).set_index("ticker")

    # Z-score cada sub-señal por separado
    rev_z = z_score(df["revision_pct"])
    breadth_z = z_score(df["breadth"])

    # Dispersion: bajo es bueno (más consenso), invertimos signo
    disp_z = -z_score(df["dispersion"])

    # Combinar disponibles (si una sub-señal falta para un ticker, no lo penaliza)
    composite = pd.DataFrame({
        "rev_z": rev_z,
        "breadth_z": breadth_z,
        "disp_z": disp_z,
    }).mean(axis=1)

    return composite.sort_values(ascending=False)


def compute_revisions_factor_simple(
        revisions_dict: Dict[str, RevisionsMetrics],
) -> pd.Series:
    """
    Versión simplificada cuando solo tenemos revision_pct (yfinance fallback).
    """
    rows = {}
    for ticker, m in revisions_dict.items():
        if m.eps_revision_pct_90d is not None:
            rows[ticker] = m.eps_revision_pct_90d

    if not rows:
        return pd.Series(dtype=float)

    s = pd.Series(rows)
    return z_score(s).sort_values(ascending=False)