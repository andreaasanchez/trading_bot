"""
ranking/composite_score.py
==========================
Combina los 3 factores (momentum + revisions + quality) en un score único.
Genera el ranking final del que salen los candidatos.
"""

from __future__ import annotations
import logging
from typing import Dict, List, Optional

import pandas as pd

from config.config import FactorWeights
from data.market_data import MarketDataClient
from data.fundamentals import (
    RevisionsMetrics, QualityMetrics
)
from factors.momentum import compute_momentum_factor, z_score
from factors.revisions import compute_revisions_factor
from factors.quality import compute_quality_factor

logger = logging.getLogger(__name__)


def compute_composite_score(
        stock_data: Dict[str, pd.DataFrame],
        market_data: pd.DataFrame,
        revisions: Dict[str, RevisionsMetrics],
        quality: Dict[str, QualityMetrics],
        weights: Optional[FactorWeights] = None,
) -> pd.DataFrame:
    """
    Calcula el composite score multi-factor.

    Returns:
        DataFrame con columnas:
            - momentum_score (z-scored)
            - revisions_score (z-scored)
            - quality_score (z-scored)
            - composite_score (weighted sum)
        ordenado descendente por composite_score
    """
    if weights is None:
        weights = FactorWeights()

    # Calcular cada factor
    momentum = compute_momentum_factor(stock_data, market_data)
    revisions_score = compute_revisions_factor(revisions)
    quality_score = compute_quality_factor(quality)

    # Z-score cada factor (ya están normalizados pero re-normalizamos
    # para asegurar comparabilidad)
    mom_z = z_score(momentum)
    rev_z = z_score(revisions_score)
    qual_z = z_score(quality_score)

    # Combinar
    df = pd.DataFrame({
        "momentum_score": mom_z,
        "revisions_score": rev_z,
        "quality_score": qual_z,
    })

    # Composite: weighted sum. NaN se trata como 0 (no penaliza, no premia)
    df["composite_score"] = (
            weights.momentum * df["momentum_score"].fillna(0) +
            weights.revisions * df["revisions_score"].fillna(0) +
            weights.quality * df["quality_score"].fillna(0)
    )

    # Filtrar tickers que NO tienen ningún score (todos los factores fallaron)
    has_any = df[["momentum_score", "revisions_score", "quality_score"]].notna().any(axis=1)
    df = df[has_any]

    return df.sort_values("composite_score", ascending=False)


def select_top_candidates(
        composite_df: pd.DataFrame,
        top_n: int = 30,
        min_score: float = 0.0,
) -> List[str]:
    """
    Selecciona los top N candidatos del ranking.

    Args:
        composite_df: output de compute_composite_score
        top_n: cuántos candidatos retornar
        min_score: score mínimo (0.0 = solo positivos)
    """
    if composite_df.empty:
        return []

    filtered = composite_df[composite_df["composite_score"] > min_score]
    return filtered.head(top_n).index.tolist()