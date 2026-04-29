"""
data/macro.py
=============
Datos macro del mercado: VIX, Fear & Greed, eventos económicos.
Usados para CAPA 0 (régimen).
"""

from __future__ import annotations
import logging
from datetime import datetime
from enum import Enum
from typing import Optional

import pandas as pd
import requests

from data.market_data import get_market_data

logger = logging.getLogger(__name__)


class Regime(Enum):
    """Estados del régimen de mercado."""
    OPPORTUNITY = "opportunity"  # miedo sin pánico - tamaño 125%
    NORMAL = "normal"  # tamaño 100%
    STANDARD = "standard"  # tamaño 75%
    ELEVATED = "elevated"  # tamaño 50%
    CRISIS = "crisis"  # no operar


class MacroDataClient:
    """Cliente para datos macro y régimen del mercado."""

    FEAR_GREED_URL = "https://feargreedchart.com/api/?action=all"

    def __init__(self):
        self._fg_cache: Optional[tuple[datetime, dict]] = None
        self._fg_cache_minutes = 60

    # --- Fear & Greed ---

    def get_fear_greed_current(self) -> Optional[int]:
        """Score actual de Fear & Greed (0-100)."""
        data = self._fetch_fear_greed()
        if data is None:
            return None
        try:
            return int(data["score"]["score"])
        except (KeyError, TypeError):
            return None

    def get_fear_greed_history(self) -> pd.DataFrame:
        """Historial completo de Fear & Greed."""
        try:
            r = requests.get(
                "https://feargreedchart.com/api/?action=history",
                timeout=10
            )
            r.raise_for_status()
            data = r.json()
            if isinstance(data, list):
                df = pd.DataFrame(data)
                df["date"] = pd.to_datetime(df["date"])
                return df.set_index("date").sort_index()
        except Exception as e:
            logger.error(f"F&G history fetch failed: {e}")
        return pd.DataFrame()

    def _fetch_fear_greed(self) -> Optional[dict]:
        """Fetch con cache."""
        if self._fg_cache:
            cached_time, data = self._fg_cache
            age_min = (datetime.now() - cached_time).total_seconds() / 60
            if age_min < self._fg_cache_minutes:
                return data

        try:
            r = requests.get(self.FEAR_GREED_URL, timeout=10)
            r.raise_for_status()
            data = r.json()
            self._fg_cache = (datetime.now(), data)
            return data
        except Exception as e:
            logger.error(f"F&G fetch failed: {e}")
            return None

    # --- VIX ---

    def get_vix_current(self) -> Optional[float]:
        market = get_market_data()
        df = market.get_vix(period="5d")
        if df.empty:
            return None
        return float(df["Close"].iloc[-1])

    def get_vix_ma200(self) -> Optional[float]:
        """Media de 200 días del VIX. Filtro de régimen dinámico."""
        market = get_market_data()
        df = market.get_vix(period="2y")
        if df.empty or len(df) < 200:
            return None
        return float(df["Close"].rolling(200).mean().iloc[-1])

    # --- Régimen combinado ---

    def determine_regime(
            self,
            vix_normal: float = 15.0,
            vix_standard: float = 20.0,
            vix_elevated: float = 30.0,
            fg_extreme_fear: int = 35,
            fg_extreme_greed: int = 80,
    ) -> Regime:
        """
        Determina el régimen actual combinando VIX y Fear&Greed.

        Lógica:
        - VIX > 30 → CRISIS
        - VIX 20-30 → ELEVATED
        - VIX 15-20 → STANDARD
        - VIX < 20 + F&G < 35 → OPPORTUNITY (miedo controlado)
        - VIX < 15 → NORMAL
        """
        vix = self.get_vix_current()
        fg = self.get_fear_greed_current()

        if vix is None:
            logger.warning("VIX unavailable, defaulting to STANDARD")
            return Regime.STANDARD

        if vix > vix_elevated:
            return Regime.CRISIS
        if vix > vix_standard:
            return Regime.ELEVATED
        if vix > vix_normal:
            return Regime.STANDARD

        # VIX bajo. Mirar F&G para detectar oportunidad
        if fg is not None and fg < fg_extreme_fear:
            return Regime.OPPORTUNITY

        return Regime.NORMAL

    def regime_size_multiplier(self, regime: Regime) -> float:
        """Multiplicador de tamaño de posición según régimen."""
        return {
            Regime.OPPORTUNITY: 1.25,
            Regime.NORMAL: 1.00,
            Regime.STANDARD: 0.75,
            Regime.ELEVATED: 0.50,
            Regime.CRISIS: 0.0,
        }[regime]

    def can_open_positions(self, regime: Regime) -> bool:
        return regime != Regime.CRISIS


def get_macro_client() -> MacroDataClient:
    if not hasattr(get_macro_client, "_instance"):
        get_macro_client._instance = MacroDataClient()
    return get_macro_client._instance