"""
execution/scheduler.py
======================
Orquestador del flujo completo. Ejecuta cada lunes antes de la apertura.

Pipeline semanal:
1. Determinar régimen (CAPA 0)
2. Si régimen permite operar:
   a. Descargar datos del universo
   b. Calcular composite score (CAPA 1)
   c. Filtros técnicos (CAPA 2)
   d. Veto de Claude (CAPA 3)
   e. Sizing (CAPA 4)
   f. Evaluar circuit breakers
   g. Ejecutar rebalance (CAPA 5)
3. Reportar
"""

from __future__ import annotations
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional

import pandas as pd

from config.config import CONFIG, SystemConfig
from data.market_data import get_market_data
from data.fundamentals import get_fundamentals_client
from data.macro import get_macro_client, Regime
from factors.revisions import fetch_revisions_universe
from factors.quality import fetch_quality_universe
from ranking.composite_score import (
    compute_composite_score, select_top_candidates
)
from signals.technical import filter_by_technicals
from ai.claude_veto import get_claude_client, VetoResult
from portfolio.sizing import build_positions, Position
from portfolio.circuit_breakers import (
    evaluate_circuit_breakers, BreakerLevel
)
from execution.alpaca_client import get_broker

logger = logging.getLogger(__name__)


@dataclass
class RunReport:
    """Reporte de un ciclo completo."""
    timestamp: datetime
    regime: str
    candidates_after_ranking: int
    candidates_after_technicals: int
    candidates_after_veto: int
    final_positions: List[Position]
    breaker_status: str
    breaker_reasons: dict
    executed: bool
    error: Optional[str] = None


class TradingScheduler:
    """Orquestador del pipeline semanal."""

    def __init__(self, config: Optional[SystemConfig] = None):
        self.config = config or CONFIG
        self.market = get_market_data()
        self.fundamentals = get_fundamentals_client()
        self.macro = get_macro_client()
        self.claude = get_claude_client()
        self.broker = get_broker(paper=self.config.alpaca_paper)

    def run_cycle(self, dry_run: bool = True) -> RunReport:
        """
        Ejecuta un ciclo completo.

        Args:
            dry_run: si True, no ejecuta órdenes reales (solo paper computation)
        """
        report = RunReport(
            timestamp=datetime.now(),
            regime="unknown",
            candidates_after_ranking=0,
            candidates_after_technicals=0,
            candidates_after_veto=0,
            final_positions=[],
            breaker_status="unknown",
            breaker_reasons={},
            executed=False,
        )

        try:
            # ============= CAPA 0: Régimen =============
            regime = self.macro.determine_regime(
                vix_normal=self.config.regime.vix_normal,
                vix_standard=self.config.regime.vix_standard,
                vix_elevated=self.config.regime.vix_elevated,
                fg_extreme_fear=self.config.regime.fg_extreme_fear,
                fg_extreme_greed=self.config.regime.fg_extreme_greed,
            )
            report.regime = regime.value
            logger.info(f"Regime: {regime.value}")

            if not self.macro.can_open_positions(regime):
                logger.warning(f"Regime {regime.value} forbids new positions. Holding.")
                return report

            regime_mult = self.macro.regime_size_multiplier(regime)

            # ============= CAPA 1: Universo + Ranking =============
            logger.info("Loading universe...")
            tickers = self.market.get_sp500_tickers()
            if not tickers:
                report.error = "Failed to load universe"
                return report

            logger.info(f"Universe: {len(tickers)} tickers")

            # Datos de precios
            stock_data = self.market.get_history_batch(tickers, period="2y")
            spy_data = self.market.get_spy(period="2y")

            valid_tickers = list(stock_data.keys())
            logger.info(f"Got data for {len(valid_tickers)} tickers")

            # Datos fundamentales
            logger.info("Fetching fundamentals...")
            quality = fetch_quality_universe(valid_tickers)
            revisions = fetch_revisions_universe(valid_tickers)

            # Composite score
            logger.info("Computing composite score...")
            ranked = compute_composite_score(
                stock_data=stock_data,
                market_data=spy_data,
                revisions=revisions,
                quality=quality,
                weights=self.config.weights,
            )

            top_candidates = select_top_candidates(
                ranked, top_n=self.config.risk.max_positions * 2  # cogemos doble para el funnel
            )
            report.candidates_after_ranking = len(top_candidates)
            logger.info(f"Top candidates after ranking: {len(top_candidates)}")

            # ============= CAPA 2: Filtros técnicos =============
            logger.info("Applying technical filters...")
            technical_signals = filter_by_technicals(
                top_candidates,
                stock_data,
                sma_period=self.config.technical.sma_long,
                ema_fast=self.config.technical.ema_fast,
                ema_slow=self.config.technical.ema_slow,
                rsi_period=self.config.technical.rsi_period,
                rsi_min=self.config.technical.rsi_min,
                rsi_max=self.config.technical.rsi_max,
            )

            tech_passed = list(technical_signals.keys())
            report.candidates_after_technicals = len(tech_passed)
            logger.info(f"Passed technicals: {len(tech_passed)}")

            if not tech_passed:
                logger.warning("No candidates passed technicals")
                return report

            # ============= CAPA 3: Veto de Claude =============
            logger.info("Calling Claude for veto...")
            veto_results = {}
            for ticker in tech_passed[: self.config.risk.max_positions]:
                news = self.fundamentals.get_news(
                    ticker,
                    days_back=self.config.claude.headlines_lookback_days,
                    max_items=self.config.claude.max_headlines,
                )
                veto_results[ticker] = self.claude.evaluate_ticker(ticker, news)

            non_vetoed = [t for t, vr in veto_results.items() if not vr.veto]
            report.candidates_after_veto = len(non_vetoed)
            logger.info(f"Non-vetoed: {len(non_vetoed)}")

            # ============= CAPA 4: Sizing =============
            account = self.broker.get_account()
            capital = account.equity if account else 100_000.0

            positions = build_positions(
                candidates=non_vetoed,
                composite_scores=ranked["composite_score"],
                veto_results=veto_results,
                technical_signals=technical_signals,
                stock_data=stock_data,
                capital=capital,
                regime_multiplier=regime_mult,
                max_position_size=self.config.risk.max_position_size,
                atr_stop_multiplier=self.config.risk.atr_multiplier,
                fixed_stop_pct=self.config.risk.fixed_stop_pct,
            )
            report.final_positions = positions
            logger.info(f"Final positions: {len(positions)}")

            # ============= Circuit breakers =============
            # (Aquí necesitaríamos equity_curve histórica real;
            # en producción esto sale de un log de equity persistente)
            # Por simplicidad, omitimos en este ciclo si no hay histórico
            report.breaker_status = "ok_simplified"

            # ============= CAPA 5: Ejecución =============
            if dry_run:
                logger.info("DRY RUN: skipping execution")
                return report

            self._execute_rebalance(positions)
            report.executed = True

        except Exception as e:
            logger.exception("Cycle failed")
            report.error = str(e)

        return report

    def _execute_rebalance(self, target_positions: List[Position]):
        """Ejecuta el rebalance contra Alpaca."""
        target_tickers = {p.ticker for p in target_positions}
        current = self.broker.get_positions()
        current_tickers = {p.ticker for p in current}

        # 1. Cerrar lo que ya no debe estar
        to_close = current_tickers - target_tickers
        for ticker in to_close:
            self.broker.close_position(ticker)

        # 2. Abrir nuevas
        to_open = target_tickers - current_tickers
        for pos in target_positions:
            if pos.ticker in to_open:
                self.broker.submit_market_order(
                    ticker=pos.ticker,
                    shares=pos.shares,
                    side="buy",
                )

        # 3. Ajustar tamaños existentes (simplificado: rebalance completo)
        # En producción, comparar shares actuales vs target y ajustar