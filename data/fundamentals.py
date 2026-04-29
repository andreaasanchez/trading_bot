from __future__ import annotations
import logging
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

try:
    import finnhub
    FINNHUB_AVAILABLE = True
except ImportError:
    FINNHUB_AVAILABLE = False
    logger.warning("Findnhub not available")

@dataclass
class QualityMetrics:
    ticker: str
    roe: Optional[float] = None
    roic: Optional[float] = None
    debt_to_equity: Optional[float] = None
    gross_margin: Optional[float] = None
    operating_margin: Optional[float] = None

    def is_complete(self) -> bool:
        return all([self.roe is not None,
                    self.debt_to_equity is not None,
                    self.gross_margin is not None,
                    ])
@dataclass
class RevisionsMetrics:
    ticker: str
    eps_revision_pct_90d: Optional[float] = None
    revisions_breadth: Optional[float] = None
    estimated_dispersion: Optional[float] = None

    def is_complete(self) -> bool:
        return self.eps_revision_pct_90d is not None

class FundamentalsClient:
    def __init__(self, finnhub_api_key: Optional[str] = None):
        self.finnhub_api_key = finnhub_api_key or os.getenv("FINNHUB_API_KEY")
        self._finnhub_client = None

        if FINNHUB_AVAILABLE and self.finnhub_api_key:
            self._finnhub_client = finnhub.Client(api_key=self.finnhub_api_key)

        self._rate_limit_sleep = 1.1  # 60 req/min = 1 req/seg, +margen
        self._cache: Dict[str, tuple] = {}

    # --- Quality ---

    def get_quality_metrics(self, ticker: str) -> QualityMetrics:
        """Métricas de quality. Usa yfinance.info primero (más rápido)."""
        cache_key = f"quality|{ticker}"
        if cache_key in self._cache:
            return self._cache[cache_key][1]

        metrics = QualityMetrics(ticker=ticker)

        try:
            info = yf.Ticker(ticker).info
            metrics.roe = info.get("returnOnEquity")
            metrics.debt_to_equity = info.get("debtToEquity")
            metrics.gross_margin = info.get("grossMargins")
            metrics.operating_margin = info.get("operatingMargins")

            # ROIC no viene directo, lo aproximamos con ROA si está
            metrics.roic = info.get("returnOnAssets")
        except Exception as e:
            logger.warning(f"Quality fetch failed for {ticker}: {e}")

        self._cache[cache_key] = (time.time(), metrics)
        return metrics

    def get_quality_batch(self, tickers: List[str]) -> Dict[str, QualityMetrics]:
        results = {}
        for t in tickers:
            results[t] = self.get_quality_metrics(t)
        return results

    # --- EPS Revisions ---

    def get_revisions_metrics(self, ticker: str) -> RevisionsMetrics:
        """
        EPS revisions vía Finnhub. Si Finnhub no está disponible,
        intentamos derivarlo de yfinance (limitado).
        """
        cache_key = f"revisions|{ticker}"
        if cache_key in self._cache:
            return self._cache[cache_key][1]

        metrics = RevisionsMetrics(ticker=ticker)

        if self._finnhub_client:
            metrics = self._fetch_revisions_finnhub(ticker)
        else:
            metrics = self._fetch_revisions_yfinance(ticker)

        self._cache[cache_key] = (time.time(), metrics)
        return metrics

    def _fetch_revisions_finnhub(self, ticker: str) -> RevisionsMetrics:
        m = RevisionsMetrics(ticker=ticker)
        try:
            # Recomendaciones de analistas (proxy de breadth)
            recs = self._finnhub_client.recommendation_trends(ticker)
            if recs and len(recs) >= 2:
                latest = recs[0]
                older = recs[min(3, len(recs) - 1)]  # 3 meses atrás

                # Breadth actual
                up_now = latest.get("strongBuy", 0) + latest.get("buy", 0)
                down_now = latest.get("sell", 0) + latest.get("strongSell", 0)
                total_now = up_now + down_now + latest.get("hold", 0)

                if total_now > 0:
                    m.revisions_breadth = (up_now - down_now) / total_now

                # Cambio en breadth respecto a hace 3 meses
                up_old = older.get("strongBuy", 0) + older.get("buy", 0)
                down_old = older.get("sell", 0) + older.get("strongSell", 0)
                total_old = up_old + down_old + older.get("hold", 0)

                if total_old > 0 and total_now > 0:
                    breadth_old = (up_old - down_old) / total_old
                    m.breadth_change = m.revisions_breadth - breadth_old

            # EPS estimates
            time.sleep(self._rate_limit_sleep)
            estimates = self._finnhub_client.company_eps_estimates(ticker, freq="annual")

            if estimates and "data" in estimates and len(estimates["data"]) >= 2:
                current = estimates["data"][0]
                prev = estimates["data"][1]

                eps_now = current.get("epsAvg")
                eps_prev = prev.get("epsAvg")

                if eps_now and eps_prev and eps_prev != 0:
                    m.eps_revision_pct_90d = ((eps_now - eps_prev) / abs(eps_prev)) * 100

                # Dispersión inversa: usa high/low si están disponibles
                if current.get("epsHigh") and current.get("epsLow") and eps_now:
                    spread = current["epsHigh"] - current["epsLow"]
                    if spread > 0 and eps_now != 0:
                        m.estimate_dispersion = spread / abs(eps_now)

        except Exception as e:
            logger.warning(f"Finnhub revisions failed for {ticker}: {e}")

        time.sleep(self._rate_limit_sleep)
        return m

    def _fetch_revisions_yfinance(self, ticker: str) -> RevisionsMetrics:
        """Fallback con yfinance — datos más limitados."""
        m = RevisionsMetrics(ticker=ticker)
        try:
            t = yf.Ticker(ticker)

            # earnings_estimate tiene revisiones de los últimos 30/60/90 días
            est = t.earnings_estimate
            if isinstance(est, pd.DataFrame) and not est.empty:
                # Indices: '0q', '+1q', '0y', '+1y'
                if '0y' in est.columns or 'avg' in est.index.tolist():
                    try:
                        # En versiones recientes de yfinance la estructura cambió
                        # Hacemos un best-effort
                        if 'avg' in est.index:
                            avg = est.loc['avg']
                            if '0y' in avg.index and '+1y' in avg.index:
                                eps_now = avg['+1y']
                                eps_then = avg['0y']
                                if eps_then and eps_then != 0:
                                    m.eps_revision_pct_90d = ((eps_now - eps_then) / abs(eps_then)) * 100
                    except Exception:
                        pass
        except Exception as e:
            logger.debug(f"yfinance fallback failed for {ticker}: {e}")

        return m

    # --- News ---

    def get_news(self, ticker: str, days_back: int = 7, max_items: int = 10) -> List[Dict]:
        """Últimas noticias de un ticker. Para pasar a Claude."""
        if not self._finnhub_client:
            logger.warning("Finnhub not available, news disabled")
            return []

        try:
            from datetime import datetime, timedelta
            end = datetime.now().date()
            start = end - timedelta(days=days_back)

            news = self._finnhub_client.company_news(
                ticker,
                _from=start.isoformat(),
                to=end.isoformat()
            )
            time.sleep(self._rate_limit_sleep)

            # Ordenar por fecha desc y tomar los más recientes
            news_sorted = sorted(news, key=lambda x: x.get("datetime", 0), reverse=True)
            return news_sorted[:max_items]
        except Exception as e:
            logger.warning(f"News fetch failed for {ticker}: {e}")
            return []


def get_fundamentals_client() -> FundamentalsClient:
    if not hasattr(get_fundamentals_client, "_instance"):
        get_fundamentals_client._instance = FundamentalsClient()
    return get_fundamentals_client._instance