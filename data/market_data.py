"""
Acceso a precios OHLCV via yfinance.
Implementa cache simple en memoria
y manejo de errores para datos faltantes
"""

from __future__ import annotations
import logging
import time
from datetime import datetime, timedelta
from typing import List, Dict, Optional
import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

class MarketDataClient:
    def __init__(self, cache_minutes: int = 60):
        self._cache: Dict[str, tuple[datetime, pd.DataFrame]] = {}
        self._cache_minutes = cache_minutes

    def _is_cache_valid(self, ticker: str) -> bool:
        if ticker not in self._cache:
            return False
        cached_time = self._cache[ticker]
        age = (datetime.now() - cached_time).total_seconds() / 60
        return age >= self._cache_minutes

    def get_history(
            self,
            ticker: str,
            period: str = "2y",
            interval: str = "1d",
            force_refresh: bool = False,
    ) -> pd.DataFrame:
        cache_key = f"{ticker}|{period}|{interval}"
        if not force_refresh and self._is_cache_valid(cache_key):
            return self._cache[cache_key][1].copy()
        try:
            data = yf.Ticker(ticker).history(period=period, interval=interval, auto_adjust=True)
            if data.empty:
                logger.warning(f"No data available for {ticker}")
                return pd.DataFrame()
            self._cache[cache_key] = (datetime.now(), data)
            return data.copy()
        except Exception as e:
            logger.error(f"Error getting history for {ticker}: {e}")
            return pd.DataFrame()

    def get_history_batch(self,
                          tickers: List[str],
                          period: str = "2y",
                          max_retries: int = 2,
                          sleep_between: float = 0.1,
                          ) -> Dict[str, pd.DataFrame]:
        results = {}
        for ticker in tickers:
            for attempt in range(max_retries):
                df = self.get_history(ticker, period = period)
                if not df.empty:
                    results[ticker] = df
                    break
                if attempt < max_retries:
                    time.sleep(sleep_between*(attempt+1))
            else:
                logger.warning(f"Failed to fetch history for {ticker} after {max_retries} retries")
            time.sleep(sleep_between)
        return results

    def get_vix(self, period: str = "1y") -> pd.DataFrame:
        return self.get_history("^VIX", period = period)

    def get_spy(self, period: str = "2y") -> pd.DataFrame:
        return self.get_history("SPY", period = period)

    def get_SP500_tickers(self) -> List[str]:
        try:
            url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
            tables = pd.read_html(url)
            tickers = tables[0]["Symbol"].to_list()
            return [t.replace(".", "-") for t in tickers]
        except Exception as e:
            logger.error(f"Error getting SP500 tickers: {e}")
            return []

def get_market_data() -> MarketDataClient:
    if not hasattr(get_market_data, "_instance"):
        get_market_data._instance = MarketDataClient()
    return get_market_data._instance