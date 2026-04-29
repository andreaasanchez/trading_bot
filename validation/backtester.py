"""
validation/backtester.py
========================
Motor de backtesting simplificado para la estrategia multi-factor.

NOTA: Este es un motor educativo. Para producción real considerar
vectorbt o backtrader, que manejan mejor:
- Costes de transacción granulares
- Slippage realista
- Múltiples timeframes
- Borrowing costs en shorts
"""

from __future__ import annotations
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class BacktestConfig:
    """Configuración del backtest."""
    initial_capital: float = 100_000.0
    commission_per_share: float = 0.005
    commission_min: float = 1.0
    slippage_bps: float = 5.0  # 5 puntos básicos por trade
    rebalance_frequency: str = "W-MON"  # weekly Monday
    top_n_candidates: int = 20


@dataclass
class Trade:
    """Una operación cerrada."""
    ticker: str
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    entry_price: float
    exit_price: float
    shares: int
    pnl: float
    pnl_pct: float
    side: str = "long"
    reason: str = ""


@dataclass
class OpenPosition:
    """Posición abierta durante el backtest."""
    ticker: str
    entry_date: pd.Timestamp
    entry_price: float
    shares: int
    stop_loss: float


class SimpleBacktester:
    """
    Backtester básico para validar la estrategia.

    Asume:
    - Datos diarios
    - Solo posiciones long
    - Ejecución a cierre del día de señal
    - Una operación por ticker simultánea
    """

    def __init__(self, config: BacktestConfig):
        self.config = config
        self.cash = config.initial_capital
        self.positions: Dict[str, OpenPosition] = {}
        self.trades: List[Trade] = []
        self.equity_history: List[tuple[pd.Timestamp, float]] = []

    def reset(self):
        self.cash = self.config.initial_capital
        self.positions = {}
        self.trades = []
        self.equity_history = []

    def _commission(self, shares: int) -> float:
        return max(
            self.config.commission_per_share * shares,
            self.config.commission_min,
        )

    def _slippage(self, price: float) -> float:
        return price * (self.config.slippage_bps / 10000)

    def open_position(
            self,
            ticker: str,
            date: pd.Timestamp,
            price: float,
            target_dollar: float,
            stop_loss: float,
    ):
        """Abre una posición long."""
        if ticker in self.positions:
            return  # ya abierta

        # Aplicar slippage
        execution_price = price + self._slippage(price)

        shares = int(target_dollar / execution_price)
        if shares <= 0:
            return

        cost = shares * execution_price + self._commission(shares)
        if cost > self.cash:
            return  # no hay capital

        self.cash -= cost
        self.positions[ticker] = OpenPosition(
            ticker=ticker,
            entry_date=date,
            entry_price=execution_price,
            shares=shares,
            stop_loss=stop_loss,
        )

    def close_position(
            self,
            ticker: str,
            date: pd.Timestamp,
            price: float,
            reason: str = "rebalance",
    ):
        if ticker not in self.positions:
            return

        pos = self.positions[ticker]
        execution_price = price - self._slippage(price)

        proceeds = pos.shares * execution_price - self._commission(pos.shares)
        self.cash += proceeds

        pnl = (execution_price - pos.entry_price) * pos.shares - self._commission(pos.shares)
        pnl_pct = (execution_price - pos.entry_price) / pos.entry_price

        self.trades.append(Trade(
            ticker=ticker,
            entry_date=pos.entry_date,
            exit_date=date,
            entry_price=pos.entry_price,
            exit_price=execution_price,
            shares=pos.shares,
            pnl=pnl,
            pnl_pct=pnl_pct,
            reason=reason,
        ))

        del self.positions[ticker]

    def check_stops(
            self,
            date: pd.Timestamp,
            prices: pd.Series,
    ):
        """Revisa stops antes del rebalance."""
        to_close = []
        for ticker, pos in self.positions.items():
            if ticker not in prices.index:
                continue
            current = prices[ticker]
            if pd.isna(current):
                continue
            if current <= pos.stop_loss:
                to_close.append((ticker, current))

        for ticker, price in to_close:
            self.close_position(ticker, date, price, reason="stop_loss")

    def total_equity(self, prices: pd.Series) -> float:
        equity = self.cash
        for ticker, pos in self.positions.items():
            if ticker in prices.index and not pd.isna(prices[ticker]):
                equity += pos.shares * prices[ticker]
        return equity

    def record_equity(self, date: pd.Timestamp, prices: pd.Series):
        self.equity_history.append((date, self.total_equity(prices)))

    def run(
            self,
            signals_fn: Callable,
            price_data: pd.DataFrame,
            start: pd.Timestamp,
            end: pd.Timestamp,
            verbose: bool = False,
    ) -> tuple[pd.Series, pd.DataFrame]:
        """
        Ejecuta el backtest.

        Args:
            signals_fn: función(date, history) -> dict {ticker: (target_dollar, stop_loss)}
            price_data: DataFrame wide con tickers como columnas, fechas como index
            start, end: rango temporal

        Returns:
            (returns_series, trades_df)
        """
        self.reset()

        price_data = price_data.loc[start:end]
        if price_data.empty:
            return pd.Series(dtype=float), pd.DataFrame()

        # Generar fechas de rebalance
        rebalance_dates = pd.date_range(
            start=start, end=end,
            freq=self.config.rebalance_frequency,
        )
        rebalance_set = set(d.normalize() for d in rebalance_dates)

        for date, prices in price_data.iterrows():
            # 1. Check stops every day
            self.check_stops(date, prices)

            # 2. Rebalance on scheduled days
            if date.normalize() in rebalance_set:
                # Cerrar todo lo que tengamos
                history = price_data.loc[:date]
                target_positions = signals_fn(date, history)

                # Cerrar tickers que ya no están
                for ticker in list(self.positions.keys()):
                    if ticker not in target_positions:
                        if ticker in prices.index and not pd.isna(prices[ticker]):
                            self.close_position(ticker, date, prices[ticker], "rebalance_out")

                # Abrir nuevos
                for ticker, (target_dollar, stop_loss) in target_positions.items():
                    if ticker not in self.positions:
                        if ticker in prices.index and not pd.isna(prices[ticker]):
                            self.open_position(ticker, date, prices[ticker], target_dollar, stop_loss)

            # 3. Record daily equity
            self.record_equity(date, prices)

            if verbose and date.day == 1:
                logger.info(f"{date.date()}: equity={self.total_equity(prices):.0f}, "
                            f"positions={len(self.positions)}")

        # Construir resultados
        equity_df = pd.DataFrame(self.equity_history, columns=["date", "equity"])
        equity_df = equity_df.set_index("date")["equity"]
        returns = equity_df.pct_change().dropna()

        trades_df = pd.DataFrame([t.__dict__ for t in self.trades])

        return returns, trades_df