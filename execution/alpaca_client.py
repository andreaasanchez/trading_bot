"""
execution/alpaca_client.py
==========================
Cliente de broker (Alpaca). Paper trading por defecto.

NUNCA cambiar a live sin antes:
1. Pasar walk-forward validation
2. Mínimo 90 días en paper
3. Performance live ≈ esperada del backtest
"""

from __future__ import annotations
import logging
import os
from dataclasses import dataclass
from typing import List, Optional, Dict

logger = logging.getLogger(__name__)

try:
    from alpaca.trading.client import TradingClient
    from alpaca.trading.requests import MarketOrderRequest, GetOrdersRequest
    from alpaca.trading.enums import OrderSide, TimeInForce, OrderStatus

    ALPACA_AVAILABLE = True
except ImportError:
    ALPACA_AVAILABLE = False
    logger.warning("alpaca-py not installed. Live execution disabled.")


@dataclass
class BrokerPosition:
    ticker: str
    shares: int
    avg_entry_price: float
    current_price: float
    market_value: float
    unrealized_pnl: float
    unrealized_pnl_pct: float


@dataclass
class AccountInfo:
    cash: float
    portfolio_value: float
    buying_power: float
    equity: float


class AlpacaBroker:
    """Wrapper sobre la API de Alpaca."""

    def __init__(
            self,
            api_key: Optional[str] = None,
            secret_key: Optional[str] = None,
            paper: bool = True,
    ):
        self.api_key = api_key or os.getenv("ALPACA_API_KEY")
        self.secret_key = secret_key or os.getenv("ALPACA_SECRET_KEY")
        self.paper = paper

        if not ALPACA_AVAILABLE:
            self.client = None
            return

        if not self.api_key or not self.secret_key:
            logger.warning("Alpaca credentials missing")
            self.client = None
            return

        self.client = TradingClient(
            api_key=self.api_key,
            secret_key=self.secret_key,
            paper=paper,
        )
        mode = "PAPER" if paper else "LIVE"
        logger.info(f"Alpaca broker initialized in {mode} mode")

    def get_account(self) -> Optional[AccountInfo]:
        if self.client is None:
            return None
        try:
            acc = self.client.get_account()
            return AccountInfo(
                cash=float(acc.cash),
                portfolio_value=float(acc.portfolio_value),
                buying_power=float(acc.buying_power),
                equity=float(acc.equity),
            )
        except Exception as e:
            logger.error(f"get_account failed: {e}")
            return None

    def get_positions(self) -> List[BrokerPosition]:
        if self.client is None:
            return []
        try:
            positions = self.client.get_all_positions()
            return [
                BrokerPosition(
                    ticker=p.symbol,
                    shares=int(p.qty),
                    avg_entry_price=float(p.avg_entry_price),
                    current_price=float(p.current_price),
                    market_value=float(p.market_value),
                    unrealized_pnl=float(p.unrealized_pl),
                    unrealized_pnl_pct=float(p.unrealized_plpc),
                )
                for p in positions
            ]
        except Exception as e:
            logger.error(f"get_positions failed: {e}")
            return []

    def submit_market_order(
            self,
            ticker: str,
            shares: int,
            side: str = "buy",
    ) -> bool:
        """Envía una orden de mercado."""
        if self.client is None:
            logger.error("Alpaca client not initialized")
            return False

        if shares <= 0:
            return False

        try:
            order_side = OrderSide.BUY if side.lower() == "buy" else OrderSide.SELL

            request = MarketOrderRequest(
                symbol=ticker,
                qty=shares,
                side=order_side,
                time_in_force=TimeInForce.DAY,
            )

            order = self.client.submit_order(order_data=request)
            logger.info(f"Submitted {side} {shares} {ticker}, order_id={order.id}")
            return True
        except Exception as e:
            logger.error(f"submit_market_order failed for {ticker}: {e}")
            return False

    def close_position(self, ticker: str) -> bool:
        if self.client is None:
            return False
        try:
            self.client.close_position(ticker)
            logger.info(f"Closed position {ticker}")
            return True
        except Exception as e:
            logger.error(f"close_position failed for {ticker}: {e}")
            return False

    def close_all_positions(self) -> bool:
        """USAR CON PRECAUCIÓN. Cierra TODAS las posiciones."""
        if self.client is None:
            return False
        try:
            self.client.close_all_positions(cancel_orders=True)
            logger.warning("All positions closed")
            return True
        except Exception as e:
            logger.error(f"close_all_positions failed: {e}")
            return False

    def is_market_open(self) -> bool:
        if self.client is None:
            return False
        try:
            clock = self.client.get_clock()
            return clock.is_open
        except Exception as e:
            logger.error(f"is_market_open failed: {e}")
            return False


def get_broker(paper: bool = True) -> AlpacaBroker:
    if not hasattr(get_broker, "_instance"):
        get_broker._instance = AlpacaBroker(paper=paper)
    return get_broker._instance