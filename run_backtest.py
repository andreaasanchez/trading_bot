"""
run_backtest.py
===============
Ejemplo de cómo ejecutar un backtest con walk-forward sobre la estrategia.

Este es un script de demostración. Para producción real:
- Usar más años de datos (mínimo 10)
- Incluir survivorship bias correction (lista de S&P 500 histórica)
- Stress tests sobre crisis específicas
- Monte Carlo de las operaciones
"""

import logging
from datetime import datetime

import pandas as pd

from data.market_data import get_market_data
from validation.backtester import SimpleBacktester, BacktestConfig
from validation.walk_forward import (
    generate_walk_forward_windows,
    run_walk_forward,
    aggregate_oos_results,
    generalization_ratio,
    compute_metrics,
)
from monitoring.reporting import (
    format_metrics, format_walk_forward_summary
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def simple_signals_fn(date: pd.Timestamp, history: pd.DataFrame):
    """
    Función de señales simplificada para demo.
    En la versión real, esto llamaría al pipeline completo:
    composite score → filtros técnicos → veto Claude → sizing.

    Aquí usamos solo momentum simple para demostrar el motor.
    """
    if len(history) < 200:
        return {}

    # Retorno de últimos 6 meses skip último mes
    if len(history) < 147:  # 21*7
        return {}

    six_months = history.iloc[-147:-21]
    if len(six_months) < 100:
        return {}

    returns_6m = (six_months.iloc[-1] / six_months.iloc[0] - 1).dropna()

    # Filtro: precio > SMA200
    sma200 = history.rolling(200).mean().iloc[-1]
    last_prices = history.iloc[-1]
    above_sma = last_prices > sma200

    eligible = returns_6m[above_sma[returns_6m.index]]

    if eligible.empty:
        return {}

    # Top 10
    top = eligible.nlargest(10).index.tolist()

    target_dollar_per_position = 10_000.0
    targets = {}
    for ticker in top:
        if ticker in last_prices.index and not pd.isna(last_prices[ticker]):
            stop = last_prices[ticker] * 0.92  # 8% stop fijo
            targets[ticker] = (target_dollar_per_position, stop)

    return targets


def run_simple_backtest_demo():
    """Demo: backtest sobre un universo pequeño."""
    market = get_market_data()

    # Universo de demo (top 30 del S&P para que sea rápido)
    demo_tickers = [
        "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "BRK-B",
        "JPM", "V", "UNH", "XOM", "JNJ", "PG", "MA", "HD", "CVX", "ABBV",
        "MRK", "AVGO", "PEP", "COST", "KO", "WMT", "CSCO", "MCD", "TMO",
        "DIS", "DHR", "ACN",
    ]

    logger.info(f"Loading data for {len(demo_tickers)} tickers...")
    stock_data = market.get_history_batch(demo_tickers, period="5y")

    if not stock_data:
        logger.error("No data loaded")
        return

    # Construir DataFrame wide
    closes = pd.DataFrame({
        ticker: df["Close"]
        for ticker, df in stock_data.items()
    }).dropna(how="all")

    if closes.empty:
        logger.error("No price data")
        return

    logger.info(f"Data range: {closes.index.min()} to {closes.index.max()}")

    config = BacktestConfig(initial_capital=100_000.0)

    # Backtest simple
    bt = SimpleBacktester(config)
    returns, trades = bt.run(
        signals_fn=simple_signals_fn,
        price_data=closes,
        start=closes.index.min(),
        end=closes.index.max(),
    )

    metrics = compute_metrics(returns, trades)
    print()
    print(format_metrics(metrics, "DEMO BACKTEST RESULTS"))
    print()

    # Walk-forward
    logger.info("Running walk-forward analysis...")
    windows = generate_walk_forward_windows(
        start=closes.index.min(),
        end=closes.index.max(),
        train_years=2,
        test_months=6,
        step_months=6,
    )
    logger.info(f"Generated {len(windows)} walk-forward windows")

    if not windows:
        logger.warning("Not enough data for walk-forward")
        return

    def wf_backtest(start, end):
        local_bt = SimpleBacktester(config)
        return local_bt.run(simple_signals_fn, closes, start, end)

    windows = run_walk_forward(wf_backtest, windows)
    aggregate = aggregate_oos_results(windows)
    gen_ratio = generalization_ratio(windows)

    print(format_walk_forward_summary(windows, aggregate, gen_ratio))


if __name__ == "__main__":
    run_simple_backtest_demo()