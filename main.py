"""
main.py
=======
Punto de entrada del sistema. Modos disponibles:

  python main.py paper           # ejecuta un ciclo en paper trading (live data)
  python main.py dry-run         # ejecuta un ciclo SIN enviar órdenes
  python main.py backtest        # ejecuta un backtest histórico
  python main.py walk-forward    # walk-forward analysis completo
  python main.py status          # muestra estado de la cuenta y posiciones
"""

from __future__ import annotations
import argparse
import logging
import sys

from execution.scheduler import TradingScheduler
from execution.alpaca_client import get_broker
from monitoring.reporting import format_run_report

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def cmd_dry_run():
    """Ejecuta un ciclo completo SIN órdenes reales."""
    logger.info("Starting DRY RUN cycle")
    scheduler = TradingScheduler()
    report = scheduler.run_cycle(dry_run=True)
    print(format_run_report(report))


def cmd_paper():
    """Ejecuta un ciclo completo en paper trading (Alpaca paper)."""
    logger.info("Starting PAPER trading cycle")
    scheduler = TradingScheduler()
    report = scheduler.run_cycle(dry_run=False)
    print(format_run_report(report))


def cmd_status():
    """Muestra estado de la cuenta y posiciones."""
    broker = get_broker(paper=True)

    account = broker.get_account()
    if account is None:
        print("Cannot connect to broker")
        return

    print("=" * 60)
    print("ACCOUNT STATUS (paper)")
    print("=" * 60)
    print(f"Cash:            ${account.cash:>14,.2f}")
    print(f"Portfolio Value: ${account.portfolio_value:>14,.2f}")
    print(f"Buying Power:    ${account.buying_power:>14,.2f}")
    print(f"Equity:          ${account.equity:>14,.2f}")
    print()

    positions = broker.get_positions()
    if not positions:
        print("No open positions")
        return

    print(f"OPEN POSITIONS ({len(positions)})")
    print(f"  {'Ticker':<8} {'Shares':>8} {'Entry':>10} {'Current':>10} {'P&L':>12} {'P&L %':>8}")
    print("  " + "-" * 60)
    for p in positions:
        print(
            f"  {p.ticker:<8} {p.shares:>8} {p.avg_entry_price:>10.2f} "
            f"{p.current_price:>10.2f} {p.unrealized_pnl:>12,.2f} "
            f"{p.unrealized_pnl_pct:>7.2%}"
        )


def cmd_backtest():
    """Backtest histórico simplificado."""
    print("Backtest mode requires significant computational resources.")
    print("See run_backtest.py for a complete example.")
    print("Recommended: run with at least 5 years of S&P 500 data.")


def cmd_walk_forward():
    """Walk-forward analysis."""
    print("Walk-forward analysis requires significant computational resources.")
    print("See run_backtest.py for a complete example.")
    print()
    print("Quick reference:")
    print("  - Train window: 3 years rolling")
    print("  - Test window:  6 months out-of-sample")
    print("  - Step:         6 months")
    print("  - Min Sharpe OOS: 1.0 to advance to paper trading")


def main():
    parser = argparse.ArgumentParser(description="Multi-factor trading system")
    parser.add_argument(
        "command",
        choices=["dry-run", "paper", "status", "backtest", "walk-forward"],
        help="What to run",
    )
    args = parser.parse_args()

    commands = {
        "dry-run": cmd_dry_run,
        "paper": cmd_paper,
        "status": cmd_status,
        "backtest": cmd_backtest,
        "walk-forward": cmd_walk_forward,
    }

    try:
        commands[args.command]()
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
        sys.exit(0)
    except Exception as e:
        logger.exception("Unhandled error")
        sys.exit(1)


if __name__ == "__main__":
    main()