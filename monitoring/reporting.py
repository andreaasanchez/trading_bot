"""
monitoring/reporting.py
=======================
Reportes legibles del sistema. Salen por consola o por archivo.

Para producción real, conectar con Telegram/Slack/email.
"""

from __future__ import annotations
import logging
from typing import List, Optional

import pandas as pd

from execution.scheduler import RunReport
from portfolio.sizing import Position
from validation.walk_forward import BacktestMetrics

logger = logging.getLogger(__name__)


def format_run_report(report: RunReport) -> str:
    """Formatea un RunReport como texto legible."""
    lines = []
    lines.append("=" * 60)
    lines.append(f"TRADING CYCLE REPORT — {report.timestamp.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 60)
    lines.append("")
    lines.append(f"Regime:                    {report.regime}")
    lines.append(f"Breaker status:            {report.breaker_status}")
    lines.append("")
    lines.append("FUNNEL")
    lines.append(f"  After ranking:           {report.candidates_after_ranking}")
    lines.append(f"  After technical filter:  {report.candidates_after_technicals}")
    lines.append(f"  After Claude veto:       {report.candidates_after_veto}")
    lines.append(f"  Final positions:         {len(report.final_positions)}")
    lines.append("")

    if report.final_positions:
        lines.append("POSITIONS")
        lines.append(
            f"  {'Ticker':<8} {'Weight':>8} {'$':>12} {'Shares':>8} {'Entry':>10} {'Stop':>10} {'Score':>7} {'Conf':>5}")
        lines.append("  " + "-" * 76)
        for p in sorted(report.final_positions, key=lambda x: x.weight, reverse=True):
            lines.append(
                f"  {p.ticker:<8} {p.weight:>7.2%} {p.dollar_amount:>12,.0f} "
                f"{p.shares:>8} {p.entry_price:>10.2f} {p.stop_loss:>10.2f} "
                f"{p.composite_score:>7.2f} {p.confidence:>5}"
            )
        total_weight = sum(p.weight for p in report.final_positions)
        total_dollar = sum(p.dollar_amount for p in report.final_positions)
        lines.append(f"  {'TOTAL':<8} {total_weight:>7.2%} {total_dollar:>12,.0f}")

    if report.breaker_reasons:
        lines.append("")
        lines.append("CIRCUIT BREAKERS")
        for k, v in report.breaker_reasons.items():
            lines.append(f"  {k}: {v}")

    if report.error:
        lines.append("")
        lines.append(f"ERROR: {report.error}")

    lines.append("")
    lines.append(f"Executed: {report.executed}")
    lines.append("=" * 60)

    return "\n".join(lines)


def format_metrics(metrics: BacktestMetrics, label: str = "Backtest") -> str:
    """Formatea las métricas de un backtest."""
    lines = []
    lines.append(f"=== {label} ===")
    lines.append(f"  Total Return:        {metrics.total_return:>8.2%}")
    lines.append(f"  Annualized Return:   {metrics.annualized_return:>8.2%}")
    lines.append(f"  Annualized Vol:      {metrics.annualized_vol:>8.2%}")
    lines.append(f"  Sharpe Ratio:        {metrics.sharpe_ratio:>8.2f}")
    lines.append(f"  Sortino Ratio:       {metrics.sortino_ratio:>8.2f}")
    lines.append(f"  Max Drawdown:        {metrics.max_drawdown:>8.2%}")
    lines.append(f"  Calmar Ratio:        {metrics.calmar_ratio:>8.2f}")
    lines.append(f"  Win Rate:            {metrics.win_rate:>8.2%}")
    lines.append(f"  Profit Factor:       {metrics.profit_factor:>8.2f}")
    lines.append(f"  N Trades:            {metrics.n_trades:>8}")
    return "\n".join(lines)


def format_walk_forward_summary(
        windows: list,
        aggregate: BacktestMetrics,
        generalization: float,
) -> str:
    lines = []
    lines.append("\n" + "=" * 70)
    lines.append("WALK-FORWARD ANALYSIS RESULTS")
    lines.append("=" * 70)
    lines.append(f"Total windows: {len(windows)}")
    lines.append(f"Generalization ratio (OOS/IS return): {generalization:.2f}")

    if generalization > 0.8:
        verdict = "EXCELLENT — minimal overfitting"
    elif generalization > 0.5:
        verdict = "ACCEPTABLE"
    else:
        verdict = "POOR — likely overfitting"
    lines.append(f"Verdict: {verdict}")
    lines.append("")

    lines.append(format_metrics(aggregate, "OUT-OF-SAMPLE AGGREGATE"))

    # Threshold check
    passes, failures = aggregate.passes_thresholds()
    lines.append("")
    if passes:
        lines.append("✓ PASSES minimum thresholds. Strategy can advance to paper trading.")
    else:
        lines.append("✗ FAILS minimum thresholds:")
        for f in failures:
            lines.append(f"   - {f}")
        lines.append("DO NOT operate with real capital.")

    return "\n".join(lines)