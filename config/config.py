"""
Parámetros centrales del sistema.
Todo lo configurable vive aqui.
Cambiar parametros aqui, no tocal la lógica del sistema
"""

from dataclasses import dataclass, field
from typing import List

@dataclass
class FactorWeights:
    momentum: float = 0.40
    revisions: float = 0.35
    quality: float = 0.25

    def __post_init__(self):
        total = self.momentum + self.revisions + self.quality
        assert abs(total - 1) < 1e-6, f"Pesos deben suman uno, suman {total}"

@dataclass
class RegimeThresholds:
    """ Umbrales de regimen macro (VIX y FearGreed) """
    vix_normal: float = 15.0
    vix_standard: float = 20.0
    vix_elevated: float = 30.0
    vix_crisis: float = 30.0  # mismo que elevated, simplifica lógica

    fg_extreme_fear: int = 35
    fg_neutral_max: int = 65
    fg_extreme_greed: int = 80

    regime_confirmation_days: int = 5  # días en nuevo rango antes de aceptar cambio

@dataclass
class TechnicalFilters:
    sma_long: int = 200
    ema_fast: int = 20
    ema_slow: int = 50
    rsi_period: int = 14
    rsi_min: float = 40.0
    rsi_max: float = 70.0

@dataclass
class RiskLimits:
    max_positions: int = 20
    max_total_exposure: float = 0.95  # % del capital invertido
    max_position_size: float = 0.08  # max 8% en una sola posición

    # Stop-loss
    atr_period: int = 14
    atr_multiplier: float = 2.5
    fixed_stop_pct: float = 0.08  # 8% stop fijo

    # Circuit breakers
    monthly_dd_warning: float = 0.10  # reducir tamaño 50%
    monthly_dd_pause: float = 0.20  # pausar sistema
    peak_dd_audit: float = 0.25  # auditoría obligatoria
    crisis_correlation_drop: float = 0.05  # 2 activos no correlacionados cayendo > 5%
    gap_atr_multiplier: float = 3.0  # gap > 3x ATR -> cierre inmediato
    cvar_multiplier_limit: float = 2.0  # CVaR > 2x histórico -> pausar

@dataclass
class KellyConfig:
    fraction: float = 0.5 # Half Kelly
    min_trades_for_kelly: int = 20
    rolling_window: int = 50 #utilizar últimas N operaciones para calcular

@dataclass
class ClaudeConfig:
    model: str = "claude-opus-4-7"
    max_headlines: int = 10
    headlines_lookback_days: int = 7
    min_confidence_full_size: int = 60
    blackout_days_around_event: int = 2

@dataclass
class SystemConfig:
    universe: str = "SP500"
    custom_tickers: List[str] = field(default_factory=list)
    rebalance_frequency: str = "weekly"
    rebalance_day: str = "Monday"
    weights: FactorWeights = field(default_factory=FactorWeights)
    regime: RegimeThresholds = field(default_factory=RegimeThresholds)
    technical: TechnicalFilters = field(default_factory=TechnicalFilters)
    risk: RiskLimits = field(default_factory=RiskLimits)
    kelly: KellyConfig = field(default_factory=KellyConfig)
    claude: ClaudeConfig = field(default_factory=ClaudeConfig)

    finnhub_api_key_env: str = "FINNHUB_API_KEY"
    anthropic_api_key_env: str = "ANTHROPIC_API_KEY"
    fred_api_key_env: str = "FRED_API_KEY"
    alpaca_api_key_env: str = "ALPACA_API_KEY"
    alpaca_secret_env: str = "ALPACA_SECRET_KEY"
    alpaca_paper: bool = True

CONFIG = SystemConfig()


