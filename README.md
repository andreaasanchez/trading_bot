# Multi-Factor Trading System

Sistema de trading algorítmico multi-factor con orquestación de Claude para vetos cualitativos. Implementa la estrategia v3 documentada en `estrategia-trading-v3.md`.

## Arquitectura

```
trading_system/
├── config/         # Parámetros centralizados
├── data/           # Market data (yfinance), fundamentales (Finnhub), macro (VIX, F&G)
├── factors/        # Momentum, EPS revisions, Quality
├── ranking/        # Composite score multi-factor
├── signals/        # Filtros técnicos (SMA200, EMA20/50, RSI)
├── ai/             # Claude veto cualitativo
├── portfolio/      # Position sizing + circuit breakers
├── execution/      # Alpaca (paper/live) + scheduler semanal
├── validation/     # Backtester + walk-forward analysis
├── monitoring/     # Drift detection + reporting
├── main.py         # Entry point CLI
└── run_backtest.py # Demo de backtesting
```

## Instalación

```bash
# 1. Crear venv
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# 2. Instalar dependencias
pip install -r requirements.txt
```

## Configuración (variables de entorno)

```bash
# Finnhub (gratis, registro en finnhub.io)
export FINNHUB_API_KEY="tu_clave"

# Anthropic (https://console.anthropic.com)
export ANTHROPIC_API_KEY="tu_clave"

# Alpaca paper (gratis, alpaca.markets)
export ALPACA_API_KEY="tu_clave"
export ALPACA_SECRET_KEY="tu_secret"
```

Si alguna API no está disponible, el sistema degrada con gracia:
- Sin Finnhub: revisiones limitadas, sin noticias
- Sin Claude: el veto de la Capa 3 se salta
- Sin Alpaca: solo dry-run, sin ejecución

## Uso

### Dry run (sin enviar órdenes)

```bash
python main.py dry-run
```

Ejecuta el pipeline completo (datos → ranking → técnicos → veto → sizing) pero NO envía órdenes al broker. Útil para validar que todo conecta.

### Paper trading

```bash
python main.py paper
```

Ejecuta el ciclo y envía órdenes reales a Alpaca paper. Dinero ficticio.

### Estado de la cuenta

```bash
python main.py status
```

### Backtest demo

```bash
python run_backtest.py
```

Backtest sobre 30 acciones del S&P 500, 5 años, con walk-forward analysis.

## Roadmap operativo

**NO operes con capital real sin completar estos pasos.**

### Fase 1 — Construcción ✅
Código del sistema implementado.

### Fase 2 — Validación
1. Ejecutar `run_backtest.py` con datos amplios (10+ años, 100+ tickers)
2. Verificar walk-forward: Sharpe OOS > 1.0, generalization ratio > 0.5
3. Stress test sobre 2008, 2020, Q4 2018
4. **Si no pasa los umbrales, NO continuar.**

### Fase 3 — Paper trading (mínimo 90 días)
1. `python main.py paper` programado semanal (cron lunes 9:25 ET)
2. Loggear todos los reports
3. Comparar performance live vs backtest esperado
4. Si drift > 2σ durante 4 semanas, pausar

### Fase 4 — Capital real
1. Empezar con 10% del capital previsto
2. Si tras 3 meses cumple → 30%
3. Si tras 6 meses cumple → 100%
4. **Nunca capital que no puedas permitirte perder**

## Riesgos importantes

- Los retornos pasados no garantizan los futuros
- Cualquier sistema puede dejar de funcionar tras un cambio de régimen
- No es asesoramiento financiero
- Operar sin completar Fase 2 y 3 = pérdidas casi seguras

## Tests

Para producción real, añadir tests unitarios sobre:
- `factors/momentum.py`: cálculo de alpha y beta
- `factors/revisions.py`: agregación de sub-señales
- `signals/technical.py`: indicadores
- `portfolio/sizing.py`: pipeline de pesos
- `portfolio/circuit_breakers.py`: triggers
- `validation/walk_forward.py`: ventanas correctas

## Mejoras futuras

- Survivorship bias correction (lista histórica de S&P 500)
- Sector neutrality (limitar exposición por sector)
- Short side activado en regímenes específicos
- Multi-asset (extender a crypto, FX, commodities)
- Machine learning para ajuste dinámico de pesos
- Reemplazar SimpleBacktester por vectorbt para validación industrial
