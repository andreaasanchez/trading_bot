"""
ai/claude_veto.py
=================
CAPA 3: Veto cualitativo con Claude.

Filosofía: los datos cuantitativos ya dijeron "compra".
Claude solo te puede SACAR (vetar). Nunca añade convicción extra.
"""

from __future__ import annotations
import json
import logging
import os
import re
from dataclasses import dataclass
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)

try:
    from anthropic import Anthropic

    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False
    logger.warning("anthropic SDK not installed. Claude veto disabled.")


@dataclass
class VetoResult:
    """Resultado del veto de Claude para un ticker."""
    ticker: str
    veto: bool  # True = descartar
    reason: str
    main_risk: str
    confidence: int  # 0-100
    raw_response: str = ""

    def size_modifier(self, min_full_size: int = 60) -> float:
        """
        Modificador de tamaño según confianza.
        - Veto SÍ → 0.0 (excluido)
        - Veto NO + confianza ≥ min_full_size → 1.0
        - Veto NO + confianza < min_full_size → 0.5
        """
        if self.veto:
            return 0.0
        if self.confidence >= min_full_size:
            return 1.0
        return 0.5


VETO_PROMPT_TEMPLATE = """You are a senior equity analyst doing risk screening.

Evaluate {ticker} for short-term equity holding (1-4 weeks) based on the following recent news headlines:

{headlines}

Apply VETO if any of these are present:
- Active regulatory investigation or enforcement
- CEO/CFO recent resignation or termination (last 30d)
- Accounting fraud, restatement, or material weakness disclosure
- Loss of customer/contract representing >20% of revenue
- Class action lawsuit on material grounds
- Bankruptcy risk or going concern warning
- Major product recall or safety crisis

Do NOT veto for routine operational news, earnings beats/misses (already in fundamentals), or generic market commentary.

Respond ONLY in this exact JSON format, nothing else:
{{
    "veto": true/false,
    "reason": "one short sentence",
    "main_risk": "one short sentence describing the principal risk",
    "confidence": 0-100
}}"""


class ClaudeVetoClient:
    """Cliente para vetos con Claude API."""

    def __init__(
            self,
            api_key: Optional[str] = None,
            model: str = "claude-opus-4-7",
            max_tokens: int = 300,
    ):
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self.model = model
        self.max_tokens = max_tokens

        if not ANTHROPIC_AVAILABLE:
            self.client = None
            return

        if not self.api_key:
            logger.warning("ANTHROPIC_API_KEY not set, Claude veto disabled")
            self.client = None
            return

        self.client = Anthropic(api_key=self.api_key)

    def evaluate_ticker(
            self,
            ticker: str,
            headlines: List[Dict],
    ) -> VetoResult:
        """
        Pasa los titulares de un ticker a Claude para veto.

        Args:
            ticker: símbolo del activo
            headlines: lista de dicts {headline, datetime, source, summary?}
        """
        if self.client is None:
            # Sin Claude, asumimos no veto (fail-open por defecto)
            return VetoResult(
                ticker=ticker, veto=False,
                reason="Claude unavailable, no veto",
                main_risk="N/A", confidence=50,
            )

        if not headlines:
            return VetoResult(
                ticker=ticker, veto=False,
                reason="No recent news",
                main_risk="Insufficient information for risk assessment",
                confidence=40,
            )

        # Formatear titulares
        headlines_text = "\n".join([
            f"- [{h.get('source', 'unknown')}] {h.get('headline', '')}"
            for h in headlines[:10]
        ])

        prompt = VETO_PROMPT_TEMPLATE.format(
            ticker=ticker,
            headlines=headlines_text,
        )

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                messages=[{"role": "user", "content": prompt}],
            )

            raw_text = response.content[0].text if response.content else ""
            return self._parse_response(ticker, raw_text)

        except Exception as e:
            logger.error(f"Claude API error for {ticker}: {e}")
            # Fail-open en caso de error de API
            return VetoResult(
                ticker=ticker, veto=False,
                reason=f"API error: {e}",
                main_risk="Could not assess",
                confidence=30,
            )

    def _parse_response(self, ticker: str, raw: str) -> VetoResult:
        """Extrae el JSON del response de Claude."""
        try:
            # Buscar primer JSON object en la respuesta
            json_match = re.search(r'\{[^{}]*\}', raw, re.DOTALL)
            if not json_match:
                raise ValueError("No JSON found in response")

            data = json.loads(json_match.group())

            return VetoResult(
                ticker=ticker,
                veto=bool(data.get("veto", False)),
                reason=str(data.get("reason", "")),
                main_risk=str(data.get("main_risk", "")),
                confidence=int(data.get("confidence", 50)),
                raw_response=raw,
            )
        except Exception as e:
            logger.warning(f"Failed to parse Claude response for {ticker}: {e}")
            # Fallback conservador: no vetar pero baja confianza
            return VetoResult(
                ticker=ticker, veto=False,
                reason="Parse error, defaulting to no veto",
                main_risk="Unable to assess",
                confidence=30,
                raw_response=raw,
            )

    def evaluate_batch(
            self,
            ticker_news: Dict[str, List[Dict]],
    ) -> Dict[str, VetoResult]:
        """Evalúa múltiples tickers."""
        results = {}
        for ticker, news in ticker_news.items():
            results[ticker] = self.evaluate_ticker(ticker, news)
        return results


def get_claude_client() -> ClaudeVetoClient:
    if not hasattr(get_claude_client, "_instance"):
        get_claude_client._instance = ClaudeVetoClient()
    return get_claude_client._instance