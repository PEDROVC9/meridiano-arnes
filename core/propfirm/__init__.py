"""Simulador del reglamento de una firma de fondeo.

En la vía B el adversario no es el mercado: es el reglamento. Tocar el suelo del
trailing drawdown **termina la fase**, y eso convierte el resultado en algo
dependiente del camino, no de la media. La esperanza y el Sharpe son las
métricas equivocadas aquí; las correctas son la probabilidad de incumplir, los
días hasta el primer cobro y el valor esperado de la campaña completa.

Orden de uso
------------
1. Recoger las reglas del reglamento de la firma  ->  :class:`PhaseRules`,
   :class:`FirmProgram` (una por fase y por programa).
2. Convertir el backtest en días con sus extremos  ->  :func:`day_from_trades`.
3. Remuestrear por bloques  ->  :class:`BlockBootstrapSampler`.
4. Simular campañas  ->  :func:`simulate`.
5. Decidir con el valor esperado y su error típico, no con la mediana.

Y para la pregunta que nadie se hace: :func:`compare_profit_caps` mide lo que
cuesta, o lo que da, **dejar de ganar** para cumplir la regla de consistencia.
"""

from __future__ import annotations

from .account import Account, Breach, DayRecord, Status
from .day import (
    BlockBootstrapSampler,
    DayOutcome,
    day_from_trades,
    days_from_closes_only,
)
from .errors import AccountError, DayError, PropFirmError, RulesError
from .rules import FirmProgram, PhaseRules
from .simulate import (
    CampaignOutcome,
    SimulationResult,
    compare_profit_caps,
    simulate,
    simulate_campaign,
)

__all__ = [
    # errores
    "PropFirmError",
    "RulesError",
    "AccountError",
    "DayError",
    # reglas
    "PhaseRules",
    "FirmProgram",
    # días
    "DayOutcome",
    "day_from_trades",
    "days_from_closes_only",
    "BlockBootstrapSampler",
    # cuenta
    "Account",
    "Status",
    "Breach",
    "DayRecord",
    # simulación
    "CampaignOutcome",
    "SimulationResult",
    "simulate_campaign",
    "simulate",
    "compare_profit_caps",
]
