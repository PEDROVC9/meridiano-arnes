"""Parámetros del reglamento de una firma de fondeo.

Los valores se rellenan desde el **reglamento descargado de la firma**, no desde
un comparador ni de memoria. Mientras falte un dato, se deja en ``None`` y el
simulador se niega a usarlo: ver :mod:`core.propfirm.errors`.

Estos datos se recogen del reglamento publicado de cada firma, y la
política de automatización se obtiene por escrito con los tickets de
confirmación por escrito de la propia firma.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .errors import RulesError

TrailingMode = Literal["intraday", "eod"]
IntradayOrder = Literal["worst", "best"]
ConsistencyWindow = Literal["phase", "since_last_payout"]


@dataclass(frozen=True)
class PhaseRules:
    """Reglas de **una** fase: evaluación o cuenta financiada.

    Casi todas las firmas aplican reglas distintas en cada fase, así que se
    modelan por separado y se combinan en :class:`FirmProgram`.

    Parameters
    ----------
    account_size:
        Saldo inicial de la cuenta simulada.
    profit_target:
        Objetivo para superar la fase. ``None`` en la fase financiada, que no se
        supera: se cobra.
    trailing_drawdown:
        Distancia entre el máximo alcanzado y el suelo que termina la fase.
    trailing_mode:
        ``"intraday"`` si el suelo persigue el máximo de capital **no
        realizado**; ``"eod"`` si sólo sube con el saldo al cierre. Es el
        parámetro que más determina si una estrategia es viable, y el que más
        se cita mal en los comparadores.
    floor_freeze_level:
        Nivel absoluto en el que el suelo **deja de subir**. Lo habitual es
        ``account_size``: una vez que la cuenta está asegurada en el punto de
        partida, el suelo no sigue persiguiendo. ``None`` para que persiga
        siempre, que es el caso más duro.
    daily_loss_limit:
        Pérdida máxima medida desde el saldo de apertura del día.
    min_trading_days:
        Días con operaciones exigidos para superar la fase o para poder cobrar.
    min_day_profit_to_count:
        Beneficio mínimo para que un día cuente como día válido. Varias firmas
        exigen "días ganadores" de al menos cierto importe.
    consistency_pct:
        Fracción máxima del beneficio total que puede venir de un solo día.
        ``None`` si la fase no tiene regla de consistencia.
    consistency_window:
        Si la consistencia se mide sobre toda la fase o sólo desde el último
        cobro.
    payout_min_profit, payout_cap_per_request, payout_cadence_days,
    payout_min_days_in_phase, payout_retain_buffer:
        Condiciones de retiro. Sólo tienen sentido en la fase financiada.
    intraday_order:
        Qué se supone sobre el orden de los extremos dentro del día. Con
        ``"worst"`` se asume que el máximo ocurrió **antes** del mínimo, de modo
        que el suelo ya había subido cuando llegó la caída: da una **cota
        superior** de la probabilidad de incumplir. Con ``"best"``, la inversa.
        La plataforma de la firma conoce el camino real; nosotros no, así que el
        valor por defecto es el conservador.
    eod_breach_on_intraday_low:
        Si con trailing al cierre el mínimo intradía también puede tocar el
        suelo. En la mayoría de las firmas sí: el suelo no sube durante el día,
        pero sigue estando ahí.
    """

    account_size: float
    trailing_drawdown: float
    trailing_mode: TrailingMode
    profit_target: float | None = None
    floor_freeze_level: float | None = None
    daily_loss_limit: float | None = None
    min_trading_days: int = 0
    min_day_profit_to_count: float = 0.0
    consistency_pct: float | None = None
    consistency_window: ConsistencyWindow = "phase"
    payout_min_profit: float = 0.0
    payout_cap_per_request: float | None = None
    payout_cadence_days: int = 14
    payout_min_days_in_phase: int = 0
    payout_retain_buffer: float = 0.0
    intraday_order: IntradayOrder = "worst"
    eod_breach_on_intraday_low: bool = True

    def __post_init__(self) -> None:
        if self.account_size <= 0:
            raise RulesError(f"account_size debe ser positivo, llegó {self.account_size}")
        if self.trailing_drawdown <= 0:
            raise RulesError(
                f"trailing_drawdown debe ser positivo, llegó {self.trailing_drawdown}. "
                f"Si la firma no tiene trailing, usa un valor enorme y documéntalo; "
                f"no pongas cero."
            )
        if self.trailing_mode not in ("intraday", "eod"):
            raise RulesError(
                f"trailing_mode debe ser 'intraday' o 'eod', llegó "
                f"{self.trailing_mode!r}. Este dato se confirma con la firma por "
                f"escrito: las fuentes secundarias lo contradicen."
            )
        if self.intraday_order not in ("worst", "best"):
            raise RulesError(f"intraday_order no válido: {self.intraday_order!r}")
        if self.consistency_window not in ("phase", "since_last_payout"):
            raise RulesError(f"consistency_window no válido: {self.consistency_window!r}")
        if self.profit_target is not None and self.profit_target <= 0:
            raise RulesError(f"profit_target debe ser positivo, llegó {self.profit_target}")
        if self.daily_loss_limit is not None and self.daily_loss_limit <= 0:
            raise RulesError(
                f"daily_loss_limit debe ser positivo, llegó {self.daily_loss_limit}"
            )
        if self.consistency_pct is not None and not 0.0 < self.consistency_pct <= 1.0:
            raise RulesError(
                f"consistency_pct debe estar en (0,1], llegó {self.consistency_pct}"
            )
        if self.min_trading_days < 0:
            raise RulesError(f"min_trading_days no puede ser negativo")
        if self.payout_cadence_days < 0:
            raise RulesError("payout_cadence_days no puede ser negativo")
        if self.payout_cap_per_request is not None and self.payout_cap_per_request <= 0:
            raise RulesError(
                f"payout_cap_per_request debe ser positivo o None, llegó "
                f"{self.payout_cap_per_request}"
            )
        if self.payout_retain_buffer < 0:
            raise RulesError("payout_retain_buffer no puede ser negativo")
        if (
            self.floor_freeze_level is not None
            and self.floor_freeze_level < self.account_size - self.trailing_drawdown
        ):
            raise RulesError(
                f"floor_freeze_level ({self.floor_freeze_level}) está por debajo del "
                f"suelo inicial ({self.account_size - self.trailing_drawdown}): "
                f"el suelo nunca podría subir y la fase sería imposible de perder "
                f"por trailing, lo que casi seguro no es lo que dice el reglamento."
            )

    @property
    def initial_floor(self) -> float:
        """Suelo al abrir la fase."""
        return self.account_size - self.trailing_drawdown

    @property
    def target_balance(self) -> float | None:
        """Saldo que hay que alcanzar para superar la fase."""
        if self.profit_target is None:
            return None
        return self.account_size + self.profit_target

    def describe(self) -> str:
        """Resumen legible, para incluirlo en los informes."""
        lineas = [
            f"  tamaño de cuenta            : {self.account_size:,.0f}",
            f"  objetivo                    : "
            + ("—" if self.profit_target is None else f"{self.profit_target:,.0f}"),
            f"  trailing drawdown           : {self.trailing_drawdown:,.0f} "
            f"({'intradía' if self.trailing_mode == 'intraday' else 'al cierre'})",
            f"  suelo inicial               : {self.initial_floor:,.0f}",
            f"  congelación del suelo       : "
            + ("nunca" if self.floor_freeze_level is None else f"{self.floor_freeze_level:,.0f}"),
            f"  límite de pérdida diaria    : "
            + ("—" if self.daily_loss_limit is None else f"{self.daily_loss_limit:,.0f}"),
            f"  días mínimos                : {self.min_trading_days}"
            + (
                ""
                if self.min_day_profit_to_count <= 0
                else f" (días con >= {self.min_day_profit_to_count:,.0f})"
            ),
            f"  consistencia                : "
            + (
                "—"
                if self.consistency_pct is None
                else f"{self.consistency_pct:.0%} ({self.consistency_window})"
            ),
        ]
        if self.profit_target is None:
            lineas += [
                f"  beneficio mínimo p/ cobrar  : {self.payout_min_profit:,.0f}",
                f"  tope por solicitud          : "
                + (
                    "sin tope"
                    if self.payout_cap_per_request is None
                    else f"{self.payout_cap_per_request:,.0f}"
                ),
                f"  cadencia de cobro           : {self.payout_cadence_days} días",
                f"  colchón a mantener          : {self.payout_retain_buffer:,.0f}",
            ]
        lineas.append(
            f"  orden intradía supuesto     : {self.intraday_order} "
            f"({'cota superior' if self.intraday_order == 'worst' else 'cota inferior'} "
            f"de P(incumplir))"
        )
        return "\n".join(lineas)


@dataclass(frozen=True)
class FirmProgram:
    """Programa completo: evaluación, fase financiada y costes.

    Parameters
    ----------
    payout_split:
        Fracción del beneficio retirado que llega al trader.
    evaluation_fee:
        Coste del primer intento.
    reset_fee:
        Coste de cada intento posterior. ``None`` usa ``evaluation_fee``.
    monthly_fee:
        Suscripción mensual, prorrateada por ``days_per_month`` días de mercado.
    rules_source:
        De dónde salen estos números. **Obligatorio**: un reglamento sin
        procedencia no es un reglamento, y en tres meses no sabrás si lo
        confirmaste o lo supusiste.
    """

    name: str
    evaluation: PhaseRules
    funded: PhaseRules
    rules_source: str
    payout_split: float = 0.9
    evaluation_fee: float = 0.0
    reset_fee: float | None = None
    monthly_fee: float = 0.0
    days_per_month: int = 21

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise RulesError("el programa necesita un nombre")
        if not self.rules_source.strip():
            raise RulesError(
                "falta rules_source: de dónde salen estos números y con qué fecha. "
                "Un reglamento sin procedencia no se puede auditar ni revisar "
                "cuando la firma lo cambie."
            )
        if self.evaluation.profit_target is None:
            raise RulesError(
                "la fase de evaluación necesita profit_target; sin objetivo no hay "
                "nada que superar"
            )
        if self.funded.profit_target is not None:
            raise RulesError(
                "la fase financiada no debe tener profit_target: no se supera, se "
                "cobra. Sus condiciones van en los parámetros payout_*"
            )
        if not 0.0 < self.payout_split <= 1.0:
            raise RulesError(f"payout_split debe estar en (0,1], llegó {self.payout_split}")
        if self.evaluation_fee < 0 or self.monthly_fee < 0:
            raise RulesError("las cuotas no pueden ser negativas")
        if self.reset_fee is not None and self.reset_fee < 0:
            raise RulesError("reset_fee no puede ser negativa")
        if self.days_per_month <= 0:
            raise RulesError("days_per_month debe ser positivo")

    @property
    def retry_fee(self) -> float:
        """Coste de un intento posterior al primero."""
        return self.evaluation_fee if self.reset_fee is None else self.reset_fee

    def describe(self) -> str:
        return "\n".join(
            [
                f"PROGRAMA: {self.name}",
                f"  fuente de las reglas        : {self.rules_source}",
                f"  reparto de beneficios       : {self.payout_split:.0%}",
                f"  cuota de evaluación         : {self.evaluation_fee:,.2f}",
                f"  cuota de reintento          : {self.retry_fee:,.2f}",
                f"  suscripción mensual         : {self.monthly_fee:,.2f}",
                "",
                "FASE DE EVALUACIÓN",
                self.evaluation.describe(),
                "",
                "FASE FINANCIADA",
                self.funded.describe(),
            ]
        )
