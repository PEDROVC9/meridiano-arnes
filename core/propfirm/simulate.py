"""Monte Carlo de campañas completas y valor esperado de la evaluación.

Qué es una campaña
------------------
Todo el ciclo, no una cuenta: comprar la evaluación, superarla o incumplirla,
reiniciar si quedan reintentos, llegar a la fase financiada, cobrar lo que se
pueda, y volver a empezar si la cuenta financiada incumple. La campaña termina
al agotar el horizonte o los reintentos.

Simular sólo "una evaluación" responde a la pregunta equivocada. La pregunta es
cuánto dinero sale de todo el ciclo, descontadas **todas** las cuotas, y con qué
dispersión.

La cifra que decide
-------------------
.. code::

    valor_esperado = media( cobrado * reparto - cuotas )

Si sale negativo, no hay versión de esto que funcione en esa firma, por bueno
que sea el Sharpe de la estrategia. Y como es una media sobre caminos, viene con
su error típico: sin él no se sabe si la cifra es un resultado o es ruido del
propio Monte Carlo.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .account import Account, Status
from .day import BlockBootstrapSampler, DayOutcome
from .errors import RulesError
from .rules import FirmProgram


@dataclass(frozen=True)
class CampaignOutcome:
    """Resultado de una campaña completa."""

    passed_evaluation: bool
    attempts: int
    days_used: int
    days_to_pass: int | None
    days_to_first_payout: int | None
    n_payouts: int
    withdrawn_gross: float
    paid_net: float
    fees_paid: float
    profit: float
    end_reason: str
    breaches: tuple[str, ...]


def simulate_campaign(
    program: FirmProgram,
    days: list[DayOutcome],
    *,
    max_resets: int = 2,
    daily_profit_cap: float | None = None,
) -> CampaignOutcome:
    """Simula una campaña sobre una secuencia **ya muestreada** de días.

    Separar el muestreo de la simulación hace que la campaña sea determinista y
    por tanto comprobable con casos escritos a mano.

    Parameters
    ----------
    days:
        Días disponibles. Su longitud es el horizonte de la campaña.
    max_resets:
        Reintentos permitidos después del primer intento. ``0`` significa un
        único intento.
    daily_profit_cap:
        Tope de beneficio diario del bot, para cumplir la consistencia.
    """
    if max_resets < 0:
        raise RulesError(f"max_resets no puede ser negativo, llegó {max_resets}")
    if not days:
        raise RulesError("la campaña necesita al menos un día")

    horizonte = len(days)
    cursor = 0
    intentos = 0
    cuotas = 0.0
    cobros = 0
    retirado = 0.0
    dias_hasta_superar: int | None = None
    dias_hasta_primer_cobro: int | None = None
    incumplimientos: list[str] = []
    supero_alguna_vez = False
    motivo_fin = "horizonte"

    while cursor < horizonte:
        intentos += 1
        cuotas += program.evaluation_fee if intentos == 1 else program.retry_fee

        evaluacion = Account(program.evaluation, daily_profit_cap=daily_profit_cap)
        while cursor < horizonte and evaluacion.is_active:
            evaluacion.process_day(days[cursor])
            cursor += 1

        if evaluacion.status is Status.INCUMPLIDA:
            assert evaluacion.breach_reason is not None
            incumplimientos.append(f"evaluacion:{evaluacion.breach_reason.value}")
            if intentos > max_resets:
                motivo_fin = "reintentos_agotados"
                break
            continue

        if evaluacion.status is not Status.SUPERADA:
            motivo_fin = "horizonte_en_evaluacion"
            break

        supero_alguna_vez = True
        if dias_hasta_superar is None:
            dias_hasta_superar = cursor

        inicio_financiada = cursor
        financiada = Account(program.funded, daily_profit_cap=daily_profit_cap)
        while cursor < horizonte and financiada.is_active:
            financiada.process_day(days[cursor])
            cursor += 1

        cobros += financiada.payouts
        retirado += financiada.withdrawn_gross
        if dias_hasta_primer_cobro is None and financiada.day_of_first_payout is not None:
            dias_hasta_primer_cobro = inicio_financiada + financiada.day_of_first_payout

        if financiada.status is Status.INCUMPLIDA:
            assert financiada.breach_reason is not None
            incumplimientos.append(f"financiada:{financiada.breach_reason.value}")
            if intentos > max_resets:
                motivo_fin = "reintentos_agotados"
                break
            continue

        motivo_fin = "horizonte_en_financiada"
        break

    meses_iniciados = math.ceil(cursor / program.days_per_month) if cursor else 0
    cuotas += program.monthly_fee * meses_iniciados

    cobrado_neto = retirado * program.payout_split

    return CampaignOutcome(
        passed_evaluation=supero_alguna_vez,
        attempts=intentos,
        days_used=cursor,
        days_to_pass=dias_hasta_superar,
        days_to_first_payout=dias_hasta_primer_cobro,
        n_payouts=cobros,
        withdrawn_gross=retirado,
        paid_net=cobrado_neto,
        fees_paid=cuotas,
        profit=cobrado_neto - cuotas,
        end_reason=motivo_fin,
        breaches=tuple(incumplimientos),
    )


def _percentiles(values: list[int] | list[float]) -> dict[str, float] | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=float)
    return {
        "p10": float(np.percentile(arr, 10)),
        "p25": float(np.percentile(arr, 25)),
        "mediana": float(np.percentile(arr, 50)),
        "p75": float(np.percentile(arr, 75)),
        "p90": float(np.percentile(arr, 90)),
        "media": float(arr.mean()),
    }


@dataclass(frozen=True)
class SimulationResult:
    """Agregado del Monte Carlo."""

    program_name: str
    n_paths: int
    horizon_days: int
    max_resets: int
    daily_profit_cap: float | None

    p_pass_evaluation: float
    p_sin_ningun_cobro: float
    p_incumple_antes_del_primer_cobro: float
    p_campana_en_verde: float

    expected_value: float
    ev_stderr: float
    profit_percentiles: dict[str, float]

    days_to_pass: dict[str, float] | None
    days_to_first_payout: dict[str, float] | None
    payouts_per_month: dict[str, float]
    withdrawn_gross: dict[str, float]
    fees_paid: dict[str, float]
    attempts: dict[str, float]

    breach_reasons: dict[str, int]
    end_reasons: dict[str, int]

    outcomes: tuple[CampaignOutcome, ...] = field(repr=False, default=())

    @property
    def ev_ci95(self) -> tuple[float, float]:
        """Intervalo de confianza aproximado al 95 % del valor esperado."""
        margen = 1.96 * self.ev_stderr
        return (self.expected_value - margen, self.expected_value + margen)

    @property
    def verdict(self) -> str:
        """Lectura del valor esperado, teniendo en cuenta su error típico."""
        bajo, alto = self.ev_ci95
        if bajo > 0.0:
            return "VALOR ESPERADO POSITIVO, distinguible de cero"
        if alto < 0.0:
            return "VALOR ESPERADO NEGATIVO, distinguible de cero"
        return (
            f"VALOR ESPERADO NO DISTINGUIBLE DE CERO con {self.n_paths} caminos "
            f"(el intervalo cruza el cero)"
        )

    def report(self) -> str:
        """Informe legible, para archivar junto al resultado del backtest."""
        lineas = [
            f"SIMULACIÓN DEL REGLAMENTO: {self.program_name}",
            "=" * 72,
            f"  caminos                     : {self.n_paths}",
            f"  horizonte                   : {self.horizon_days} días de mercado",
            f"  reintentos permitidos       : {self.max_resets}",
            f"  tope de beneficio diario    : "
            + ("sin tope" if self.daily_profit_cap is None else f"{self.daily_profit_cap:,.0f}"),
            "",
            "SUPERVIVENCIA",
            f"  P(superar la evaluación)    : {self.p_pass_evaluation:.1%}",
            f"  P(ningún cobro)             : {self.p_sin_ningun_cobro:.1%}",
            f"  P(incumplir antes del 1er cobro | superó) : "
            f"{self.p_incumple_antes_del_primer_cobro:.1%}",
            f"  P(campaña en verde)         : {self.p_campana_en_verde:.1%}",
            "",
            "TIEMPOS (días de mercado)",
        ]
        if self.days_to_pass:
            d = self.days_to_pass
            lineas.append(
                f"  hasta superar               : mediana {d['mediana']:.0f}  "
                f"[p10 {d['p10']:.0f} - p90 {d['p90']:.0f}]"
            )
        else:
            lineas.append("  hasta superar               : ninguna campaña lo logró")
        if self.days_to_first_payout:
            d = self.days_to_first_payout
            lineas.append(
                f"  hasta el primer cobro       : mediana {d['mediana']:.0f}  "
                f"[p10 {d['p10']:.0f} - p90 {d['p90']:.0f}]"
            )
        else:
            lineas.append("  hasta el primer cobro       : ninguna campaña cobró")

        lineas += [
            "",
            "FLUJO",
            f"  cobros por mes              : mediana {self.payouts_per_month['mediana']:.2f}"
            f"  media {self.payouts_per_month['media']:.2f}",
            f"  retirado bruto              : mediana {self.withdrawn_gross['mediana']:,.0f}"
            f"  media {self.withdrawn_gross['media']:,.0f}",
            f"  cuotas pagadas              : media {self.fees_paid['media']:,.2f}",
            f"  intentos                    : media {self.attempts['media']:.2f}",
            "",
            "VALOR ESPERADO DE LA CAMPAÑA",
            f"  media                       : {self.expected_value:,.2f}",
            f"  error típico                : {self.ev_stderr:,.2f}",
            f"  IC 95 %                     : [{self.ev_ci95[0]:,.2f}, {self.ev_ci95[1]:,.2f}]",
            f"  percentiles                 : p10 {self.profit_percentiles['p10']:,.0f}"
            f"  mediana {self.profit_percentiles['mediana']:,.0f}"
            f"  p90 {self.profit_percentiles['p90']:,.0f}",
            "",
            f"  -> {self.verdict}",
        ]

        if self.breach_reasons:
            lineas += ["", "MOTIVOS DE INCUMPLIMIENTO (todos los intentos)"]
            total = sum(self.breach_reasons.values())
            for motivo, cuenta in sorted(
                self.breach_reasons.items(), key=lambda kv: -kv[1]
            ):
                lineas.append(f"  {motivo:<42} {cuenta:>6} ({cuenta / total:.1%})")

        lineas += ["", "FIN DE CAMPAÑA"]
        for motivo, cuenta in sorted(self.end_reasons.items(), key=lambda kv: -kv[1]):
            lineas.append(f"  {motivo:<42} {cuenta:>6} ({cuenta / self.n_paths:.1%})")

        if self.expected_value <= 0.0:
            lineas += [
                "",
                "No hay versión de esto que funcione en esta firma con esta "
                "estrategia:",
                "el valor esperado de la campaña no es positivo, y eso no lo "
                "arregla un Sharpe mejor",
                "sin cambiar las reglas o la estrategia.",
            ]
        return "\n".join(lineas)


def simulate(
    program: FirmProgram,
    sampler: BlockBootstrapSampler,
    *,
    n_paths: int = 5_000,
    horizon_days: int = 180,
    max_resets: int = 2,
    daily_profit_cap: float | None = None,
    keep_outcomes: bool = False,
) -> SimulationResult:
    """Monte Carlo de campañas.

    Parameters
    ----------
    n_paths:
        Campañas simuladas. El coste es lineal en ``n_paths * horizon_days`` y
        la máquina de estados es pura Python, así que 5.000 caminos de 180 días
        son unos 900.000 pasos. Si el error típico del valor esperado sale
        grande respecto a la media, **el problema es el número de caminos**, no
        el resultado: súbelo.
    horizon_days:
        Días de mercado de la campaña. 180 son unos nueve meses.
    daily_profit_cap:
        Tope de beneficio diario. Comparar la simulación con y sin tope es la
        forma de medir lo que cuesta, o lo que da, cumplir la consistencia.

    Returns
    -------
    SimulationResult
        Con ``report()`` para archivarlo junto al backtest que lo originó.
    """
    if n_paths < 2:
        raise RulesError(f"n_paths debe ser >= 2, llegó {n_paths}")
    if horizon_days < 1:
        raise RulesError(f"horizon_days debe ser >= 1, llegó {horizon_days}")

    resultados: list[CampaignOutcome] = []
    for _ in range(n_paths):
        dias = sampler.sample(horizon_days)
        resultados.append(
            simulate_campaign(
                program, dias, max_resets=max_resets, daily_profit_cap=daily_profit_cap
            )
        )

    beneficios = np.array([r.profit for r in resultados], dtype=float)
    superaron = np.array([r.passed_evaluation for r in resultados], dtype=bool)
    cobros = np.array([r.n_payouts for r in resultados], dtype=float)
    dias_usados = np.array([max(r.days_used, 1) for r in resultados], dtype=float)

    sin_cobro = cobros == 0
    n_superaron = int(superaron.sum())
    p_incumple_antes = (
        float((sin_cobro & superaron).sum() / n_superaron) if n_superaron else 0.0
    )

    motivos: Counter[str] = Counter()
    for r in resultados:
        motivos.update(r.breaches)
    finales: Counter[str] = Counter(r.end_reason for r in resultados)

    por_mes = cobros / (dias_usados / program.days_per_month)

    return SimulationResult(
        program_name=program.name,
        n_paths=n_paths,
        horizon_days=horizon_days,
        max_resets=max_resets,
        daily_profit_cap=daily_profit_cap,
        p_pass_evaluation=float(superaron.mean()),
        p_sin_ningun_cobro=float(sin_cobro.mean()),
        p_incumple_antes_del_primer_cobro=p_incumple_antes,
        p_campana_en_verde=float((beneficios > 0.0).mean()),
        expected_value=float(beneficios.mean()),
        ev_stderr=float(beneficios.std(ddof=1) / math.sqrt(n_paths)),
        profit_percentiles=_percentiles(list(beneficios)) or {},
        days_to_pass=_percentiles(
            [r.days_to_pass for r in resultados if r.days_to_pass is not None]
        ),
        days_to_first_payout=_percentiles(
            [
                r.days_to_first_payout
                for r in resultados
                if r.days_to_first_payout is not None
            ]
        ),
        payouts_per_month=_percentiles(list(por_mes)) or {},
        withdrawn_gross=_percentiles([r.withdrawn_gross for r in resultados]) or {},
        fees_paid=_percentiles([r.fees_paid for r in resultados]) or {},
        attempts=_percentiles([r.attempts for r in resultados]) or {},
        breach_reasons=dict(motivos),
        end_reasons=dict(finales),
        outcomes=tuple(resultados) if keep_outcomes else (),
    )


def compare_profit_caps(
    program: FirmProgram,
    sampler: BlockBootstrapSampler,
    caps: list[float | None],
    *,
    n_paths: int = 5_000,
    horizon_days: int = 180,
    max_resets: int = 2,
) -> str:
    """Compara varios topes de beneficio diario y devuelve una tabla.

    Es la respuesta cuantitativa a la pregunta contraintuitiva del proyecto:
    **¿cuánto cuesta, o cuánto da, dejar de ganar?** Con regla de consistencia,
    un tope diario reduce el beneficio bruto y aumenta la elegibilidad para
    cobrar; cuál de los dos efectos gana no se puede razonar de cabeza.
    """
    filas = [
        f"{'tope diario':>14} {'P(cobrar)':>11} {'cobros/mes':>11} "
        f"{'valor esperado':>16} {'IC 95 %':>26}",
        "-" * 82,
    ]
    for cap in caps:
        resultado = simulate(
            program,
            sampler,
            n_paths=n_paths,
            horizon_days=horizon_days,
            max_resets=max_resets,
            daily_profit_cap=cap,
        )
        bajo, alto = resultado.ev_ci95
        etiqueta = "sin tope" if cap is None else f"{cap:,.0f}"
        filas.append(
            f"{etiqueta:>14} "
            f"{1.0 - resultado.p_sin_ningun_cobro:>10.1%} "
            f"{resultado.payouts_per_month['media']:>11.2f} "
            f"{resultado.expected_value:>16,.2f} "
            f"{'[' + format(bajo, ',.0f') + ', ' + format(alto, ',.0f') + ']':>26}"
        )
    return "\n".join(filas)
