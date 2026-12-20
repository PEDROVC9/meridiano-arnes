"""Simulación del reglamento: lo que cuesta cada regla, en números.

Ejecutar desde la raíz del repositorio::

    python examples/evaluar_firma.py

AVISO SOBRE LOS NÚMEROS
-----------------------
Los parámetros del reglamento que usa este ejemplo son **ilustrativos**, no
investigados. Los reales se recogen del reglamento de cada firma con
el reglamento publicado de cada firma y se confirman por escrito con la propia
firma. Simular con parámetros supuestos da una probabilidad de
incumplimiento con aspecto de válida y sin ninguna relación con la cuenta real.

Qué demuestra
-------------
1. Que el **modo del trailing drawdown** cambia el resultado más que la propia
   estrategia: la misma serie de días, con trailing intradía o al cierre, da
   probabilidades de supervivencia muy distintas.
2. Que simular **sólo los cierres** infravalora la probabilidad de incumplir.
3. Que con regla de consistencia, **dejar de ganar** puede salir a cuenta, y
   que cuál de los dos efectos gana no se razona de cabeza.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.propfirm import (  # noqa: E402
    BlockBootstrapSampler,
    DayOutcome,
    FirmProgram,
    PhaseRules,
    compare_profit_caps,
    days_from_closes_only,
    simulate,
)

N_DIAS_HISTORICOS = 250
MU_DIARIO = 120.0
SIGMA_DIARIO = 450.0
# Caminos deliberadamente modestos para que el ejemplo tarde segundos y no
# minutos: la máquina de estados es pura Python y el coste es lineal en
# caminos x días. Con estos valores el error típico del valor esperado sale
# visible en el informe, que es justo la señal de "sube los caminos" cuando se
# haga en serio.
N_CAMINOS = 800
N_CAMINOS_TABLA = 500
HORIZONTE = 180


def generar_dias(seed: int = 20261019) -> list[DayOutcome]:
    """Días con excursión intradía, que es lo que el trailing intradía necesita.

    El recorrido adverso se modela aparte del cierre: un día puede acabar en
    verde habiendo pasado por un punto muy malo, y es ahí donde salta el suelo.
    """
    rng = np.random.default_rng(seed)
    dias: list[DayOutcome] = []
    for _ in range(N_DIAS_HISTORICOS):
        net = float(rng.normal(MU_DIARIO, SIGMA_DIARIO))
        extra_abajo = abs(float(rng.normal(0.0, SIGMA_DIARIO * 0.6)))
        extra_arriba = abs(float(rng.normal(0.0, SIGMA_DIARIO * 0.6)))
        dias.append(
            DayOutcome(
                net=net,
                high=max(0.0, net) + extra_arriba,
                low=min(0.0, net) - extra_abajo,
                n_trades=int(rng.integers(1, 5)),
            )
        )
    return dias


def fase_evaluacion(modo: str, consistencia: float | None = None) -> PhaseRules:
    return PhaseRules(
        account_size=50_000,
        profit_target=3_000,
        trailing_drawdown=2_000,
        trailing_mode=modo,  # type: ignore[arg-type]
        floor_freeze_level=50_000,
        daily_loss_limit=1_000,
        min_trading_days=5,
        consistency_pct=consistencia,
    )


def fase_financiada(modo: str, consistencia: float | None = None) -> PhaseRules:
    return PhaseRules(
        account_size=50_000,
        trailing_drawdown=2_000,
        trailing_mode=modo,  # type: ignore[arg-type]
        floor_freeze_level=50_000,
        daily_loss_limit=1_000,
        min_trading_days=5,
        consistency_pct=consistencia,
        payout_min_profit=1_000,
        payout_cap_per_request=1_500,
        payout_cadence_days=14,
        payout_retain_buffer=100,
    )


def programa(nombre: str, modo: str, consistencia: float | None = None) -> FirmProgram:
    return FirmProgram(
        name=nombre,
        evaluation=fase_evaluacion(modo, consistencia),
        funded=fase_financiada(modo, consistencia),
        rules_source="ILUSTRATIVO - no investigado; recoger del reglamento de la firma",
        payout_split=0.9,
        evaluation_fee=150.0,
        reset_fee=100.0,
        monthly_fee=0.0,
    )


def main() -> int:
    dias = generar_dias()

    print("=" * 76)
    print("LA ESTRATEGIA (sintética)")
    print("=" * 76)
    print(BlockBootstrapSampler(dias, block_size=5, seed=1).describe())
    print()
    print("  Nota: los días llevan excursión intradía. Un día puede cerrar en")
    print("  verde habiendo pasado por un punto muy malo, y es ahí donde salta")
    print("  el suelo del trailing intradía.")

    print()
    print("=" * 76)
    print("1. EL MISMO BACKTEST, DOS MODOS DE TRAILING")
    print("=" * 76)
    resultados = {}
    for etiqueta, modo in (("intradía", "intraday"), ("al cierre", "eod")):
        resultado = simulate(
            programa(f"trailing {etiqueta}", modo),
            BlockBootstrapSampler(dias, block_size=5, seed=99),
            n_paths=N_CAMINOS,
            horizon_days=HORIZONTE,
            max_resets=2,
        )
        resultados[etiqueta] = resultado
        print()
        print(resultado.report())

    print()
    print("-" * 76)
    print("COMPARACIÓN")
    print("-" * 76)
    print(f"{'':<30} {'intradía':>18} {'al cierre':>18}")
    filas = [
        ("P(superar la evaluación)", "p_pass_evaluation", "{:.1%}"),
        ("P(ningún cobro)", "p_sin_ningun_cobro", "{:.1%}"),
        ("P(campaña en verde)", "p_campana_en_verde", "{:.1%}"),
        ("valor esperado", "expected_value", "{:,.0f}"),
    ]
    for titulo, campo, formato in filas:
        a = formato.format(getattr(resultados["intradía"], campo))
        b = formato.format(getattr(resultados["al cierre"], campo))
        print(f"{titulo:<30} {a:>18} {b:>18}")
    print()
    print("  Misma estrategia, mismos días, mismas cuotas: sólo cambia un")
    print("  parámetro del reglamento. Pero antes de sacar conclusiones, mira")
    print("  los MOTIVOS DE INCUMPLIMIENTO de los dos informes de arriba: con")
    print("  estos números el que más cuentas mata es el LÍMITE DE PÉRDIDA")
    print("  DIARIA, no el trailing. El parámetro del que todo el mundo habla")
    print("  no tiene por qué ser el que te limita, y eso se lee en la tabla,")
    print("  no se supone.")

    print()
    print("=" * 76)
    print("2. LO QUE CUESTA SIMULAR SÓLO LOS CIERRES")
    print("=" * 76)
    solo_cierres = days_from_closes_only([d.net for d in dias], n_trades_por_dia=2)
    optimista = simulate(
        programa("sólo cierres", "intraday"),
        BlockBootstrapSampler(solo_cierres, block_size=5, seed=99),
        n_paths=N_CAMINOS,
        horizon_days=HORIZONTE,
        max_resets=2,
    )
    con_excursion = resultados["intradía"]
    print(f"{'':<30} {'con excursión':>18} {'sólo cierres':>18}")
    print(
        f"{'P(superar la evaluación)':<30} "
        f"{con_excursion.p_pass_evaluation:>17.1%} {optimista.p_pass_evaluation:>17.1%}"
    )
    print(
        f"{'P(ningún cobro)':<30} "
        f"{con_excursion.p_sin_ningun_cobro:>17.1%} {optimista.p_sin_ningun_cobro:>17.1%}"
    )
    print(
        f"{'valor esperado':<30} "
        f"{con_excursion.expected_value:>18,.0f} {optimista.expected_value:>18,.0f}"
    )
    print()
    print("  La columna de la derecha es la que sale si se simula con la curva")
    print("  de resultados diarios y nada más. Es una COTA SUPERIOR optimista:")
    print("  supone que el capital fue directo al cierre sin pasar por ningún")
    print("  punto peor. Con trailing intradía, la diferencia no es un matiz.")

    print()
    print("=" * 76)
    print("3. CON REGLA DE CONSISTENCIA: ¿CUÁNTO CUESTA DEJAR DE GANAR?")
    print("=" * 76)
    con_consistencia = programa("con consistencia 40 %", "eod", consistencia=0.40)
    print(con_consistencia.describe())
    print()
    print(
        compare_profit_caps(
            con_consistencia,
            BlockBootstrapSampler(dias, block_size=5, seed=7),
            [None, 1_500.0, 1_000.0, 700.0, 500.0],
            n_paths=N_CAMINOS_TABLA,
            horizon_days=HORIZONTE,
            max_resets=2,
        )
    )
    print()
    print("  Un tope diario resta beneficio bruto y suma elegibilidad para")
    print("  cobrar. Cuál de los dos efectos gana depende de la distribución de")
    print("  los días y del porcentaje de consistencia, así que se mide. Esta")
    print("  tabla es la que decide si el bot necesita una regla de parar.")

    print()
    print("=" * 76)
    print("LO QUE HAY QUE LLEVARSE")
    print("=" * 76)
    print("  1. El reglamento pesa más que la estrategia, pero cuál de sus")
    print("     reglas te limita se lee en la tabla de motivos, no se supone.")
    print("  2. Sin excursión intradía, la simulación miente a tu favor.")
    print("  3. El tope de beneficio diario es un parámetro de diseño del bot,")
    print("     no una ocurrencia: se elige con una tabla como la de arriba.")
    print("  4. Los números de este ejemplo son inventados. Los de verdad salen")
    print("     del reglamento publicado de la firma, confirmado por escrito.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
