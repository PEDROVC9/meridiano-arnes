"""Recorrido completo del arnés sobre datos sintéticos.

Ejecutar desde la raíz del repositorio::

    python examples/validar_hipotesis.py

Qué hace, en el orden de la escalera del método:

1. Genera 3 años de barras horarias con una señal **débil** plantada.
2. Mide el solape de etiquetas, para saber si el purgado cambia algo.
3. Parte con :class:`PurgedKFold` y comprueba que no hay fuga.
4. Convierte las predicciones fuera de muestra en operaciones con coste.
5. Corre la permutación por bloques y la PBO.
6. Lee el registro de intentos y evalúa las seis puertas.

El resultado esperado es **RECHAZADA**, y eso es lo interesante: la señal
plantada es del orden de la fricción, que es el caso realista. Un arnés que
aprueba una señal así no serviría para nada.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.validation import (  # noqa: E402
    CombinatorialPurgedCV,
    Fold,
    Friction,
    PurgedKFold,
    Trade,
    TrialRegistry,
    assert_no_temporal_leakage,
    block_permutation_test,
    bootstrap_noise_floor,
    effective_n_trials,
    evaluate_gates,
    overlap_fraction,
    probability_of_backtest_overfitting,
)
from core.validation.trials import Trial  # noqa: E402

RNG = np.random.default_rng(20261019)

# Tres años naturales completos de barras horarias. Hacen falta al menos dos
# años para que la puerta 4 (estabilidad en cada año natural) se pueda evaluar.
N_BARRAS = 3 * 365 * 24
SPAN = 4  # la etiqueta abarca 4 barras: hay solape, y por eso hace falta purgar
FRICCION_PUNTOS = 0.02  # fricción por operación completa, en unidades de retorno


def generar_datos() -> tuple[pd.Series, pd.Series, pd.Series]:
    """Barras horarias, una señal con algo de información y el retorno futuro."""
    idx = pd.date_range("2023-01-01 00:00", periods=N_BARRAS, freq="h")
    ruido = RNG.normal(0.0, 0.10, size=N_BARRAS)
    senal = RNG.normal(0.0, 1.0, size=N_BARRAS)

    # Retorno de las próximas SPAN barras: algo de señal y mucho ruido.
    futuro = 0.012 * senal + ruido

    label_end = pd.Series(idx[np.minimum(np.arange(N_BARRAS) + SPAN, N_BARRAS - 1)], index=idx)
    return pd.Series(senal, index=idx), pd.Series(futuro, index=idx), label_end


def operaciones_del_pliegue(
    nombre: str, senal: pd.Series, futuro: pd.Series, test_idx: np.ndarray, umbral: float
) -> Fold:
    """Convierte las barras fuera de muestra con señal fuerte en operaciones."""
    trades: list[Trade] = []
    for pos in test_idx:
        s = senal.iloc[pos]
        if abs(s) < umbral:
            continue
        direccion = np.sign(s)
        bruto = float(direccion * futuro.iloc[pos])
        entrada = senal.index[pos]
        salida = senal.index[min(pos + SPAN, len(senal) - 1)]
        trades.append(
            Trade(
                entry=entrada,
                exit=salida,
                gross_return=bruto,
                cost=FRICCION_PUNTOS,
                trade_id=f"{nombre}:{pos}",
            )
        )
    return Fold(nombre, tuple(trades))


def main() -> int:
    senal, futuro, label_end = generar_datos()

    print("=" * 72)
    print("1. DIAGNÓSTICO DE SOLAPE")
    print("=" * 72)
    solape = overlap_fraction(label_end)
    print(f"  fracción media de solape entre etiquetas : {solape:.2f}")
    print(
        "  -> por encima de 1 el purgado es imprescindible; cualquier k-fold\n"
        "     normal sobre estos datos filtraría el futuro."
    )

    print()
    print("=" * 72)
    print("2. WALK-FORWARD PURGADO CON EMBARGO")
    print("=" * 72)
    cv = PurgedKFold(n_splits=6, embargo=0.01)
    folds: list[Fold] = []
    umbral = 1.5
    for i, split in enumerate(cv.split(label_end), 1):
        assert_no_temporal_leakage(split, label_end)
        fold = operaciones_del_pliegue(f"p{i}", senal, futuro, split.test, umbral)
        folds.append(fold)
        print(
            f"  pliegue {i}: entrenamiento={split.train.size:5d}  "
            f"prueba={split.test.size:4d}  operaciones={fold.n_trades:4d}  "
            f"neto={fold.net_total:+.3f}"
        )
    print("  -> sin fuga temporal en ningún pliegue")

    print()
    print("=" * 72)
    print("3. SUELO DE RUIDO")
    print("=" * 72)
    todos = np.concatenate([f.net_returns for f in folds])
    suelo = bootstrap_noise_floor(todos, n_bootstrap=10_000, seed=1)
    print("  " + str(suelo).replace("\n", "\n  "))
    print(
        "  -> dos configuraciones que difieran menos que el suelo absoluto no se\n"
        "     distinguen, salvo que la comparación sea pareada."
    )

    print()
    print("=" * 72)
    print("4. PERMUTACIÓN POR BLOQUES")
    print("=" * 72)
    posiciones = np.where(np.abs(senal.values) >= umbral, np.sign(senal.values), 0.0)
    perm = block_permutation_test(
        posiciones,
        futuro.values - FRICCION_PUNTOS * np.abs(posiciones),
        n_permutations=2_000,
        seed=11,
    )
    print("  " + str(perm).replace("\n", "\n  "))

    print()
    print("=" * 72)
    print("5. PBO SOBRE LA REJILLA DE UMBRALES")
    print("=" * 72)
    umbrales = np.arange(0.8, 2.6, 0.1)
    matriz = np.column_stack(
        [
            np.where(np.abs(senal.values) >= u, np.sign(senal.values) * futuro.values, 0.0)
            - FRICCION_PUNTOS * (np.abs(senal.values) >= u)
            for u in umbrales
        ]
    )
    pbo = probability_of_backtest_overfitting(matriz, n_blocks=10)
    print("  " + str(pbo).replace("\n", "\n  "))
    print(f"  configuraciones de la rejilla            : {len(umbrales)}")

    # Sharpe por observación de cada configuración, EN EL ORDEN en que se
    # recorrió la rejilla. Es la secuencia que necesita el estimador de
    # intentos efectivos, y aquí la tenemos gratis porque la rejilla ya está
    # calculada para la PBO.
    sharpes_rejilla = []
    for columna in matriz.T:
        sd = columna.std(ddof=0)
        sharpes_rejilla.append(float(columna.mean() / sd) if sd > 0 else 0.0)
    n_efectivos = effective_n_trials(np.asarray(sharpes_rejilla))
    print(f"  intentos efectivos de esa rejilla        : {n_efectivos}")
    print(
        "  -> vecinos de una rejilla no son experimentos independientes.\n"
        "     Contar los 18 como tales sobre-deflacta las puertas 1 y 6."
    )

    print()
    print("=" * 72)
    print("6. CPCV: CUÁNTOS CAMINOS DARÍA")
    print("=" * 72)
    cpcv = CombinatorialPurgedCV(n_groups=8, n_test_groups=2, embargo=0.01)
    print(f"  pliegues                                 : {cpcv.get_n_splits()}")
    print(f"  caminos fuera de muestra completos       : {cpcv.n_paths}")
    print(
        "  -> frente a UN camino del walk-forward. De esa distribución sale una\n"
        "     idea honesta de la dispersión del resultado."
    )

    print()
    print("=" * 72)
    print("7. LAS SEIS PUERTAS")
    print("=" * 72)
    friccion = Friction(
        value=FRICCION_PUNTOS,
        measured_on="2026-11-01",
        method="sintético: fricción declarada del ejemplo",
    )
    registro = TrialRegistry(
        [
            Trial(
                fecha="2026-11-01",
                id="H-DEMO",
                razon_economica="ejemplo sintético del arnés",
                via="A",
                instrumento="sintético",
                periodo="2023-2025",
                parametros=f"umbral={umbrales[0]:.1f}..{umbrales[-1]:.1f}",
                variantes=len(umbrales),
                sharpe_media=None,
                sharpe_var=None,
                sharpe_max=max(sharpes_rejilla),
                escalon="2",
                resultado="ver informe",
                decision="pendiente",
                linea=0,
                # La secuencia manda sobre los valores declarados, y permite
                # estimar los intentos efectivos.
                sharpes=tuple(sharpes_rejilla),
            )
        ]
    )
    print("  " + registro.summary().replace("\n", "\n  "))
    print()

    veredicto = evaluate_gates(folds, friccion, registro, permutation=perm)
    print(veredicto.report())

    print()
    print("=" * 72)
    print(
        "Lectura: la señal plantada es del orden de la fricción, que es el caso\n"
        "realista. Un arnés que aprobara esto no serviría para nada."
    )
    print("=" * 72)
    return 0 if veredicto.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
