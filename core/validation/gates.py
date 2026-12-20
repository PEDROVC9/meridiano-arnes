"""Las seis puertas de aceptación.

Cinco son los criterios del estudio de falsificación sistemática sobre MNQ
(Mesfin, 2026, arXiv:2605.04004). Se adoptan porque son públicos, explícitos y
sirvieron a su autor para **rechazar sus propias catorce hipótesis**, que es la
única prueba de que un criterio tiene dientes. La sexta corrige por selección
múltiple y es la que exige llevar el registro de intentos.

=====  ==================================  ==========================================
 Nº    Puerta                              Criterio
=====  ==================================  ==========================================
  1    Significancia neta deflactada       t >= max(2,0, umbral de Šidák para N)
  2    Muestra suficiente                  >= 30 operaciones por pliegue
  3    Supera la fricción                  neto positivo tras la fricción medida
  4    Estabilidad temporal                misma dirección en cada año natural
  5    No es casualidad                    p < 0,001 en permutación por bloques
  6    Deflactada por los intentos         DSR >= 0,95 con el N real
=====  ==================================  ==========================================

Regla de diseño, y es la que más disciplina aporta
--------------------------------------------------
**Una puerta que no se puede evaluar NO pasa.** No se omite, no se deja en
blanco, no se arrastra "para más adelante": aparece en el informe como fallida,
con el motivo. Sin esto, la práctica deriva sola hacia evaluar sólo las puertas
cómodas.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from .errors import (
    FrictionError,
    InsufficientTrialDataError,
    ValidationError,
)
from .metrics import (
    deflate_t_statistic,
    deflated_sharpe_from_returns,
    max_trials_for_backtest,
    minimum_backtest_length,
    t_statistic,
)
from .significance import PermutationResult
from .trials import TrialRegistry

# ---------------------------------------------------------------------------
# Entradas
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Friction:
    """Fricción **medida**, no estimada.

    El arnés exige la fecha de medición y el método porque una fricción
    heredada, supuesta o copiada de un foro invalida las puertas 1, 3 y 6 a la
    vez, y lo hace sin dar ningún síntoma.
    """

    value: float
    measured_on: str
    method: str
    instrument: str = ""

    def __post_init__(self) -> None:
        if self.value <= 0.0:
            raise FrictionError(
                f"la fricción debe ser positiva, llegó {self.value}. Una fricción "
                f"de cero no existe en ningún mercado: si no la has medido, "
                f"mídela antes de validar nada."
            )
        if not self.measured_on.strip():
            raise FrictionError("falta la fecha de medición de la fricción")
        if not self.method.strip():
            raise FrictionError(
                "falta el método de medición de la fricción. 'Lo que suele "
                "costar' no es un método."
            )


@dataclass(frozen=True)
class Trade:
    """Una operación fuera de muestra.

    ``cost`` es el coste real aplicado por el backtest a esta operación. El
    arnés comprueba que no sea menor que la fricción medida: si lo es, el
    backtest está cobrando de menos y su resultado no es un resultado.
    """

    entry: object  # pd.Timestamp o datetime
    exit: object
    gross_return: float
    cost: float
    trade_id: str = ""

    @property
    def net_return(self) -> float:
        return self.gross_return - self.cost

    @property
    def exit_year(self) -> int:
        return int(self.exit.year)


@dataclass(frozen=True)
class Fold:
    """Un pliegue fuera de muestra con sus operaciones."""

    name: str
    trades: tuple[Trade, ...]

    @property
    def net_returns(self) -> np.ndarray:
        return np.array([t.net_return for t in self.trades], dtype=float)

    @property
    def net_total(self) -> float:
        return float(sum(t.net_return for t in self.trades))

    @property
    def n_trades(self) -> int:
        return len(self.trades)


# ---------------------------------------------------------------------------
# Salidas
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GateResult:
    """Resultado de una puerta."""

    number: int
    name: str
    passed: bool
    value: float | None
    threshold: float | None
    detail: str = ""

    @property
    def mark(self) -> str:
        return "PASA" if self.passed else "FALLA"


@dataclass(frozen=True)
class Verdict:
    """Veredicto completo: las seis puertas."""

    gates: tuple[GateResult, ...]

    @property
    def passed(self) -> bool:
        return all(g.passed for g in self.gates)

    @property
    def failed_gates(self) -> tuple[GateResult, ...]:
        return tuple(g for g in self.gates if not g.passed)

    def report(self) -> str:
        """Informe legible, pensado para pegarlo en el registro de intentos."""
        lines = [
            "VEREDICTO: " + ("CANDIDATA A PRODUCCIÓN" if self.passed else "RECHAZADA"),
            "",
            f"{'Nº':<3} {'Puerta':<36} {'':<6} {'valor':>12} {'umbral':>10}",
            "-" * 72,
        ]
        for g in self.gates:
            value = "n/d" if g.value is None else f"{g.value:.6g}"
            threshold = "n/d" if g.threshold is None else f"{g.threshold:.6g}"
            lines.append(
                f"{g.number:<3} {g.name:<36} {g.mark:<6} {value:>12} {threshold:>10}"
            )
        lines.append("-" * 72)
        for g in self.gates:
            if g.detail:
                lines.append(f"[{g.number}] {g.detail}")
        if not self.passed:
            lines.append("")
            lines.append(
                "Ninguna puerta se negocia después. Una hipótesis rechazada se "
                "anota en el registro y se pasa a la siguiente."
            )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Evaluación
# ---------------------------------------------------------------------------


def _trials_for_deflation(
    registry: TrialRegistry, use_effective_n: bool
) -> tuple[int, str]:
    """N con el que deflactar, y el texto que lo explica.

    Siempre se informa de **los dos** números. El efectivo relaja las puertas y
    depende del orden declarado de los intentos, así que esconderlo sería
    esconder justo la palanca que el investigador controla.
    """
    declarado = registry.n_trials
    efectivo = registry.n_effective_trials
    if not use_effective_n:
        return declarado, f"N declarado={declarado} (sin corregir por redundancia)"

    texto = f"N declarado={declarado}, efectivo={efectivo}"
    if declarado > 0 and efectivo / declarado < 0.1:
        texto += (
            f" [REVISAR: el efectivo es el {efectivo / declarado:.1%} del declarado; "
            f"comprueba que la secuencia es el orden REAL de ejecución y que estaba "
            f"comprometida antes de evaluar]"
        )
    sin_secuencia = registry.n_rows - registry.rows_with_sequence
    if sin_secuencia:
        texto += f"; {sin_secuencia} fila(s) sin secuencia cuentan completas"
    return efectivo, texto


def _check_friction_applied(folds: Sequence[Fold], friction: Friction) -> None:
    tolerance = 1e-12
    for fold in folds:
        for trade in fold.trades:
            if trade.cost + tolerance < friction.value:
                raise FrictionError(
                    f"pliegue {fold.name!r}, operación {trade.trade_id or '<sin id>'}: "
                    f"coste aplicado {trade.cost:.6g} por debajo de la fricción "
                    f"medida {friction.value:.6g} ({friction.method}, "
                    f"{friction.measured_on}).\n"
                    f"El backtest está cobrando de menos. Esto no es un resultado "
                    f"peor: es un resultado inválido."
                )


def evaluate_gates(
    folds: Iterable[Fold],
    friction: Friction,
    registry: TrialRegistry,
    *,
    permutation: PermutationResult | None = None,
    t_threshold: float = 2.0,
    t_family_alpha: float = 0.05,
    min_trades_per_fold: int = 30,
    min_trades_per_year: int = 10,
    permutation_alpha: float = 0.001,
    dsr_threshold: float = 0.95,
    allow_extreme_sharpe: bool = False,
    use_effective_n: bool = True,
    anos_backtest: float | None = None,
    minbtl_sharpe_objetivo: float = 1.0,
) -> Verdict:
    """Evalúa las seis puertas sobre los resultados fuera de muestra.

    Parameters
    ----------
    folds:
        Pliegues fuera de muestra. Hacen falta al menos 2: con uno solo no hay
        validación cruzada que evaluar.
    friction:
        Fricción medida. Se usa además para comprobar que el backtest la aplicó.
    registry:
        Registro de intentos, de donde salen N y la varianza para el DSR.
    permutation:
        Resultado de :func:`~core.validation.significance.block_permutation_test`.
        Si es ``None``, la puerta 5 **falla** por no evaluada.
    use_effective_n:
        Si las puertas 1 y 6 deflactan con los intentos **efectivos** (estimados
        de la autocorrelación de la secuencia de Sharpes) en lugar del recuento
        declarado. Por defecto sí, porque contar una rejilla contigua como N
        experimentos independientes sobre-deflacta y rechaza edges reales. Las
        dos cifras aparecen siempre en el informe: el efectivo **relaja** las
        puertas y depende del orden declarado de los intentos, que es una
        palanca del investigador. Pásalo a ``False`` si no puedes garantizar que
        la secuencia sea el orden real de ejecución.
    anos_backtest:
        Años de histórico sobre los que se produjo el resultado. Si se da, la
        puerta 1 informa además del MinBTL de Bailey: los años que harían falta
        para que ese número de intentos no fabrique solo un Sharpe anualizado de
        ``minbtl_sharpe_objetivo``.

        **Es un aviso, no un criterio de la puerta.** Se ha dejado así a
        propósito: el t deflactado y el MinBTL corrigen el mismo problema desde
        ángulos distintos —uno sube el umbral, el otro dice que la muestra no
        alcanza— y convertirlo en eliminatorio cambiaría el significado de las
        seis puertas, que están fijadas en el documento del método. Si quieres
        que bloquee, es una condición de una línea aquí, pero entonces hay que
        actualizar el documento 04 primero y no al revés.
    minbtl_sharpe_objetivo:
        Sharpe **anualizado** que el MinBTL toma como referencia. 1,0 por
        defecto, que es el valor del artículo.

    Raises
    ------
    FrictionError
        Si alguna operación lleva un coste inferior a la fricción medida. Es un
        error de modelado y no se degrada a "puerta fallida": hay que arreglar
        el backtest.
    ValidationError
        Si se pasan menos de 2 pliegues.
    """
    folds = tuple(folds)
    if len(folds) < 2:
        raise ValidationError(
            f"hacen falta al menos 2 pliegues fuera de muestra, llegaron {len(folds)}"
        )
    if any(f.n_trades == 0 for f in folds):
        empty = [f.name for f in folds if f.n_trades == 0]
        raise ValidationError(f"pliegues sin operaciones: {empty}")

    _check_friction_applied(folds, friction)

    all_trades = [t for f in folds for t in f.trades]
    pooled = np.array([t.net_return for t in all_trades], dtype=float)

    gates: list[GateResult] = []

    # --- Puerta 1: significancia neta fuera de muestra, deflactada --------
    t_stat = t_statistic(pooled)
    per_fold_t = []
    for f in folds:
        try:
            per_fold_t.append(f"{f.name}={t_statistic(f.net_returns):.2f}")
        except Exception:  # pliegue degenerado: se informa, no se oculta
            per_fold_t.append(f"{f.name}=n/d")

    n_trials, texto_n = _trials_for_deflation(registry, use_effective_n)

    minbtl_txt = ""
    if anos_backtest is not None and n_trials >= 1:
        if anos_backtest <= 0.0:
            raise ValidationError(
                f"anos_backtest debe ser > 0, llegó {anos_backtest}"
            )
        necesarios = minimum_backtest_length(
            n_trials, sharpe_objetivo=minbtl_sharpe_objetivo
        )
        tope = max_trials_for_backtest(
            anos_backtest, sharpe_objetivo=minbtl_sharpe_objetivo
        )
        if anos_backtest < necesarios:
            minbtl_txt = (
                f" AVISO MinBTL: con {n_trials} intentos harían falta "
                f"{necesarios:.1f} años para que un Sharpe anualizado de "
                f"{minbtl_sharpe_objetivo:.2f} no saliera solo, y hay "
                f"{anos_backtest:.1f}. Con este histórico el tope son {tope} "
                f"intentos. Deflactar el t sube el umbral; no alarga la muestra."
            )
        else:
            minbtl_txt = (
                f" MinBTL: {necesarios:.1f} años necesarios para {n_trials} "
                f"intentos, {anos_backtest:.1f} disponibles (tope {tope})."
            )

    if n_trials < 1:
        gates.append(
            GateResult(
                number=1,
                name="Significancia neta deflactada",
                passed=False,
                value=t_stat,
                threshold=t_threshold,
                detail=(
                    f"NO EVALUADA. El registro de intentos está vacío, así que no "
                    f"se puede corregir el t por selección múltiple. t observado = "
                    f"{t_stat:.4f}. Anota los intentos y vuelve a pasar el veredicto."
                ),
            )
        )
    else:
        deflated = deflate_t_statistic(
            t_stat, n_trials, threshold_base=t_threshold, alpha=t_family_alpha
        )
        gates.append(
            GateResult(
                number=1,
                name="Significancia neta deflactada",
                passed=deflated.passed,
                value=t_stat,
                threshold=deflated.threshold,
                detail=(
                    f"{texto_n}; umbral base {t_threshold:.2f}, "
                    f"deflactado (Šidák α={t_family_alpha:.3f}) "
                    f"{deflated.threshold_deflated:.2f}; t máximo esperado por azar "
                    f"{deflated.expected_max_under_null:.2f}; p de la familia "
                    f"{deflated.family_wise_p:.6f}. "
                    f"t por pliegue: {', '.join(per_fold_t)}" + minbtl_txt
                ),
            )
        )

    # --- Puerta 2: muestra suficiente por pliegue ------------------------
    min_trades = min(f.n_trades for f in folds)
    gates.append(
        GateResult(
            number=2,
            name="Muestra suficiente por pliegue",
            passed=min_trades >= min_trades_per_fold,
            value=float(min_trades),
            threshold=float(min_trades_per_fold),
            detail="operaciones por pliegue: "
            + ", ".join(f"{f.name}={f.n_trades}" for f in folds),
        )
    )

    # --- Puerta 3: supera la fricción ------------------------------------
    total_net = float(pooled.sum())
    negative_folds = [f.name for f in folds if f.net_total <= 0.0]
    gates.append(
        GateResult(
            number=3,
            name="Neto positivo tras la fricción",
            passed=total_net > 0.0 and not negative_folds,
            value=total_net,
            threshold=0.0,
            detail=(
                f"fricción {friction.value:.6g} medida el {friction.measured_on} "
                f"({friction.method}). "
                + (
                    f"Pliegues en negativo: {negative_folds}"
                    if negative_folds
                    else "Todos los pliegues en positivo."
                )
            ),
        )
    )

    # --- Puerta 4: estabilidad entre años --------------------------------
    by_year: dict[int, list[float]] = {}
    for trade in all_trades:
        by_year.setdefault(trade.exit_year, []).append(trade.net_return)

    aggregate_sign = np.sign(total_net)
    year_lines = []
    stable = True
    if len(by_year) < 2:
        stable = False
        year_lines.append(
            f"sólo hay {len(by_year)} año natural: la estabilidad temporal no se "
            f"puede evaluar, así que la puerta no pasa"
        )
    for year in sorted(by_year):
        values = np.array(by_year[year], dtype=float)
        year_net = float(values.sum())
        enough = values.size >= min_trades_per_year
        same_sign = np.sign(year_net) == aggregate_sign
        if not (enough and same_sign):
            stable = False
        year_lines.append(
            f"{year}: n={values.size} neto={year_net:.6g}"
            + ("" if enough else f" (por debajo de {min_trades_per_year})")
            + ("" if same_sign else " SIGNO CONTRARIO")
        )
    gates.append(
        GateResult(
            number=4,
            name="Estabilidad en cada año natural",
            passed=stable,
            value=float(len(by_year)),
            threshold=2.0,
            detail="; ".join(year_lines),
        )
    )

    # --- Puerta 5: permutación -------------------------------------------
    if permutation is None:
        gates.append(
            GateResult(
                number=5,
                name="Permutación por bloques",
                passed=False,
                value=None,
                threshold=permutation_alpha,
                detail=(
                    "NO EVALUADA. Una puerta sin evaluar no pasa: ejecuta "
                    "block_permutation_test y vuelve a pasar el veredicto."
                ),
            )
        )
    elif permutation.min_achievable_p >= permutation_alpha:
        gates.append(
            GateResult(
                number=5,
                name="Permutación por bloques",
                passed=False,
                value=permutation.p_value,
                threshold=permutation_alpha,
                detail=(
                    f"con {permutation.n_permutations} permutaciones el p mínimo "
                    f"alcanzable es {permutation.min_achievable_p:.6f}, que no es "
                    f"menor que {permutation_alpha}. La puerta no puede pasarse "
                    f"con esta muestra: hacen falta al menos "
                    f"{int(1 / permutation_alpha)} permutaciones."
                ),
            )
        )
    else:
        gates.append(
            GateResult(
                number=5,
                name="Permutación por bloques",
                passed=permutation.p_value < permutation_alpha,
                value=permutation.p_value,
                threshold=permutation_alpha,
                detail=(
                    f"estadístico={permutation.statistic}, "
                    f"bloque={permutation.block_size}, "
                    f"permutaciones={permutation.n_permutations}"
                ),
            )
        )

    # --- Puerta 6: Sharpe deflactado -------------------------------------
    # Usa EL MISMO N que la puerta 1: deflactar las dos con recuentos distintos
    # haría incomparables sus veredictos.
    if n_trials < 1:
        gates.append(
            GateResult(
                number=6,
                name="Sharpe deflactado por los intentos",
                passed=False,
                value=None,
                threshold=dsr_threshold,
                detail=(
                    "NO EVALUADA. El registro de intentos está vacío: sin N no hay "
                    "nada que deflactar."
                ),
            )
        )
    else:
        try:
            variance = registry.sharpe_variance()
            dsr_result = deflated_sharpe_from_returns(
                pooled,
                n_trials=n_trials,
                sharpe_variance=variance,
                allow_extreme=allow_extreme_sharpe,
            )
            gates.append(
                GateResult(
                    number=6,
                    name="Sharpe deflactado por los intentos",
                    passed=dsr_result.dsr >= dsr_threshold,
                    value=dsr_result.dsr,
                    threshold=dsr_threshold,
                    detail=(
                        f"{texto_n}; varianza de Sharpe={variance:.6f}, "
                        f"SR observado={dsr_result.sharpe:.6f}, "
                        f"SR0={dsr_result.sharpe_benchmark:.6f}"
                    ),
                )
            )
        except InsufficientTrialDataError as exc:
            gates.append(
                GateResult(
                    number=6,
                    name="Sharpe deflactado por los intentos",
                    passed=False,
                    value=None,
                    threshold=dsr_threshold,
                    detail=f"NO EVALUADA. {exc}",
                )
            )

    return Verdict(gates=tuple(gates))
