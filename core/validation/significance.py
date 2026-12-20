"""¿Es real o es suerte? PBO por CSCV y prueba de permutación por bloques.

Son dos preguntas distintas y hacen falta las dos:

- La **PBO** pregunta: *al elegir la mejor de mis N configuraciones dentro de
  muestra, ¿qué probabilidad hay de que quede por debajo de la mediana fuera de
  muestra?* Mide el sobreajuste por selección entre configuraciones.
- La **permutación** pregunta: *¿el momento en que mi estrategia está dentro del
  mercado lleva información, o cualquier reparto de las mismas posiciones sobre
  los mismos retornos habría dado lo mismo?* Mide si la señal existe.

Referencias
-----------
- Bailey, D., Borwein, J., López de Prado, M. y Zhu, Q. (2016), "The Probability
  of Backtest Overfitting", *Journal of Computational Finance* — CSCV y PBO.
- Masters, T. (2018), *Permutation and Randomization Tests for Trading System
  Development* — permutación por bloques.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations
from typing import Callable

import numpy as np

from .errors import InsufficientDataError, ValidationError

# ---------------------------------------------------------------------------
# PBO por validación cruzada combinatoriamente simétrica (CSCV)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PBOResult:
    """Resultado de la PBO, con los intermedios para poder dibujarlos."""

    pbo: float
    #: logit del rango relativo fuera de muestra, uno por combinación.
    logits: np.ndarray
    #: Métrica dentro de muestra de la configuración elegida en cada combinación.
    is_metric_of_selected: np.ndarray
    #: Métrica fuera de muestra de esa misma configuración.
    oos_metric_of_selected: np.ndarray
    n_combinations: int
    n_configurations: int
    n_blocks: int

    @property
    def median_degradation(self) -> float:
        """Caída mediana de la métrica al pasar de dentro a fuera de muestra.

        Es el complemento útil de la PBO: la PBO dice con qué frecuencia te
        equivocas al elegir, y esto dice cuánto te cuesta cuando ocurre.
        """
        return float(
            np.median(self.is_metric_of_selected - self.oos_metric_of_selected)
        )

    def __str__(self) -> str:  # pragma: no cover - sólo presentación
        return (
            f"PBO = {self.pbo:.4f}\n"
            f"  configuraciones            : {self.n_configurations}\n"
            f"  bloques                    : {self.n_blocks}\n"
            f"  combinaciones evaluadas    : {self.n_combinations}\n"
            f"  degradación mediana        : {self.median_degradation:.6f}"
        )


def _block_moments(
    returns_matrix: np.ndarray, n_blocks: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Momentos por bloque, para evaluar cualquier combinación en O(bloques).

    Se centra cada columna por su media global antes de acumular los cuadrados.
    No cambia el resultado (la media se reconstruye sumando la constante y la
    varianza es invariante a un desplazamiento) y evita la cancelación
    catastrófica de ``sum(x^2) - n*mean(x)^2`` cuando la media es minúscula
    frente a la desviación típica, que es exactamente el caso de una serie de
    retornos.
    """
    offsets = returns_matrix.mean(axis=0)
    centred = returns_matrix - offsets
    blocks = np.array_split(np.arange(returns_matrix.shape[0]), n_blocks)

    counts = np.array([b.size for b in blocks], dtype=float)
    sums = np.vstack([centred[b].sum(axis=0) for b in blocks])
    sumsq = np.vstack([(centred[b] ** 2).sum(axis=0) for b in blocks])
    return counts, sums, sumsq, offsets


def _sharpe_from_moments(
    counts: np.ndarray,
    sums: np.ndarray,
    sumsq: np.ndarray,
    offsets: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """Sharpe por configuración para el subconjunto de bloques de ``mask``."""
    n = counts[mask].sum()
    if n < 2:
        raise InsufficientDataError(f"el subconjunto tiene {n} observaciones")
    s = sums[mask].sum(axis=0)
    ss = sumsq[mask].sum(axis=0)
    mean_centred = s / n
    var = (ss - n * mean_centred**2) / (n - 1)
    var = np.maximum(var, 0.0)
    sd = np.sqrt(var)
    mean = mean_centred + offsets
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(sd > 0, mean / sd, -np.inf)
    return out


def probability_of_backtest_overfitting(
    returns_matrix,
    *,
    n_blocks: int = 16,
    max_combinations: int | None = None,
    seed: int | None = None,
    metric: Callable[[np.ndarray], np.ndarray] | None = None,
) -> PBOResult:
    """PBO por CSCV.

    Parameters
    ----------
    returns_matrix:
        Matriz ``(T, N)``: T observaciones por N configuraciones probadas. Son
        las **mismas** configuraciones que cuentas como intentos para el DSR;
        si aquí pones menos de las que probaste, los dos estadísticos mienten
        en la misma dirección favorable.
    n_blocks:
        Número de bloques contiguos, par. 16 da 12.870 combinaciones.
    max_combinations:
        Si se indica, se evalúa una muestra aleatoria de combinaciones en lugar
        de todas. Útil mientras exploras; para el resultado final, déjalo en
        ``None``.
    metric:
        Métrica alternativa. Recibe una submatriz ``(t, N)`` y devuelve un
        vector de N valores. Por defecto, Sharpe por la vía rápida de momentos.

    Returns
    -------
    PBOResult
        ``pbo`` es la fracción de combinaciones en las que la configuración
        mejor dentro de muestra cayó por debajo de la mediana fuera de muestra.

    Notes
    -----
    Lectura del número: una PBO alta no dice que tus configuraciones sean malas,
    dice que **tu procedimiento de elegir la mejor no funciona**. Son cosas
    distintas y la segunda es peor, porque invalida también las elecciones
    futuras.
    """
    m = np.asarray(returns_matrix, dtype=float)
    if m.ndim != 2:
        raise ValidationError(f"se esperaba una matriz (T, N), llegó {m.shape}")
    n_obs, n_configs = m.shape
    if n_configs < 2:
        raise ValidationError(
            f"la PBO necesita al menos 2 configuraciones para poder ordenarlas, "
            f"llegaron {n_configs}"
        )
    if n_blocks % 2 != 0:
        raise ValidationError(f"n_blocks debe ser par, llegó {n_blocks}")
    if n_blocks < 4:
        raise ValidationError(f"n_blocks debe ser >= 4, llegó {n_blocks}")
    if n_obs < n_blocks * 2:
        raise InsufficientDataError(
            f"{n_obs} observaciones no bastan para {n_blocks} bloques con al "
            f"menos 2 observaciones cada uno"
        )

    half = n_blocks // 2
    all_combos = list(combinations(range(n_blocks), half))
    if max_combinations is not None and max_combinations < len(all_combos):
        rng = np.random.default_rng(seed)
        picked = rng.choice(len(all_combos), size=max_combinations, replace=False)
        combos = [all_combos[i] for i in sorted(picked)]
    else:
        combos = all_combos

    if metric is None:
        counts, sums, sumsq, offsets = _block_moments(m, n_blocks)

        def evaluate(mask: np.ndarray) -> np.ndarray:
            return _sharpe_from_moments(counts, sums, sumsq, offsets, mask)

    else:
        blocks = np.array_split(np.arange(n_obs), n_blocks)

        def evaluate(mask: np.ndarray) -> np.ndarray:
            rows = np.concatenate([blocks[i] for i in np.flatnonzero(mask)])
            return np.asarray(metric(m[rows]), dtype=float)

    logits = np.empty(len(combos), dtype=float)
    is_selected = np.empty(len(combos), dtype=float)
    oos_selected = np.empty(len(combos), dtype=float)

    for k, combo in enumerate(combos):
        is_mask = np.zeros(n_blocks, dtype=bool)
        is_mask[list(combo)] = True
        oos_mask = ~is_mask

        is_perf = evaluate(is_mask)
        oos_perf = evaluate(oos_mask)

        best = int(np.argmax(is_perf))
        # Rango ascendente del elegido fuera de muestra, 1-based.
        rank = float(np.sum(oos_perf <= oos_perf[best]))
        omega = rank / (n_configs + 1.0)
        omega = min(max(omega, 1e-12), 1.0 - 1e-12)

        logits[k] = math.log(omega / (1.0 - omega))
        is_selected[k] = is_perf[best]
        oos_selected[k] = oos_perf[best]

    return PBOResult(
        pbo=float(np.mean(logits < 0.0)),
        logits=logits,
        is_metric_of_selected=is_selected,
        oos_metric_of_selected=oos_selected,
        n_combinations=len(combos),
        n_configurations=n_configs,
        n_blocks=n_blocks,
    )


# ---------------------------------------------------------------------------
# Prueba de permutación por bloques
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PermutationResult:
    """Resultado de la prueba de permutación."""

    p_value: float
    observed: float
    permuted: np.ndarray
    n_permutations: int
    block_size: int
    statistic: str

    @property
    def min_achievable_p(self) -> float:
        """p más pequeño que este número de permutaciones puede producir.

        Con 999 permutaciones el mínimo es 0,001, que **no** es menor que 0,001:
        para pasar la puerta 5 hacen falta al menos 1.000, y en la práctica
        10.000 para que el valor sea estable.
        """
        return 1.0 / (1.0 + self.n_permutations)

    def __str__(self) -> str:  # pragma: no cover - sólo presentación
        return (
            f"p = {self.p_value:.6f}  (mínimo alcanzable {self.min_achievable_p:.6f})\n"
            f"  estadístico                : {self.statistic}\n"
            f"  observado                  : {self.observed:.6f}\n"
            f"  permutaciones              : {self.n_permutations}\n"
            f"  tamaño de bloque           : {self.block_size}"
        )


def median_holding_length(positions) -> int:
    """Longitud mediana de los tramos de posición constante y no nula.

    Es el tamaño de bloque por defecto de la permutación: permutar en bloques de
    este tamaño preserva la estructura de permanencia de la estrategia.
    """
    p = np.asarray(positions, dtype=float)
    if p.size == 0:
        return 1
    runs: list[int] = []
    current = p[0]
    length = 1
    for value in p[1:]:
        if value == current:
            length += 1
        else:
            if current != 0.0:
                runs.append(length)
            current = value
            length = 1
    if current != 0.0:
        runs.append(length)
    return int(max(1, np.median(runs))) if runs else 1


def block_permutation_test(
    positions,
    period_returns,
    *,
    n_permutations: int = 10_000,
    block_size: int | None = None,
    statistic: str = "sum",
    seed: int | None = None,
) -> PermutationResult:
    """¿Lleva información el momento en que la estrategia está posicionada?

    Mantiene fijos los retornos del mercado y permuta **las posiciones** en
    bloques contiguos. Si la estrategia no tiene señal, cualquier reparto de las
    mismas posiciones sobre los mismos retornos debería dar un resultado
    parecido.

    Parameters
    ----------
    positions:
        Exposición por periodo (p. ej. -1, 0, +1, o tamaño en contratos).
    period_returns:
        Retorno del instrumento en ese periodo, **ya neto de fricción** si la
        fricción se modela por periodo.
    block_size:
        Tamaño del bloque permutado. Por defecto,
        :func:`median_holding_length`.
    statistic:
        ``"sum"`` (retorno total) o ``"sharpe"``.

    Notes
    -----
    Por qué por bloques y no fila a fila: una permutación fila a fila destruye
    la permanencia de las posiciones, genera series irreales con muchísimo más
    ruido y por tanto hace que **cualquier** estrategia parezca significativa.
    La permutación por bloques es más conservadora y es la que se debe usar para
    la puerta 5.

    El valor p lleva la corrección de continuidad habitual:
    ``p = (1 + nº de permutaciones >= observado) / (1 + nº de permutaciones)``,
    que nunca devuelve 0 y por tanto no permite afirmar imposibilidad.
    """
    pos = np.asarray(positions, dtype=float)
    rets = np.asarray(period_returns, dtype=float)
    if pos.shape != rets.shape:
        raise ValidationError(
            f"posiciones {pos.shape} y retornos {rets.shape} deben tener la misma forma"
        )
    if pos.ndim != 1:
        raise ValidationError(f"se esperaban series unidimensionales, llegó {pos.shape}")
    if pos.size < 20:
        raise InsufficientDataError(f"serie demasiado corta: {pos.size} periodos")
    if n_permutations < 100:
        raise ValidationError(
            f"n_permutations={n_permutations} es demasiado bajo para que el valor p "
            f"signifique algo; usa al menos 1.000, y 10.000 para la puerta 5"
        )
    if statistic not in ("sum", "sharpe"):
        raise ValidationError(f"statistic debe ser 'sum' o 'sharpe', llegó {statistic!r}")

    if block_size is None:
        block_size = median_holding_length(pos)
    if not 1 <= block_size <= pos.size:
        raise ValidationError(f"block_size fuera de rango: {block_size}")

    def compute(p: np.ndarray) -> float:
        strategy = p * rets
        if statistic == "sum":
            return float(strategy.sum())
        sd = strategy.std(ddof=1)
        return float(strategy.mean() / sd) if sd > 0 else -np.inf

    observed = compute(pos)

    n_blocks = int(math.ceil(pos.size / block_size))
    padded = np.full(n_blocks * block_size, np.nan)
    padded[: pos.size] = pos
    block_view = padded.reshape(n_blocks, block_size)

    rng = np.random.default_rng(seed)
    permuted = np.empty(n_permutations, dtype=float)
    for i in range(n_permutations):
        order = rng.permutation(n_blocks)
        candidate = block_view[order].ravel()
        candidate = candidate[~np.isnan(candidate)]
        # El relleno puede dejar la serie más corta; se recorta por la derecha.
        permuted[i] = compute(candidate[: pos.size])

    hits = int(np.sum(permuted >= observed))
    p_value = (1.0 + hits) / (1.0 + n_permutations)

    return PermutationResult(
        p_value=p_value,
        observed=observed,
        permuted=permuted,
        n_permutations=n_permutations,
        block_size=block_size,
        statistic=statistic,
    )
