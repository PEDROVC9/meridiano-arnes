"""Validación cruzada purgada con embargo, y CPCV.

El problema que resuelven
-------------------------
En series temporales con etiquetas que abarcan varias barras, una fila de
entrenamiento cuyo periodo de etiqueta solapa con el periodo de prueba
**filtra el futuro**. El k-fold normal lo hace constantemente y el resultado es
un backtest que parece excelente por una razón que no tiene nada que ver con el
mercado.

- **Purgado**: fuera del entrenamiento toda fila cuyo periodo de etiqueta
  solape con el de prueba.
- **Embargo**: además, un margen temporal después de cada bloque de prueba,
  porque la autocorrelación serial filtra información aunque no haya solape
  formal.

Referencia: López de Prado, M. (2018), *Advances in Financial Machine Learning*,
capítulos 7 (purgado y embargo) y 12 (CPCV).

Una desviación deliberada de la implementación de referencia
------------------------------------------------------------
La implementación del libro admite en entrenamiento la fila cuyo inicio coincide
**exactamente** con el fin de etiqueta más tardío del bloque de prueba (usa
``searchsorted`` con ``side="left"`` y compara con ``<=``). Aquí se excluye: las
dos observaciones comparten ese instante frontera, y :func:`assert_no_temporal_leakage`
lo cuenta como solape. Dejar pasar la fila habría exigido relajar la
comprobación de seguridad para que el código la superara, que es exactamente al
revés. El coste de ser estricto es una fila por frontera.

Convenio de datos
-----------------
Todo este módulo trabaja con ``label_end``: una ``pd.Series`` **ordenada**,
indexada por el instante en que empieza cada observación, cuyos valores son el
instante en que **termina** su etiqueta. Para una etiqueta que no abarca más que
su propia barra, ``label_end.values == label_end.index``.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import comb
from typing import Iterator, Sequence

import numpy as np
import pandas as pd

from .errors import LeakageError, ValidationError


@dataclass(frozen=True)
class Split:
    """Un pliegue: índices posicionales de entrenamiento y de prueba."""

    train: np.ndarray
    test: np.ndarray
    #: Grupos que forman la prueba (sólo en CPCV; ``None`` en PurgedKFold).
    test_groups: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if np.intersect1d(self.train, self.test).size:
            raise LeakageError(
                "hay índices compartidos entre entrenamiento y prueba: "
                f"{np.intersect1d(self.train, self.test)[:10]}"
            )


def _validate_label_end(label_end: pd.Series) -> pd.Series:
    if not isinstance(label_end, pd.Series):
        raise ValidationError(f"label_end debe ser pd.Series, llegó {type(label_end)}")
    if label_end.size < 2:
        raise ValidationError(f"label_end necesita al menos 2 filas, tiene {label_end.size}")
    if not label_end.index.is_monotonic_increasing:
        raise ValidationError("label_end debe estar ordenada por su índice temporal")
    if (label_end.values < label_end.index.values).any():
        bad = int(np.argmax(label_end.values < label_end.index.values))
        raise ValidationError(
            f"la etiqueta de la fila {bad} termina antes de empezar: "
            f"inicio={label_end.index[bad]}, fin={label_end.iloc[bad]}"
        )
    return label_end


def _group_bounds(n: int, n_groups: int) -> list[tuple[int, int]]:
    """Límites ``[inicio, fin)`` de ``n_groups`` grupos contiguos sobre ``n`` filas."""
    if n_groups < 2:
        raise ValidationError(f"hacen falta al menos 2 grupos, llegaron {n_groups}")
    if n_groups > n:
        raise ValidationError(f"no caben {n_groups} grupos en {n} filas")
    blocks = np.array_split(np.arange(n), n_groups)
    return [(int(b[0]), int(b[-1]) + 1) for b in blocks]


def _allowed_train_mask(
    label_end: pd.Series,
    test_blocks: Sequence[tuple[int, int]],
    embargo_rows: int,
) -> np.ndarray:
    """Máscara de filas admisibles como entrenamiento frente a varios bloques de prueba.

    Una fila es admisible si, **para todos** los bloques de prueba, está
    enteramente a su izquierda (su etiqueta terminó antes de que el bloque
    empezara) o enteramente a su derecha (empieza después del fin de etiqueta
    más tardío del bloque, más el embargo).
    """
    n = label_end.size
    positions = np.arange(n)
    starts = label_end.index.values
    ends = label_end.values
    allowed = np.ones(n, dtype=bool)

    for block_start, block_stop in test_blocks:
        test_t0 = starts[block_start]
        test_t1 = ends[block_start:block_stop].max()
        # Izquierda: la etiqueta terminó ESTRICTAMENTE antes de que empezara la
        # prueba. Con "<=" se colaría la fila cuya etiqueta acaba justo en el
        # instante en que arranca el bloque: comparten ese instante, y eso es
        # solape.
        left = ends < test_t0
        # Derecha: la fila empieza ESTRICTAMENTE después del fin de etiqueta más
        # tardío del bloque, más el embargo. De ahí side="right".
        right_from = int(np.searchsorted(starts, test_t1, side="right")) + embargo_rows
        right = positions >= right_from
        allowed &= left | right

    return allowed


class PurgedKFold:
    """K-fold con bloques de prueba contiguos, purgado y embargo.

    Parameters
    ----------
    n_splits:
        Número de pliegues.
    embargo:
        Fracción del total de filas que se embarga **después** de cada bloque de
        prueba. ``0.01`` sobre 10.000 filas son 100 filas de margen.
    """

    def __init__(self, n_splits: int = 5, *, embargo: float = 0.0) -> None:
        if n_splits < 2:
            raise ValidationError(f"n_splits debe ser >= 2, llegó {n_splits}")
        if not 0.0 <= embargo < 1.0:
            raise ValidationError(f"embargo debe estar en [0,1), llegó {embargo}")
        self.n_splits = n_splits
        self.embargo = embargo

    def get_n_splits(self) -> int:
        return self.n_splits

    def split(self, label_end: pd.Series) -> Iterator[Split]:
        label_end = _validate_label_end(label_end)
        n = label_end.size
        embargo_rows = int(n * self.embargo)
        positions = np.arange(n)

        for block_start, block_stop in _group_bounds(n, self.n_splits):
            test = positions[block_start:block_stop]
            allowed = _allowed_train_mask(label_end, [(block_start, block_stop)], embargo_rows)
            allowed[test] = False
            yield Split(train=positions[allowed], test=test)


class CombinatorialPurgedCV:
    """CPCV: validación cruzada purgada combinatoria.

    Parte los datos en ``n_groups`` grupos contiguos y usa ``n_test_groups`` de
    ellos como prueba en cada pliegue, recorriendo todas las combinaciones. En
    lugar de un único camino fuera de muestra, produce
    ``comb(n_groups-1, n_test_groups-1)`` caminos completos, y de esa
    distribución salen la PBO y una idea honesta de la dispersión del resultado.

    El coste es combinatorio: con ``n_groups=10`` y ``n_test_groups=2`` son 45
    ajustes del modelo. Es la limitación reconocida del método.
    """

    def __init__(
        self, n_groups: int = 6, n_test_groups: int = 2, *, embargo: float = 0.0
    ) -> None:
        if n_groups < 3:
            raise ValidationError(f"n_groups debe ser >= 3, llegó {n_groups}")
        if not 1 <= n_test_groups < n_groups:
            raise ValidationError(
                f"n_test_groups debe estar en [1, n_groups), llegó {n_test_groups}"
            )
        if not 0.0 <= embargo < 1.0:
            raise ValidationError(f"embargo debe estar en [0,1), llegó {embargo}")
        self.n_groups = n_groups
        self.n_test_groups = n_test_groups
        self.embargo = embargo

    @property
    def combinations(self) -> list[tuple[int, ...]]:
        """Combinaciones de grupos de prueba, en orden determinista.

        El orden importa: :meth:`reconstruct_paths` lo usa para repartir los
        pliegues entre caminos, así que tiene que ser el mismo que el de
        :meth:`split`.
        """
        return list(combinations(range(self.n_groups), self.n_test_groups))

    def get_n_splits(self) -> int:
        return comb(self.n_groups, self.n_test_groups)

    @property
    def n_paths(self) -> int:
        """Caminos fuera de muestra completos que produce el esquema."""
        return comb(self.n_groups - 1, self.n_test_groups - 1)

    def split(self, label_end: pd.Series) -> Iterator[Split]:
        label_end = _validate_label_end(label_end)
        n = label_end.size
        embargo_rows = int(n * self.embargo)
        positions = np.arange(n)
        bounds = _group_bounds(n, self.n_groups)

        for combo in self.combinations:
            test_blocks = [bounds[g] for g in combo]
            test = np.concatenate([positions[a:b] for a, b in test_blocks])
            allowed = _allowed_train_mask(label_end, test_blocks, embargo_rows)
            allowed[test] = False
            yield Split(train=positions[allowed], test=np.sort(test), test_groups=combo)

    def reconstruct_paths(self) -> list[list[tuple[int, int]]]:
        """Reparte los pliegues en caminos fuera de muestra completos.

        Devuelve una lista de ``n_paths`` caminos. Cada camino es una lista de
        ``(índice_de_pliegue, grupo)`` que cubre **todos** los grupos exactamente
        una vez, así que concatenando sus predicciones se obtiene una serie
        fuera de muestra de la longitud total de los datos.

        Cada grupo aparece como prueba en exactamente ``n_paths`` pliegues; la
        j-ésima aparición de cada grupo se asigna al camino j.
        """
        combos = self.combinations
        occurrences: dict[int, list[int]] = {g: [] for g in range(self.n_groups)}
        for split_index, combo in enumerate(combos):
            for g in combo:
                occurrences[g].append(split_index)

        expected = self.n_paths
        for g, occ in occurrences.items():
            if len(occ) != expected:
                raise ValidationError(
                    f"el grupo {g} aparece en {len(occ)} pliegues y se esperaban "
                    f"{expected}: la construcción de caminos es incorrecta"
                )

        return [
            [(occurrences[g][j], g) for g in range(self.n_groups)]
            for j in range(expected)
        ]


# ---------------------------------------------------------------------------
# Comprobaciones de fuga
# ---------------------------------------------------------------------------


def assert_no_temporal_leakage(
    split: Split, label_end: pd.Series, *, embargo_rows: int = 0
) -> None:
    """Falla si algún periodo de etiqueta de entrenamiento solapa con la prueba.

    Esta es la comprobación que convierte el purgado en algo verificable en
    lugar de en una intención. Se ejecuta sobre cada pliegue en las pruebas, y
    merece la pena dejarla activada también en la primera corrida de cualquier
    experimento nuevo.
    """
    label_end = _validate_label_end(label_end)
    starts = label_end.index.values
    ends = label_end.values

    train_starts = starts[split.train]
    train_ends = ends[split.train]

    # Se comprueba bloque contiguo a bloque contiguo de prueba.
    for block in _contiguous_blocks(split.test):
        t0 = starts[block[0]]
        t1 = ends[block[0] : block[-1] + 1].max()
        overlap = (train_starts <= t1) & (t0 <= train_ends)
        if overlap.any():
            offenders = split.train[overlap][:5]
            raise LeakageError(
                f"{int(overlap.sum())} filas de entrenamiento solapan con el bloque "
                f"de prueba [{t0}, {t1}]. Primeras: {offenders.tolist()}"
            )

        if embargo_rows > 0:
            right_from = int(np.searchsorted(starts, t1, side="right"))
            embargoed = set(range(right_from, min(right_from + embargo_rows, len(starts))))
            intruders = embargoed.intersection(split.train.tolist())
            if intruders:
                raise LeakageError(
                    f"{len(intruders)} filas dentro del embargo están en el "
                    f"entrenamiento. Primeras: {sorted(intruders)[:5]}"
                )


def _contiguous_blocks(indices: np.ndarray) -> list[np.ndarray]:
    """Parte un vector de índices ordenados en tramos contiguos."""
    if indices.size == 0:
        return []
    idx = np.sort(np.asarray(indices))
    cuts = np.where(np.diff(idx) > 1)[0] + 1
    return np.split(idx, cuts)


def overlap_fraction(label_end: pd.Series) -> float:
    """Fracción media de solape entre etiquetas consecutivas.

    Diagnóstico rápido: si sale cerca de 0, el purgado apenas cambia nada y el
    k-fold normal habría dado casi lo mismo. Si sale alto, el purgado es
    imprescindible y cualquier resultado anterior sin purgar es sospechoso.
    """
    label_end = _validate_label_end(label_end)
    starts = label_end.index.values
    ends = label_end.values
    if label_end.size < 2:
        return 0.0
    spans = (ends - starts).astype("timedelta64[ns]").astype(float)
    gaps = np.diff(starts).astype("timedelta64[ns]").astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(gaps > 0, spans[:-1] / gaps, np.nan)
    finite = ratio[np.isfinite(ratio)]
    return float(np.clip(np.mean(finite), 0.0, None)) if finite.size else 0.0
