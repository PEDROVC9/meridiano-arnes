"""Suelo de ruido propio del sistema, por bootstrap.

Por qué se mide y no se hereda
------------------------------
El suelo de ruido depende de la frecuencia de operaciones, de la varianza por
operación y del tamaño de muestra. Un umbral calibrado en otro mercado, con
otra frecuencia y otro coste, **no es transferible**: usarlo aquí es tan
arbitrario como inventarlo.

Definición operativa
--------------------
Se remuestrean con reemplazo dos muestras independientes del **mismo** conjunto
de operaciones y se mide la diferencia de sus medias. Esa diferencia es, por
construcción, puro azar. El percentil 95 de su valor absoluto es el suelo: por
debajo de él, dos resultados no se distinguen de la misma estrategia medida dos
veces.

Y la excepción que importa: las comparaciones **pareadas** están exentas, porque
ahí el error común se cancela. Ver :mod:`core.validation.compare`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .errors import InsufficientDataError, ValidationError
from .metrics import effective_n_trials


@dataclass(frozen=True)
class NoiseFloor:
    """Suelo de ruido estimado para un conjunto de operaciones."""

    absolute: float
    relative: float
    quantile: float
    n_trades: int
    n_bootstrap: int

    def is_conclusive(self, difference: float, *, paired: bool = False) -> bool:
        """¿Se puede concluir algo de una diferencia de medias de ``difference``?

        Parameters
        ----------
        paired:
            ``True`` si la comparación es pareada (un conjunto es el otro menos
            un subconjunto identificado). En ese caso el suelo no aplica y
            cualquier diferencia es real, por pequeña que sea.
        """
        if paired:
            return True
        return abs(difference) >= self.absolute

    def __str__(self) -> str:  # pragma: no cover - sólo presentación
        return (
            f"suelo de ruido (percentil {self.quantile:.0%})\n"
            f"  absoluto por operación     : {self.absolute:.6f}\n"
            f"  relativo sobre |media|     : {self.relative:.2%}\n"
            f"  operaciones                : {self.n_trades}\n"
            f"  remuestreos                : {self.n_bootstrap}"
        )


def bootstrap_noise_floor(
    trade_returns,
    *,
    n_bootstrap: int = 10_000,
    quantile: float = 0.95,
    seed: int | None = None,
) -> NoiseFloor:
    """Estima el suelo de ruido de la media por operación.

    Se fija **antes** de mirar la tabla de resultados. Calcularlo después de ver
    que una diferencia "parece buena" es el mismo error que elegir la ventana
    horaria por intuición, sólo con mejor coartada.
    """
    r = np.asarray(trade_returns, dtype=float)
    if r.ndim != 1:
        raise ValidationError(f"se esperaba una serie unidimensional, llegó {r.shape}")
    if r.size < 10:
        raise InsufficientDataError(
            f"{r.size} operaciones son demasiadas pocas para estimar el suelo de ruido"
        )
    if not 0.5 < quantile < 1.0:
        raise ValidationError(f"quantile debe estar en (0.5, 1), llegó {quantile}")
    if n_bootstrap < 1000:
        raise ValidationError(f"n_bootstrap debe ser >= 1000, llegó {n_bootstrap}")

    rng = np.random.default_rng(seed)
    n = r.size

    # Se remuestrea por lotes para acotar la memoria. Una matriz
    # (n_bootstrap x n) con 10.000 remuestreos y 3.500 operaciones ocupa unos
    # 280 MB, y hacen falta dos a la vez; por lotes el pico se queda en pocos
    # MB. El tamaño de lote sólo depende de n y n_bootstrap, así que el
    # resultado sigue siendo reproducible con la misma semilla.
    celdas_objetivo = 2_000_000
    lote = max(1, min(n_bootstrap, celdas_objetivo // max(n, 1)))

    diffs = np.empty(n_bootstrap, dtype=float)
    hechos = 0
    while hechos < n_bootstrap:
        actual = min(lote, n_bootstrap - hechos)
        a = rng.choice(r, size=(actual, n), replace=True).mean(axis=1)
        b = rng.choice(r, size=(actual, n), replace=True).mean(axis=1)
        diffs[hechos : hechos + actual] = np.abs(a - b)
        hechos += actual

    absolute = float(np.quantile(diffs, quantile))
    mean_abs = abs(float(r.mean()))
    relative = absolute / mean_abs if mean_abs > 0 else float("inf")

    return NoiseFloor(
        absolute=absolute,
        relative=relative,
        quantile=quantile,
        n_trades=n,
        n_bootstrap=n_bootstrap,
    )


# ---------------------------------------------------------------------------
# Bootstrap por bloques: cuando las observaciones NO son independientes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IntervaloBloques:
    """Intervalo de confianza que respeta la dependencia temporal de la serie."""

    inferior: float
    superior: float
    media_observada: float
    sharpe_inferior: float
    sharpe_superior: float
    sharpe_observado: float
    longitud_bloque: int
    n: int
    n_remuestreos: int
    quantile: float

    @property
    def anchura(self) -> float:
        return self.superior - self.inferior

    @property
    def distinto_de_cero(self) -> bool:
        """¿El intervalo excluye el cero? Es la pregunta operativa."""
        return self.inferior > 0.0 or self.superior < 0.0


def longitud_bloque_sugerida(serie) -> int:
    """Longitud de bloque a partir del tiempo de autocorrelación de la serie.

    Se estima en lugar de fijar un número: una serie independiente necesita
    bloques de 1 y una con regímenes necesita bloques largos, y usar el mismo
    valor para las dos estrecha el intervalo justo donde no debe.
    """
    r = np.asarray(serie, dtype=float)
    if r.size < 8:
        return 1
    n_eff = effective_n_trials([float(x) for x in r])
    tau = r.size / n_eff if n_eff else 1.0
    # Dos veces tau: la regla habitual para que cada bloque contenga la
    # dependencia y no solo una parte.
    return int(max(1, min(r.size // 4, round(2.0 * tau))))


def bootstrap_bloques(
    serie,
    *,
    longitud_bloque: int | None = None,
    n_remuestreos: int = 2_000,
    quantile: float = 0.95,
    seed: int | None = None,
) -> IntervaloBloques:
    """Bootstrap de bloques móviles sobre una serie **autocorrelada**.

    ``bootstrap_noise_floor`` remuestrea observación a observación, lo que
    destruye la dependencia y produce un intervalo demasiado **estrecho**: es el
    error que hace que una estrategia parezca significativa sin serlo. Aquí se
    remuestrean bloques contiguos, así que la estructura temporal de dentro del
    bloque sobrevive.

    Con ``longitud_bloque=1`` esto **es** el bootstrap i.i.d., lo que sirve para
    ver cuánto ensancha la corrección.

    Medido en el funding de BTCUSDT: el tiempo de autocorrelación integrado sale
    151, así que las 7.801 liquidaciones valen unas 52 observaciones
    independientes y el error típico va inflado doce veces.
    """
    r = np.asarray(serie, dtype=float)
    if r.ndim != 1:
        raise ValidationError(f"se esperaba una serie 1-D, llegó {r.shape}")
    if r.size < 8:
        raise ValidationError(
            f"hacen falta al menos 8 observaciones, llegaron {r.size}"
        )
    if not 0.0 < quantile < 1.0:
        raise ValidationError(f"quantile debe estar en (0,1), llegó {quantile}")

    L = longitud_bloque_sugerida(r) if longitud_bloque is None else int(longitud_bloque)
    if L < 1:
        raise ValidationError(f"longitud_bloque debe ser >= 1, llegó {L}")
    if L > r.size:
        raise ValidationError(
            f"longitud_bloque {L} mayor que la serie ({r.size})"
        )
    if n_remuestreos < 1:
        raise ValidationError(f"n_remuestreos debe ser >= 1, llegó {n_remuestreos}")

    rng = np.random.default_rng(seed)
    n_bloques = int(np.ceil(r.size / L))
    inicios_posibles = r.size - L + 1

    medias = np.empty(n_remuestreos, dtype=float)
    sharpes = np.empty(n_remuestreos, dtype=float)
    for i in range(n_remuestreos):
        inicios = rng.integers(0, inicios_posibles, size=n_bloques)
        muestra = np.concatenate([r[s:s + L] for s in inicios])[: r.size]
        medias[i] = muestra.mean()
        sd = muestra.std()
        sharpes[i] = muestra.mean() / sd if sd > 0 else 0.0

    alfa = 1.0 - quantile
    bajo, alto = alfa / 2.0, 1.0 - alfa / 2.0
    sd_obs = float(r.std())
    return IntervaloBloques(
        inferior=float(np.quantile(medias, bajo)),
        superior=float(np.quantile(medias, alto)),
        media_observada=float(r.mean()),
        sharpe_inferior=float(np.quantile(sharpes, bajo)),
        sharpe_superior=float(np.quantile(sharpes, alto)),
        sharpe_observado=float(r.mean() / sd_obs) if sd_obs > 0 else 0.0,
        longitud_bloque=L,
        n=int(r.size),
        n_remuestreos=int(n_remuestreos),
        quantile=float(quantile),
    )
