"""Modelo de un día de operativa y remuestreo por bloques.

Por qué un día no es un número
------------------------------
Con un trailing drawdown **intradía**, lo que te saca de la cuenta no es el
resultado del día: es el peor punto por el que pasó el capital durante el día.
Simular sólo los cierres **infravalora sistemáticamente** la probabilidad de
incumplir, y lo hace sin dar ningún síntoma: la curva de resultados diarios sale
idéntica y la cuenta aguanta en el simulador lo que no aguantaría en la realidad.

De ahí que :class:`DayOutcome` exija los dos extremos del día, y que el
constructor que sólo tiene cierres lo diga en su nombre y en su resultado.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from .errors import DayError

_TOL = 1e-9


@dataclass(frozen=True)
class DayOutcome:
    """Un día de operativa, visto desde el saldo de apertura.

    Parameters
    ----------
    net:
        Resultado al cierre, relativo al saldo de apertura.
    high:
        Máxima excursión al alza durante el día. Nunca menor que
        ``max(0, net)``.
    low:
        Máxima excursión a la baja, en negativo o cero. Nunca mayor que
        ``min(0, net)``.
    n_trades:
        Operaciones del día. Un día sin operaciones no cuenta como día de
        operativa para los mínimos exigidos.
    """

    net: float
    high: float
    low: float
    n_trades: int

    def __post_init__(self) -> None:
        if self.n_trades < 0:
            raise DayError(f"n_trades no puede ser negativo, llegó {self.n_trades}")
        if self.high < max(0.0, self.net) - _TOL:
            raise DayError(
                f"high={self.high:.6g} es menor que max(0, net)={max(0.0, self.net):.6g}: "
                f"el máximo del día no puede estar por debajo del cierre ni de cero"
            )
        if self.low > min(0.0, self.net) + _TOL:
            raise DayError(
                f"low={self.low:.6g} es mayor que min(0, net)={min(0.0, self.net):.6g}: "
                f"el mínimo del día no puede estar por encima del cierre ni de cero"
            )
        if self.n_trades == 0 and (
            abs(self.net) > _TOL or self.high > _TOL or self.low < -_TOL
        ):
            raise DayError("un día sin operaciones no puede mover el capital")

    @property
    def excursion_adversa(self) -> float:
        """Recorrido adverso máximo, en positivo."""
        return -self.low

    @property
    def es_dia_de_operativa(self) -> bool:
        return self.n_trades > 0


def day_from_trades(trade_pnls: Sequence[float]) -> DayOutcome:
    """Construye el día a partir de la secuencia **ordenada** de resultados.

    Los extremos salen de la suma acumulada, así que reflejan el recorrido del
    capital **realizado**. Si tu estrategia mantiene posiciones abiertas con
    excursiones mayores que los resultados cerrados, estos extremos se quedan
    cortos: en ese caso hay que construir el :class:`DayOutcome` con la
    excursión de la posición abierta.
    """
    if len(trade_pnls) == 0:
        return DayOutcome(net=0.0, high=0.0, low=0.0, n_trades=0)
    acumulado = np.cumsum(np.asarray(trade_pnls, dtype=float))
    return DayOutcome(
        net=float(acumulado[-1]),
        high=float(max(0.0, acumulado.max())),
        low=float(min(0.0, acumulado.min())),
        n_trades=len(trade_pnls),
    )


def days_from_closes_only(
    daily_pnls: Iterable[float], *, n_trades_por_dia: int = 1
) -> list[DayOutcome]:
    """Días construidos **sólo** con el cierre, sin excursión intradía.

    El nombre es explícito a propósito. Con estos días:

    - ``high = max(0, net)`` y ``low = min(0, net)``, es decir, se supone que el
      capital fue directo al cierre sin pasar por ningún punto peor.
    - La probabilidad de incumplir que salga de aquí es una **cota inferior**,
      y con trailing intradía puede quedarse muy corta.

    Úsalo sólo para una primera aproximación, o cuando el reglamento tenga
    trailing al cierre y ``eod_breach_on_intraday_low=False``, que es el único
    caso en que los extremos del día no influyen.
    """
    salida: list[DayOutcome] = []
    for pnl in daily_pnls:
        valor = float(pnl)
        if valor == 0.0:
            salida.append(DayOutcome(0.0, 0.0, 0.0, n_trades=n_trades_por_dia))
        else:
            salida.append(
                DayOutcome(
                    net=valor,
                    high=max(0.0, valor),
                    low=min(0.0, valor),
                    n_trades=n_trades_por_dia,
                )
            )
    return salida


class BlockBootstrapSampler:
    """Remuestreo por bloques circulares de días históricos.

    Por qué por bloques y no día a día: las rachas son lo que mata una cuenta.
    Remuestrear días independientes destruye la autocorrelación de los
    resultados y produce caminos más suaves que los reales, lo que **infravalora**
    la probabilidad de incumplir. El bloque preserva las rachas que de verdad
    hubo.

    Es circular: los bloques que se salen por el final continúan por el
    principio, para que todos los días tengan la misma probabilidad de aparecer
    y no se penalicen los extremos de la muestra.
    """

    def __init__(
        self,
        days: Sequence[DayOutcome],
        *,
        block_size: int = 5,
        seed: int | None = None,
    ) -> None:
        if len(days) < 2:
            raise DayError(f"hacen falta al menos 2 días históricos, hay {len(days)}")
        if not 1 <= block_size <= len(days):
            raise DayError(
                f"block_size debe estar entre 1 y {len(days)}, llegó {block_size}"
            )
        self.days = list(days)
        self.block_size = block_size
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.days)

    @property
    def n_historical_days(self) -> int:
        return len(self.days)

    def sample(self, n_days: int) -> list[DayOutcome]:
        """Devuelve ``n_days`` días remuestreados."""
        if n_days <= 0:
            raise DayError(f"n_days debe ser positivo, llegó {n_days}")
        total = len(self.days)
        n_bloques = int(np.ceil(n_days / self.block_size))
        inicios = self._rng.integers(0, total, size=n_bloques)
        salida: list[DayOutcome] = []
        for inicio in inicios:
            for k in range(self.block_size):
                salida.append(self.days[(int(inicio) + k) % total])
        return salida[:n_days]

    def describe(self) -> str:
        netos = np.array([d.net for d in self.days], dtype=float)
        adversas = np.array([d.excursion_adversa for d in self.days], dtype=float)
        operativos = sum(1 for d in self.days if d.es_dia_de_operativa)
        return "\n".join(
            [
                f"  días históricos             : {len(self.days)} "
                f"({operativos} con operaciones)",
                f"  bloque de remuestreo        : {self.block_size} días",
                f"  neto diario medio           : {netos.mean():,.2f}",
                f"  desviación típica diaria    : {netos.std(ddof=1):,.2f}",
                f"  mejor / peor día            : {netos.max():,.2f} / {netos.min():,.2f}",
                f"  excursión adversa media     : {adversas.mean():,.2f}",
                f"  excursión adversa máxima    : {adversas.max():,.2f}",
            ]
        )
