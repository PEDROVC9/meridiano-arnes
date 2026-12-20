"""Guardas de comparación: una sola variable, y detección de pares.

Dos reglas del método, implementadas para que no dependan de acordarse:

1. **Una sola variable por comparación.** Dos configuraciones que difieren en
   más de un parámetro no son comparables, porque no se sabe a qué atribuir la
   diferencia. La función se niega, y **esa negativa es la comprobación**: si se
   sortea con un script propio, se pierde justo lo que aportaba.

2. **Las comparaciones pareadas están exentas del suelo de ruido.** Cuando un
   conjunto de operaciones es el otro menos un subconjunto identificado (cortar
   una hora, subir un umbral), el error común se cancela y la diferencia es real
   aunque sea pequeña. Confundir los dos casos lleva a descartar mejoras reales
   por "estar dentro del ruido", o a creerse diferencias que no lo son.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass

from .errors import ComparisonError


def assert_single_variable(
    reference: Mapping[str, object],
    candidate: Mapping[str, object],
    *,
    ignore: Collection[str] = (),
) -> str:
    """Comprueba que dos configuraciones difieren en exactamente una clave.

    Returns
    -------
    str
        El nombre de la clave que cambia, para etiquetar la comparación.

    Raises
    ------
    ComparisonError
        Si no difieren en nada, si difieren en más de una clave, o si una tiene
        claves que la otra no.
    """
    ignored = set(ignore)
    keys_a = set(reference) - ignored
    keys_b = set(candidate) - ignored

    if keys_a != keys_b:
        only_a = sorted(keys_a - keys_b)
        only_b = sorted(keys_b - keys_a)
        raise ComparisonError(
            f"las configuraciones no tienen las mismas claves. "
            f"Sólo en la referencia: {only_a}. Sólo en la candidata: {only_b}."
        )

    differing = sorted(k for k in keys_a if reference[k] != candidate[k])

    if not differing:
        raise ComparisonError(
            "las configuraciones son idénticas: no hay nada que comparar"
        )
    if len(differing) > 1:
        detalle = ", ".join(
            f"{k}: {reference[k]!r} -> {candidate[k]!r}" for k in differing
        )
        raise ComparisonError(
            f"difieren en {len(differing)} variables y una comparación sólo es "
            f"interpretable con una. Cambia una cada vez.\n  {detalle}"
        )

    return differing[0]


@dataclass(frozen=True)
class PairedCheck:
    """Resultado de comprobar si dos conjuntos de operaciones están pareados."""

    is_paired: bool
    removed: tuple[str, ...]
    added: tuple[str, ...]

    @property
    def exempt_from_noise_floor(self) -> bool:
        """``True`` si la comparación puede concluirse por debajo del suelo de ruido."""
        return self.is_paired

    def __str__(self) -> str:  # pragma: no cover - sólo presentación
        if self.is_paired:
            return (
                f"pareada: la variante es la referencia menos {len(self.removed)} "
                f"operaciones identificadas. Exenta del suelo de ruido."
            )
        return (
            f"NO pareada: {len(self.removed)} operaciones quitadas y "
            f"{len(self.added)} añadidas. Se aplica el suelo de ruido."
        )


def paired_subset_check(
    reference_trade_ids: Collection[str], candidate_trade_ids: Collection[str]
) -> PairedCheck:
    """¿Es la variante un subconjunto estricto de la referencia?

    Si la variante no añade ninguna operación y quita al menos una, la
    comparación es pareada: las operaciones comunes son **las mismas**
    operaciones, su contribución se cancela y la diferencia observada no es
    ruido de muestreo.

    Si añade operaciones, aunque también quite, deja de estar pareada y vuelve a
    aplicarse el suelo de ruido medido para el sistema.
    """
    ref = set(reference_trade_ids)
    cand = set(candidate_trade_ids)
    removed = tuple(sorted(ref - cand))
    added = tuple(sorted(cand - ref))
    return PairedCheck(
        is_paired=bool(removed) and not added, removed=removed, added=added
    )
