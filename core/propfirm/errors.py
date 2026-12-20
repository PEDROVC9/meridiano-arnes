"""Errores del simulador de reglamentos."""

from __future__ import annotations


class PropFirmError(Exception):
    """Base de los errores del simulador."""


class RulesError(PropFirmError):
    """Reglamento incoherente o incompleto.

    El simulador se niega a funcionar con un reglamento a medias: simular con
    un parámetro supuesto produce una probabilidad de incumplimiento con
    aspecto de válida y sin ninguna relación con la cuenta real.
    """


class AccountError(PropFirmError):
    """Uso incorrecto de la máquina de estados."""


class DayError(PropFirmError):
    """Resultado diario imposible."""
