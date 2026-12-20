"""Errores del arnés de validación.

Principio de diseño: el arnés **falla en voz alta**. Nunca devuelve un número
por defecto cuando le faltan datos para calcularlo bien, porque un número
inventado con apariencia de válido es peor que una excepción.
"""

from __future__ import annotations


class ValidationError(Exception):
    """Base de todos los errores del arnés."""


class InsufficientDataError(ValidationError):
    """No hay muestra suficiente para calcular el estadístico pedido."""


class InsufficientTrialDataError(ValidationError):
    """Falta información del registro de intentos para deflactar el Sharpe.

    El DSR necesita la varianza de los Sharpe entre configuraciones probadas.
    Si el registro no la tiene, el DSR **no se puede calcular**: el arnés se
    niega en lugar de suponer un valor, porque suponerlo equivale a inflar el
    resultado justo en la dirección que conviene al que lo mira.
    """


class SuspiciousSharpeError(ValidationError):
    """El Sharpe recibido parece anualizado y debería ser por observación.

    Es el error de frecuencia clásico: pasar un Sharpe anual (p. ej. 1,8) a
    una fórmula que espera el Sharpe por observación junto a T observaciones.
    El resultado sale espectacular y no significa nada.
    """


class LeakageError(ValidationError):
    """Un pliegue tiene fuga temporal entre entrenamiento y prueba."""


class ComparisonError(ValidationError):
    """Comparación no válida: las configuraciones difieren en más de una variable."""


class RegistryFormatError(ValidationError):
    """El registro de intentos no tiene el formato esperado."""


class FrictionError(ValidationError):
    """La fricción no está medida, o el backtest no la aplicó."""
