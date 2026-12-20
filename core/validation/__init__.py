"""Arnés de validación de MERIDIANO.

Ninguna hipótesis llega a producción sin pasar las seis puertas de
:mod:`core.validation.gates`. El orden de uso es el de la escalera del método:

1. Medir la fricción  ->  :class:`~core.validation.gates.Friction`
2. Cribar             ->  (fuera de este paquete; ``vectorbt``)
3. Walk-forward       ->  :class:`~core.validation.splitters.PurgedKFold`
4. CPCV               ->  :class:`~core.validation.splitters.CombinatorialPurgedCV`
5. PBO y permutación  ->  :mod:`core.validation.significance`
6. DSR                ->  :mod:`core.validation.metrics` + :mod:`core.validation.trials`
7. Veredicto          ->  :func:`~core.validation.gates.evaluate_gates`
"""

from __future__ import annotations

from .compare import PairedCheck, assert_single_variable, paired_subset_check
from .errors import (
    ComparisonError,
    FrictionError,
    InsufficientDataError,
    InsufficientTrialDataError,
    LeakageError,
    RegistryFormatError,
    SuspiciousSharpeError,
    ValidationError,
)
from .gates import Fold, Friction, GateResult, Trade, Verdict, evaluate_gates
from .metrics import (
    EULER_MASCHERONI,
    DeflatedSharpeResult,
    DeflatedTResult,
    deflate_t_statistic,
    deflated_sharpe_from_returns,
    deflated_sharpe_ratio,
    deflated_t_threshold,
    effective_n_trials,
    expected_max_sharpe,
    expected_max_t_under_null,
    family_wise_p_value,
    max_trials_for_backtest,
    min_track_record_length,
    minimum_backtest_length,
    moments_from_returns,
    probabilistic_sharpe_ratio,
    sharpe_ratio,
    sharpe_stderr,
    t_statistic,
)
from .noise import NoiseFloor, bootstrap_noise_floor
from .significance import (
    PBOResult,
    PermutationResult,
    block_permutation_test,
    median_holding_length,
    probability_of_backtest_overfitting,
)
from .splitters import (
    CombinatorialPurgedCV,
    PurgedKFold,
    Split,
    assert_no_temporal_leakage,
    overlap_fraction,
)
from .trials import EXPECTED_COLUMNS, Trial, TrialRegistry

__all__ = [
    # errores
    "ValidationError",
    "InsufficientDataError",
    "InsufficientTrialDataError",
    "SuspiciousSharpeError",
    "LeakageError",
    "ComparisonError",
    "RegistryFormatError",
    "FrictionError",
    # métricas
    "EULER_MASCHERONI",
    "sharpe_ratio",
    "moments_from_returns",
    "t_statistic",
    "sharpe_stderr",
    "probabilistic_sharpe_ratio",
    "min_track_record_length",
    "minimum_backtest_length",
    "max_trials_for_backtest",
    "expected_max_sharpe",
    "deflated_sharpe_ratio",
    "deflated_sharpe_from_returns",
    "DeflatedSharpeResult",
    "effective_n_trials",
    "expected_max_t_under_null",
    "deflated_t_threshold",
    "family_wise_p_value",
    "deflate_t_statistic",
    "DeflatedTResult",
    # particionadores
    "Split",
    "PurgedKFold",
    "CombinatorialPurgedCV",
    "assert_no_temporal_leakage",
    "overlap_fraction",
    # significancia
    "PBOResult",
    "PermutationResult",
    "probability_of_backtest_overfitting",
    "block_permutation_test",
    "median_holding_length",
    # ruido
    "NoiseFloor",
    "bootstrap_noise_floor",
    # comparación
    "assert_single_variable",
    "paired_subset_check",
    "PairedCheck",
    # registro
    "Trial",
    "TrialRegistry",
    "EXPECTED_COLUMNS",
    # puertas
    "Friction",
    "Trade",
    "Fold",
    "GateResult",
    "Verdict",
    "evaluate_gates",
]
