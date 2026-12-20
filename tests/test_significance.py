"""PBO por CSCV y permutación por bloques.

Las pruebas de la permutación están construidas con **casos deterministas**
(posición constante, previsión perfecta) en lugar de con series aleatorias cuyo
valor p depende de la semilla. Una prueba que a veces falla es peor que ninguna:
enseña a ignorar los fallos.
"""

import numpy as np
import pytest

from core.validation import (
    InsufficientDataError,
    ValidationError,
    block_permutation_test,
    median_holding_length,
    probability_of_backtest_overfitting,
)

# ---------------------------------------------------------------------------
# PBO
# ---------------------------------------------------------------------------


def test_pbo_con_puro_ruido_ronda_un_medio():
    """Sin ningún edge, elegir la mejor dentro de muestra es echar una moneda."""
    rng = np.random.default_rng(42)
    m = rng.normal(0.0, 1.0, size=(400, 20))
    resultado = probability_of_backtest_overfitting(m, n_blocks=10)
    assert resultado.n_combinations == 252  # C(10,5)
    assert resultado.pbo > 0.3


def test_pbo_con_un_edge_plantado_es_baja():
    """Si una configuración tiene señal de verdad, elegirla funciona."""
    rng = np.random.default_rng(7)
    m = rng.normal(0.0, 1.0, size=(400, 20))
    m[:, 3] += 0.3  # Sharpe por observación de 0,3 frente a 0 del resto
    resultado = probability_of_backtest_overfitting(m, n_blocks=10)
    assert resultado.pbo < 0.1


def test_pbo_informa_de_la_degradacion():
    rng = np.random.default_rng(1)
    m = rng.normal(0.0, 1.0, size=(400, 12))
    resultado = probability_of_backtest_overfitting(m, n_blocks=10)
    assert np.isfinite(resultado.median_degradation)
    assert resultado.logits.size == resultado.n_combinations
    assert "PBO" in str(resultado)


def test_pbo_submuestreo_de_combinaciones():
    rng = np.random.default_rng(3)
    m = rng.normal(0.0, 1.0, size=(400, 10))
    resultado = probability_of_backtest_overfitting(
        m, n_blocks=12, max_combinations=50, seed=5
    )
    assert resultado.n_combinations == 50


def test_pbo_rechaza_bloques_impares():
    m = np.random.default_rng(0).normal(size=(200, 5))
    with pytest.raises(ValidationError, match="par"):
        probability_of_backtest_overfitting(m, n_blocks=9)


def test_pbo_necesita_al_menos_dos_configuraciones():
    m = np.random.default_rng(0).normal(size=(200, 1))
    with pytest.raises(ValidationError, match="ordenarlas"):
        probability_of_backtest_overfitting(m, n_blocks=8)


def test_pbo_rechaza_muestra_insuficiente():
    m = np.random.default_rng(0).normal(size=(10, 5))
    with pytest.raises(InsufficientDataError):
        probability_of_backtest_overfitting(m, n_blocks=8)


def test_pbo_acepta_una_metrica_propia():
    rng = np.random.default_rng(11)
    m = rng.normal(0.0, 1.0, size=(240, 8))

    def retorno_total(sub: np.ndarray) -> np.ndarray:
        return sub.sum(axis=0)

    resultado = probability_of_backtest_overfitting(m, n_blocks=8, metric=retorno_total)
    assert 0.0 <= resultado.pbo <= 1.0


# ---------------------------------------------------------------------------
# Longitud mediana de permanencia
# ---------------------------------------------------------------------------


def test_longitud_mediana_ignora_los_tramos_en_plano():
    # Tramos no nulos: [1,1,1] (3) y [-1,-1] (2) -> mediana 2,5 -> 2
    assert median_holding_length([0, 0, 1, 1, 1, 0, -1, -1]) == 2


def test_longitud_mediana_con_un_solo_tramo():
    assert median_holding_length([1, 1, 1, 1]) == 4


def test_longitud_mediana_sin_posiciones_es_uno():
    assert median_holding_length([0, 0, 0]) == 1
    assert median_holding_length([]) == 1


# ---------------------------------------------------------------------------
# Permutación por bloques
# ---------------------------------------------------------------------------


def test_permutacion_con_posicion_constante_da_p_igual_a_uno():
    """Caso determinista: si la posición es constante, permutar no cambia nada.

    Todas las permutaciones igualan al observado, así que p = 1 exactamente.
    Es la prueba de que el estadístico y el conteo de empates están bien.
    """
    rng = np.random.default_rng(0)
    rets = rng.normal(0.0, 0.01, size=200)
    pos = np.ones(200)
    resultado = block_permutation_test(
        pos, rets, n_permutations=1000, block_size=5, seed=1
    )
    assert resultado.p_value == pytest.approx(1.0)


def test_permutacion_con_prevision_perfecta_da_el_p_minimo():
    """Con posiciones = signo del retorno futuro, el observado es el máximo posible.

    Ninguna permutación puede superarlo y los empates son imposibles con
    retornos continuos, así que p toca su mínimo alcanzable.
    """
    rng = np.random.default_rng(2)
    rets = rng.normal(0.0, 0.01, size=200)
    pos = np.sign(rets)
    resultado = block_permutation_test(
        pos, rets, n_permutations=1000, block_size=5, seed=3
    )
    assert resultado.p_value == pytest.approx(1.0 / 1001.0)
    assert resultado.min_achievable_p == pytest.approx(1.0 / 1001.0)
    assert resultado.observed == pytest.approx(np.abs(rets).sum())


def test_permutacion_con_estadistico_sharpe():
    rng = np.random.default_rng(4)
    rets = rng.normal(0.0, 0.01, size=200)
    pos = np.sign(rets)
    resultado = block_permutation_test(
        pos, rets, n_permutations=500, block_size=4, statistic="sharpe", seed=9
    )
    assert resultado.statistic == "sharpe"
    assert resultado.p_value == pytest.approx(1.0 / 501.0)


def test_permutacion_el_p_minimo_depende_del_numero_de_permutaciones():
    rng = np.random.default_rng(5)
    rets = rng.normal(0.0, 0.01, size=200)
    pos = np.sign(rets)
    pocas = block_permutation_test(pos, rets, n_permutations=100, block_size=5, seed=1)
    muchas = block_permutation_test(pos, rets, n_permutations=2000, block_size=5, seed=1)
    assert pocas.min_achievable_p > muchas.min_achievable_p
    # Con 100 permutaciones es imposible afirmar p < 0,001.
    assert pocas.min_achievable_p > 0.001
    assert muchas.min_achievable_p < 0.001


def test_permutacion_rechaza_formas_distintas():
    with pytest.raises(ValidationError, match="misma forma"):
        block_permutation_test(np.ones(100), np.ones(99))


def test_permutacion_rechaza_pocas_permutaciones():
    rng = np.random.default_rng(6)
    with pytest.raises(ValidationError, match="demasiado bajo"):
        block_permutation_test(
            np.ones(100), rng.normal(size=100), n_permutations=50
        )


def test_permutacion_rechaza_series_cortas():
    with pytest.raises(InsufficientDataError):
        block_permutation_test(np.ones(10), np.ones(10))


def test_permutacion_rechaza_estadistico_desconocido():
    rng = np.random.default_rng(8)
    with pytest.raises(ValidationError, match="statistic"):
        block_permutation_test(
            np.ones(100), rng.normal(size=100), statistic="calmar"
        )


def test_permutacion_usa_la_permanencia_mediana_por_defecto():
    rng = np.random.default_rng(10)
    rets = rng.normal(0.0, 0.01, size=200)
    pos = np.repeat([1.0, 0.0, -1.0, 0.0], 50)
    resultado = block_permutation_test(pos, rets, n_permutations=200, seed=1)
    assert resultado.block_size == median_holding_length(pos)
