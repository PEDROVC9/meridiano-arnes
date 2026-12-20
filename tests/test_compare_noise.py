"""Guardas de comparación y suelo de ruido."""

import numpy as np
import pytest

from core.validation import (
    ComparisonError,
    InsufficientDataError,
    ValidationError,
    assert_single_variable,
    bootstrap_noise_floor,
    paired_subset_check,
)

BASE = {"umbral": 0.6, "lookback": 24, "stop": 2.0}


# ---------------------------------------------------------------------------
# Una sola variable
# ---------------------------------------------------------------------------


def test_devuelve_la_variable_que_cambia():
    candidata = dict(BASE, umbral=0.7)
    assert assert_single_variable(BASE, candidata) == "umbral"


def test_rechaza_dos_variables_a_la_vez():
    candidata = dict(BASE, umbral=0.7, lookback=48)
    with pytest.raises(ComparisonError, match="difieren en 2 variables"):
        assert_single_variable(BASE, candidata)


def test_el_mensaje_dice_que_cambio():
    candidata = dict(BASE, umbral=0.7, stop=3.0)
    with pytest.raises(ComparisonError, match="umbral"):
        assert_single_variable(BASE, candidata)


def test_rechaza_configuraciones_identicas():
    with pytest.raises(ComparisonError, match="idénticas"):
        assert_single_variable(BASE, dict(BASE))


def test_rechaza_claves_distintas():
    candidata = {"umbral": 0.6, "lookback": 24, "trailing": 1.0}
    with pytest.raises(ComparisonError, match="mismas claves"):
        assert_single_variable(BASE, candidata)


def test_ignora_las_claves_indicadas():
    candidata = dict(BASE, umbral=0.7, semilla=99)
    referencia = dict(BASE, semilla=1)
    assert assert_single_variable(referencia, candidata, ignore=["semilla"]) == "umbral"


# ---------------------------------------------------------------------------
# Comparaciones pareadas
# ---------------------------------------------------------------------------


def test_un_subconjunto_estricto_esta_pareado():
    """Quitar una hora identificada deja las demás operaciones intactas."""
    resultado = paired_subset_check(["t1", "t2", "t3", "t4"], ["t1", "t3", "t4"])
    assert resultado.is_paired
    assert resultado.removed == ("t2",)
    assert resultado.added == ()
    assert resultado.exempt_from_noise_floor
    assert "Exenta" in str(resultado)


def test_si_anade_operaciones_deja_de_estar_pareado():
    resultado = paired_subset_check(["t1", "t2"], ["t1", "t3"])
    assert not resultado.is_paired
    assert resultado.removed == ("t2",)
    assert resultado.added == ("t3",)
    assert not resultado.exempt_from_noise_floor
    assert "NO pareada" in str(resultado)


def test_conjuntos_iguales_no_estan_pareados_porque_no_hay_nada_que_comparar():
    resultado = paired_subset_check(["t1", "t2"], ["t1", "t2"])
    assert not resultado.is_paired


# ---------------------------------------------------------------------------
# Suelo de ruido
# ---------------------------------------------------------------------------


def test_el_suelo_de_ruido_es_del_orden_del_error_de_la_media():
    """80 operaciones alternando +3 y -1: media 1, sd ~2,01.

    La diferencia entre dos remuestreos tiene desviación
    sd*sqrt(2/n) = 2,01*0,158 = 0,318, así que el percentil 95 de su valor
    absoluto ronda 1,96*0,318 = 0,62.
    """
    r = np.array([3.0, -1.0] * 40)
    suelo = bootstrap_noise_floor(r, n_bootstrap=20_000, seed=1)
    assert 0.3 < suelo.absolute < 1.0
    assert 0.3 < suelo.relative < 1.0
    assert suelo.n_trades == 80
    assert "suelo de ruido" in str(suelo)


def test_una_diferencia_por_debajo_del_suelo_no_es_concluyente():
    r = np.array([3.0, -1.0] * 40)
    suelo = bootstrap_noise_floor(r, n_bootstrap=20_000, seed=1)
    assert not suelo.is_conclusive(suelo.absolute * 0.5)
    assert suelo.is_conclusive(suelo.absolute * 1.5)


def test_una_comparacion_pareada_esta_exenta_del_suelo():
    """Es la excepción del método: en pareadas el error común se cancela."""
    r = np.array([3.0, -1.0] * 40)
    suelo = bootstrap_noise_floor(r, n_bootstrap=20_000, seed=1)
    assert suelo.is_conclusive(suelo.absolute * 0.01, paired=True)


def test_es_reproducible_con_la_misma_semilla():
    r = np.array([3.0, -1.0] * 40)
    a = bootstrap_noise_floor(r, n_bootstrap=5_000, seed=7).absolute
    b = bootstrap_noise_floor(r, n_bootstrap=5_000, seed=7).absolute
    assert a == pytest.approx(b)


def test_rechaza_muestras_minusculas():
    with pytest.raises(InsufficientDataError):
        bootstrap_noise_floor(np.array([1.0, 2.0, 3.0]))


def test_rechaza_pocos_remuestreos():
    with pytest.raises(ValidationError, match="n_bootstrap"):
        bootstrap_noise_floor(np.arange(50.0), n_bootstrap=10)


def test_rechaza_un_percentil_absurdo():
    with pytest.raises(ValidationError, match="quantile"):
        bootstrap_noise_floor(np.arange(50.0), quantile=0.3)
