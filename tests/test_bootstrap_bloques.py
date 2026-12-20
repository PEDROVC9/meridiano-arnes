"""Bootstrap por bloques: el intervalo que la autocorrelacion exige.

Por que hace falta
------------------
``bootstrap_noise_floor`` remuestrea operaciones de forma independiente. Eso
vale cuando lo son. El funding NO lo es: en BTCUSDT, rho(1 liquidacion) = 0,80 y
el tiempo de autocorrelacion integrado sale 151, asi que 7.801 liquidaciones son
unas 52 observaciones independientes.

Remuestrear un dato asi de forma independiente destruye la dependencia y produce
un intervalo DEMASIADO ESTRECHO: exactamente el error que hace que una
estrategia parezca significativa cuando no lo es. El bootstrap por bloques
conserva la estructura temporal dentro de cada bloque.

La prueba que de verdad importa es la ultima: con una serie autocorrelada, el
intervalo por bloques tiene que salir MAS ANCHO que el i.i.d. Si saliera igual,
el modulo no estaria haciendo nada.
"""

from __future__ import annotations

import numpy as np
import pytest

from core.validation.errors import ValidationError
from core.validation.noise import bootstrap_bloques


def _ar1(n, phi, sigma=1.0, media=0.0, semilla=0):
    rng = np.random.default_rng(semilla)
    x, fuera = 0.0, []
    for _ in range(n):
        x = phi * x + rng.normal(0.0, sigma)
        fuera.append(media + x)
    return np.array(fuera)


def test_devuelve_un_intervalo_que_contiene_la_media():
    r = _ar1(2000, 0.0, media=1.0, semilla=1)
    b = bootstrap_bloques(r, longitud_bloque=1, seed=3)
    assert b.inferior < r.mean() < b.superior


def test_sin_autocorrelacion_el_intervalo_es_del_tamano_que_toca():
    """Con bloques de 1 esto ES el bootstrap i.i.d., y su anchura debe
    corresponder al error tipico de la media: ~2*1,96*sd/sqrt(n)."""
    r = _ar1(1500, 0.0, sigma=1.0, media=0.5, semilla=5)
    b = bootstrap_bloques(r, longitud_bloque=1, seed=7, quantile=0.95)
    esperada = 2 * 1.96 * r.std() / np.sqrt(len(r))
    assert b.anchura == pytest.approx(esperada, rel=0.15), (b.anchura, esperada)


def test_el_suelo_de_ruido_iid_sigue_existiendo_y_es_otra_pregunta():
    """bootstrap_noise_floor contesta '¿que diferencia es concluyente?';
    esto contesta '¿donde esta la media de verdad?'. No se sustituyen."""
    from core.validation.noise import bootstrap_noise_floor
    r = _ar1(800, 0.0, media=0.5, semilla=5)
    suelo = bootstrap_noise_floor(r, quantile=0.95, seed=7)
    assert suelo.absolute > 0.0


def test_con_autocorrelacion_el_intervalo_es_MAS_ANCHO():
    """La prueba que justifica el modulo entero."""
    r = _ar1(3000, 0.9, media=0.3, semilla=11)
    estrecho = bootstrap_bloques(r, longitud_bloque=1, seed=13)
    ancho = bootstrap_bloques(r, longitud_bloque=200, seed=13)
    assert ancho.anchura > 1.5 * estrecho.anchura, (
        ancho.anchura, estrecho.anchura)


def test_bloques_mas_largos_dan_intervalos_mas_anchos():
    r = _ar1(3000, 0.9, media=0.3, semilla=17)
    anchuras = [bootstrap_bloques(r, longitud_bloque=L, seed=19).anchura
                for L in (1, 10, 50, 200)]
    assert anchuras == sorted(anchuras), anchuras


def test_la_longitud_por_defecto_sale_de_la_autocorrelacion():
    """Sin longitud, la estima de la serie en lugar de inventar un numero."""
    independiente = bootstrap_bloques(_ar1(2000, 0.0, semilla=23), seed=29)
    dependiente = bootstrap_bloques(_ar1(2000, 0.9, semilla=23), seed=29)
    assert dependiente.longitud_bloque > independiente.longitud_bloque


def test_tambien_da_el_intervalo_del_sharpe():
    r = _ar1(2000, 0.5, media=0.2, semilla=31)
    b = bootstrap_bloques(r, longitud_bloque=50, seed=37)
    assert b.sharpe_inferior < b.sharpe_superior
    sharpe_observado = r.mean() / r.std()
    assert b.sharpe_inferior < sharpe_observado < b.sharpe_superior


def test_el_intervalo_del_sharpe_tambien_se_ensancha_con_los_bloques():
    r = _ar1(3000, 0.9, media=0.3, semilla=41)
    estrecho = bootstrap_bloques(r, longitud_bloque=1, seed=43)
    ancho = bootstrap_bloques(r, longitud_bloque=200, seed=43)
    a_e = estrecho.sharpe_superior - estrecho.sharpe_inferior
    a_a = ancho.sharpe_superior - ancho.sharpe_inferior
    assert a_a > 1.5 * a_e


def test_es_reproducible_con_la_misma_semilla():
    r = _ar1(1000, 0.7, semilla=47)
    a = bootstrap_bloques(r, longitud_bloque=30, seed=53)
    b = bootstrap_bloques(r, longitud_bloque=30, seed=53)
    assert (a.inferior, a.superior) == (b.inferior, b.superior)


def test_dice_si_el_cero_queda_dentro_del_intervalo():
    """Es la pregunta operativa: ¿se distingue de cero?"""
    bueno = bootstrap_bloques(_ar1(3000, 0.5, media=2.0, semilla=59),
                              longitud_bloque=20, seed=61)
    nulo = bootstrap_bloques(_ar1(3000, 0.5, media=0.0, semilla=59),
                             longitud_bloque=20, seed=61)
    assert bueno.distinto_de_cero
    assert not nulo.distinto_de_cero


@pytest.mark.parametrize("mal", [0, -5])
def test_rechaza_longitudes_de_bloque_invalidas(mal):
    with pytest.raises(ValidationError):
        bootstrap_bloques(_ar1(100, 0.0), longitud_bloque=mal)


def test_rechaza_un_bloque_mas_largo_que_la_serie():
    with pytest.raises(ValidationError):
        bootstrap_bloques(_ar1(50, 0.0), longitud_bloque=100)


def test_rechaza_una_serie_demasiado_corta():
    with pytest.raises(ValidationError):
        bootstrap_bloques([1.0, 2.0])


@pytest.mark.parametrize("q", [0.0, 1.0, 1.5])
def test_rechaza_cuantiles_imposibles(q):
    with pytest.raises(ValidationError):
        bootstrap_bloques(_ar1(500, 0.0), longitud_bloque=10, quantile=q)
