"""Longitud mínima de backtest (MinBTL) de Bailey, Borwein, López de Prado y Zhu.

Qué pregunta responde, y por qué no es la misma que MinTRL
----------------------------------------------------------
Son dos preguntas distintas y se confunden con facilidad:

- **MinTRL**: cuánta muestra hace falta para tener *potencia* suficiente para
  distinguir un Sharpe de su referencia. Es una pregunta sobre el ruido.
- **MinBTL**: cuánta muestra hace falta para que el sesgo de selección no
  *fabrique* ese Sharpe. Es una pregunta sobre cuántas veces has mirado.

Con una sola hipótesis pre-registrada, MinBTL es **cero** —no hay nada que
deflactar— y lo que manda es MinTRL. Con un cribado de mil configuraciones,
MinBTL puede exigir décadas de datos que no existen, y entonces el resultado no
es interpretable por mucha potencia que tenga.

El ancla
--------
El artículo afirma que con **2 años** de datos no deberían intentarse más de
**7** configuraciones si se quiere que un Sharpe anualizado de 1 signifique
algo. Eso se comprueba en los dos sentidos, y es el único número publicado que
sirve de referencia externa aquí.
"""

from __future__ import annotations

import math

import pytest

from core.validation.errors import ValidationError
from core.validation.metrics import (
    expected_max_t_under_null,
    max_trials_for_backtest,
    minimum_backtest_length,
)


# ---------------------------------------------------------------------------
# El ancla publicada
# ---------------------------------------------------------------------------


def test_el_ancla_del_articulo_dos_anos_son_siete_intentos():
    """Con SR* = 1 anualizado, 7 intentos exigen algo menos de 2 años."""
    anos = minimum_backtest_length(7, sharpe_objetivo=1.0)
    assert 1.85 < anos < 2.0, anos


def test_ocho_intentos_ya_no_caben_en_dos_anos():
    """El límite tiene que estar entre 7 y 8, o no es el del artículo."""
    assert minimum_backtest_length(7, sharpe_objetivo=1.0) <= 2.0
    assert minimum_backtest_length(8, sharpe_objetivo=1.0) > 2.0


def test_el_ancla_en_el_sentido_inverso():
    """Es la forma útil: tengo dos años, ¿cuántas cosas puedo probar?"""
    assert max_trials_for_backtest(2.0, sharpe_objetivo=1.0) == 7


# ---------------------------------------------------------------------------
# Que sea la misma expresión que ya usan las puertas 1 y 6
# ---------------------------------------------------------------------------


def test_reutiliza_el_banco_extremo_de_las_puertas():
    """Si MinBTL usara su propia copia, acabarían discrepando."""
    for n in (2, 7, 18, 240, 5000):
        esperado = expected_max_t_under_null(n) ** 2
        assert minimum_backtest_length(n, sharpe_objetivo=1.0) == pytest.approx(
            esperado, rel=1e-12
        )


def test_la_cota_del_articulo_dos_logaritmos():
    """El artículo da MinBTL < 2*ln(N) para SR* = 1. Es cota, no igualdad."""
    for n in (7, 50, 1000, 10**6):
        anos = minimum_backtest_length(n, sharpe_objetivo=1.0)
        assert anos < 2.0 * math.log(n), (n, anos)


# ---------------------------------------------------------------------------
# Comportamiento
# ---------------------------------------------------------------------------


def test_un_solo_intento_no_exige_nada():
    """Una hipótesis pre-registrada y probada una vez no tiene sesgo de
    selección que corregir. Lo que manda entonces es MinTRL, no esto."""
    assert minimum_backtest_length(1, sharpe_objetivo=1.0) == 0.0


def test_crece_con_el_numero_de_intentos():
    anterior = -1.0
    for n in (1, 2, 5, 10, 100, 1000, 10000):
        actual = minimum_backtest_length(n, sharpe_objetivo=1.0)
        assert actual > anterior, (n, actual, anterior)
        anterior = actual


def test_escala_con_el_inverso_del_cuadrado_del_objetivo():
    """Pedir el doble de Sharpe divide por cuatro la muestra necesaria."""
    uno = minimum_backtest_length(240, sharpe_objetivo=1.0)
    dos = minimum_backtest_length(240, sharpe_objetivo=2.0)
    assert dos == pytest.approx(uno / 4.0, rel=1e-12)

    medio = minimum_backtest_length(240, sharpe_objetivo=0.5)
    assert medio == pytest.approx(uno * 4.0, rel=1e-12)


def test_las_cifras_de_la_tabla_del_docstring():
    """Una tabla en un docstring que nadie comprueba acaba siendo mentira.
    Estas dos entradas las escribi mal a la primera: 6,8 y 9,8 en vez de
    8,0 y 13,6."""
    assert minimum_backtest_length(18, sharpe_objetivo=1.0) == pytest.approx(3.4, abs=0.05)
    assert minimum_backtest_length(240, sharpe_objetivo=1.0) == pytest.approx(8.0, abs=0.05)
    assert minimum_backtest_length(5000, sharpe_objetivo=1.0) == pytest.approx(13.6, abs=0.05)


def test_las_cifras_de_la_tabla_inversa():
    assert max_trials_for_backtest(0.5, sharpe_objetivo=1.0) == 2
    assert max_trials_for_backtest(1.0, sharpe_objetivo=1.0) == 3
    assert max_trials_for_backtest(3.0, sharpe_objetivo=1.0) == 13
    assert max_trials_for_backtest(5.0, sharpe_objetivo=1.0) == 45
    assert max_trials_for_backtest(10.0, sharpe_objetivo=1.0) == 724


# ---------------------------------------------------------------------------
# El inverso
# ---------------------------------------------------------------------------


def test_ida_y_vuelta():
    """max_trials(MinBTL(N)) tiene que devolver exactamente N."""
    for n in (2, 3, 7, 18, 50, 240, 5000):
        anos = minimum_backtest_length(n, sharpe_objetivo=1.0)
        assert max_trials_for_backtest(anos, sharpe_objetivo=1.0) == n, n


def test_el_inverso_no_decrece_con_mas_datos():
    anterior = 0
    for anos in (0.5, 1.0, 2.0, 5.0, 10.0, 30.0):
        actual = max_trials_for_backtest(anos, sharpe_objetivo=1.0)
        assert actual >= anterior, (anos, actual, anterior)
        anterior = actual


def test_con_muy_poca_muestra_solo_cabe_una_hipotesis():
    """Y eso significa pre-registrada: no hay margen para cribar nada."""
    assert max_trials_for_backtest(0.1, sharpe_objetivo=1.0) == 1


def test_el_inverso_respeta_el_objetivo():
    """Con el mismo histórico, exigir más Sharpe permite probar más cosas."""
    flojo = max_trials_for_backtest(5.0, sharpe_objetivo=0.5)
    normal = max_trials_for_backtest(5.0, sharpe_objetivo=1.0)
    exigente = max_trials_for_backtest(5.0, sharpe_objetivo=2.0)
    assert flojo < normal < exigente


def test_el_inverso_tiene_tope_y_lo_dice():
    """Con muchísima muestra el número es enorme; que no se cuelgue buscando."""
    n = max_trials_for_backtest(10_000.0, sharpe_objetivo=1.0)
    assert n >= 10**6


# ---------------------------------------------------------------------------
# Entradas inválidas
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [0, -1, -100])
def test_rechaza_intentos_no_positivos(n):
    with pytest.raises(ValidationError):
        minimum_backtest_length(n, sharpe_objetivo=1.0)


@pytest.mark.parametrize("sr", [0.0, -0.5, -10.0])
def test_rechaza_objetivo_no_positivo(sr):
    with pytest.raises(ValidationError):
        minimum_backtest_length(18, sharpe_objetivo=sr)


@pytest.mark.parametrize("anos", [0.0, -1.0])
def test_el_inverso_rechaza_muestra_no_positiva(anos):
    with pytest.raises(ValidationError):
        max_trials_for_backtest(anos, sharpe_objetivo=1.0)


@pytest.mark.parametrize("sr", [0.0, -1.0])
def test_el_inverso_rechaza_objetivo_no_positivo(sr):
    with pytest.raises(ValidationError):
        max_trials_for_backtest(2.0, sharpe_objetivo=sr)


def test_no_acepta_un_numero_de_intentos_no_entero():
    with pytest.raises((ValidationError, TypeError)):
        minimum_backtest_length(7.5, sharpe_objetivo=1.0)


# ---------------------------------------------------------------------------
# Los umbrales de muestra de H-001 salen de MinTRL, no de un numero redondo
# ---------------------------------------------------------------------------
#
# La enmienda 1 de H-001 (research/TRIALS.md) sustituye "21 periodos porque es
# una semana" por MinTRL evaluado al efecto minimo detectable. Si la convencion
# de MinTRL cambiara, esos numeros quedarian mintiendo en el registro sin que
# nadie lo notase. Esto los ancla.


def test_los_umbrales_de_muestra_de_h001_son_los_que_dice_la_enmienda():
    from core.validation import min_track_record_length

    # Entrar: efecto minimo detectable SR/periodo = 0,20
    assert min_track_record_length(0.20, benchmark=0.0, confidence=0.95) == 70
    # Evaluar: SR/periodo = 0,10, mas exigente que el filtro de entrada
    assert min_track_record_length(0.10, benchmark=0.0, confidence=0.95) == 273


def test_el_umbral_viejo_de_21_periodos_era_demasiado_laxo():
    """21 periodos solo detectan un Sharpe por periodo de ~0,4: el filtro
    admitia instrumentos con evidencia mas debil de la que la evaluacion
    (90 periodos, ~0,18) podia juzgar."""
    from core.validation import min_track_record_length

    assert min_track_record_length(0.40, benchmark=0.0, confidence=0.95) <= 21
    assert min_track_record_length(0.30, benchmark=0.0, confidence=0.95) > 21
    # Y la incoherencia: entrar exigia menos muestra que evaluar por un factor
    entrar_viejo = 21
    evaluar_viejo = 90
    assert evaluar_viejo / entrar_viejo > 4


def test_el_filtro_de_entrada_es_menos_exigente_que_la_evaluacion():
    """Tiene que ser asi, o el filtro decidiria en lugar de la evaluacion."""
    from core.validation import min_track_record_length

    entrar = min_track_record_length(0.20, benchmark=0.0, confidence=0.95)
    evaluar = min_track_record_length(0.10, benchmark=0.0, confidence=0.95)
    assert entrar < evaluar
