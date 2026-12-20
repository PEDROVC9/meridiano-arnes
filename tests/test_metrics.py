"""Verificación de PSR, DSR, máximo esperado y MinTRL.

CÓMO ESTÁ ANCLADA ESTA VERIFICACIÓN, y por qué no se ancla donde se dijo
----------------------------------------------------------------------
El plan inicial decía "verificado contra el ejemplo de AFML §7.4.1". Esa
referencia venía de la librería ``purged-cross-validation``, que afirma ser
"numerically exact to the worked example in §7.4.1" **sin publicar ni un
número**: ni Sharpe, ni T, ni asimetría, ni curtosis, ni resultado. Además, el
§7.4 del capítulo 7 de AFML es la clase *Purged K-Fold*; el DSR pertenece al
material de estadísticos de backtest y al artículo de Bailey y López de Prado
(2014). Así que esa cita no sirve como ancla de verificación.

Lo que se usa en su lugar, por orden de fuerza:

1. **Invariantes exactos**, que no dependen de ninguna tabla:
   - ``PSR(SR) == 0.5`` para cualquier T, asimetría y curtosis.
   - ``sharpe_stderr`` con asimetría 0 y curtosis 3 se reduce a
     ``sqrt((1 + SR^2/2)/(T-1))``.
   - ``expected_max_sharpe`` escala con ``sqrt(V)``.
   - ``PSR(SR, MinTRL(SR, b, c), b) == c``, que cruza dos funciones distintas.
2. **Un vector calculado a mano**, con la aritmética escrita en el test para que
   se pueda auditar sin ejecutar nada.
3. **Monotonías y casos límite**, que detectan errores de signo y de peso.

Queda pendiente, y está anotado en ARNES.md: contrastar un valor contra una
implementación independiente. El procedimiento manual está descrito allí.
"""

import math

import numpy as np
import pytest
from scipy.stats import norm

from core.validation import (
    EULER_MASCHERONI,
    InsufficientDataError,
    SuspiciousSharpeError,
    ValidationError,
    deflate_t_statistic,
    deflated_sharpe_from_returns,
    deflated_sharpe_ratio,
    deflated_t_threshold,
    effective_n_trials,
    expected_max_sharpe,
    expected_max_t_under_null,
    family_wise_p_value,
    min_track_record_length,
    moments_from_returns,
    probabilistic_sharpe_ratio,
    sharpe_ratio,
    sharpe_stderr,
    t_statistic,
)

# ---------------------------------------------------------------------------
# Sharpe y estadístico t
# ---------------------------------------------------------------------------


def test_sharpe_ratio_usa_desviacion_poblacional_por_defecto():
    """Convención del proyecto: ddof=0, como Bailey-LdP y como purgedcv."""
    r = np.array([1.0, 2.0, 3.0, 4.0])
    assert sharpe_ratio(r) == pytest.approx(r.mean() / r.std(ddof=0), rel=1e-12)
    assert sharpe_ratio(r, ddof=1) == pytest.approx(r.mean() / r.std(ddof=1), rel=1e-12)
    # El de ddof=0 es el mayor, por el factor sqrt(n/(n-1)).
    assert sharpe_ratio(r) > sharpe_ratio(r, ddof=1)


def test_los_momentos_usan_la_convencion_declarada():
    rng = np.random.default_rng(3)
    r = rng.normal(0.01, 0.1, 5_000)
    sr, skew, kurt = moments_from_returns(r)
    assert sr == pytest.approx(r.mean() / r.std(ddof=0), rel=1e-12)
    # Curtosis NO en exceso: para una normal ronda 3, no 0.
    assert kurt == pytest.approx(3.0, abs=0.25)
    assert abs(skew) < 0.15


def test_los_momentos_estan_corregidos_de_sesgo():
    """Los corregidos difieren de los crudos, y más cuanto menor la muestra."""
    rng = np.random.default_rng(11)
    r = rng.normal(0.0, 1.0, 30)
    _, skew, kurt = moments_from_returns(r)
    media, sd0 = r.mean(), r.std(ddof=0)
    skew_crudo = float(np.mean(((r - media) / sd0) ** 3))
    kurt_crudo = float(np.mean(((r - media) / sd0) ** 4))
    assert skew != pytest.approx(skew_crudo, rel=1e-6)
    assert kurt != pytest.approx(kurt_crudo, rel=1e-6)


def test_sharpe_ratio_rechaza_serie_constante():
    with pytest.raises(InsufficientDataError):
        sharpe_ratio(np.ones(50))


def test_sharpe_ratio_rechaza_muestra_minima():
    with pytest.raises(InsufficientDataError):
        sharpe_ratio([1.0])


def test_t_es_sharpe_por_raiz_de_n_con_el_mismo_ddof():
    """La igualdad sólo se cumple con ddof=1 en los dos lados.

    El t es un contraste de la media y usa su estimador canónico (ddof=1); el
    Sharpe del proyecto usa ddof=0. La asimetría es deliberada y está
    documentada en `sharpe_ratio`.
    """
    r = np.array([3.0, -1.0] * 40)
    assert t_statistic(r) == pytest.approx(sharpe_ratio(r, ddof=1) * math.sqrt(r.size))
    assert t_statistic(r) != pytest.approx(sharpe_ratio(r) * math.sqrt(r.size))


# ---------------------------------------------------------------------------
# Error típico del Sharpe
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sharpe", [0.0, 0.05, 0.2, 0.5, 0.9])
@pytest.mark.parametrize("n_obs", [50, 251, 1001])
def test_stderr_se_reduce_al_caso_normal(sharpe, n_obs):
    """Con asimetría 0 y curtosis 3: sqrt((1 + SR^2/2)/(T-1))."""
    esperado = math.sqrt((1.0 + sharpe**2 / 2.0) / (n_obs - 1))
    assert sharpe_stderr(sharpe, n_obs) == pytest.approx(esperado, rel=1e-12)


def test_stderr_vector_calculado_a_mano():
    """SR=0.1, T=1001, asimetría 0, curtosis 3.

    numerador = 1 - 0*0.1 + ((3-1)/4)*0.1^2 = 1 + 0.5*0.01 = 1.005
    stderr    = sqrt(1.005/1000)
    """
    assert sharpe_stderr(0.1, 1001) == pytest.approx(
        math.sqrt(1.005 / 1000.0), rel=1e-12
    )


def test_stderr_detecta_curtosis_en_exceso():
    """Pasar la curtosis EN EXCESO (normal = 0) debe acabar en error, no en un número.

    numerador = 1 - 0*2.5 + ((0-1)/4)*2.5^2 = 1 - 1.5625 = -0.5625 < 0
    """
    with pytest.raises(ValidationError, match="varianza no positiva"):
        sharpe_stderr(2.5, 500, skew=0.0, kurtosis=0.0, allow_extreme=True)


def test_guarda_de_frecuencia_rechaza_sharpe_anualizado():
    with pytest.raises(SuspiciousSharpeError, match="ANUALIZADO"):
        sharpe_stderr(1.8, 252)


def test_guarda_de_frecuencia_se_puede_desactivar():
    assert sharpe_stderr(1.8, 252, allow_extreme=True) > 0.0


# ---------------------------------------------------------------------------
# PSR
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sharpe", [0.02, 0.1, 0.4])
@pytest.mark.parametrize("skew", [-0.5, 0.0, 0.5])
@pytest.mark.parametrize("kurtosis", [3.0, 5.0])
def test_psr_con_referencia_igual_al_observado_es_un_medio(sharpe, skew, kurtosis):
    """Invariante exacto: PSR(SR) = Phi(0) = 0.5, siempre."""
    psr = probabilistic_sharpe_ratio(
        sharpe, 500, benchmark=sharpe, skew=skew, kurtosis=kurtosis
    )
    assert psr == pytest.approx(0.5, abs=1e-12)


def test_psr_vector_calculado_a_mano():
    """SR=0.1, T=1001, referencia 0, normal.

    stderr = sqrt(1.005/1000) = 0.03170173...
    z      = 0.1 / 0.03170173 = 3.154401...
    Phi(3.1544) ~ 0.999196   (tabla normal, interpolando entre 3.15 y 3.16)
    """
    psr = probabilistic_sharpe_ratio(0.1, 1001)
    assert psr == pytest.approx(0.999196, abs=1e-5)


def test_psr_crece_con_el_sharpe_y_con_la_muestra():
    base = probabilistic_sharpe_ratio(0.1, 500)
    assert probabilistic_sharpe_ratio(0.2, 500) > base
    assert probabilistic_sharpe_ratio(0.1, 2000) > base


# ---------------------------------------------------------------------------
# MinTRL
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sharpe", [0.05, 0.1, 0.3])
@pytest.mark.parametrize("confidence", [0.90, 0.95, 0.99])
def test_mintrl_cierra_el_circulo_con_psr(sharpe, confidence):
    """Con T = MinTRL, el PSR vale exactamente la confianza pedida.

    Cruza dos funciones independientes: si una tiene el álgebra mal, no cuadran.
    """
    t = min_track_record_length(sharpe, confidence=confidence)
    assert isinstance(t, int)
    # Al redondear hacia arriba, T >= T_exacto, y el PSR crece con T.
    assert probabilistic_sharpe_ratio(sharpe, t) >= confidence - 1e-9
    # Y es ajustado: una observación menos ya no llega.
    assert probabilistic_sharpe_ratio(sharpe, t - 1) < confidence


def test_mintrl_exige_superar_la_referencia():
    with pytest.raises(ValidationError, match="no supera"):
        min_track_record_length(0.05, benchmark=0.10)


# ---------------------------------------------------------------------------
# Máximo esperado del Sharpe
# ---------------------------------------------------------------------------


def test_max_esperado_escala_con_la_raiz_de_la_varianza():
    """Invariante exacto: cuadruplicar V duplica SR0."""
    a = expected_max_sharpe(0.01, 100)
    b = expected_max_sharpe(0.04, 100)
    assert b == pytest.approx(2.0 * a, rel=1e-12)


def test_max_esperado_es_cero_sin_dispersion():
    assert expected_max_sharpe(0.0, 1000) == 0.0


@pytest.mark.parametrize("n", [2, 5, 50, 500, 5000, 100_000])
def test_max_esperado_crece_con_los_intentos(n):
    assert expected_max_sharpe(0.04, n) > 0.0
    if n > 2:
        assert expected_max_sharpe(0.04, n) > expected_max_sharpe(0.04, n - 1)


def test_max_esperado_vector_calculado_a_mano():
    """V=1, N=10.

    Phi^-1(1 - 1/10)      = Phi^-1(0.9)        = 1.2815516
    Phi^-1(1 - 1/(10*e))  = Phi^-1(0.9632121)  = 1.789270   (tabla, interpolado)
    gamma                 = 0.5772157

    SR0 = (1 - gamma)*1.2815516 + gamma*1.789270
        = 0.4227843*1.2815516 + 0.5772157*1.789270
        = 0.541817 + 1.032798
        = 1.574615

    La tolerancia es holgada porque el segundo cuantil está interpolado a mano,
    pero discrimina lo que tiene que discriminar: intercambiar los pesos
    (1-gamma) y gamma daría 1.496, que queda fuera.
    """
    assert expected_max_sharpe(1.0, 10) == pytest.approx(1.5746, abs=2e-3)


def test_max_esperado_con_un_solo_intento_es_cero():
    """Con un intento no hay sesgo de selección que deflactar.

    Una hipótesis pre-registrada y probada una vez fuera de muestra es el caso
    más limpio que existe: el DSR debe reducirse al PSR frente a cero, no
    negarse a puntuarla.
    """
    assert expected_max_sharpe(0.04, 1) == 0.0
    assert expected_max_t_under_null(1) == 0.0


def test_max_esperado_rechaza_cero_intentos():
    with pytest.raises(ValidationError, match="n_trials"):
        expected_max_sharpe(0.04, 0)


def test_dsr_con_un_intento_es_el_psr_frente_a_cero():
    rng = np.random.default_rng(5)
    r = rng.normal(0.002, 0.01, 500)
    sr, skew, kurt = moments_from_returns(r)
    esperado = probabilistic_sharpe_ratio(
        sr, r.size, benchmark=0.0, skew=skew, kurtosis=kurt
    )
    obtenido = deflated_sharpe_from_returns(r, n_trials=1, sharpe_variance=0.04)
    assert obtenido.sharpe_benchmark == 0.0
    assert obtenido.dsr == pytest.approx(esperado, rel=1e-12)


def test_max_esperado_rechaza_varianza_negativa():
    with pytest.raises(ValidationError, match="negativa"):
        expected_max_sharpe(-0.01, 10)


def test_max_esperado_usa_isf_y_no_pierde_la_cola():
    """Con N muy grande, Phi^-1(1-1/N) se rompe si se calcula como ppf(1-1/N).

    Con N = 10^17, ``1 - 1/N`` se redondea a 1.0 en coma flotante y ``ppf``
    devuelve infinito. ``isf(1/N)`` sigue siendo finito.
    """
    valor = expected_max_sharpe(0.04, 10**17)
    assert math.isfinite(valor)
    assert valor > expected_max_sharpe(0.04, 10**6)


# ---------------------------------------------------------------------------
# DSR
# ---------------------------------------------------------------------------


def test_dsr_sin_dispersion_coincide_con_psr_contra_cero():
    """Si V=0, SR0=0 y el DSR es el PSR frente a cero."""
    resultado = deflated_sharpe_ratio(0.2, 500, n_trials=100, sharpe_variance=0.0)
    assert resultado.sharpe_benchmark == 0.0
    assert resultado.dsr == pytest.approx(probabilistic_sharpe_ratio(0.2, 500), rel=1e-12)


def test_dsr_baja_al_declarar_mas_intentos():
    """El resultado es el mismo; lo que cambia es cuántas veces lo buscaste."""
    pocos = deflated_sharpe_ratio(0.3, 500, n_trials=5, sharpe_variance=0.04).dsr
    muchos = deflated_sharpe_ratio(0.3, 500, n_trials=5000, sharpe_variance=0.04).dsr
    assert muchos < pocos


def test_dsr_baja_con_mas_dispersion_entre_intentos():
    poca = deflated_sharpe_ratio(0.3, 500, n_trials=100, sharpe_variance=0.01).dsr
    mucha = deflated_sharpe_ratio(0.3, 500, n_trials=100, sharpe_variance=0.09).dsr
    assert mucha < poca


def test_dsr_es_una_probabilidad():
    r = deflated_sharpe_ratio(0.25, 400, n_trials=200, sharpe_variance=0.02)
    assert 0.0 <= r.dsr <= 1.0


def test_dsr_expone_todas_sus_entradas():
    r = deflated_sharpe_ratio(
        0.25, 400, n_trials=200, sharpe_variance=0.02, skew=-0.3, kurtosis=4.0
    )
    assert r.n_obs == 400
    assert r.n_trials == 200
    assert r.sharpe_variance == 0.02
    assert r.skew == -0.3
    assert r.kurtosis == 4.0
    assert "SR0" in str(r)


def test_dsr_desde_retornos_calcula_curtosis_no_en_exceso():
    """Una serie normal debe dar curtosis cercana a 3, no a 0."""
    rng = np.random.default_rng(7)
    r = rng.normal(0.01, 0.1, size=4000)
    resultado = deflated_sharpe_from_returns(r, n_trials=50, sharpe_variance=0.01)
    assert resultado.kurtosis == pytest.approx(3.0, abs=0.3)
    assert abs(resultado.skew) < 0.2


# ---------------------------------------------------------------------------
# Intentos efectivos
# ---------------------------------------------------------------------------


def test_intentos_identicos_valen_uno():
    """Si todas las variantes dan lo mismo, están máximamente correlacionadas."""
    assert effective_n_trials(np.full(50, 0.02)) == 1


def test_una_secuencia_alterna_no_se_reduce():
    """Caso determinista: la autocorrelación de orden 1 es negativa.

    El estimador corta en el primer retardo no positivo, así que tau = 1 y los
    intentos efectivos son todos.
    """
    alterna = np.array([0.05 if i % 2 == 0 else -0.05 for i in range(40)])
    assert effective_n_trials(alterna) == 40


def test_una_rampa_se_reduce_mucho():
    """Una rampa monótona es lo que produce un barrido de vecinos."""
    rampa = np.linspace(0.0, 0.1, 240)
    n_eff = effective_n_trials(rampa)
    assert 1 <= n_eff < 240
    assert n_eff / 240 < 0.5


def test_el_orden_cambia_el_resultado_y_esa_es_la_cautela():
    """La misma información, dos órdenes, dos respuestas.

    El orden natural de una rejilla es INDULGENTE y el aleatorizado EXIGENTE. Es
    una palanca que el investigador controla, y apunta en la dirección que le
    conviene: de ahí que el método exija el orden real de ejecución y el fichero
    comprometido en Git antes de evaluar.
    """
    rampa = np.linspace(0.0, 0.1, 200)
    mezclada = rampa.copy()
    np.random.default_rng(7).shuffle(mezclada)
    assert effective_n_trials(mezclada) > effective_n_trials(rampa)


@pytest.mark.parametrize("n", [1, 2])
def test_con_una_o_dos_observaciones_se_devuelve_el_recuento(n):
    """No hay autocorrelación que estimar: se conserva la opción conservadora."""
    assert effective_n_trials(np.full(n, 0.03)) == n


def test_el_resultado_esta_acotado():
    rng = np.random.default_rng(1)
    for n in (5, 50, 500):
        n_eff = effective_n_trials(rng.normal(0.0, 0.05, n))
        assert 1 <= n_eff <= n


def test_intentos_efectivos_rechaza_entradas_imposibles():
    with pytest.raises(InsufficientDataError):
        effective_n_trials(np.array([]))
    with pytest.raises(ValidationError, match="no finitos"):
        effective_n_trials(np.array([0.1, np.nan, 0.2]))
    with pytest.raises(ValidationError, match="unidimensional"):
        effective_n_trials(np.zeros((4, 4)))
    with pytest.raises(ValidationError, match="método desconocido"):
        effective_n_trials(np.full(10, 0.01), method="bootstrap")


# ---------------------------------------------------------------------------
# Deflactado del estadístico t (puerta 1)
# ---------------------------------------------------------------------------


def test_t_maximo_esperado_con_18_intentos_ya_roza_el_umbral_de_dos():
    """Con sólo 18 configuraciones, el mejor t por azar ronda 1,85.

    Es el argumento entero de la puerta 1 deflactada: el umbral de 2,0 sin
    corregir está a un suspiro de lo que entrega el puro azar en cuanto se
    prueban unas cuantas cosas.
    """
    assert expected_max_t_under_null(18) == pytest.approx(1.854, abs=0.01)


def test_t_maximo_esperado_es_el_sharpe_maximo_con_varianza_uno():
    """Coherencia entre la puerta 1 y la puerta 6: misma expresión de extremos."""
    for n in (2, 10, 500, 10_000):
        assert expected_max_t_under_null(n) == pytest.approx(
            expected_max_sharpe(1.0, n), rel=1e-12
        )


def test_t_maximo_esperado_crece_con_los_intentos():
    assert (
        expected_max_t_under_null(10_000)
        > expected_max_t_under_null(1_000)
        > expected_max_t_under_null(100)
        > expected_max_t_under_null(10)
    )


@pytest.mark.parametrize("n", [1, 2, 5, 18, 240, 5_000, 1_000_000])
def test_umbral_deflactado_coincide_con_la_definicion_directa(n):
    """Comprueba la versión numéricamente estable contra la fórmula ingenua.

    La implementación usa ``expm1``/``log1p`` para que no se pierda precisión
    con N grande; este test verifica que coincide con ``1-(1-alpha)^(1/N)``.
    """
    alpha = 0.05
    p_directo = 1.0 - (1.0 - alpha) ** (1.0 / n)
    assert deflated_t_threshold(n, alpha=alpha) == pytest.approx(
        norm.isf(p_directo), rel=1e-9
    )


def test_umbral_deflactado_con_un_intento_es_el_test_de_una_cola():
    assert deflated_t_threshold(1, alpha=0.05) == pytest.approx(norm.isf(0.05), rel=1e-12)


def test_umbral_deflactado_crece_con_los_intentos():
    assert deflated_t_threshold(5_000) > deflated_t_threshold(240) > deflated_t_threshold(18)


def test_umbral_deflactado_rechaza_entradas_imposibles():
    with pytest.raises(ValidationError, match="n_trials"):
        deflated_t_threshold(0)
    with pytest.raises(ValidationError, match="alpha"):
        deflated_t_threshold(10, alpha=1.5)


@pytest.mark.parametrize("t,n", [(2.0, 1), (2.0, 18), (4.0, 5_000), (-1.0, 10), (0.0, 3)])
def test_p_de_la_familia_coincide_con_la_definicion_directa(t, n):
    p_individual = float(norm.sf(t))
    esperado = 1.0 - (1.0 - p_individual) ** n
    assert family_wise_p_value(t, n) == pytest.approx(esperado, rel=1e-9, abs=1e-12)


def test_un_t_de_dos_es_practicamente_suerte_garantizada_tras_un_cribado():
    """Con 5.000 configuraciones, ver un t de 2,0 en alguna es casi seguro."""
    assert family_wise_p_value(2.0, 5_000) > 0.99
    # Con un solo intento, el mismo t es el ~2,3 % de siempre.
    assert family_wise_p_value(2.0, 1) == pytest.approx(0.02275, abs=1e-4)


def test_el_umbral_aplicado_es_el_mas_exigente_de_los_dos():
    """Con un intento manda el base (2,0); con muchos, el deflactado."""
    pocos = deflate_t_statistic(3.0, 1)
    assert pocos.threshold_deflated < 2.0
    assert pocos.threshold == 2.0
    assert pocos.passed

    muchos = deflate_t_statistic(3.0, 5_000)
    assert muchos.threshold_deflated > 4.0
    assert muchos.threshold == muchos.threshold_deflated
    assert not muchos.passed


def test_el_resultado_del_t_deflactado_expone_su_cuenta():
    r = deflate_t_statistic(4.5, 1_000, threshold_base=2.0, alpha=0.05)
    assert r.n_trials == 1_000
    assert r.alpha == 0.05
    assert r.expected_max_under_null > 0.0
    assert 0.0 <= r.family_wise_p <= 1.0
    assert "Šidák" in str(r)


def test_el_mismo_t_pasa_o_falla_segun_cuantas_veces_lo_buscaste():
    """El dato no cambia; cambia lo que sabes sobre cómo lo encontraste."""
    t = 3.5
    assert deflate_t_statistic(t, 10).passed
    assert not deflate_t_statistic(t, 100_000).passed


def test_dsr_una_estrategia_sin_edge_y_muchos_intentos_no_pasa_la_puerta():
    """El caso que justifica toda la puerta 6.

    Un Sharpe modesto, buscado entre muchas configuraciones dispersas, no debe
    superar 0,95.
    """
    resultado = deflated_sharpe_ratio(
        0.08, 250, n_trials=5000, sharpe_variance=0.09
    )
    assert resultado.dsr < 0.95
