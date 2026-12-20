"""Contraste contra una implementación independiente: ``purgedcv``.

Por qué existe este fichero
---------------------------
Los invariantes analíticos y los vectores calculados a mano de
``test_metrics.py`` demuestran que nuestra álgebra es coherente consigo misma.
No demuestran que sea la misma álgebra que usa el resto del mundo. Eso sólo lo
demuestra otra implementación, escrita por otra persona a partir de los mismos
artículos.

Lo que este contraste encontró la primera vez
---------------------------------------------
La fórmula coincidía a precisión de máquina; lo que no coincidía eran los
**estimadores de los momentos**:

- desviación típica ``ddof=0`` (ellos) contra ``ddof=1`` (nosotros),
- asimetría y curtosis corregidas de sesgo (ellos) contra la media simple de
  cubos y cuartas potencias estandarizada por ``ddof=1`` (nosotros), que no
  correspondía a **ninguna** convención estándar.

El efecto sobre el DSR era del 0,6 % al 1,9 %, siempre en la dirección de ser
más exigentes, y creciendo al encoger la muestra (13,7 % de desvío en la
curtosis con n=30). Se alineó nuestra convención con la suya, que es la de los
artículos de Bailey y López de Prado. Este fichero es lo que impide que vuelva
a divergir.

Sólo se usa la **API pública** de ``purgedcv``: sus funciones privadas de
momentos sirvieron para el diagnóstico, pero atar una prueba permanente a un
``_nombre_privado`` es pedir que se rompa en la siguiente versión menor.
"""

import numpy as np
import pytest
from scipy import stats

from core.validation import (
    deflated_sharpe_from_returns,
    min_track_record_length,
    moments_from_returns,
    probabilistic_sharpe_ratio,
)

purgedcv = pytest.importorskip(
    "purgedcv",
    reason="dependencia de desarrollo; instalar con pip install -r requirements.txt",
)

#: Tras alinear las convenciones, la coincidencia debe ser de precisión de
#: máquina. Una tolerancia holgada aquí dejaría pasar justo lo que este fichero
#: existe para detectar.
TOL = 1e-12

RNG = np.random.default_rng(20261019)

CASOS: dict[str, np.ndarray] = {
    "normal n=252": RNG.normal(0.001, 0.01, 252),
    "normal n=2000": RNG.normal(0.0008, 0.012, 2000),
    "asimetrica n=500": RNG.lognormal(0.0, 0.3, 500) - 1.0,
    "colas gruesas n=1000": stats.t.rvs(df=4, size=1000, random_state=7) * 0.01 + 0.0015,
    "muestra corta n=30": RNG.normal(0.002, 0.01, 30),
    "muestra minima n=5": RNG.normal(0.003, 0.01, 5),
}

N_TRIALS = 100
VAR_SHARPE = 0.01


@pytest.mark.parametrize("nombre", list(CASOS))
def test_psr_coincide_con_purgedcv(nombre):
    r = CASOS[nombre]
    sr, skew, kurt = moments_from_returns(r)
    nuestro = probabilistic_sharpe_ratio(
        sr, r.size, benchmark=0.0, skew=skew, kurtosis=kurt
    )
    suyo = purgedcv.probabilistic_sharpe_ratio(r, 0.0)
    assert nuestro == pytest.approx(suyo, rel=TOL, abs=TOL)


@pytest.mark.parametrize("nombre", list(CASOS))
def test_psr_coincide_tambien_con_referencia_no_nula(nombre):
    r = CASOS[nombre]
    sr, skew, kurt = moments_from_returns(r)
    referencia = 0.05
    nuestro = probabilistic_sharpe_ratio(
        sr, r.size, benchmark=referencia, skew=skew, kurtosis=kurt
    )
    suyo = purgedcv.probabilistic_sharpe_ratio(r, referencia)
    assert nuestro == pytest.approx(suyo, rel=TOL, abs=TOL)


@pytest.mark.parametrize("nombre", list(CASOS))
def test_dsr_coincide_con_purgedcv(nombre):
    """La prueba que importa: de retornos a DSR, sin alinear nada a mano.

    Si los momentos volvieran a divergir, esta comparación lo cazaría, porque
    cada implementación calcula los suyos por su cuenta.
    """
    r = CASOS[nombre]
    nuestro = deflated_sharpe_from_returns(
        r, n_trials=N_TRIALS, sharpe_variance=VAR_SHARPE
    ).dsr
    suyo = purgedcv.deflated_sharpe_ratio(r, N_TRIALS, VAR_SHARPE)
    assert nuestro == pytest.approx(suyo, rel=TOL, abs=TOL)


@pytest.mark.parametrize("n_trials", [1, 2, 10, 100, 5_000, 1_000_000])
def test_dsr_coincide_para_todo_el_rango_de_intentos(n_trials):
    """Cubre N=1 (sin deflactar) y N enorme, donde la cola pierde precisión.

    El N grande es el que valida el uso de ``norm.isf`` en lugar de
    ``norm.ppf(1-q)``: si alguien lo cambiara, aquí se vería.
    """
    r = CASOS["normal n=2000"]
    nuestro = deflated_sharpe_from_returns(
        r, n_trials=n_trials, sharpe_variance=VAR_SHARPE
    ).dsr
    suyo = purgedcv.deflated_sharpe_ratio(r, n_trials, VAR_SHARPE)
    assert nuestro == pytest.approx(suyo, rel=TOL, abs=TOL)


@pytest.mark.parametrize("var_sharpe", [0.0, 0.0001, 0.01, 0.25])
def test_dsr_coincide_para_todo_el_rango_de_dispersion(var_sharpe):
    r = CASOS["normal n=252"]
    nuestro = deflated_sharpe_from_returns(
        r, n_trials=N_TRIALS, sharpe_variance=var_sharpe
    ).dsr
    suyo = purgedcv.deflated_sharpe_ratio(r, N_TRIALS, var_sharpe)
    assert nuestro == pytest.approx(suyo, rel=TOL, abs=TOL)


@pytest.mark.parametrize("nombre", ["normal n=252", "normal n=2000", "asimetrica n=500"])
@pytest.mark.parametrize("alpha", [0.01, 0.05, 0.10])
def test_mintrl_coincide_con_purgedcv(nombre, alpha):
    """Misma fórmula y mismo redondeo hacia arriba."""
    r = CASOS[nombre]
    sr, skew, kurt = moments_from_returns(r)
    if sr <= 0.0:
        pytest.skip("Sharpe no positivo: MinTRL no está definido")
    nuestro = min_track_record_length(
        sr, benchmark=0.0, confidence=1.0 - alpha, skew=skew, kurtosis=kurt
    )
    suyo = purgedcv.min_track_record_length(sr, 0.0, alpha, skew, kurt)
    assert float(nuestro) == pytest.approx(float(suyo), rel=TOL, abs=TOL)


SECUENCIAS: dict[str, np.ndarray] = {
    "rampa 240": np.linspace(0.0, 0.1, 240),
    "identicas 50": np.full(50, 0.02),
    "alterna 40": np.array([0.05 if i % 2 == 0 else -0.05 for i in range(40)]),
    "aleatoria 200": RNG.normal(0.02, 0.03, 200),
    "dos valores": np.array([0.01, 0.03]),
}


@pytest.mark.parametrize("nombre", list(SECUENCIAS))
def test_intentos_efectivos_coinciden_con_purgedcv(nombre):
    """Nuestro estimador es propio; el suyo es la referencia independiente.

    Tiene que dar el mismo entero: es el mismo tiempo de autocorrelación
    integrado con la regla de la secuencia inicial positiva.
    """
    serie = SECUENCIAS[nombre]
    from core.validation import effective_n_trials

    assert effective_n_trials(serie) == purgedcv.effective_n_trials(serie)


def test_la_version_contrastada_queda_registrada():
    """Si purgedcv cambia de versión mayor, conviene releer su implementación.

    No falla por una versión distinta: avisa de contra qué se contrastó.
    """
    contrastada = "0.1.11"
    instalada = getattr(purgedcv, "__version__", "desconocida")
    if instalada != contrastada:
        pytest.skip(
            f"purgedcv {instalada} instalada, el contraste se hizo contra "
            f"{contrastada}: relee su implementación de momentos antes de "
            f"confiar en esta comparación"
        )
    assert instalada == contrastada
