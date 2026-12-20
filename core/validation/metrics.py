"""Sharpe probabilístico (PSR), Sharpe deflactado (DSR) y longitud mínima de
historial (MinTRL).

Referencias de las fórmulas
---------------------------
- Bailey, D. y López de Prado, M. (2012), "The Sharpe Ratio Efficient Frontier",
  *Journal of Risk* — PSR y MinTRL.
- Bailey, D. y López de Prado, M. (2014), "The Deflated Sharpe Ratio: Correcting
  for Selection Bias, Backtest Overfitting and Non-Normality",
  *Journal of Portfolio Management* — DSR y máximo esperado del Sharpe.

CONVENIO DE FRECUENCIA, y es el que más errores causa
-----------------------------------------------------
Todo lo de este módulo trabaja con el Sharpe **por observación**, sin anualizar.
Si tus retornos son diarios, el Sharpe es diario y ``n_obs`` es el número de
días. Mezclar un Sharpe anualizado con un T de observaciones diarias infla el
PSR hasta hacerlo inútil, y el resultado parece perfectamente razonable.

Para evitarlo, las funciones rechazan un Sharpe con valor absoluto mayor que
``_SHARPE_SANITY_LIMIT`` salvo que se pase ``allow_extreme=True``. Un Sharpe por
observación por encima de 1 es extraordinario; casi siempre significa que
alguien pasó el anualizado.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import kurtosis as _sample_kurtosis
from scipy.stats import norm
from scipy.stats import skew as _sample_skew

from .errors import InsufficientDataError, SuspiciousSharpeError, ValidationError

#: Constante de Euler-Mascheroni, usada en el máximo esperado del Sharpe.
EULER_MASCHERONI = 0.5772156649015328606

#: Por encima de este valor absoluto, un Sharpe "por observación" es sospechoso
#: de venir anualizado.
_SHARPE_SANITY_LIMIT = 1.0


def _check_sharpe_frequency(sharpe: float, allow_extreme: bool) -> None:
    if not allow_extreme and abs(sharpe) > _SHARPE_SANITY_LIMIT:
        raise SuspiciousSharpeError(
            f"Sharpe por observación = {sharpe:.4f}, por encima del límite de "
            f"cordura {_SHARPE_SANITY_LIMIT}. Casi siempre esto significa que se "
            f"ha pasado un Sharpe ANUALIZADO a una función que espera el Sharpe "
            f"por observación. Si de verdad es por observación, pasa "
            f"allow_extreme=True."
        )


# ---------------------------------------------------------------------------
# Sharpe y su error típico
# ---------------------------------------------------------------------------


def sharpe_ratio(returns, *, ddof: int = 0) -> float:
    """Sharpe **por observación**, sin anualizar, de una serie de retornos.

    Usa desviación típica **poblacional** (``ddof=0``) por defecto, que es la
    convención de los artículos de Bailey y López de Prado y la de la
    implementación de referencia ``purgedcv``. El ``T-1`` del denominador de
    :func:`sharpe_stderr` viene de la varianza asintótica del **estimador** del
    Sharpe, no de corregir el sesgo de la desviación típica: son dos cosas
    distintas y mezclarlas fue un error que este proyecto ya cometió.

    Ojo a la asimetría deliberada con :func:`t_statistic`, que sí usa ``ddof=1``
    porque es un contraste t de la media y ése es su estimador canónico. Por eso
    ``t_statistic(r)`` **no** es ``sharpe_ratio(r) * sqrt(n)``: la igualdad sólo
    se cumple con ``sharpe_ratio(r, ddof=1)``.
    """
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1:
        raise ValidationError(f"se esperaba una serie unidimensional, llegó {r.shape}")
    if r.size < 2:
        raise InsufficientDataError(f"hacen falta al menos 2 observaciones, hay {r.size}")
    sd = r.std(ddof=ddof)
    if sd == 0.0:
        raise InsufficientDataError("desviación típica nula: el Sharpe no está definido")
    return float(r.mean() / sd)


def moments_from_returns(returns) -> tuple[float, float, float]:
    """``(sharpe, asimetría, curtosis)`` con la convención del proyecto.

    Un único sitio donde vive la convención, para que no vuelva a divergir:

    - **Sharpe** con desviación típica poblacional (``ddof=0``).
    - **Asimetría y curtosis corregidas de sesgo** (los estimadores muestrales
      de scipy con ``bias=False``).
    - **Curtosis NO en exceso**: para una normal vale 3, no 0, que es lo que
      esperan :func:`sharpe_stderr` y todo lo que cuelga de ella.

    La versión anterior tomaba la media simple de cubos y cuartas potencias pero
    estandarizando por la desviación ``ddof=1``: un híbrido que no correspondía
    a ninguna convención estándar y que desviaba el DSR hasta un 1,9 %, más
    cuanto menor la muestra.
    """
    r = np.asarray(returns, dtype=float)
    sr = sharpe_ratio(r)
    skew = float(_sample_skew(r, bias=False))
    kurt = float(_sample_kurtosis(r, bias=False, fisher=False))
    if not (np.isfinite(skew) and np.isfinite(kurt)):
        raise InsufficientDataError(
            "la serie produce momentos de orden superior no finitos"
        )
    return sr, skew, kurt


def t_statistic(values) -> float:
    """Estadístico t de la media de ``values`` frente a cero.

    Para una serie de retornos por operación, ``t = SR * sqrt(n)``, con el
    Sharpe por operación. Es el estadístico de la puerta 1.
    """
    x = np.asarray(values, dtype=float)
    if x.size < 2:
        raise InsufficientDataError(f"hacen falta al menos 2 observaciones, hay {x.size}")
    sd = x.std(ddof=1)
    if sd == 0.0:
        raise InsufficientDataError("desviación típica nula: el estadístico t no está definido")
    return float(x.mean() / (sd / math.sqrt(x.size)))


def sharpe_stderr(
    sharpe: float,
    n_obs: int,
    *,
    skew: float = 0.0,
    kurtosis: float = 3.0,
    allow_extreme: bool = False,
) -> float:
    """Error típico del estimador de Sharpe.

    .. code::

        var(SR) = (1 - g3*SR + ((g4 - 1)/4) * SR^2) / (T - 1)

    donde ``g3`` es la asimetría y ``g4`` la curtosis **NO en exceso**: para una
    normal, ``g4 = 3``, no 0. Pasar la curtosis en exceso es un error silencioso
    que cambia el resultado sin dar ningún síntoma.

    Comprobación útil: con ``skew=0`` y ``kurtosis=3`` la expresión se reduce a
    ``(1 + SR^2/2) / (T - 1)``, que es el resultado clásico para retornos
    normales e independientes.
    """
    _check_sharpe_frequency(sharpe, allow_extreme)
    if n_obs < 2:
        raise InsufficientDataError(f"hacen falta al menos 2 observaciones, hay {n_obs}")
    numerator = 1.0 - skew * sharpe + ((kurtosis - 1.0) / 4.0) * sharpe**2
    if numerator <= 0.0:
        raise ValidationError(
            f"varianza no positiva ({numerator:.6g}) para SR={sharpe:.4f}, "
            f"asimetría={skew:.4f}, curtosis={kurtosis:.4f}. Comprueba que la "
            f"curtosis no está en exceso (normal = 3, no 0)."
        )
    return math.sqrt(numerator / (n_obs - 1))


# ---------------------------------------------------------------------------
# PSR
# ---------------------------------------------------------------------------


def probabilistic_sharpe_ratio(
    sharpe: float,
    n_obs: int,
    *,
    benchmark: float = 0.0,
    skew: float = 0.0,
    kurtosis: float = 3.0,
    allow_extreme: bool = False,
) -> float:
    """Probabilidad de que el Sharpe verdadero supere ``benchmark``.

    .. code::

        PSR(SR*) = Phi( (SR - SR*) / stderr(SR) )

    ``benchmark`` va en la misma frecuencia que ``sharpe``.

    Invariante que conviene recordar: ``PSR(sharpe) == 0.5`` exactamente, para
    cualquier T, asimetría y curtosis. Es la prueba más rápida de que una
    implementación no está equivocada.
    """
    se = sharpe_stderr(
        sharpe, n_obs, skew=skew, kurtosis=kurtosis, allow_extreme=allow_extreme
    )
    return float(norm.cdf((sharpe - benchmark) / se))


def min_track_record_length(
    sharpe: float,
    *,
    benchmark: float = 0.0,
    confidence: float = 0.95,
    skew: float = 0.0,
    kurtosis: float = 3.0,
    allow_extreme: bool = False,
) -> int:
    """Observaciones mínimas para afirmar, con ``confidence``, que el Sharpe
    verdadero supera ``benchmark``.

    .. code::

        MinTRL = 1 + (1 - g3*SR + ((g4-1)/4)*SR^2) * (Z_a / (SR - SR*))^2

    Devuelve un **entero**, redondeando hacia arriba: el resultado son
    observaciones necesarias y 179,83 observaciones no existen. Es también la
    convención de ``purgedcv``.

    Sirve para decidir **antes** de empezar cuánta muestra hará falta, que es
    justo el orden que impone el método: el tamaño de muestra se fija antes de
    mirar la tabla, no después.
    """
    _check_sharpe_frequency(sharpe, allow_extreme)
    if not 0.0 < confidence < 1.0:
        raise ValidationError(f"confidence debe estar en (0,1), llegó {confidence}")
    if sharpe <= benchmark:
        raise ValidationError(
            f"el Sharpe observado ({sharpe:.4f}) no supera el de referencia "
            f"({benchmark:.4f}): MinTRL no está definido"
        )
    numerator = 1.0 - skew * sharpe + ((kurtosis - 1.0) / 4.0) * sharpe**2
    if numerator <= 0.0:
        raise ValidationError(f"varianza no positiva ({numerator:.6g})")
    z = norm.ppf(confidence)
    return int(math.ceil(1.0 + numerator * (z / (sharpe - benchmark)) ** 2))


# Tope práctico de la búsqueda inversa. Llegar aquí no significa "puedes probar
# un billón de cosas": significa que este criterio ha dejado de ser el que
# limita y el problema está en otra parte.
TOPE_INTENTOS = 10**12


def minimum_backtest_length(n_trials: int, *, sharpe_objetivo: float = 1.0) -> float:
    """Años de histórico mínimos para que ``n_trials`` intentos no fabriquen solos
    un Sharpe anualizado de ``sharpe_objetivo``.

    .. code::

        MinBTL = ( (1-gamma)*Phi^-1(1 - 1/N) + gamma*Phi^-1(1 - 1/(N*e)) )^2
                 / SR*^2

    Bailey, Borwein, López de Prado y Zhu. El numerador es exactamente el mismo
    banco de valores extremos que usan la puerta 1 y la puerta 6, y se reutiliza
    :func:`expected_max_t_under_null` en lugar de reescribirlo: dos copias de la
    misma fórmula acaban discrepando, y la que discrepa a favor se usa de excusa.

    **No es lo mismo que MinTRL, y confundirlas es el error típico.**

    - :func:`min_track_record_length` pregunta cuánta muestra hace falta para
      tener *potencia*: es una pregunta sobre el ruido.
    - Esta pregunta cuánta muestra hace falta para que el *sesgo de selección*
      no fabrique el resultado: es una pregunta sobre cuántas veces has mirado.

    Con ``n_trials = 1`` devuelve **0**: una hipótesis pre-registrada y probada
    una sola vez no tiene sesgo de selección que corregir, y entonces lo que
    manda es MinTRL. Con un cribado de mil configuraciones puede exigir décadas
    de datos que no existen, y en ese caso el resultado no es interpretable por
    mucha potencia que se tenga.

    Las cifras que conviene tener grabadas, con ``SR* = 1`` anualizado:

    .. code::

        N          MinBTL
        1          0 años      (pre-registrada: manda MinTRL)
        7          1,9 años    <- el ejemplo del artículo
        18         3,4 años
        240        8,0 años
        5.000     13,6 años

    Devuelve **años**, no observaciones, porque ``sharpe_objetivo`` es
    anualizado. Para pasarlo a observaciones, multiplica por los periodos por
    año de tu serie.

    Para la pregunta en el sentido útil —tengo este histórico, ¿cuántas cosas
    puedo probar?— está :func:`max_trials_for_backtest`.
    """
    if isinstance(n_trials, bool) or not isinstance(n_trials, int):
        raise ValidationError(
            f"n_trials debe ser un entero, llegó {n_trials!r} "
            f"({type(n_trials).__name__})"
        )
    if n_trials < 1:
        raise ValidationError(f"n_trials debe ser >= 1, llegó {n_trials}")
    if sharpe_objetivo <= 0.0:
        raise ValidationError(
            f"sharpe_objetivo debe ser > 0, llegó {sharpe_objetivo}. Pedir un "
            f"Sharpe nulo o negativo no define ninguna longitud mínima."
        )
    banco = expected_max_t_under_null(n_trials)
    return float(banco**2 / sharpe_objetivo**2)


def max_trials_for_backtest(anos: float, *, sharpe_objetivo: float = 1.0) -> int:
    """Intentos máximos que admite un histórico de ``anos`` años.

    El inverso de :func:`minimum_backtest_length`, y la forma en que la pregunta
    aparece de verdad: el histórico es el que es, y lo que hay que decidir es
    cuántas configuraciones se pueden mirar antes de que el mejor resultado deje
    de significar nada.

    La cifra del artículo: con **2 años** y ``SR* = 1``, el tope es **7**. Siete.
    No setenta, ni setecientos, que es el orden de magnitud de un cribado
    cualquiera hecho sin pensar.

    .. code::

        histórico   intentos máximos (SR* = 1)
        6 meses             2
        1 año               3
        2 años              7
        3 años             13
        5 años             45
        10 años           724
        20 años       145.785

    Lo que hay que mirar de esa tabla no son los números sino la curvatura:
    pasar de 10 a 20 años de histórico multiplica por 200 lo que se puede
    probar. El presupuesto de intentos no crece con los datos, explota con
    ellos — y al revés, recortar el histórico lo hunde. Por eso un cribado
    amplio sobre pocos años no se arregla con más potencia de cálculo.

    Esto hay que decidirlo **antes** de empezar a probar, y anotarlo en
    ``research/TRIALS.md``. Calcularlo después de ver los resultados es elegir el
    umbral a la vista del dato, que es la trampa que todo esto intenta evitar.
    """
    if anos <= 0.0:
        raise ValidationError(f"anos debe ser > 0, llegó {anos}")
    if sharpe_objetivo <= 0.0:
        raise ValidationError(
            f"sharpe_objetivo debe ser > 0, llegó {sharpe_objetivo}"
        )

    # MinBTL(N) <= anos  <=>  banco(N) <= SR* * sqrt(anos)
    objetivo = sharpe_objetivo * math.sqrt(anos)

    # La tolerancia no es cosmética: sin ella, max_trials(MinBTL(N)) devuelve
    # N-1 cuando sqrt(banco^2) pierde el último bit, y la ida y vuelta deja de
    # cerrar justo en los valores que se usan como referencia.
    margen = objetivo * (1.0 + 1e-12)

    def cabe(n: int) -> bool:
        return expected_max_t_under_null(n) <= margen

    if not cabe(2):
        # Sólo una, y eso significa pre-registrada: no hay margen para cribar.
        return 1

    alto = 2
    while cabe(alto):
        if alto >= TOPE_INTENTOS:
            return TOPE_INTENTOS
        alto = min(alto * 2, TOPE_INTENTOS)
    bajo = alto // 2

    # Invariante: cabe(bajo) y no cabe(alto).
    while alto - bajo > 1:
        medio = (bajo + alto) // 2
        if cabe(medio):
            bajo = medio
        else:
            alto = medio
    return bajo


# ---------------------------------------------------------------------------
# DSR
# ---------------------------------------------------------------------------


def expected_max_sharpe(sharpe_variance: float, n_trials: int) -> float:
    """Sharpe máximo esperado tras ``n_trials`` intentos sin ningún edge real.

    .. code::

        SR0 = sqrt(V) * ( (1 - gamma) * Phi^-1(1 - 1/N)
                          + gamma * Phi^-1(1 - 1/(N*e)) )

    con ``gamma`` la constante de Euler-Mascheroni y ``V`` la varianza de los
    Sharpe entre las configuraciones probadas.

    Esta es la cifra que explica por qué un backtest bonito no significa nada:
    probando lo suficiente, ``SR0`` sube solo, sin que exista ninguna señal.

    Nota numérica: se usa ``norm.isf(q)`` en lugar de ``norm.ppf(1-q)`` porque
    para N grande ``1 - 1/N`` se redondea a 1.0 y la segunda forma pierde toda
    la precisión en la cola.
    """
    if n_trials < 1:
        raise ValidationError(f"n_trials debe ser >= 1, llegó {n_trials}")
    if n_trials == 1:
        # Con un solo intento no hay sesgo de selección que deflactar, así que
        # el banco de referencia es cero y el DSR se reduce al PSR frente a 0.
        # La versión anterior levantaba excepción aquí, con el argumento de que
        # un único backtest no está validado por nada. El argumento estaba mal:
        # una hipótesis PRE-REGISTRADA y probada una sola vez fuera de muestra
        # es el caso más limpio que existe, no el más débil, y negarse a
        # puntuarlo hacía fallar la puerta 6 justo donde debía aprobar.
        return 0.0
    if sharpe_variance < 0.0:
        raise ValidationError(f"la varianza no puede ser negativa ({sharpe_variance})")
    if sharpe_variance == 0.0:
        return 0.0
    sd = math.sqrt(sharpe_variance)
    a = norm.isf(1.0 / n_trials)
    b = norm.isf(1.0 / (n_trials * math.e))
    return float(sd * ((1.0 - EULER_MASCHERONI) * a + EULER_MASCHERONI * b))


@dataclass(frozen=True)
class DeflatedSharpeResult:
    """Resultado del DSR, con todas las entradas a la vista.

    Se devuelven también los intermedios para que un informe pueda mostrar la
    cuenta completa. Un número sin su cuenta no es auditable.
    """

    dsr: float
    sharpe: float
    sharpe_benchmark: float
    sharpe_stderr: float
    n_obs: int
    n_trials: int
    sharpe_variance: float
    skew: float
    kurtosis: float

    def __str__(self) -> str:  # pragma: no cover - sólo presentación
        return (
            f"DSR = {self.dsr:.4f}\n"
            f"  Sharpe observado (por observación) : {self.sharpe:.6f}\n"
            f"  SR0 (máximo esperado por azar)     : {self.sharpe_benchmark:.6f}\n"
            f"  error típico del Sharpe            : {self.sharpe_stderr:.6f}\n"
            f"  observaciones (T)                  : {self.n_obs}\n"
            f"  intentos (N)                       : {self.n_trials}\n"
            f"  varianza de Sharpe entre intentos  : {self.sharpe_variance:.6f}\n"
            f"  asimetría / curtosis               : {self.skew:.4f} / {self.kurtosis:.4f}"
        )


def deflated_sharpe_ratio(
    sharpe: float,
    n_obs: int,
    n_trials: int,
    sharpe_variance: float,
    *,
    skew: float = 0.0,
    kurtosis: float = 3.0,
    allow_extreme: bool = False,
) -> DeflatedSharpeResult:
    """Sharpe deflactado: el PSR tomando como referencia el máximo esperado por azar.

    .. code::

        DSR = PSR(SR0),  SR0 = expected_max_sharpe(V, N)

    Interpretación: probabilidad de que el Sharpe verdadero supere lo que cabría
    esperar del mejor de ``N`` intentos sin ningún edge. El umbral del proyecto
    es ``DSR >= 0.95`` (puerta 6).

    ``n_trials`` sale del registro de intentos y es la **suma de variantes
    probadas**, no el número de filas del registro. Contar de menos aquí es la
    forma más fácil, y más tentadora, de aprobar la puerta 6.
    """
    sr0 = expected_max_sharpe(sharpe_variance, n_trials)
    se = sharpe_stderr(
        sharpe, n_obs, skew=skew, kurtosis=kurtosis, allow_extreme=allow_extreme
    )
    dsr = float(norm.cdf((sharpe - sr0) / se))
    return DeflatedSharpeResult(
        dsr=dsr,
        sharpe=sharpe,
        sharpe_benchmark=sr0,
        sharpe_stderr=se,
        n_obs=n_obs,
        n_trials=n_trials,
        sharpe_variance=sharpe_variance,
        skew=skew,
        kurtosis=kurtosis,
    )


def deflated_sharpe_from_returns(
    returns,
    n_trials: int,
    sharpe_variance: float,
    *,
    allow_extreme: bool = False,
) -> DeflatedSharpeResult:
    """:func:`deflated_sharpe_ratio` calculando Sharpe, asimetría y curtosis de
    la propia serie.

    La curtosis se calcula **no en exceso** (normal = 3), que es lo que esperan
    las fórmulas de este módulo.
    """
    r = np.asarray(returns, dtype=float)
    sr, skew, kurt = moments_from_returns(r)
    return deflated_sharpe_ratio(
        sr,
        r.size,
        n_trials,
        sharpe_variance,
        skew=skew,
        kurtosis=kurt,
        allow_extreme=allow_extreme,
    )


# ---------------------------------------------------------------------------
# Intentos efectivos
# ---------------------------------------------------------------------------


def effective_n_trials(trial_sharpes, *, method: str = "autocorr") -> int:
    """Cuántos intentos **independientes** hay detrás de una búsqueda correlacionada.

    El problema que resuelve
    ------------------------
    Un barrido de rejilla no son N experimentos independientes. Probar
    ``umbral = 1,50`` y ``umbral = 1,51`` sobre los mismos datos produce
    prácticamente el mismo resultado, así que contar los 240 puntos de una
    rejilla como 240 intentos **sobre-deflacta**: exige un listón mucho más alto
    del que corresponde y puede rechazar un edge real.

    Medido sobre una rejilla contigua de 240 puntos, el número efectivo baja a
    ~3, y el banco de referencia ``SR0`` pasa de 0,064 a 0,019: un factor 3,3.

    Cómo
    ----
    Tiempo de autocorrelación integrado sobre la secuencia de Sharpes **en el
    orden en que se ejecutaron los intentos**, con la regla de la secuencia
    inicial positiva (Geyer): se suman las autocorrelaciones hasta la primera
    que deja de ser positiva.

    .. code::

        tau   = 1 + 2 * sum(rho_k,  k = 1, 2, ...  mientras rho_k > 0)
        n_eff = round(n / tau),  acotado a [1, n]

    LA CAUTELA, y es importante
    ---------------------------
    El estimador depende del **orden declarado**. El orden natural de una
    rejilla (vecinos juntos) da un ``n_eff`` bajo, que es **indulgente**; un
    orden aleatorizado lo sube hacia ``n``, que es **exigente**. O sea: hay una
    palanca que el investigador controla, y apunta en la dirección que le
    conviene.

    Por eso el método exige que la secuencia sea el **orden real de ejecución**,
    guardada en un fichero lateral y **comprometida en Git antes** de evaluar
    las puertas. El histórico es la única garantía de que el orden no se eligió
    después de ver los resultados. Si no puedes garantizarlo, no uses el número
    efectivo: declara los intentos y come la deflactación completa.

    Coste: ``np.correlate`` es O(n²). Con n de unos pocos miles, décimas de
    segundo; con n de cientos de miles, replantéatelo.
    """
    if method != "autocorr":
        raise ValidationError(
            f"método desconocido {method!r}; sólo está implementado 'autocorr'"
        )
    arr = np.asarray(trial_sharpes, dtype=float)
    if arr.ndim != 1:
        raise ValidationError(
            f"se esperaba una secuencia unidimensional en orden de ejecución, "
            f"llegó {arr.ndim}-D"
        )
    if arr.size == 0:
        raise InsufficientDataError("la secuencia de Sharpes está vacía")
    if not np.isfinite(arr).all():
        raise ValidationError("la secuencia de Sharpes contiene valores no finitos")

    n = arr.size
    if n < 3:
        # Con una o dos observaciones no hay autocorrelación que estimar: se
        # devuelve el recuento, que es la opción conservadora.
        return int(n)

    centrado = arr - arr.mean()
    varianza = float(np.dot(centrado, centrado))
    if varianza == 0.0:
        # Todos los intentos dieron lo mismo: máximamente correlacionados.
        return 1

    acf = np.correlate(centrado, centrado, mode="full")[n - 1 :] / varianza
    tau = 1.0
    for k in range(1, n):
        rho = float(acf[k])
        if rho <= 0.0:
            break
        tau += 2.0 * rho

    n_eff = int(round(n / tau))
    return max(1, min(n, n_eff))


# ---------------------------------------------------------------------------
# Deflactado del estadístico t
# ---------------------------------------------------------------------------
#
# El DSR corrige el Sharpe por haber probado muchas configuraciones. El
# estadístico t sufre EXACTAMENTE el mismo sesgo de selección: si pruebas N
# cosas y te quedas con la mejor, su t no se distribuye como el t de una sola
# prueba. Pedirle 2,0 sin corregir deja la puerta abierta justo por donde entra
# el sobreajuste.


def expected_max_t_under_null(n_trials: int) -> float:
    """Estadístico t máximo esperado entre ``n_trials`` pruebas SIN ningún edge.

    Un estadístico t ya viene estandarizado, así que bajo la hipótesis nula los
    t de los distintos intentos se distribuyen aproximadamente como normales
    estándar. El máximo esperado de N normales estándar es la misma expresión de
    valores extremos que usa :func:`expected_max_sharpe` con varianza 1, lo que
    mantiene coherentes la puerta 1 y la puerta 6.

    La cifra que conviene tener grabada: con sólo **18** configuraciones
    probadas, el mejor t que cabe esperar por puro azar ronda **1,85**, casi el
    umbral de 2,0 que la puerta 1 pedía sin corregir.
    """
    return expected_max_sharpe(1.0, n_trials)


def deflated_t_threshold(n_trials: int, *, alpha: float = 0.05) -> float:
    """Umbral de t con error de tipo I controlado para TODA la familia de intentos.

    Corrección de Šidák: se exige a cada intento un nivel
    ``p = 1 - (1-alpha)^(1/N)``, de forma que la probabilidad de que **alguno**
    de los N supere el umbral por azar sea ``alpha``.

    .. code::

        N          umbral (alpha = 0,05)
        1          1,64
        18         2,77
        240        3,52
        5.000      4,26

    Dicho de otro modo: el umbral de 2,0 del estudio de MNQ es razonable para un
    puñado de hipótesis y claramente insuficiente después de un cribado.
    """
    if n_trials < 1:
        raise ValidationError(f"n_trials debe ser >= 1, llegó {n_trials}")
    if not 0.0 < alpha < 1.0:
        raise ValidationError(f"alpha debe estar en (0,1), llegó {alpha}")
    # 1 - (1-alpha)^(1/N), calculado de forma estable para N grande.
    p_por_intento = -math.expm1(math.log1p(-alpha) / n_trials)
    return float(norm.isf(p_por_intento))


def family_wise_p_value(t_stat: float, n_trials: int) -> float:
    """Probabilidad de ver un t así de grande en ALGUNO de ``n_trials`` intentos nulos.

    .. code::

        p_familia = 1 - (1 - p_individual)^N

    Es el número más interpretable de los tres: responde directamente a "¿qué
    probabilidad hay de que esto sea suerte, sabiendo cuántas veces lo busqué?".
    """
    if n_trials < 1:
        raise ValidationError(f"n_trials debe ser >= 1, llegó {n_trials}")
    p_individual = float(norm.sf(t_stat))
    if p_individual >= 1.0:
        return 1.0
    # 1 - (1-p)^N, estable cuando p es diminuto.
    return float(-math.expm1(n_trials * math.log1p(-p_individual)))


@dataclass(frozen=True)
class DeflatedTResult:
    """Estadístico t frente a su umbral deflactado por los intentos."""

    t_stat: float
    n_trials: int
    threshold_base: float
    threshold_deflated: float
    expected_max_under_null: float
    family_wise_p: float
    alpha: float

    @property
    def threshold(self) -> float:
        """El umbral que de verdad se aplica: el más exigente de los dos."""
        return max(self.threshold_base, self.threshold_deflated)

    @property
    def passed(self) -> bool:
        return self.t_stat >= self.threshold

    def __str__(self) -> str:  # pragma: no cover - sólo presentación
        return (
            f"t = {self.t_stat:.4f}  (umbral aplicado {self.threshold:.4f})\n"
            f"  intentos (N)                       : {self.n_trials}\n"
            f"  umbral base                        : {self.threshold_base:.4f}\n"
            f"  umbral deflactado (Šidák, α={self.alpha:.3f}) : "
            f"{self.threshold_deflated:.4f}\n"
            f"  t máximo esperado por azar         : {self.expected_max_under_null:.4f}\n"
            f"  p de la familia                    : {self.family_wise_p:.6f}"
        )


def deflate_t_statistic(
    t_stat: float,
    n_trials: int,
    *,
    threshold_base: float = 2.0,
    alpha: float = 0.05,
) -> DeflatedTResult:
    """Compara un t observado contra su umbral corregido por selección múltiple.

    ``threshold_base`` es el umbral del estudio de MNQ (2,0). Se aplica el más
    exigente de los dos, así que con un solo intento la puerta sigue pidiendo
    2,0 y no se relaja nunca por efecto de la corrección.

    ``n_trials`` sale del registro de intentos y es la **suma de variantes
    probadas**, igual que en el DSR.
    """
    return DeflatedTResult(
        t_stat=t_stat,
        n_trials=n_trials,
        threshold_base=threshold_base,
        threshold_deflated=deflated_t_threshold(n_trials, alpha=alpha),
        expected_max_under_null=expected_max_t_under_null(n_trials),
        family_wise_p=family_wise_p_value(t_stat, n_trials),
        alpha=alpha,
    )
