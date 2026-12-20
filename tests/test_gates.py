"""Las seis puertas.

El caso base está construido con operaciones **deterministas** (alternan +3 y
-1 netos) para que los seis estadísticos sean reproducibles y comprobables a
mano. Los números están en el docstring de
:func:`test_caso_que_pasa_las_seis_puertas`.
"""

import numpy as np
import pandas as pd
import pytest

from core.validation import (
    Fold,
    Friction,
    FrictionError,
    PermutationResult,
    Trade,
    TrialRegistry,
    ValidationError,
    evaluate_gates,
)
from core.validation.trials import Trial

FRICCION = Friction(
    value=0.5,
    measured_on="2026-11-01",
    method="40 órdenes reales de 1 contrato, 4 franjas horarias",
    instrument="MNQ",
)


def hacer_trades(n, anio, *, netos=(3.0, -1.0), coste=0.5, prefijo="t"):
    """``n`` operaciones en el año ``anio``, con netos alternos."""
    trades = []
    base = pd.Timestamp(f"{anio}-01-02 15:00")
    for i in range(n):
        neto = netos[i % len(netos)]
        salida = base + pd.Timedelta(days=i)
        trades.append(
            Trade(
                entry=salida - pd.Timedelta(hours=2),
                exit=salida,
                gross_return=neto + coste,
                cost=coste,
                trade_id=f"{prefijo}{i}",
            )
        )
    return tuple(trades)


def registro(*, variantes=10, media=0.0, var=0.01, sharpes=None):
    return TrialRegistry(
        [
            Trial(
                fecha="2026-11-02",
                id="H-001",
                razon_economica="prueba",
                via="B",
                instrumento="MNQ",
                periodo="2024-2025",
                parametros="rejilla",
                variantes=variantes,
                sharpe_media=media,
                sharpe_var=var,
                sharpe_max=0.5,
                escalon="4",
                resultado="n/a",
                decision="candidata",
                linea=1,
                sharpes=sharpes,
            )
        ]
    )


def permutacion(*, p=1e-4, n=10_000):
    return PermutationResult(
        p_value=p,
        observed=80.0,
        permuted=np.empty(0),
        n_permutations=n,
        block_size=5,
        statistic="sum",
    )


def folds_base():
    return [
        Fold("pliegue-2024", hacer_trades(40, 2024, prefijo="a")),
        Fold("pliegue-2025", hacer_trades(40, 2025, prefijo="b")),
    ]


# ---------------------------------------------------------------------------
# Caso que pasa
# ---------------------------------------------------------------------------


def test_caso_que_pasa_las_seis_puertas():
    """80 operaciones netas que alternan +3 y -1, en dos pliegues y dos años.

    media   = 1,0
    sd      = sqrt(320/79) = 2,012618
    SR      = 0,496866        (por operación)
    t       = SR*sqrt(80)     = 4,4444   >= 2,0          -> puerta 1
    mínimo por pliegue = 40                >= 30         -> puerta 2
    neto    = +80, y +40 en cada pliegue   > 0           -> puerta 3
    años    = 2024 (+40, n=40) y 2025 (+40, n=40)        -> puerta 4
    p       = 1e-4                         < 1e-3        -> puerta 5
    N=10, V=0,01 -> SR0 = 0,1*1,574615 = 0,157462
    stderr  = sqrt(0,998466/79) = 0,112422
    z       = (0,496866-0,157462)/0,112422 = 3,019
    DSR     = Phi(3,019) = 0,9987          >= 0,95       -> puerta 6
    """
    veredicto = evaluate_gates(
        folds_base(), FRICCION, registro(), permutation=permutacion()
    )
    assert veredicto.passed, veredicto.report()
    assert [g.number for g in veredicto.gates] == [1, 2, 3, 4, 5, 6]
    assert veredicto.failed_gates == ()
    assert "CANDIDATA A PRODUCCIÓN" in veredicto.report()


def test_los_valores_de_las_puertas_son_los_esperados():
    veredicto = evaluate_gates(
        folds_base(), FRICCION, registro(), permutation=permutacion()
    )
    por_numero = {g.number: g for g in veredicto.gates}
    assert por_numero[1].value == pytest.approx(4.4444, abs=1e-3)
    assert por_numero[2].value == 40.0
    assert por_numero[3].value == pytest.approx(80.0)
    assert por_numero[4].value == 2.0
    assert por_numero[5].value == pytest.approx(1e-4)
    assert por_numero[6].value == pytest.approx(0.9987, abs=2e-3)


# ---------------------------------------------------------------------------
# Cada puerta, fallando por separado
# ---------------------------------------------------------------------------


def test_la_puerta_1_se_deflacta_por_el_numero_de_intentos():
    """El mismo t de 4,44 pasa con 10 configuraciones y falla con 20.000.

    El dato no cambia: cambia lo que sabes sobre cuántas veces lo buscaste.
    Umbral de Šidák con alpha=0,05: N=10 -> 2,57 ; N=20.000 -> 4,56.
    """
    pocos = evaluate_gates(
        folds_base(), FRICCION, registro(variantes=10), permutation=permutacion()
    )
    muchos = evaluate_gates(
        folds_base(),
        FRICCION,
        registro(variantes=20_000, var=0.09),
        permutation=permutacion(),
    )
    p1_pocos, p1_muchos = pocos.gates[0], muchos.gates[0]

    assert p1_pocos.value == pytest.approx(p1_muchos.value)  # el mismo t
    assert p1_muchos.threshold > p1_pocos.threshold
    assert p1_pocos.passed
    assert not p1_muchos.passed
    assert "Šidák" in p1_muchos.detail
    assert "N declarado=20000" in p1_muchos.detail


def test_las_puertas_deflactan_con_los_intentos_efectivos():
    """Una rejilla contigua de 20 variantes no son 20 experimentos.

    El mismo registro, con y sin la corrección: el umbral de la puerta 1 baja,
    porque contar vecinos como independientes sobre-deflacta.
    """
    secuencia = tuple(0.01 + 0.001 * i for i in range(20))
    reg = registro(variantes=20, media=None, var=None, sharpes=secuencia)

    con = evaluate_gates(folds_base(), FRICCION, reg, permutation=permutacion())
    sin = evaluate_gates(
        folds_base(),
        FRICCION,
        reg,
        permutation=permutacion(),
        use_effective_n=False,
    )
    assert con.gates[0].threshold < sin.gates[0].threshold
    # Y la puerta 6 usa el MISMO N, así que su SR0 también baja.
    assert con.gates[5].value > sin.gates[5].value


def test_el_informe_muestra_siempre_las_dos_n():
    """Esconder el efectivo sería esconder la palanca."""
    secuencia = tuple(0.01 + 0.001 * i for i in range(20))
    reg = registro(variantes=20, media=None, var=None, sharpes=secuencia)
    veredicto = evaluate_gates(folds_base(), FRICCION, reg, permutation=permutacion())
    for puerta in (veredicto.gates[0], veredicto.gates[5]):
        assert "N declarado=20" in puerta.detail
        assert "efectivo=" in puerta.detail


def test_sin_correccion_el_informe_lo_dice():
    veredicto = evaluate_gates(
        folds_base(),
        FRICCION,
        registro(),
        permutation=permutacion(),
        use_effective_n=False,
    )
    assert "sin corregir por redundancia" in veredicto.gates[0].detail


def test_avisa_cuando_la_reduccion_es_extrema():
    """40 variantes idénticas dan 1 efectiva: hay que mirarlo dos veces."""
    reg = registro(variantes=40, media=None, var=None, sharpes=tuple([0.02] * 40))
    veredicto = evaluate_gates(folds_base(), FRICCION, reg, permutation=permutacion())
    assert "REVISAR" in veredicto.gates[0].detail
    assert "orden REAL de ejecución" in veredicto.gates[0].detail


def test_avisa_de_las_filas_sin_secuencia():
    veredicto = evaluate_gates(
        folds_base(), FRICCION, registro(), permutation=permutacion()
    )
    assert "sin secuencia cuentan completas" in veredicto.gates[0].detail


def test_la_puerta_1_nunca_se_relaja_por_debajo_del_umbral_base():
    """Con un solo intento, Šidák daría 1,64; la puerta sigue pidiendo 2,0."""
    veredicto = evaluate_gates(
        folds_base(), FRICCION, registro(variantes=1), permutation=permutacion()
    )
    assert veredicto.gates[0].threshold == pytest.approx(2.0)


def test_la_puerta_1_no_pasa_con_el_registro_vacio():
    """Sin intentos anotados no se puede corregir, así que no se aprueba."""
    veredicto = evaluate_gates(
        folds_base(), FRICCION, TrialRegistry([]), permutation=permutacion()
    )
    p1 = veredicto.gates[0]
    assert not p1.passed
    assert "NO EVALUADA" in p1.detail
    assert "registro de intentos está vacío" in p1.detail


def test_puerta_2_falla_con_pocas_operaciones_en_un_pliegue():
    folds = [
        Fold("grande", hacer_trades(40, 2024, prefijo="a")),
        Fold("pequeño", hacer_trades(20, 2025, prefijo="b")),
    ]
    veredicto = evaluate_gates(folds, FRICCION, registro(), permutation=permutacion())
    assert not veredicto.passed
    assert [g.number for g in veredicto.failed_gates] == [2]
    assert "pequeño=20" in veredicto.gates[1].detail


def test_puerta_3_falla_si_un_pliegue_queda_en_negativo():
    folds = [
        Fold("bueno", hacer_trades(40, 2024, prefijo="a")),
        Fold("malo", hacer_trades(40, 2025, netos=(1.0, -3.0), prefijo="b")),
    ]
    veredicto = evaluate_gates(folds, FRICCION, registro(), permutation=permutacion())
    numeros = [g.number for g in veredicto.failed_gates]
    assert 3 in numeros
    assert "malo" in veredicto.gates[2].detail


def test_puerta_4_falla_con_un_solo_ano():
    folds = [
        Fold("a", hacer_trades(40, 2024, prefijo="a")),
        Fold("b", hacer_trades(40, 2024, prefijo="b")),
    ]
    veredicto = evaluate_gates(folds, FRICCION, registro(), permutation=permutacion())
    assert 4 in [g.number for g in veredicto.failed_gates]
    assert "sólo hay 1 año" in veredicto.gates[3].detail


def test_puerta_4_falla_si_un_ano_va_en_contra():
    folds = [
        Fold("a", hacer_trades(40, 2024, prefijo="a")),
        Fold("b", hacer_trades(40, 2025, netos=(1.0, -3.0), prefijo="b")),
    ]
    veredicto = evaluate_gates(folds, FRICCION, registro(), permutation=permutacion())
    assert 4 in [g.number for g in veredicto.failed_gates]
    assert "SIGNO CONTRARIO" in veredicto.gates[3].detail


def test_puerta_4_falla_si_un_ano_tiene_muy_pocas_operaciones():
    folds = [
        Fold("a", hacer_trades(40, 2024, prefijo="a")),
        Fold("b", hacer_trades(40, 2025, prefijo="b")),
        Fold("c", hacer_trades(4, 2026, prefijo="c")),
    ]
    veredicto = evaluate_gates(folds, FRICCION, registro(), permutation=permutacion())
    assert 4 in [g.number for g in veredicto.failed_gates]
    assert "por debajo de 10" in veredicto.gates[3].detail


def test_puerta_5_no_evaluada_no_pasa():
    """La regla de diseño: una puerta sin evaluar FALLA, no se omite."""
    veredicto = evaluate_gates(folds_base(), FRICCION, registro(), permutation=None)
    assert not veredicto.passed
    assert [g.number for g in veredicto.failed_gates] == [5]
    assert "NO EVALUADA" in veredicto.gates[4].detail


def test_puerta_5_falla_si_no_hay_permutaciones_suficientes():
    """Con 500 permutaciones el p mínimo es 1/501 y nunca puede ser < 0,001."""
    veredicto = evaluate_gates(
        folds_base(), FRICCION, registro(), permutation=permutacion(p=1e-3, n=500)
    )
    assert 5 in [g.number for g in veredicto.failed_gates]
    assert "p mínimo alcanzable" in veredicto.gates[4].detail


def test_puerta_6_falla_al_declarar_muchos_intentos():
    """El mismo resultado, buscado entre muchas configuraciones dispersas."""
    veredicto = evaluate_gates(
        folds_base(),
        FRICCION,
        registro(variantes=20_000, media=0.0, var=0.09),
        permutation=permutacion(),
    )
    assert 6 in [g.number for g in veredicto.failed_gates]


def test_puerta_6_no_evaluable_sin_sharpe_en_el_registro():
    veredicto = evaluate_gates(
        folds_base(),
        FRICCION,
        registro(variantes=1, media=None, var=None),
        permutation=permutacion(),
    )
    puerta = veredicto.gates[5]
    assert not puerta.passed
    assert puerta.value is None
    assert "NO EVALUADA" in puerta.detail


# ---------------------------------------------------------------------------
# Errores de uso: no se degradan a "puerta fallida"
# ---------------------------------------------------------------------------


def test_coste_por_debajo_de_la_friccion_es_un_error_de_modelado():
    """Si el backtest cobra menos que la fricción medida, su resultado no vale.

    No es un resultado peor: es un resultado inválido, y por eso levanta una
    excepción en lugar de aparecer como puerta fallida.
    """
    folds = [
        Fold("a", hacer_trades(40, 2024, coste=0.5, prefijo="a")),
        Fold("b", hacer_trades(40, 2025, coste=0.1, prefijo="b")),
    ]
    with pytest.raises(FrictionError, match="cobrando de menos"):
        evaluate_gates(folds, FRICCION, registro(), permutation=permutacion())


def test_un_solo_pliegue_no_es_validacion_cruzada():
    folds = [Fold("único", hacer_trades(40, 2024))]
    with pytest.raises(ValidationError, match="al menos 2 pliegues"):
        evaluate_gates(folds, FRICCION, registro(), permutation=permutacion())


def test_pliegue_vacio():
    folds = [Fold("a", hacer_trades(40, 2024)), Fold("vacío", ())]
    with pytest.raises(ValidationError, match="sin operaciones"):
        evaluate_gates(folds, FRICCION, registro(), permutation=permutacion())


def test_friccion_cero_no_existe():
    with pytest.raises(FrictionError, match="debe ser positiva"):
        Friction(value=0.0, measured_on="2026-11-01", method="x")


def test_friccion_sin_metodo():
    with pytest.raises(FrictionError, match="método"):
        Friction(value=0.5, measured_on="2026-11-01", method="  ")


def test_friccion_sin_fecha():
    with pytest.raises(FrictionError, match="fecha"):
        Friction(value=0.5, measured_on="", method="medido")


# ---------------------------------------------------------------------------
# Tipos auxiliares e informe
# ---------------------------------------------------------------------------


def test_trade_calcula_el_neto_y_el_ano():
    t = Trade(
        entry=pd.Timestamp("2025-03-01 10:00"),
        exit=pd.Timestamp("2025-03-01 14:00"),
        gross_return=3.5,
        cost=0.5,
    )
    assert t.net_return == pytest.approx(3.0)
    assert t.exit_year == 2025


def test_fold_agrega_sus_operaciones():
    fold = Fold("x", hacer_trades(10, 2024))
    assert fold.n_trades == 10
    assert fold.net_total == pytest.approx(10.0)  # 5*(+3) + 5*(-1)
    assert fold.net_returns.size == 10


def test_el_informe_nombra_el_rechazo_y_los_motivos():
    veredicto = evaluate_gates(folds_base(), FRICCION, registro(), permutation=None)
    informe = veredicto.report()
    assert "RECHAZADA" in informe
    assert "se negocia" in informe
    assert "Permutación por bloques" in informe


# ---------------------------------------------------------------------------
# MinBTL en el informe de la puerta 1
# ---------------------------------------------------------------------------
#
# MinBTL avisa, no elimina. Está puesto así a propósito: el t deflactado y el
# MinBTL corrigen el mismo problema desde ángulos distintos —uno sube el
# umbral, el otro dice que la muestra no alcanza— y convertirlo en
# eliminatorio cambiaría el significado de las seis puertas, que están fijadas
# en el documento del método. Estas pruebas fijan que avise, y que NO elimine.


def test_sin_anos_de_backtest_el_informe_no_menciona_minbtl():
    """El parámetro es opcional y no cambia nada si no se da."""
    veredicto = evaluate_gates(
        folds_base(), FRICCION, registro(), permutation=permutacion()
    )
    assert "MinBTL" not in veredicto.report()


def test_avisa_cuando_el_historico_no_llega_para_los_intentos():
    veredicto = evaluate_gates(
        folds_base(), FRICCION, registro(variantes=10),
        permutation=permutacion(), anos_backtest=1.0,
    )
    informe = veredicto.report()
    assert "AVISO MinBTL" in informe, informe
    assert "no alarga la muestra" in informe


def test_no_avisa_cuando_el_historico_sobra():
    veredicto = evaluate_gates(
        folds_base(), FRICCION, registro(variantes=10),
        permutation=permutacion(), anos_backtest=20.0,
    )
    informe = veredicto.report()
    assert "MinBTL" in informe
    assert "AVISO MinBTL" not in informe, informe


def test_el_aviso_de_minbtl_no_cambia_el_veredicto():
    """Lo importante: avisa sin alterar el pase de las seis puertas."""
    sin = evaluate_gates(
        folds_base(), FRICCION, registro(), permutation=permutacion()
    )
    con = evaluate_gates(
        folds_base(), FRICCION, registro(), permutation=permutacion(),
        anos_backtest=0.25,       # histórico ridículo: el aviso saltará
    )
    assert "AVISO MinBTL" in con.report()
    assert con.passed == sin.passed
    assert [g.passed for g in con.gates] == [g.passed for g in sin.gates]
    assert [g.threshold for g in con.gates] == [g.threshold for g in sin.gates]


def test_el_objetivo_de_sharpe_del_minbtl_se_respeta():
    """Exigir más Sharpe reduce la muestra necesaria y puede apagar el aviso."""
    exigente = evaluate_gates(
        folds_base(), FRICCION, registro(variantes=10),
        permutation=permutacion(), anos_backtest=1.0,
        minbtl_sharpe_objetivo=3.0,
    )
    assert "AVISO MinBTL" not in exigente.report()


def test_rechaza_anos_de_backtest_no_positivos():
    for anos in (0.0, -1.0):
        with pytest.raises(ValidationError):
            evaluate_gates(
                folds_base(), FRICCION, registro(),
                permutation=permutacion(), anos_backtest=anos,
            )
