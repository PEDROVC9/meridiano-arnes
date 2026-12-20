"""Campañas completas y Monte Carlo.

Los casos de campaña son **deterministas**: se les pasa una lista de días
escrita a mano en lugar de un muestreador, así que el ciclo completo —cuotas,
reintentos, paso a financiada, cobros— se puede comprobar con aritmética.
"""

import pytest

from core.propfirm import (
    BlockBootstrapSampler,
    DayOutcome,
    FirmProgram,
    PhaseRules,
    RulesError,
    compare_profit_caps,
    simulate,
    simulate_campaign,
)


def dia(net: float, *, high: float | None = None, low: float | None = None, trades: int = 1):
    return DayOutcome(
        net=net,
        high=max(0.0, net) if high is None else high,
        low=min(0.0, net) if low is None else low,
        n_trades=trades,
    )


EVAL = PhaseRules(
    account_size=50_000,
    profit_target=3_000,
    trailing_drawdown=2_000,
    trailing_mode="eod",
    floor_freeze_level=50_000,
    daily_loss_limit=1_000,
    min_trading_days=0,
)

FUNDED = PhaseRules(
    account_size=50_000,
    trailing_drawdown=2_000,
    trailing_mode="eod",
    floor_freeze_level=50_000,
    payout_min_profit=1_000,
    payout_cadence_days=0,
    min_trading_days=0,
)

PROGRAMA = FirmProgram(
    name="Firma de prueba",
    evaluation=EVAL,
    funded=FUNDED,
    rules_source="reglamento sintético de las pruebas",
    payout_split=0.9,
    evaluation_fee=150.0,
    monthly_fee=0.0,
)


# ---------------------------------------------------------------------------
# Campaña determinista
# ---------------------------------------------------------------------------


def test_campana_que_supera_y_cobra():
    """Diez días de +1.000, objetivo 3.000, horizonte 10.

    Días 1-3 : evaluación superada al llegar a 53.000      -> days_to_pass = 3
    Días 4-10: fase financiada, 7 días, cobra 1.000 cada día
    retirado  = 7.000 ; cobrado neto = 7.000 * 0,9 = 6.300
    cuotas    = 150 (un intento, sin mensualidad)
    beneficio = 6.300 - 150 = 6.150
    """
    dias = [dia(1_000) for _ in range(10)]
    r = simulate_campaign(PROGRAMA, dias, max_resets=2)

    assert r.passed_evaluation
    assert r.attempts == 1
    assert r.days_used == 10
    assert r.days_to_pass == 3
    assert r.days_to_first_payout == 4
    assert r.n_payouts == 7
    assert r.withdrawn_gross == pytest.approx(7_000)
    assert r.paid_net == pytest.approx(6_300)
    assert r.fees_paid == pytest.approx(150)
    assert r.profit == pytest.approx(6_150)
    assert r.end_reason == "horizonte_en_financiada"
    assert r.breaches == ()


def test_campana_que_agota_los_reintentos():
    """Días de -2.500 con límite diario de 1.000: incumple el primer día.

    Tres intentos (uno inicial y dos reintentos), un día cada uno.
    cuotas = 150 * 3 = 450 ; beneficio = -450
    """
    dias = [dia(-2_500) for _ in range(10)]
    r = simulate_campaign(PROGRAMA, dias, max_resets=2)

    assert not r.passed_evaluation
    assert r.attempts == 3
    assert r.days_used == 3
    assert r.n_payouts == 0
    assert r.fees_paid == pytest.approx(450)
    assert r.profit == pytest.approx(-450)
    assert r.end_reason == "reintentos_agotados"
    assert len(r.breaches) == 3
    assert all(b == "evaluacion:limite_perdida_diaria" for b in r.breaches)


def test_un_solo_intento_cuando_no_hay_reintentos():
    dias = [dia(-2_500) for _ in range(10)]
    r = simulate_campaign(PROGRAMA, dias, max_resets=0)
    assert r.attempts == 1
    assert r.days_used == 1
    assert r.fees_paid == pytest.approx(150)


def test_el_orden_intradia_supuesto_cambia_la_duracion_de_la_campana():
    """Mismo día repetido, dos supuestos de orden intradía.

    Día: máximo +1.000, mínimo -1.100, cierre -500, con trailing intradía de
    2.000 y sin congelación.

    worst: incumple el día 1 de cada intento          -> 3 intentos x 1 = 3 días
    best : sobrevive el día 1 (suelo a 49.000) y cae el día 2
                                                      -> 3 intentos x 2 = 6 días
    """
    dia_trampa = dia(-500, high=1_000, low=-1_100)

    def programa(orden):
        return FirmProgram(
            name=f"orden-{orden}",
            evaluation=PhaseRules(
                account_size=50_000,
                profit_target=3_000,
                trailing_drawdown=2_000,
                trailing_mode="intraday",
                intraday_order=orden,
            ),
            funded=FUNDED,
            rules_source="sintético",
            evaluation_fee=100.0,
        )

    dias = [dia_trampa for _ in range(20)]
    peor = simulate_campaign(programa("worst"), dias, max_resets=2)
    mejor = simulate_campaign(programa("best"), dias, max_resets=2)

    assert peor.days_used == 3
    assert mejor.days_used == 6
    assert mejor.days_used > peor.days_used
    assert peor.attempts == mejor.attempts == 3


def test_las_mensualidades_se_prorratean_por_meses_iniciados():
    """21 días de mercado son un mes iniciado; 22 ya son dos."""
    reglas_eval = PhaseRules(
        account_size=50_000,
        profit_target=999_999,  # inalcanzable: la campaña agota el horizonte
        trailing_drawdown=999_999,  # no se puede incumplir por trailing
        trailing_mode="eod",
        min_trading_days=0,
    )
    programa = FirmProgram(
        name="mensualidades",
        evaluation=reglas_eval,
        funded=FUNDED,
        rules_source="sintético",
        evaluation_fee=100.0,
        monthly_fee=50.0,
        days_per_month=21,
    )

    un_mes = simulate_campaign(programa, [dia(0.0) for _ in range(21)], max_resets=0)
    assert un_mes.days_used == 21
    assert un_mes.fees_paid == pytest.approx(150)  # 100 + 50
    assert un_mes.end_reason == "horizonte_en_evaluacion"

    dos_meses = simulate_campaign(programa, [dia(0.0) for _ in range(22)], max_resets=0)
    assert dos_meses.fees_paid == pytest.approx(200)  # 100 + 2*50


def test_la_campana_rechaza_entradas_imposibles():
    with pytest.raises(RulesError, match="al menos un día"):
        simulate_campaign(PROGRAMA, [], max_resets=1)
    with pytest.raises(RulesError, match="max_resets"):
        simulate_campaign(PROGRAMA, [dia(100)], max_resets=-1)


# ---------------------------------------------------------------------------
# Monte Carlo
# ---------------------------------------------------------------------------


def muestreador_ganador(seed=1):
    historicos = [dia(600), dia(800), dia(-200), dia(400), dia(-100), dia(900)]
    return BlockBootstrapSampler(historicos, block_size=2, seed=seed)


def muestreador_perdedor(seed=1):
    historicos = [dia(-300), dia(-500), dia(100), dia(-400), dia(-250), dia(50)]
    return BlockBootstrapSampler(historicos, block_size=2, seed=seed)


def test_con_dias_ganadores_el_valor_esperado_es_positivo():
    r = simulate(
        PROGRAMA, muestreador_ganador(), n_paths=300, horizon_days=60, max_resets=1
    )
    assert r.expected_value > 0.0
    assert r.p_pass_evaluation > 0.5
    assert r.payouts_per_month["media"] > 0.0


def test_con_dias_perdedores_el_valor_esperado_es_negativo():
    r = simulate(
        PROGRAMA, muestreador_perdedor(), n_paths=300, horizon_days=60, max_resets=1
    )
    assert r.expected_value < 0.0
    assert "NEGATIVO" in r.verdict
    assert "No hay versión de esto que funcione" in r.report()


def test_el_intervalo_de_confianza_rodea_la_media():
    r = simulate(PROGRAMA, muestreador_ganador(), n_paths=200, horizon_days=40)
    bajo, alto = r.ev_ci95
    assert bajo < r.expected_value < alto
    assert r.ev_stderr > 0.0


def test_las_probabilidades_son_coherentes():
    r = simulate(PROGRAMA, muestreador_ganador(), n_paths=200, horizon_days=40)
    for p in (
        r.p_pass_evaluation,
        r.p_sin_ningun_cobro,
        r.p_incumple_antes_del_primer_cobro,
        r.p_campana_en_verde,
    ):
        assert 0.0 <= p <= 1.0


def test_los_motivos_de_incumplimiento_se_cuentan():
    r = simulate(
        PROGRAMA, muestreador_perdedor(), n_paths=200, horizon_days=40, max_resets=2
    )
    assert r.breach_reasons
    assert sum(r.end_reasons.values()) == r.n_paths


def test_el_informe_contiene_las_secciones():
    r = simulate(PROGRAMA, muestreador_ganador(), n_paths=100, horizon_days=40)
    informe = r.report()
    for seccion in (
        "SIMULACIÓN DEL REGLAMENTO",
        "SUPERVIVENCIA",
        "TIEMPOS",
        "FLUJO",
        "VALOR ESPERADO DE LA CAMPAÑA",
        "FIN DE CAMPAÑA",
    ):
        assert seccion in informe


def test_el_monte_carlo_es_reproducible_con_la_misma_semilla():
    a = simulate(PROGRAMA, muestreador_ganador(seed=5), n_paths=150, horizon_days=40)
    b = simulate(PROGRAMA, muestreador_ganador(seed=5), n_paths=150, horizon_days=40)
    assert a.expected_value == pytest.approx(b.expected_value)
    assert a.p_pass_evaluation == pytest.approx(b.p_pass_evaluation)


def test_se_pueden_guardar_los_caminos():
    r = simulate(
        PROGRAMA,
        muestreador_ganador(),
        n_paths=50,
        horizon_days=30,
        keep_outcomes=True,
    )
    assert len(r.outcomes) == 50
    sin_guardar = simulate(PROGRAMA, muestreador_ganador(), n_paths=50, horizon_days=30)
    assert sin_guardar.outcomes == ()


def test_el_monte_carlo_rechaza_parametros_imposibles():
    with pytest.raises(RulesError, match="n_paths"):
        simulate(PROGRAMA, muestreador_ganador(), n_paths=1)
    with pytest.raises(RulesError, match="horizon_days"):
        simulate(PROGRAMA, muestreador_ganador(), n_paths=10, horizon_days=0)


# ---------------------------------------------------------------------------
# Tope de beneficio diario
# ---------------------------------------------------------------------------


def test_la_comparacion_de_topes_devuelve_una_fila_por_tope():
    topes = [None, 500.0, 1_000.0]
    tabla = compare_profit_caps(
        PROGRAMA,
        muestreador_ganador(),
        topes,
        n_paths=60,
        horizon_days=40,
        max_resets=1,
    )
    lineas = tabla.splitlines()
    assert len(lineas) == 2 + len(topes)  # cabecera + separador + filas
    assert "sin tope" in tabla
    assert "valor esperado" in lineas[0]


def test_el_tope_diario_reduce_el_beneficio_bruto_retirado():
    """Sin regla de consistencia, dejar de ganar sólo puede restar.

    Es la referencia contra la que se mide el caso interesante: cuando SÍ hay
    regla de consistencia, el tope puede sumar, y cuál de los dos efectos gana
    no se razona de cabeza.
    """
    sin_tope = simulate(
        PROGRAMA, muestreador_ganador(seed=3), n_paths=200, horizon_days=60
    )
    con_tope = simulate(
        PROGRAMA,
        muestreador_ganador(seed=3),
        n_paths=200,
        horizon_days=60,
        daily_profit_cap=200.0,
    )
    assert con_tope.withdrawn_gross["media"] <= sin_tope.withdrawn_gross["media"]
