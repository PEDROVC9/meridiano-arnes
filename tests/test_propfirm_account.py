"""Máquina de estados del reglamento, con escenarios escritos a mano.

Todo lo de aquí es determinista: cada caso lleva la aritmética en su docstring.
Es la parte del proyecto donde un error no se nota —produce una probabilidad de
incumplimiento plausible y equivocada— así que las pruebas son el único sitio
donde se puede comprobar que el suelo sube cuando debe y mata cuando debe.
"""

import pytest

from core.propfirm import (
    Account,
    AccountError,
    Breach,
    BlockBootstrapSampler,
    DayError,
    DayOutcome,
    FirmProgram,
    PhaseRules,
    RulesError,
    Status,
    day_from_trades,
    days_from_closes_only,
)


def dia(net: float, *, high: float | None = None, low: float | None = None, trades: int = 1):
    """Atajo: los extremos por defecto son los mínimos admisibles."""
    return DayOutcome(
        net=net,
        high=max(0.0, net) if high is None else high,
        low=min(0.0, net) if low is None else low,
        n_trades=trades,
    )


EVAL_EOD = PhaseRules(
    account_size=50_000,
    profit_target=3_000,
    trailing_drawdown=2_000,
    trailing_mode="eod",
    floor_freeze_level=50_000,
    daily_loss_limit=1_000,
    min_trading_days=0,
)

EVAL_INTRA = PhaseRules(
    account_size=50_000,
    profit_target=3_000,
    trailing_drawdown=2_000,
    trailing_mode="intraday",
    min_trading_days=0,
)

FUNDED = PhaseRules(
    account_size=50_000,
    trailing_drawdown=2_000,
    trailing_mode="eod",
    floor_freeze_level=50_000,
    payout_min_profit=1_000,
    payout_cadence_days=0,
    payout_cap_per_request=None,
    payout_retain_buffer=0.0,
    min_trading_days=0,
)


# ---------------------------------------------------------------------------
# Estado inicial y trailing
# ---------------------------------------------------------------------------


def test_suelo_inicial_es_tamano_menos_drawdown():
    cuenta = Account(EVAL_EOD)
    assert cuenta.balance == 50_000
    assert cuenta.floor == 48_000
    assert cuenta.buffer_to_floor == 2_000
    assert cuenta.is_active


def test_trailing_al_cierre_sube_con_el_cierre():
    """+500 al cierre: suelo = max(48.000, 50.500 - 2.000) = 48.500."""
    cuenta = Account(EVAL_EOD)
    cuenta.process_day(dia(500))
    assert cuenta.balance == 50_500
    assert cuenta.floor == 48_500


def test_trailing_al_cierre_NO_sube_con_el_maximo_del_dia():
    """Día que llega a +1.500 y cierra en 0: el suelo se queda en 48.000.

    Es la diferencia que hace que el modo del trailing sea el parámetro más
    determinante del reglamento.
    """
    cuenta = Account(EVAL_EOD)
    cuenta.process_day(dia(0.0, high=1_500))
    assert cuenta.balance == 50_000
    assert cuenta.floor == 48_000


def test_trailing_intradia_SI_sube_con_el_maximo_del_dia():
    """El mismo día, con trailing intradía: suelo = 51.500 - 2.000 = 49.500."""
    cuenta = Account(EVAL_INTRA)
    cuenta.process_day(dia(0.0, high=1_500))
    assert cuenta.balance == 50_000
    assert cuenta.floor == 49_500
    assert cuenta.buffer_to_floor == 500


def test_el_suelo_se_congela_en_el_nivel_indicado():
    """+2.500: el suelo querría ir a 50.500, pero se congela en 50.000."""
    cuenta = Account(EVAL_EOD)
    cuenta.process_day(dia(2_500))
    assert cuenta.balance == 52_500
    assert cuenta.floor == 50_000


def test_el_suelo_nunca_baja():
    cuenta = Account(EVAL_EOD)
    cuenta.process_day(dia(1_500))
    assert cuenta.floor == 49_500
    cuenta.process_day(dia(-500))
    assert cuenta.floor == 49_500
    assert cuenta.balance == 51_000


# ---------------------------------------------------------------------------
# Incumplimientos
# ---------------------------------------------------------------------------


def test_limite_de_perdida_diaria_termina_la_fase():
    cuenta = Account(EVAL_EOD)
    cuenta.process_day(dia(-1_000))
    assert cuenta.status is Status.INCUMPLIDA
    assert cuenta.breach_reason is Breach.LIMITE_DIARIO


def test_un_euro_por_encima_del_limite_diario_sobrevive():
    cuenta = Account(EVAL_EOD)
    cuenta.process_day(dia(-999))
    assert cuenta.is_active
    assert cuenta.balance == 49_001


def test_el_limite_diario_mira_el_minimo_del_dia_no_el_cierre():
    """Día que baja a -1.200 y cierra en +300: incumple igual."""
    cuenta = Account(EVAL_EOD)
    cuenta.process_day(dia(300, high=300, low=-1_200))
    assert cuenta.status is Status.INCUMPLIDA
    assert cuenta.breach_reason is Breach.LIMITE_DIARIO


def test_el_orden_intradia_supuesto_cambia_el_resultado():
    """Mismo día, dos supuestos opuestos, dos desenlaces.

    Día: máximo +1.000, mínimo -1.100, cierre -500. DD = 2.000, suelo 48.000.

    worst (máximo primero): el suelo sube a 51.000 - 2.000 = 49.000, y cuando
      llega el mínimo el capital está en 48.900 <= 49.000  -> INCUMPLE
    best (mínimo primero): 48.900 > 48.000, sobrevive; luego el suelo sube a
      49.000 y el cierre queda en 49.500 > 49.000           -> SOBREVIVE

    La plataforma de la firma conoce el camino real; el simulador no. Por eso el
    valor por defecto es el conservador y por eso conviene reportar los dos.
    """
    peor = Account(
        PhaseRules(
            account_size=50_000,
            profit_target=3_000,
            trailing_drawdown=2_000,
            trailing_mode="intraday",
            intraday_order="worst",
        )
    )
    peor.process_day(dia(-500, high=1_000, low=-1_100))
    assert peor.status is Status.INCUMPLIDA
    assert peor.breach_reason is Breach.TRAILING_INTRADIA

    mejor = Account(
        PhaseRules(
            account_size=50_000,
            profit_target=3_000,
            trailing_drawdown=2_000,
            trailing_mode="intraday",
            intraday_order="best",
        )
    )
    mejor.process_day(dia(-500, high=1_000, low=-1_100))
    assert mejor.is_active
    assert mejor.balance == 49_500
    assert mejor.floor == 49_000


def test_devolver_mas_que_el_drawdown_desde_el_maximo_incumple_al_cierre():
    """Día que llega a +2.500 y cierra en 0, con DD de 2.000 y sin congelación.

    Con orden "best" el mínimo no incumple, el suelo sube a 52.500-2.000 =
    50.500, y el cierre en 50.000 queda por debajo. Es el caso que sólo detecta
    la comprobación del cierre contra el suelo ya levantado.
    """
    cuenta = Account(
        PhaseRules(
            account_size=50_000,
            profit_target=5_000,
            trailing_drawdown=2_000,
            trailing_mode="intraday",
            intraday_order="best",
        )
    )
    cuenta.process_day(dia(0.0, high=2_500))
    assert cuenta.status is Status.INCUMPLIDA
    assert cuenta.breach_reason is Breach.TRAILING_CIERRE


def test_con_trailing_al_cierre_el_minimo_intradia_tambien_mata():
    """El suelo no sube durante el día, pero sigue estando ahí."""
    reglas = PhaseRules(
        account_size=50_000,
        profit_target=3_000,
        trailing_drawdown=2_000,
        trailing_mode="eod",
        eod_breach_on_intraday_low=True,
    )
    cuenta = Account(reglas)
    cuenta.process_day(dia(100, high=100, low=-2_100))
    assert cuenta.status is Status.INCUMPLIDA
    assert cuenta.breach_reason is Breach.TRAILING_CIERRE


def test_si_la_firma_no_mira_el_intradia_el_mismo_dia_sobrevive():
    reglas = PhaseRules(
        account_size=50_000,
        profit_target=3_000,
        trailing_drawdown=2_000,
        trailing_mode="eod",
        eod_breach_on_intraday_low=False,
    )
    cuenta = Account(reglas)
    cuenta.process_day(dia(100, high=100, low=-2_100))
    assert cuenta.is_active
    assert cuenta.balance == 50_100


def test_una_cuenta_incumplida_no_sigue_operando():
    cuenta = Account(EVAL_EOD)
    cuenta.process_day(dia(-1_000))
    with pytest.raises(AccountError, match="incumplida"):
        cuenta.process_day(dia(100))


# ---------------------------------------------------------------------------
# Superar la fase
# ---------------------------------------------------------------------------


def test_se_supera_al_alcanzar_el_objetivo():
    cuenta = Account(EVAL_EOD)
    cuenta.process_day(dia(3_000))
    assert cuenta.status is Status.SUPERADA
    assert cuenta.day_of_pass == 1


def test_los_dias_minimos_bloquean_superar():
    """Objetivo alcanzado el día 1, pero hacen falta 5 días válidos."""
    reglas = PhaseRules(
        account_size=50_000,
        profit_target=3_000,
        trailing_drawdown=2_000,
        trailing_mode="eod",
        floor_freeze_level=50_000,
        min_trading_days=5,
    )
    cuenta = Account(reglas)
    cuenta.process_day(dia(3_000))
    assert cuenta.is_active
    for _ in range(3):
        cuenta.process_day(dia(0.0))
    assert cuenta.is_active
    cuenta.process_day(dia(0.0))
    assert cuenta.status is Status.SUPERADA
    assert cuenta.day_of_pass == 5


def test_un_dia_sin_operaciones_no_cuenta_como_dia_valido():
    reglas = PhaseRules(
        account_size=50_000,
        profit_target=1_000,
        trailing_drawdown=2_000,
        trailing_mode="eod",
        floor_freeze_level=50_000,
        min_trading_days=2,
    )
    cuenta = Account(reglas)
    cuenta.process_day(dia(1_000))
    cuenta.process_day(dia(0.0, trades=0))
    assert cuenta.is_active
    assert cuenta.trading_days == 1
    cuenta.process_day(dia(0.0, trades=1))
    assert cuenta.status is Status.SUPERADA


def test_el_minimo_de_beneficio_por_dia_filtra_los_dias_validos():
    reglas = PhaseRules(
        account_size=50_000,
        profit_target=1_000,
        trailing_drawdown=5_000,
        trailing_mode="eod",
        min_trading_days=2,
        min_day_profit_to_count=50,
    )
    cuenta = Account(reglas)
    cuenta.process_day(dia(1_000))
    cuenta.process_day(dia(10))  # opera, pero no llega a 50
    assert cuenta.qualifying_days == 1
    assert cuenta.is_active
    cuenta.process_day(dia(60))
    assert cuenta.qualifying_days == 2
    assert cuenta.status is Status.SUPERADA


def test_la_consistencia_bloquea_superar_hasta_diluir_el_dia_bueno():
    """Consistencia del 50 %: 2.000 de 3.000 es demasiado concentrado.

    Tras un tercer día de +1.000, el mejor día son 2.000 de 4.000 = 50 % justo,
    y entonces sí se supera.
    """
    reglas = PhaseRules(
        account_size=50_000,
        profit_target=3_000,
        trailing_drawdown=5_000,
        trailing_mode="eod",
        consistency_pct=0.5,
    )
    cuenta = Account(reglas)
    cuenta.process_day(dia(2_000))
    cuenta.process_day(dia(1_000))
    assert cuenta.is_active
    assert not cuenta.consistency_ok()
    cuenta.process_day(dia(1_000))
    assert cuenta.consistency_ok()
    assert cuenta.status is Status.SUPERADA


# ---------------------------------------------------------------------------
# Tope de beneficio diario
# ---------------------------------------------------------------------------


def test_el_tope_diario_recorta_el_cierre_y_el_maximo():
    """Al alcanzar el tope el bot deja de operar: el máximo tampoco lo supera."""
    cuenta = Account(EVAL_INTRA, daily_profit_cap=500)
    cuenta.process_day(dia(2_000, high=2_000))
    assert cuenta.balance == 50_500
    assert cuenta.window_best_day == 500
    # El suelo intradía sube con 50.500, no con 52.000.
    assert cuenta.floor == 48_500


def test_el_tope_diario_no_toca_las_perdidas():
    cuenta = Account(EVAL_INTRA, daily_profit_cap=500)
    cuenta.process_day(dia(-300))
    assert cuenta.balance == 49_700


def test_el_tope_diario_debe_ser_positivo():
    with pytest.raises(AccountError, match="daily_profit_cap"):
        Account(EVAL_INTRA, daily_profit_cap=0)


# ---------------------------------------------------------------------------
# Cobros
# ---------------------------------------------------------------------------


def test_se_cobra_al_cumplir_las_condiciones():
    cuenta = Account(FUNDED)
    cuenta.process_day(dia(1_500))
    assert cuenta.payouts == 1
    assert cuenta.withdrawn_gross == 1_500
    assert cuenta.balance == 50_000
    assert cuenta.day_of_first_payout == 1


def test_retirar_consume_colchon_porque_el_suelo_no_baja():
    """Antes del cobro: saldo 51.500, suelo 49.500, colchón 2.000.

    Después: saldo 50.000, suelo 49.500, colchón 500. El suelo no acompaña al
    saldo hacia abajo, así que cada cobro acerca la cuenta al límite.
    """
    cuenta = Account(FUNDED)
    cuenta.process_day(dia(1_500))
    assert cuenta.floor == 49_500
    assert cuenta.balance == 50_000
    assert cuenta.buffer_to_floor == 500


def test_el_tope_por_solicitud_limita_el_cobro():
    reglas = PhaseRules(
        account_size=50_000,
        trailing_drawdown=2_000,
        trailing_mode="eod",
        floor_freeze_level=50_000,
        payout_min_profit=1_000,
        payout_cadence_days=0,
        payout_cap_per_request=500,
        payout_retain_buffer=100,
    )
    cuenta = Account(reglas)
    cuenta.process_day(dia(1_500))
    # retirable = 1.500 - 100 = 1.400 ; solicitado = min(1.400, 500) = 500
    assert cuenta.withdrawn_gross == 500
    assert cuenta.balance == 51_000


def test_la_cadencia_impide_cobrar_dos_dias_seguidos():
    reglas = PhaseRules(
        account_size=50_000,
        trailing_drawdown=5_000,
        trailing_mode="eod",
        payout_min_profit=500,
        payout_cadence_days=5,
    )
    cuenta = Account(reglas)
    cuenta.process_day(dia(1_000))
    assert cuenta.payouts == 0  # días desde el último cobro = 1 < 5
    for _ in range(3):
        cuenta.process_day(dia(100))
    assert cuenta.payouts == 0
    cuenta.process_day(dia(100))
    assert cuenta.payouts == 1


def test_el_beneficio_minimo_impide_cobrar():
    cuenta = Account(FUNDED)
    cuenta.process_day(dia(900))
    assert cuenta.payouts == 0
    assert cuenta.balance == 50_900


def test_la_consistencia_impide_cobrar():
    reglas = PhaseRules(
        account_size=50_000,
        trailing_drawdown=5_000,
        trailing_mode="eod",
        payout_min_profit=1_000,
        payout_cadence_days=0,
        consistency_pct=0.3,
    )
    cuenta = Account(reglas)
    cuenta.process_day(dia(1_500))
    assert cuenta.payouts == 0
    assert not cuenta.consistency_ok()


def test_un_solo_dia_nunca_cumple_una_regla_de_consistencia():
    """Con todo el beneficio en un día, la concentración es del 100 %.

    Consecuencia poco intuitiva y muy práctica: ni una regla del 99 % permite
    cobrar sobre un único día bueno. Con una del 40 % hacen falta al menos tres
    días de beneficio comparable, por mucho que el importe ya esté cubierto.
    Esto es lo que obliga al bot a repartir, no solo a ganar.
    """
    reglas = PhaseRules(
        account_size=50_000,
        trailing_drawdown=5_000,
        trailing_mode="eod",
        payout_min_profit=500,
        payout_cadence_days=0,
        consistency_pct=0.99,
    )
    cuenta = Account(reglas)
    cuenta.process_day(dia(2_000))
    assert cuenta.profit == pytest.approx(2_000)
    assert cuenta.payouts == 0
    assert not cuenta.consistency_ok()


def test_la_ventana_de_consistencia_se_reinicia_tras_el_cobro():
    """Dos días de +600: el mejor día es el 50 % del beneficio, dentro del 90 %.

    Hacen falta dos días por lo que demuestra la prueba anterior: con uno solo,
    la concentración es del 100 % y no hay regla que lo admita.
    """
    reglas = PhaseRules(
        account_size=50_000,
        trailing_drawdown=5_000,
        trailing_mode="eod",
        payout_min_profit=1_000,
        payout_cadence_days=0,
        consistency_pct=0.9,
        consistency_window="since_last_payout",
    )
    cuenta = Account(reglas)
    cuenta.process_day(dia(600))
    assert cuenta.payouts == 0  # beneficio 600 < el mínimo de 1.000
    cuenta.process_day(dia(600))
    assert cuenta.payouts == 1
    assert cuenta.withdrawn_gross == pytest.approx(1_200)
    assert cuenta.window_best_day == 0.0
    assert cuenta.window_withdrawn == 0.0
    assert cuenta.window_start_balance == cuenta.balance


def test_la_ventana_de_fase_cuenta_lo_ya_retirado():
    """Con ventana de fase, el beneficio bruto incluye lo retirado.

    Si no fuera así, cada cobro empeoraría artificialmente la consistencia.
    """
    cuenta = Account(FUNDED)
    cuenta.process_day(dia(1_500))
    assert cuenta.withdrawn_gross == 1_500
    assert cuenta.window_gross_profit == pytest.approx(1_500)
    assert cuenta.gross_profit == pytest.approx(1_500)


def test_retirar_hasta_el_suelo_mata_la_cuenta_al_dia_siguiente():
    """Con colchón de retiro cero y suelo congelado, cobrar todo es suicida.

    +3.000 -> saldo 53.000, y el suelo sube hasta congelarse en 50.000. Al
    retirar los 3.000 enteros el saldo vuelve a 50.000, que **es** el suelo: el
    día siguiente incumple sin hacer nada, porque el suelo no baja con el saldo.

    No es un fallo del simulador. Es la razón de que los reglamentos tengan un
    colchón mínimo de retiro, y de que el bot deba dejar siempre margen por
    encima del suelo antes de solicitar un cobro.
    """
    cuenta = Account(FUNDED)  # payout_retain_buffer = 0, congelación en 50.000
    cuenta.process_day(dia(3_000))
    assert cuenta.payouts == 1
    assert cuenta.withdrawn_gross == pytest.approx(3_000)
    assert cuenta.balance == 50_000
    assert cuenta.floor == 50_000
    assert cuenta.buffer_to_floor == 0

    cuenta.process_day(dia(0.0))
    assert cuenta.status is Status.INCUMPLIDA
    assert cuenta.breach_reason is Breach.TRAILING_CIERRE


def test_el_colchon_de_retiro_evita_ese_suicidio():
    """Mismo día, con 500 de colchón: retira 2.500 y sobrevive con 500 de margen."""
    reglas = PhaseRules(
        account_size=50_000,
        trailing_drawdown=2_000,
        trailing_mode="eod",
        floor_freeze_level=50_000,
        payout_min_profit=1_000,
        payout_cadence_days=0,
        payout_retain_buffer=500,
        min_trading_days=0,
    )
    cuenta = Account(reglas)
    cuenta.process_day(dia(3_000))
    assert cuenta.withdrawn_gross == pytest.approx(2_500)
    assert cuenta.balance == 50_500
    assert cuenta.floor == 50_000
    assert cuenta.buffer_to_floor == 500

    cuenta.process_day(dia(0.0))
    assert cuenta.is_active


def test_el_historial_se_guarda_solo_si_se_pide():
    cuenta = Account(EVAL_EOD, track_history=True)
    cuenta.process_day(dia(500))
    cuenta.process_day(dia(-200))
    assert len(cuenta.history) == 2
    assert cuenta.history[0].closing_balance == 50_500
    assert cuenta.history[1].event == "normal"

    sin_historial = Account(EVAL_EOD)
    sin_historial.process_day(dia(500))
    assert sin_historial.history == []


def test_resumen_legible():
    cuenta = Account(FUNDED)
    cuenta.process_day(dia(1_500))
    resumen = cuenta.summary()
    assert "activa" in resumen
    assert "cobros" in resumen


# ---------------------------------------------------------------------------
# Modelo de día
# ---------------------------------------------------------------------------


def test_dia_desde_operaciones():
    """Cumulada de [+100, -300, +250] = [100, -200, 50]."""
    d = day_from_trades([100.0, -300.0, 250.0])
    assert d.net == pytest.approx(50.0)
    assert d.high == pytest.approx(100.0)
    assert d.low == pytest.approx(-200.0)
    assert d.n_trades == 3


def test_dia_sin_operaciones():
    d = day_from_trades([])
    assert d.net == 0.0 and d.n_trades == 0
    assert not d.es_dia_de_operativa


def test_dias_solo_con_cierres_no_tienen_excursion():
    dias = days_from_closes_only([100.0, -50.0, 0.0])
    assert dias[0].high == 100.0 and dias[0].low == 0.0
    assert dias[1].high == 0.0 and dias[1].low == -50.0
    assert dias[2].net == 0.0


def test_un_maximo_por_debajo_del_cierre_es_imposible():
    with pytest.raises(DayError, match="máximo del día"):
        DayOutcome(net=500, high=100, low=0, n_trades=1)


def test_un_minimo_por_encima_del_cierre_es_imposible():
    with pytest.raises(DayError, match="mínimo del día"):
        DayOutcome(net=-500, high=0, low=-100, n_trades=1)


def test_un_dia_sin_operaciones_no_puede_mover_el_capital():
    with pytest.raises(DayError, match="no puede mover"):
        DayOutcome(net=100, high=100, low=0, n_trades=0)


def test_excursion_adversa_es_positiva():
    assert dia(-300).excursion_adversa == 300


# ---------------------------------------------------------------------------
# Remuestreo
# ---------------------------------------------------------------------------


def test_el_remuestreo_devuelve_el_numero_de_dias_pedido():
    historicos = [dia(float(i)) for i in range(1, 21)]
    muestreador = BlockBootstrapSampler(historicos, block_size=5, seed=1)
    assert len(muestreador.sample(37)) == 37
    assert muestreador.n_historical_days == 20


def test_el_remuestreo_es_reproducible():
    historicos = [dia(float(i)) for i in range(1, 21)]
    a = BlockBootstrapSampler(historicos, block_size=5, seed=7).sample(50)
    b = BlockBootstrapSampler(historicos, block_size=5, seed=7).sample(50)
    assert [d.net for d in a] == [d.net for d in b]


def test_el_remuestreo_es_circular():
    """Con bloque del tamaño de la muestra, cada bloque es una rotación completa."""
    historicos = [dia(float(i)) for i in range(1, 6)]
    muestreador = BlockBootstrapSampler(historicos, block_size=5, seed=3)
    muestra = muestreador.sample(5)
    assert sorted(d.net for d in muestra) == [1.0, 2.0, 3.0, 4.0, 5.0]


def test_el_remuestreo_rechaza_configuraciones_imposibles():
    with pytest.raises(DayError):
        BlockBootstrapSampler([dia(1.0)], block_size=1)
    with pytest.raises(DayError):
        BlockBootstrapSampler([dia(1.0), dia(2.0)], block_size=5)
    with pytest.raises(DayError):
        BlockBootstrapSampler([dia(1.0), dia(2.0)]).sample(0)


def test_el_muestreador_describe_la_muestra():
    historicos = [dia(100.0), dia(-50.0, low=-400.0)]
    texto = BlockBootstrapSampler(historicos, block_size=1).describe()
    assert "excursión adversa máxima" in texto
    assert "400" in texto


# ---------------------------------------------------------------------------
# Validación del reglamento
# ---------------------------------------------------------------------------


def test_el_modo_de_trailing_debe_ser_explicito():
    with pytest.raises(RulesError, match="trailing_mode"):
        PhaseRules(
            account_size=50_000,
            trailing_drawdown=2_000,
            trailing_mode="diario",  # type: ignore[arg-type]
        )


def test_un_drawdown_de_cero_se_rechaza():
    with pytest.raises(RulesError, match="trailing_drawdown"):
        PhaseRules(account_size=50_000, trailing_drawdown=0, trailing_mode="eod")


def test_una_congelacion_por_debajo_del_suelo_inicial_se_rechaza():
    with pytest.raises(RulesError, match="floor_freeze_level"):
        PhaseRules(
            account_size=50_000,
            trailing_drawdown=2_000,
            trailing_mode="eod",
            floor_freeze_level=40_000,
        )


def test_la_evaluacion_necesita_objetivo():
    with pytest.raises(RulesError, match="profit_target"):
        FirmProgram(
            name="X",
            evaluation=PhaseRules(
                account_size=50_000, trailing_drawdown=2_000, trailing_mode="eod"
            ),
            funded=FUNDED,
            rules_source="reglamento 2026-11-01",
        )


def test_la_fase_financiada_no_debe_tener_objetivo():
    with pytest.raises(RulesError, match="no debe tener profit_target"):
        FirmProgram(
            name="X",
            evaluation=EVAL_EOD,
            funded=EVAL_EOD,
            rules_source="reglamento 2026-11-01",
        )


def test_el_programa_exige_procedencia_de_las_reglas():
    with pytest.raises(RulesError, match="rules_source"):
        FirmProgram(name="X", evaluation=EVAL_EOD, funded=FUNDED, rules_source="  ")


def test_el_programa_se_describe():
    programa = FirmProgram(
        name="Firma de prueba",
        evaluation=EVAL_EOD,
        funded=FUNDED,
        rules_source="reglamento descargado el 2026-11-01",
        evaluation_fee=150,
    )
    texto = programa.describe()
    assert "Firma de prueba" in texto
    assert "FASE DE EVALUACIÓN" in texto
    assert "al cierre" in texto
    assert programa.retry_fee == 150
