"""Lector del registro de intentos.

Las dos pruebas que más importan de este fichero comprueban que **el dato que
falta nunca favorece a quien mira el resultado**:

- :func:`test_rechaza_cribado_sin_varianza_ni_secuencia`: sin la varianza
  interna, SR0 quedaría infravalorado y el DSR inflado.
- :func:`test_una_fila_sin_secuencia_cuenta_todas_sus_variantes`: sin la
  secuencia, no se estiman intentos efectivos y se cuenta el total, que es la
  opción exigente. Si fuese al contrario, bastaría con no escribir el fichero
  para aprobar más fácil.
"""

import pytest

from core.validation import (
    EXPECTED_COLUMNS,
    InsufficientTrialDataError,
    RegistryFormatError,
    Trial,
    TrialRegistry,
)
from core.validation.trials import load_sharpe_sequence

CABECERA = "| " + " | ".join(EXPECTED_COLUMNS) + " |"
SEPARADOR = "|" + "|".join(["---"] * len(EXPECTED_COLUMNS)) + "|"

FILA_UNA_VARIANTE = (
    "| 2026-11-02 | H-001 | desequilibrio del libro en apertura | B | MNQ "
    "| 2021-2025 | umbral=0.6 | 1 | 0.10 |  | 0.10 |  | 2 | t=1.1 | descartada |"
)
FILA_CRIBADO = (
    "| 2026-11-03 | H-002 | momento transversal en perpetuos | A | perps "
    "| 2022-2025 | lookback=24..96 | 3 | 0.00 | 0.04 | 0.21 |  | 1 "
    "| ninguna supera la friccion | descartada |"
)


def escribir(tmp_path, *filas):
    ruta = tmp_path / "TRIALS.md"
    cuerpo = "\n".join(
        ["# Registro de intentos", "", CABECERA, SEPARADOR, *filas, ""]
    )
    ruta.write_text(cuerpo, encoding="utf-8")
    return ruta


def escribir_secuencia(tmp_path, nombre, valores, *, comentarios=()):
    destino = tmp_path / nombre
    destino.parent.mkdir(parents=True, exist_ok=True)
    lineas = [f"# {c}" for c in comentarios] + [f"{v:.6f}" for v in valores]
    destino.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    return destino


def fila_con_secuencia(variantes, ruta, *, media="0.02", var="", maximo="0.1"):
    return (
        f"| 2026-11-10 | H-SEQ | prueba con secuencia | A | perps | 2024 "
        f"| rejilla | {variantes} | {media} | {var} | {maximo} | {ruta} | 1 "
        f"| ver secuencia | descartada |"
    )


# ---------------------------------------------------------------------------
# Lectura
# ---------------------------------------------------------------------------


def test_lee_las_filas_y_los_campos(tmp_path):
    registro = TrialRegistry.from_markdown(
        escribir(tmp_path, FILA_UNA_VARIANTE, FILA_CRIBADO)
    )
    assert registro.n_rows == 2
    primera = registro.trials[0]
    assert primera.id == "H-001"
    assert primera.via == "B"
    assert primera.instrumento == "MNQ"
    assert primera.variantes == 1
    assert primera.sharpe_media == pytest.approx(0.10)
    assert primera.sharpe_var is None
    assert primera.decision == "descartada"
    assert not primera.tiene_secuencia


def test_n_trials_suma_variantes_y_no_cuenta_filas(tmp_path):
    """N declarado es el número de CONFIGURACIONES, no de filas del registro."""
    registro = TrialRegistry.from_markdown(
        escribir(tmp_path, FILA_UNA_VARIANTE, FILA_CRIBADO)
    )
    assert registro.n_rows == 2
    assert registro.n_trials == 4  # 1 + 3


def test_ignora_lineas_que_no_son_tabla(tmp_path):
    ruta = tmp_path / "TRIALS.md"
    ruta.write_text(
        "\n".join(
            [
                "# Registro",
                "",
                "Texto cualquiera que no es una tabla.",
                "",
                CABECERA,
                SEPARADOR,
                FILA_UNA_VARIANTE,
                "",
                "Más texto al final.",
            ]
        ),
        encoding="utf-8",
    )
    registro = TrialRegistry.from_markdown(ruta)
    assert registro.n_rows == 1


# ---------------------------------------------------------------------------
# Intentos efectivos y ficheros de secuencia
# ---------------------------------------------------------------------------


def test_una_fila_sin_secuencia_cuenta_todas_sus_variantes(tmp_path):
    """La opción exigente, y es deliberada."""
    registro = TrialRegistry.from_markdown(
        escribir(tmp_path, FILA_UNA_VARIANTE, FILA_CRIBADO)
    )
    assert registro.rows_with_sequence == 0
    assert registro.n_effective_trials == registro.n_trials == 4
    assert registro.effective_reduction == pytest.approx(1.0)


def test_una_secuencia_correlada_reduce_los_intentos_efectivos(tmp_path):
    """Una rampa monótona es lo que produce un barrido de vecinos."""
    rampa = [0.01 + 0.001 * i for i in range(20)]
    escribir_secuencia(tmp_path, "sharpes/rampa.csv", rampa)
    registro = TrialRegistry.from_markdown(
        escribir(tmp_path, fila_con_secuencia(20, "sharpes/rampa.csv"))
    )
    fila = registro.trials[0]
    assert fila.tiene_secuencia
    assert len(fila.sharpes) == 20
    assert 1 <= fila.efectivos < 20
    assert registro.n_trials == 20
    assert registro.n_effective_trials == fila.efectivos
    assert registro.effective_reduction < 1.0


def test_una_secuencia_sin_autocorrelacion_no_reduce_nada(tmp_path):
    """Alternando valores, la autocorrelación de orden 1 es negativa.

    El estimador corta en el primer retardo no positivo, así que tau = 1 y los
    intentos efectivos son todos. Caso determinista, sin azar.
    """
    alterna = [0.05 if i % 2 == 0 else -0.05 for i in range(20)]
    escribir_secuencia(tmp_path, "sharpes/alterna.csv", alterna)
    registro = TrialRegistry.from_markdown(
        escribir(tmp_path, fila_con_secuencia(20, "sharpes/alterna.csv"))
    )
    assert registro.trials[0].efectivos == 20
    assert registro.effective_reduction == pytest.approx(1.0)


def test_la_secuencia_debe_cuadrar_con_las_variantes(tmp_path):
    escribir_secuencia(tmp_path, "sharpes/corta.csv", [0.01, 0.02, 0.03])
    with pytest.raises(RegistryFormatError, match="incoherente consigo mismo"):
        TrialRegistry.from_markdown(
            escribir(tmp_path, fila_con_secuencia(20, "sharpes/corta.csv"))
        )


def test_una_secuencia_que_no_existe_es_un_error(tmp_path):
    with pytest.raises(RegistryFormatError, match="no existe el fichero de secuencia"):
        TrialRegistry.from_markdown(
            escribir(tmp_path, fila_con_secuencia(5, "sharpes/fantasma.csv"))
        )


def test_con_secuencia_no_hace_falta_declarar_la_varianza(tmp_path):
    """El fichero es la fuente de verdad, así que la columna sobra."""
    valores = [0.01, 0.02, 0.03, 0.02, 0.01]
    escribir_secuencia(tmp_path, "sharpes/s.csv", valores)
    registro = TrialRegistry.from_markdown(
        escribir(tmp_path, fila_con_secuencia(5, "sharpes/s.csv", media="", var=""))
    )
    fila = registro.trials[0]
    assert fila.sharpe_var is None
    assert fila.media_real == pytest.approx(sum(valores) / len(valores))
    assert fila.varianza_real > 0.0


def test_la_secuencia_manda_sobre_los_valores_declarados(tmp_path):
    """Los de la tabla son un resumen legible y pueden venir redondeados."""
    valores = [0.10, 0.20, 0.30]
    escribir_secuencia(tmp_path, "sharpes/s.csv", valores)
    registro = TrialRegistry.from_markdown(
        escribir(
            tmp_path,
            fila_con_secuencia(3, "sharpes/s.csv", media="0.99", var="99.0"),
        )
    )
    fila = registro.trials[0]
    assert fila.sharpe_media == pytest.approx(0.99)  # lo declarado se conserva
    assert fila.media_real == pytest.approx(0.20)  # pero manda el fichero
    assert fila.varianza_real == pytest.approx(0.01)


def test_carga_de_secuencias_admite_comentarios_y_comas(tmp_path):
    destino = tmp_path / "s.csv"
    destino.write_text(
        "# de donde salio\n# orden real de ejecucion\n0.01, 0.02\n\n0.03\n",
        encoding="utf-8",
    )
    assert load_sharpe_sequence(destino) == pytest.approx((0.01, 0.02, 0.03))


def test_una_secuencia_vacia_es_un_error(tmp_path):
    destino = tmp_path / "s.csv"
    destino.write_text("# solo comentarios\n\n", encoding="utf-8")
    with pytest.raises(RegistryFormatError, match="no contiene ningún valor"):
        load_sharpe_sequence(destino)


def test_una_secuencia_con_basura_es_un_error(tmp_path):
    destino = tmp_path / "s.csv"
    destino.write_text("0.01\nno_es_un_numero\n", encoding="utf-8")
    with pytest.raises(RegistryFormatError, match="no se puede leer como número"):
        load_sharpe_sequence(destino)


# ---------------------------------------------------------------------------
# Varianza
# ---------------------------------------------------------------------------


def test_varianza_calculada_a_mano(tmp_path):
    """Descomposición de la varianza total, con las dos filas del fixture.

    Fila 1: n=1, m=0,10, v=None
    Fila 2: n=3, m=0,00, v=0,04

    N      = 4
    M      = (1*0,10 + 3*0,00)/4 = 0,025
    dentro = (1-1)*0 + (3-1)*0,04 = 0,08
    entre  = 1*(0,10-0,025)^2 + 3*(0,00-0,025)^2
           = 0,005625 + 0,001875 = 0,0075
    V      = (0,08 + 0,0075)/(4-1) = 0,0875/3 = 0,02916667
    """
    registro = TrialRegistry.from_markdown(
        escribir(tmp_path, FILA_UNA_VARIANTE, FILA_CRIBADO)
    )
    assert registro.sharpe_variance() == pytest.approx(0.02916667, rel=1e-6)


def test_rechaza_cribado_sin_varianza_ni_secuencia(tmp_path):
    fila = (
        "| 2026-11-04 | H-003 | cribado masivo | A | perps | 2022-2025 "
        "| rejilla | 500 | 0.05 |  | 0.4 |  | 1 | varias | descartada |"
    )
    with pytest.raises(InsufficientTrialDataError, match="INFRAVALORA"):
        TrialRegistry.from_markdown(escribir(tmp_path, fila))


def test_sin_ningun_sharpe_no_hay_varianza(tmp_path):
    fila = (
        "| 2026-11-05 | H-004 | idea sin medir | A | perps | 2022-2025 "
        "| n/a | 1 |  |  |  |  | 1 | sin medir | pendiente |"
    )
    registro = TrialRegistry.from_markdown(escribir(tmp_path, fila))
    with pytest.raises(InsufficientTrialDataError, match="ninguna fila"):
        registro.sharpe_variance()


def test_una_sola_configuracion_no_tiene_varianza(tmp_path):
    registro = TrialRegistry.from_markdown(escribir(tmp_path, FILA_UNA_VARIANTE))
    with pytest.raises(InsufficientTrialDataError, match="no está definida"):
        registro.sharpe_variance()


# ---------------------------------------------------------------------------
# Errores de formato
# ---------------------------------------------------------------------------


def test_rechaza_cabecera_distinta(tmp_path):
    ruta = tmp_path / "TRIALS.md"
    ruta.write_text("| fecha | id | otra |\n|---|---|---|\n", encoding="utf-8")
    with pytest.raises(RegistryFormatError, match="ninguna tabla tiene la cabecera"):
        TrialRegistry.from_markdown(ruta)


def test_el_error_de_cabecera_dice_que_encontro(tmp_path):
    """Un nombre de columna mal escrito tiene que ser diagnosticable."""
    ruta = tmp_path / "TRIALS.md"
    mala = CABECERA.replace("sharpe_media", "sharpe_medio")
    ruta.write_text(f"{mala}\n{SEPARADOR}\n", encoding="utf-8")
    with pytest.raises(RegistryFormatError, match="sharpe_medio"):
        TrialRegistry.from_markdown(ruta)


def test_las_tablas_explicativas_no_se_confunden_con_datos(tmp_path):
    """Un registro es también documentación, y la documentación lleva tablas.

    Este fichero tiene una tabla explicativa antes y otra después de los datos:
    sólo cuenta la que tiene la cabecera del registro.
    """
    ruta = tmp_path / "TRIALS.md"
    ruta.write_text(
        "\n".join(
            [
                "# Registro",
                "",
                "## Una tabla de la documentación, antes",
                "",
                "| Orden | Efectivos |",
                "|---|---|",
                "| natural | 13 |",
                "| mezclado | 206 |",
                "",
                "## Los datos",
                "",
                CABECERA,
                SEPARADOR,
                FILA_UNA_VARIANTE,
                FILA_CRIBADO,
                "",
                "## Y otra tabla explicativa, después",
                "",
                "| Fila | Declaradas | Efectivas |",
                "|---|---|---|",
                "| H-001 | 1 | 1 |",
                "",
            ]
        ),
        encoding="utf-8",
    )
    registro = TrialRegistry.from_markdown(ruta)
    assert registro.n_rows == 2
    assert registro.n_trials == 4


def test_dos_tablas_de_registro_son_ambiguas(tmp_path):
    ruta = tmp_path / "TRIALS.md"
    ruta.write_text(
        "\n".join(
            [
                CABECERA,
                SEPARADOR,
                FILA_UNA_VARIANTE,
                "",
                "texto entre medias",
                "",
                CABECERA,
                SEPARADOR,
                FILA_CRIBADO,
                "",
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(RegistryFormatError, match="2 tablas con la cabecera"):
        TrialRegistry.from_markdown(ruta)


def test_rechaza_fila_con_columnas_de_menos(tmp_path):
    with pytest.raises(RegistryFormatError, match="columnas"):
        TrialRegistry.from_markdown(escribir(tmp_path, "| 2026-11-02 | H-9 | corta |"))


def test_rechaza_variantes_no_entero(tmp_path):
    fila = FILA_UNA_VARIANTE.replace("| 1 | 0.10 |", "| muchas | 0.10 |")
    with pytest.raises(RegistryFormatError, match="entero"):
        TrialRegistry.from_markdown(escribir(tmp_path, fila))


def test_rechaza_variantes_cero(tmp_path):
    fila = FILA_UNA_VARIANTE.replace("| 1 | 0.10 |", "| 0 | 0.10 |")
    with pytest.raises(RegistryFormatError, match=">= 1"):
        TrialRegistry.from_markdown(escribir(tmp_path, fila))


def test_registro_inexistente_es_un_error_explicito(tmp_path):
    with pytest.raises(RegistryFormatError, match="puertas 1 y 6"):
        TrialRegistry.from_markdown(tmp_path / "no-existe.md")


def test_fichero_sin_tabla(tmp_path):
    ruta = tmp_path / "TRIALS.md"
    ruta.write_text("sólo texto, ninguna tabla\n", encoding="utf-8")
    with pytest.raises(RegistryFormatError, match="ninguna tabla"):
        TrialRegistry.from_markdown(ruta)


# ---------------------------------------------------------------------------
# Búsqueda y resumen
# ---------------------------------------------------------------------------


def test_busca_para_no_repetir_experimentos(tmp_path):
    registro = TrialRegistry.from_markdown(
        escribir(tmp_path, FILA_UNA_VARIANTE, FILA_CRIBADO)
    )
    assert len(registro.find("momento")) == 1
    assert len(registro.find("MNQ")) == 1
    assert registro.find("volatilidad implícita") == []


def test_resumen_muestra_las_dos_n(tmp_path):
    registro = TrialRegistry.from_markdown(
        escribir(tmp_path, FILA_UNA_VARIANTE, FILA_CRIBADO)
    )
    resumen = registro.summary()
    assert "configuraciones declaradas : 4" in resumen
    assert "configuraciones efectivas  : 4" in resumen
    assert "0.029167" in resumen
    assert "AVISO" in resumen  # dos filas sin secuencia


def test_el_resumen_avisa_de_la_reduccion(tmp_path):
    rampa = [0.01 + 0.001 * i for i in range(20)]
    escribir_secuencia(tmp_path, "sharpes/rampa.csv", rampa)
    registro = TrialRegistry.from_markdown(
        escribir(tmp_path, fila_con_secuencia(20, "sharpes/rampa.csv"))
    )
    resumen = registro.summary()
    assert "1 con secuencia" in resumen
    assert "configuraciones declaradas : 20" in resumen
    assert "AVISO" not in resumen  # todas las filas tienen secuencia


def test_resumen_dice_cuando_la_varianza_no_es_calculable(tmp_path):
    registro = TrialRegistry.from_markdown(escribir(tmp_path, FILA_UNA_VARIANTE))
    assert "no calculable" in registro.summary()


def test_registro_en_memoria(tmp_path):
    """Se puede construir sin fichero, para pruebas y para uso programático."""
    registro = TrialRegistry(
        [
            Trial(
                fecha="2026-11-02",
                id="H-001",
                razon_economica="prueba",
                via="A",
                instrumento="perps",
                periodo="2024",
                parametros="x=1",
                variantes=10,
                sharpe_media=0.0,
                sharpe_var=0.01,
                sharpe_max=0.2,
                escalon="1",
                resultado="n/a",
                decision="descartada",
                linea=1,
            )
        ]
    )
    assert registro.n_trials == 10
    assert registro.n_effective_trials == 10  # sin secuencia, cuenta completa
    # dentro = 9*0,01 = 0,09 ; entre = 0 ; V = 0,09/9 = 0,01
    assert registro.sharpe_variance() == pytest.approx(0.01)


def test_registro_en_memoria_con_secuencia():
    """La secuencia se puede pasar directamente, sin fichero."""
    valores = tuple(0.01 + 0.001 * i for i in range(20))
    registro = TrialRegistry(
        [
            Trial(
                fecha="2026-11-02",
                id="H-SEQ",
                razon_economica="prueba",
                via="A",
                instrumento="perps",
                periodo="2024",
                parametros="rejilla",
                variantes=20,
                sharpe_media=None,
                sharpe_var=None,
                sharpe_max=None,
                escalon="1",
                resultado="n/a",
                decision="descartada",
                sharpes=valores,
            )
        ]
    )
    assert registro.n_trials == 20
    assert 1 <= registro.n_effective_trials < 20
    assert registro.rows_with_sequence == 1


# ---------------------------------------------------------------------------
# Hipotesis PRE-INSCRITAS: registradas pero todavia sin evaluar
# ---------------------------------------------------------------------------
#
# El metodo exige escribir la hipotesis ANTES de mirar los resultados, asi que
# el registro tiene que admitir filas sin Sharpe. Dos propiedades que no deben
# poder cambiar sin que algo salte:
#
# 1. Una fila pendiente SI cuenta en el N declarado. Contarla endurece las
#    puertas de las demas hipotesis, nunca las relaja. Y hacer que no contara
#    crearia una palanca: marcar una fila como 'pendiente' para bajar el N.
# 2. Una fila pendiente NO permite calcular el DSR. El arnes se niega con un
#    mensaje claro en vez de suponer un valor.


CABECERA_MD = (
    "| fecha | id | razon_economica | via | instrumento | periodo | parametros "
    "| variantes | sharpe_media | sharpe_var | sharpe_max | sharpes | escalon "
    "| resultado | decision |\n"
    "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
)


def _registro(tmp_path, *filas):
    ruta = tmp_path / "TRIALS.md"
    ruta.write_text(CABECERA_MD + "".join(f + "\n" for f in filas), encoding="utf-8")
    return TrialRegistry.from_markdown(ruta)


FILA_PENDIENTE = ("| 2026-10-22 | H-001 | una razon economica escrita antes de "
                  "mirar | A | perps | futuro | regla fija | 1 |  |  |  |  |  "
                  "| SIN EVALUAR | pendiente |")
FILA_EVALUADA = ("| 2026-11-01 | H-002 | otra razon | A | BTC | 2022-2025 | "
                 "umbral=1 | 1 | 0.05 |  | 0.05 |  | 2 | t=1.2 | descartada |")


def test_una_fila_pre_inscrita_se_lee_sin_sharpe(tmp_path):
    r = _registro(tmp_path, FILA_PENDIENTE)
    assert len(r.trials) == 1
    assert r.trials[0].sharpe_media is None
    assert r.trials[0].decision == "pendiente"


def test_una_fila_pre_inscrita_cuenta_en_el_n_declarado(tmp_path):
    """Contarla endurece; no contarla seria una palanca."""
    r = _registro(tmp_path, FILA_PENDIENTE)
    assert r.n_trials == 1
    con_otra = _registro(tmp_path, FILA_PENDIENTE, FILA_EVALUADA)
    assert con_otra.n_trials == 2


def test_solo_pre_inscripciones_no_permite_calcular_el_dsr(tmp_path):
    """El arnes se niega en vez de suponer un valor."""
    r = _registro(tmp_path, FILA_PENDIENTE)
    with pytest.raises(InsufficientTrialDataError) as exc:
        r.sharpe_variance()
    assert "no va a suponer" in str(exc.value)


def test_una_pre_inscripcion_no_contamina_la_varianza_de_las_evaluadas(tmp_path):
    """Su Sharpe ausente se excluye del calculo, no entra como cero."""
    solo_evaluadas = _registro(tmp_path, FILA_EVALUADA, FILA_EVALUADA.replace(
        "H-002", "H-003").replace("0.05 |  | 0.05", "0.09 |  | 0.09"))
    con_pendiente = _registro(tmp_path, FILA_PENDIENTE, FILA_EVALUADA,
                              FILA_EVALUADA.replace("H-002", "H-003").replace(
                                  "0.05 |  | 0.05", "0.09 |  | 0.09"))
    assert con_pendiente.sharpe_variance() == solo_evaluadas.sharpe_variance()


def test_se_puede_buscar_una_pre_inscripcion_por_palabra(tmp_path):
    """Para no volver a inscribir lo mismo con otro nombre."""
    r = _registro(tmp_path, FILA_PENDIENTE)
    assert [t.id for t in r.find("economica")] == ["H-001"]
    assert r.find("momento") == []
