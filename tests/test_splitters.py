"""Purgado, embargo y CPCV.

La prueba que importa es la de fuga: un particionador que no purga produce
backtests excelentes por una razón que no tiene nada que ver con el mercado, y
no da ningún síntoma. Aquí se comprueba con datos donde el solape es conocido.
"""

import numpy as np
import pandas as pd
import pytest

from core.validation import (
    CombinatorialPurgedCV,
    LeakageError,
    PurgedKFold,
    ValidationError,
    assert_no_temporal_leakage,
    overlap_fraction,
)


def make_labels(n: int = 200, span: int = 0, freq: str = "h") -> pd.Series:
    """Etiquetas que abarcan ``span`` barras a partir de cada observación.

    ``span=0`` son etiquetas que no solapan (fin = inicio).
    """
    idx = pd.date_range("2024-01-01", periods=n, freq=freq)
    ends = idx[np.minimum(np.arange(n) + span, n - 1)]
    return pd.Series(ends, index=idx)


# ---------------------------------------------------------------------------
# Validación de entradas
# ---------------------------------------------------------------------------


def test_rechaza_label_end_desordenada():
    labels = make_labels(50)
    revuelta = labels.iloc[::-1]
    with pytest.raises(ValidationError, match="ordenada"):
        list(PurgedKFold(3).split(revuelta))


def test_rechaza_etiqueta_que_termina_antes_de_empezar():
    labels = make_labels(50)
    roto = labels.copy()
    roto.iloc[10] = roto.index[5]
    with pytest.raises(ValidationError, match="termina antes de empezar"):
        list(PurgedKFold(3).split(roto))


def test_rechaza_n_splits_menor_que_dos():
    with pytest.raises(ValidationError):
        PurgedKFold(1)


def test_rechaza_embargo_fuera_de_rango():
    with pytest.raises(ValidationError):
        PurgedKFold(3, embargo=1.0)


# ---------------------------------------------------------------------------
# PurgedKFold
# ---------------------------------------------------------------------------


def test_los_bloques_de_prueba_parten_los_datos_sin_solapar():
    labels = make_labels(200)
    splits = list(PurgedKFold(5).split(labels))
    assert len(splits) == 5
    todos = np.concatenate([s.test for s in splits])
    assert np.array_equal(np.sort(todos), np.arange(200))


def test_sin_solape_ni_embargo_el_entrenamiento_es_todo_lo_demas():
    """Con etiquetas que no solapan, purgar no debe quitar nada extra."""
    labels = make_labels(200, span=0)
    for split in PurgedKFold(5).split(labels):
        assert split.train.size == 200 - split.test.size
        assert np.intersect1d(split.train, split.test).size == 0


def test_con_solape_el_purgado_quita_filas_adicionales():
    labels = make_labels(200, span=5)
    for split in PurgedKFold(5).split(labels):
        assert split.train.size < 200 - split.test.size


def test_el_embargo_quita_todavia_mas():
    labels = make_labels(200, span=5)
    sin = [s.train.size for s in PurgedKFold(5).split(labels)]
    con = [s.train.size for s in PurgedKFold(5, embargo=0.05).split(labels)]
    # El último pliegue no tiene nada a su derecha que embargar.
    assert sum(con) < sum(sin)


@pytest.mark.parametrize("span", [0, 1, 5, 20])
@pytest.mark.parametrize("embargo", [0.0, 0.02])
def test_purgedkfold_no_tiene_fuga_temporal(span, embargo):
    labels = make_labels(300, span=span)
    cv = PurgedKFold(6, embargo=embargo)
    filas_embargo = int(300 * embargo)
    for split in cv.split(labels):
        assert_no_temporal_leakage(split, labels, embargo_rows=filas_embargo)


def test_la_comprobacion_de_fuga_detecta_un_pliegue_sucio():
    """Un k-fold ingenuo sobre etiquetas solapadas debe ser detectado."""
    labels = make_labels(200, span=10)
    from core.validation.splitters import Split

    test = np.arange(100, 140)
    train = np.setdiff1d(np.arange(200), test)  # sin purgar, a propósito
    with pytest.raises(LeakageError, match="solapan"):
        assert_no_temporal_leakage(Split(train=train, test=test), labels)


def test_split_rechaza_indices_compartidos():
    from core.validation.splitters import Split

    with pytest.raises(LeakageError, match="compartidos"):
        Split(train=np.array([1, 2, 3]), test=np.array([3, 4]))


# ---------------------------------------------------------------------------
# CPCV
# ---------------------------------------------------------------------------


def test_cpcv_numero_de_pliegues_y_de_caminos():
    cv = CombinatorialPurgedCV(n_groups=6, n_test_groups=2)
    assert cv.get_n_splits() == 15  # C(6,2)
    assert cv.n_paths == 5  # C(5,1)
    assert len(cv.combinations) == 15


def test_cpcv_cada_pliegue_prueba_el_numero_correcto_de_grupos():
    labels = make_labels(240)
    cv = CombinatorialPurgedCV(n_groups=6, n_test_groups=2)
    for split in cv.split(labels):
        assert split.test_groups is not None
        assert len(split.test_groups) == 2
        # 240 filas en 6 grupos: 40 por grupo, 80 en la prueba.
        assert split.test.size == 80


@pytest.mark.parametrize("span", [0, 5])
@pytest.mark.parametrize("embargo", [0.0, 0.01])
def test_cpcv_no_tiene_fuga_temporal(span, embargo):
    labels = make_labels(240, span=span)
    cv = CombinatorialPurgedCV(n_groups=6, n_test_groups=2, embargo=embargo)
    filas_embargo = int(240 * embargo)
    for split in cv.split(labels):
        assert_no_temporal_leakage(split, labels, embargo_rows=filas_embargo)


def test_cpcv_los_caminos_cubren_cada_grupo_exactamente_una_vez():
    cv = CombinatorialPurgedCV(n_groups=6, n_test_groups=2)
    caminos = cv.reconstruct_paths()
    assert len(caminos) == cv.n_paths

    combos = cv.combinations
    for camino in caminos:
        grupos = [g for _, g in camino]
        assert sorted(grupos) == list(range(6))
        for indice_pliegue, grupo in camino:
            assert grupo in combos[indice_pliegue]


def test_cpcv_cada_grupo_aparece_en_n_paths_pliegues():
    cv = CombinatorialPurgedCV(n_groups=7, n_test_groups=3)
    conteo = {g: 0 for g in range(7)}
    for combo in cv.combinations:
        for g in combo:
            conteo[g] += 1
    assert set(conteo.values()) == {cv.n_paths}


def test_cpcv_un_grupo_de_prueba_equivale_a_un_kfold_en_numero_de_pliegues():
    cv = CombinatorialPurgedCV(n_groups=5, n_test_groups=1)
    assert cv.get_n_splits() == 5
    assert cv.n_paths == 1


def test_cpcv_rechaza_configuraciones_imposibles():
    with pytest.raises(ValidationError):
        CombinatorialPurgedCV(n_groups=2, n_test_groups=1)
    with pytest.raises(ValidationError):
        CombinatorialPurgedCV(n_groups=5, n_test_groups=5)


# ---------------------------------------------------------------------------
# Diagnóstico de solape
# ---------------------------------------------------------------------------


def test_overlap_fraction_es_cero_sin_solape():
    assert overlap_fraction(make_labels(200, span=0)) == pytest.approx(0.0, abs=1e-9)


def test_overlap_fraction_detecta_el_solape_conocido():
    """Etiquetas de 5 barras sobre barras de 1 hora: la fracción debe rondar 5.

    Queda algo por debajo porque las últimas etiquetas se recortan al final de
    la serie.
    """
    assert 4.5 < overlap_fraction(make_labels(200, span=5)) < 5.1
