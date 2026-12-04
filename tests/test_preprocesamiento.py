from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.preprocesamiento import (
    RAW_ALL_INPUT_COLS,
    TARGET_COL,
    PreprocesadorInventario,
    chronological_cv_splits,
    compute_derived_features,
    extract_lineage,
    load_and_deduplicate_raw,
    temporal_train_test_split,
)

ROOT = Path(__file__).resolve().parent.parent


def _sample_df(n: int = 10) -> pd.DataFrame:
    rows = []
    cats = ["Alimentos", "Bebidas", "Aseo", "Electrónica", "Ferretería", "Papelería", "Textil"]
    bods = ["Bodega Central", "Bodega Norte", "Bodega Oriente", "Bodega Sur"]
    abcs = ["A", "B", "C"]
    for i in range(n):
        rows.append({
            "id_registro": f"TST-{i:04d}",
            "fecha_corte": f"2026-03-{(i % 20) + 1:02d}",
            "id_producto": f"P{i:04d}",
            "categoria": cats[i % len(cats)],
            "clase_abc": abcs[i % len(abcs)],
            "bodega": bods[i % len(bods)],
            "id_proveedor": f"PRV{(i % 5) + 1:03d}",
            "nit": f"80012345{i % 10}-1",
            "stock_actual": float(50 + i * 20),
            "stock_minimo": float(30 + i * 5),
            "ventas_prom_diaria_30d": float(10 + i),
            "ventas_ult_7d": float(11 + i),
            "promocion_activa": i % 2,
            "pedido_en_transito": (i + 1) % 2,
            "lead_time_dias": float(5 + (i % 10)),
            "lead_time_std_dias": 1.5,
            "tasa_incumplimiento_prov": 0.12,
            "dias_desde_ultima_reposicion": 10 + i,
            "mermas_30d_unid": float(i % 4),
            "ajustes_manuales_30d": i % 3,
            "costo_unitario": float(5000 + i * 1000),
        })
    return pd.DataFrame(rows, columns=RAW_ALL_INPUT_COLS)


def test_preprocessor_schema_and_finite_output():
    df = _sample_df(20)
    prep = PreprocesadorInventario().fit(df)
    Xt = prep.transform(df)
    assert Xt.shape[0] == 20
    assert np.isfinite(Xt.to_numpy(dtype=float)).all()
    assert list(Xt.columns) == prep.feature_names_out_


def test_preprocessor_preserves_low_stock_and_handles_edge_cases():
    df = _sample_df(20)
    prep = PreprocesadorInventario(upper_only_iqr=True).fit(df)

    # Stock muy bajo (2 unidades) NO debe ser reemplazado por valla IQR inferior
    edge = _sample_df(1)
    edge.loc[0, "stock_actual"] = 2.0
    edge.loc[0, "categoria"] = "CategoriaInexistente"
    edge.loc[0, "bodega"] = "Bodega Inexistente"
    edge.loc[0, "clase_abc"] = "Z"
    edge.loc[0, "mermas_30d_unid"] = np.nan

    Xt, inter = prep.transform_with_derived(edge)
    assert inter.loc[0, "stock_actual"] == 2.0
    assert np.isfinite(Xt.to_numpy(dtype=float)).all()


def test_zero_denominator_guard_in_derived_features():
    df = _sample_df(2)
    df.loc[0, "ventas_prom_diaria_30d"] = 0.0
    df.loc[0, "stock_minimo"] = 0.0
    df.loc[0, "stock_actual"] = 0.0
    out = compute_derived_features(df)
    for col in ["cobertura_dias", "ratio_stock_minimo", "tendencia_ventas_7d", "tasa_merma_30d", "presion_reposicion"]:
        assert np.isfinite(out[col].to_numpy(dtype=float)).all()


def test_lineage_separation_and_forbidden_target():
    df = _sample_df(3)
    lin = extract_lineage(df)
    assert list(lin.columns) == ["id_registro", "fecha_corte", "id_producto", "id_proveedor", "nit"]
    prep = PreprocesadorInventario().fit(df)
    for col in ["id_registro", "id_producto", "id_proveedor", "nit", "fecha_corte"]:
        assert col not in prep.feature_names_out_

    df_with_target = df.copy()
    df_with_target[TARGET_COL] = 0
    with pytest.raises(ValueError, match=TARGET_COL):
        prep.transform(df_with_target)


def test_exported_columns_match_preprocessor():
    cols = json.loads((ROOT / "modelo" / "columnas.json").read_text(encoding="utf-8"))
    assert len(cols) == 32
    raw_csv = ROOT / "datos" / "dataset_inventario_B192_raw.csv"
    if raw_csv.is_file():
        dedup, info = load_and_deduplicate_raw(str(raw_csv))
        assert info["filas_crudas"] == 6090
        assert info["filas_unicas"] == 6000
        tr, te, split_meta = temporal_train_test_split(dedup, test_weeks=6, min_gap_days=7)
        assert split_meta["separacion_dias"] >= 7
        assert tr["fecha_corte"].max() < te["fecha_corte"].min()
        folds = chronological_cv_splits(tr, n_splits=3, val_weeks_per_fold=4, min_gap_days=7)
        assert len(folds) == 3
        for idx_tr, idx_va, finfo in folds:
            assert finfo["val_positivos"] > 0 and finfo["val_negativos"] > 0
            assert tr.loc[idx_tr, "fecha_corte"].max() < tr.loc[idx_va, "fecha_corte"].min()
