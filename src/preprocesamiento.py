"""
src/preprocesamiento.py
Módulo reproducible de preparación de datos crudos para el Proyecto B192.

Reconstruye desde el CSV crudo:
  1. Deduplicación y auditoría determinista (texto, NIT, reglas de dominio).
  2. Separación estricta de metadatos de linaje y prohibición de fuga del target.
  3. Partición temporal independiente (Semanas 1-20 train / Semanas 21-26 test)
     y folds cronológicos de ventana expansiva dentro de entrenamiento.
  4. Ajuste (fit) exclusivamente sobre train y transformación (transform)
     mediante PreprocesadorInventario (serializable con joblib).
"""
from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

EPS = 1e-6
TARGET_COL = "quiebre_stock_7d"
LINEAGE_COLS = ["id_registro", "fecha_corte", "id_producto", "id_proveedor", "nit"]

VALID_CATEGORIAS = [
    "Alimentos",
    "Aseo",
    "Bebidas",
    "Electrónica",
    "Ferretería",
    "Papelería",
    "Textil",
]
VALID_BODEGAS = [
    "Bodega Central",
    "Bodega Norte",
    "Bodega Oriente",
    "Bodega Sur",
]
VALID_CLASE_ABC = ["A", "B", "C"]

RAW_REQUIRED_COLS = [
    "id_registro",
    "fecha_corte",
    "id_producto",
    "categoria",
    "clase_abc",
    "bodega",
    "id_proveedor",
    "stock_actual",
    "stock_minimo",
    "ventas_prom_diaria_30d",
    "ventas_ult_7d",
    "promocion_activa",
    "pedido_en_transito",
    "lead_time_dias",
    "lead_time_std_dias",
    "tasa_incumplimiento_prov",
    "dias_desde_ultima_reposicion",
    "mermas_30d_unid",
    "ajustes_manuales_30d",
    "costo_unitario",
]
RAW_ALL_INPUT_COLS = [
    "id_registro",
    "fecha_corte",
    "id_producto",
    "categoria",
    "clase_abc",
    "bodega",
    "id_proveedor",
    "nit",
    "stock_actual",
    "stock_minimo",
    "ventas_prom_diaria_30d",
    "ventas_ult_7d",
    "promocion_activa",
    "pedido_en_transito",
    "lead_time_dias",
    "lead_time_std_dias",
    "tasa_incumplimiento_prov",
    "dias_desde_ultima_reposicion",
    "mermas_30d_unid",
    "ajustes_manuales_30d",
    "costo_unitario",
]

NUM_LOG_COLS = [
    "stock_actual",
    "stock_minimo",
    "ventas_prom_diaria_30d",
    "ventas_ult_7d",
    "lead_time_dias",
    "mermas_30d_unid",
    "ajustes_manuales_30d",
    "costo_unitario",
    "cobertura_dias",
    "ratio_stock_minimo",
    "presion_reposicion",
    "tasa_merma_30d",
]
NUM_LIN_COLS = [
    "lead_time_std_dias",
    "tasa_incumplimiento_prov",
    "dias_desde_ultima_reposicion",
    "tendencia_ventas_7d",
    "mes",
]
BIN_COLS = ["promocion_activa", "pedido_en_transito"]
ORD_COLS = ["clase_abc"]
CAT_OHE_COLS = ["categoria", "bodega"]

DERIVED_COLS = [
    "cobertura_dias",
    "ratio_stock_minimo",
    "tendencia_ventas_7d",
    "tasa_merma_30d",
    "presion_reposicion",
    "mes",
]


def _clip_non_negative(arr: np.ndarray) -> np.ndarray:
    """Acota valores negativos residuales a 0 antes de aplicar log1p."""
    return np.log1p(np.clip(arr, 0.0, None))


def normalize_nit_series(series: pd.Series) -> pd.Series:
    """Normaliza NIT sintético al formato NNNNNNNNN-D preservando nulos."""
    out = pd.Series(pd.NA, index=series.index, dtype="string")
    valid = series.notna() & (series.astype("string").str.strip() != "")
    digits = series.loc[valid].astype("string").str.replace(r"\D", "", regex=True)
    has_len = digits.str.len() >= 2
    formatted = pd.Series(pd.NA, index=digits.index, dtype="string")
    formatted.loc[has_len] = digits.loc[has_len].str[:-1] + "-" + digits.loc[has_len].str[-1]
    out.loc[valid] = formatted
    return out


def clean_raw_dataframe(
    df_in: pd.DataFrame,
    deduplicate: bool = False,
    collect_audit: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, dict[str, Any]]:
    """
    Aplica limpieza determinista fila a fila sobre datos crudos.

    Reglas:
      - Opcionalmente deduplica por id_registro (solo en preparación de dataset histórico).
      - Normaliza bodega ('bod. central' -> 'Bodega Central'), categoria (nulos -> 'Desconocida')
        y clase_abc (mayúsculas).
      - Normaliza formato de NIT sintético.
      - Invalida (NaN) inconsistencias de dominio: stock_actual < 0, lead_time_dias == 99 o <= 0,
        ventas_prom_diaria_30d <= 0, stock_minimo <= 0, costo_unitario <= 0.
      - Coherencia cruzada de ventas: si ventas_ult_7d / ventas_prom_diaria_30d fuera de [0.25, 4.0],
        reemplaza ventas_prom_diaria_30d por ventas_ult_7d.
      - Extrae 'mes' (1..12) desde fecha_corte.
    """
    d = df_in.copy()
    audit: dict[str, Any] = {"filas_entrada": int(len(d))}

    if deduplicate and "id_registro" in d.columns:
        dups = int(d.duplicated("id_registro").sum())
        audit["duplicados_eliminados"] = dups
        d = d.drop_duplicates("id_registro").reset_index(drop=True)
    else:
        audit["duplicados_eliminados"] = 0

    d["fecha_corte"] = pd.to_datetime(d["fecha_corte"], errors="raise")

    bodega_norm = (
        d["bodega"]
        .astype("string")
        .fillna("Desconocida")
        .str.strip()
        .str.lower()
        .replace({"": "desconocida", "nan": "desconocida", "none": "desconocida", "bod. central": "bodega central"})
        .str.title()
    )
    d["bodega"] = bodega_norm

    cat_norm = (
        d["categoria"]
        .astype("string")
        .str.strip()
        .str.title()
        .replace({"Nan": pd.NA, "None": pd.NA, "<Na>": pd.NA, "": pd.NA})
        .fillna("Desconocida")
    )
    d["categoria"] = cat_norm

    d["clase_abc"] = d["clase_abc"].astype("string").fillna("").str.strip().str.upper()

    if "nit" in d.columns:
        d["nit_normalizado"] = normalize_nit_series(d["nit"])
    else:
        d["nit_normalizado"] = pd.Series(pd.NA, index=d.index, dtype="string")

    for num_col in [
        "stock_actual",
        "stock_minimo",
        "ventas_prom_diaria_30d",
        "ventas_ult_7d",
        "lead_time_dias",
        "lead_time_std_dias",
        "tasa_incumplimiento_prov",
        "dias_desde_ultima_reposicion",
        "mermas_30d_unid",
        "ajustes_manuales_30d",
        "costo_unitario",
    ]:
        d[num_col] = pd.to_numeric(d[num_col], errors="coerce").astype(float)

    neg_stock = d["stock_actual"] < 0
    audit["stock_negativo_invalidado"] = int(neg_stock.sum())
    d.loc[neg_stock, "stock_actual"] = np.nan

    lt_centinela = (d["lead_time_dias"] == 99) | (d["lead_time_dias"] <= 0)
    audit["lead_time_invalido"] = int((d["lead_time_dias"] == 99).sum())
    d.loc[lt_centinela, "lead_time_dias"] = np.nan

    d.loc[d["ventas_prom_diaria_30d"] <= 0, "ventas_prom_diaria_30d"] = np.nan
    d.loc[d["stock_minimo"] <= 0, "stock_minimo"] = np.nan
    d.loc[d["costo_unitario"] <= 0, "costo_unitario"] = np.nan

    valid_ratio = (d["ventas_prom_diaria_30d"] > 0) & d["ventas_ult_7d"].notna() & (d["ventas_ult_7d"] >= 0)
    ratio = pd.Series(np.nan, index=d.index, dtype=float)
    ratio.loc[valid_ratio] = d.loc[valid_ratio, "ventas_ult_7d"] / d.loc[valid_ratio, "ventas_prom_diaria_30d"]
    inco = (ratio < 0.25) | (ratio > 4.0)
    audit["ventas_incoherentes"] = int(inco.sum())
    d.loc[inco, "ventas_prom_diaria_30d"] = d.loc[inco, "ventas_ult_7d"]

    d["mes"] = d["fecha_corte"].dt.month.astype(float)

    if collect_audit:
        return d, audit
    return d


def extract_lineage(df_in: pd.DataFrame) -> pd.DataFrame:
    """Extrae metadatos de linaje separados de la matriz de predicción."""
    cols = [c for c in LINEAGE_COLS if c in df_in.columns]
    lin = df_in[cols].copy()
    if "fecha_corte" in lin.columns:
        lin["fecha_corte"] = pd.to_datetime(lin["fecha_corte"]).dt.strftime("%Y-%m-%d")
    if "nit" in lin.columns:
        lin["nit"] = normalize_nit_series(lin["nit"]).fillna("")
    return lin


def compute_derived_features(d: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula las cinco variables derivadas de inventario y reposición con protección
    contra denominadores cero.
    Nota semántica: ventas_ult_7d es el promedio diario de ventas de la última semana.
    """
    out = d.copy()
    v30 = out["ventas_prom_diaria_30d"].clip(lower=EPS)
    smin = out["stock_minimo"].clip(lower=EPS)

    out["cobertura_dias"] = out["stock_actual"] / v30
    out["ratio_stock_minimo"] = out["stock_actual"] / smin
    out["tendencia_ventas_7d"] = out["ventas_ult_7d"] / v30
    out["tasa_merma_30d"] = out["mermas_30d_unid"] / (v30 * 30.0)
    out["presion_reposicion"] = out["lead_time_dias"] / out["cobertura_dias"].clip(lower=0.5)
    return out


class PreprocesadorInventario(BaseEstimator, TransformerMixin):
    """
    Pipeline reproducible completo desde datos crudos hasta vector de 32 características.

    Ajuste de dominio documentado frente a 03_preprocesamiento.py:
      - Las vallas IQR (k=2.0 sobre log1p por categoría) se aplican por defecto solo en la cola
        superior (upper_only_iqr=True) porque valores bajos pero no negativos de stock_actual
        (p. ej. 0 a 15 unidades) son señales reales de quiebre inminente y no errores de captura.
    """

    def __init__(self, k_iqr: float = 2.0, upper_only_iqr: bool = True, drop_features: list[str] | None = None):
        self.k_iqr = k_iqr
        self.upper_only_iqr = upper_only_iqr
        self.drop_features = drop_features

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "PreprocesadorInventario":
        if TARGET_COL in X.columns:
            raise ValueError(f"La columna objetivo '{TARGET_COL}' no debe incluirse en fit().")

        d = clean_raw_dataframe(X, deduplicate=False)
        self.log_fence_cols_ = ["stock_actual", "costo_unitario", "ventas_prom_diaria_30d"]
        self.vallas_: dict[str, tuple[pd.DataFrame, pd.Series]] = {}
        for c in self.log_fence_cols_:
            vals = np.log1p(d[c].clip(lower=0.0))
            by_cat = vals.groupby(d["categoria"]).quantile([0.25, 0.75]).unstack()
            glob = vals.quantile([0.25, 0.75])
            self.vallas_[c] = (by_cat, glob)

        d = self._apply_iqr_fences(d)

        self.prov_imp_cols_ = ["lead_time_dias", "tasa_incumplimiento_prov"]
        self.cat_imp_cols_ = [
            "stock_actual",
            "ventas_prom_diaria_30d",
            "ventas_ult_7d",
            "mermas_30d_unid",
            "costo_unitario",
        ]
        self.other_num_cols_ = [
            "stock_minimo",
            "lead_time_std_dias",
            "dias_desde_ultima_reposicion",
            "ajustes_manuales_30d",
            "mes",
        ]

        if "id_proveedor" in d.columns:
            self.med_prov_ = d.groupby("id_proveedor")[self.prov_imp_cols_].median()
        else:
            self.med_prov_ = pd.DataFrame(columns=self.prov_imp_cols_)

        self.med_cat_ = d.groupby("categoria")[self.cat_imp_cols_].median()
        all_num = self.prov_imp_cols_ + self.cat_imp_cols_ + self.other_num_cols_
        self.med_glob_ = d[all_num].median()

        d = self._impute(d)
        d = compute_derived_features(d)

        drop_set = set(self.drop_features or [])
        num_log = [c for c in NUM_LOG_COLS if c not in drop_set]
        num_lin = [c for c in NUM_LIN_COLS if c not in drop_set]
        binarias = [c for c in BIN_COLS if c not in drop_set]
        ordinal = [c for c in ORD_COLS if c not in drop_set]
        cat_ohe = [c for c in CAT_OHE_COLS if c not in drop_set]

        transformers = []
        if num_log:
            transformers.append(
                (
                    "num_log",
                    Pipeline(
                        [
                            ("log", FunctionTransformer(_clip_non_negative, feature_names_out="one-to-one")),
                            ("sc", StandardScaler()),
                        ]
                    ),
                    num_log,
                )
            )
        if num_lin:
            transformers.append(("num_lin", StandardScaler(), num_lin))
        if binarias:
            transformers.append(("bin", "passthrough", binarias))
        if ordinal:
            transformers.append(
                (
                    "ord",
                    OrdinalEncoder(
                        categories=[["C", "B", "A"]],
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                    ),
                    ordinal,
                )
            )
        if cat_ohe:
            transformers.append(
                (
                    "ohe",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    cat_ohe,
                )
            )

        self.column_transformer_ = ColumnTransformer(
            transformers, verbose_feature_names_out=False
        ).set_output(transform="pandas")
        self.column_transformer_.fit(d)
        self.feature_names_out_ = list(self.column_transformer_.get_feature_names_out())

        # Valores de referencia para el formulario (en unidades crudas reales)
        self.raw_reference_medians_ = {
            "stock_actual": round(float(self.med_glob_["stock_actual"]), 0),
            "stock_minimo": round(float(self.med_glob_["stock_minimo"]), 0),
            "ventas_prom_diaria_30d": round(float(self.med_glob_["ventas_prom_diaria_30d"]), 2),
            "ventas_ult_7d": round(float(self.med_glob_["ventas_ult_7d"]), 2),
            "lead_time_dias": round(float(self.med_glob_["lead_time_dias"]), 0),
            "lead_time_std_dias": round(float(self.med_glob_["lead_time_std_dias"]), 2),
            "tasa_incumplimiento_prov": round(float(self.med_glob_["tasa_incumplimiento_prov"]), 3),
            "dias_desde_ultima_reposicion": int(round(float(self.med_glob_["dias_desde_ultima_reposicion"]))),
            "mermas_30d_unid": int(round(float(self.med_glob_["mermas_30d_unid"]))),
            "ajustes_manuales_30d": int(round(float(self.med_glob_["ajustes_manuales_30d"]))),
            "costo_unitario": round(float(self.med_glob_["costo_unitario"]), 0),
        }
        return self

    def _apply_iqr_fences(self, d: pd.DataFrame) -> pd.DataFrame:
        out = d.copy()
        for c in self.log_fence_cols_:
            by_cat, glob = self.vallas_[c]
            q1 = out["categoria"].map(by_cat[0.25]).fillna(glob[0.25])
            q3 = out["categoria"].map(by_cat[0.75]).fillna(glob[0.75])
            iqr = (q3 - q1).fillna(0.0)
            vals = np.log1p(out[c].clip(lower=0.0))
            if self.upper_only_iqr:
                mask = vals > (q3 + self.k_iqr * iqr)
            else:
                mask = (vals > (q3 + self.k_iqr * iqr)) | (vals < (q1 - self.k_iqr * iqr))
            out.loc[mask, c] = np.nan
        return out

    def _impute(self, d: pd.DataFrame) -> pd.DataFrame:
        out = d.copy()
        for c in self.prov_imp_cols_:
            if "id_proveedor" in out.columns and not self.med_prov_.empty:
                out[c] = out[c].fillna(out["id_proveedor"].map(self.med_prov_[c]))
            out[c] = out[c].fillna(self.med_glob_[c])
        for c in self.cat_imp_cols_:
            out[c] = out[c].fillna(out["categoria"].map(self.med_cat_[c])).fillna(self.med_glob_[c])
        for c in self.other_num_cols_:
            out[c] = out[c].fillna(self.med_glob_[c])
        out["promocion_activa"] = pd.to_numeric(out["promocion_activa"], errors="coerce").fillna(0).astype(int)
        out["pedido_en_transito"] = pd.to_numeric(out["pedido_en_transito"], errors="coerce").fillna(0).astype(int)
        return out

    def transform_with_derived(self, X: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Devuelve (vector_transformado, dataframe_intermedio_con_derivadas)."""
        if TARGET_COL in X.columns:
            raise ValueError(f"La columna objetivo '{TARGET_COL}' no debe incluirse en transform().")
        d = clean_raw_dataframe(X, deduplicate=False)
        d = self._apply_iqr_fences(d)
        d = self._impute(d)
        d = compute_derived_features(d)
        Xt = self.column_transformer_.transform(d)
        if not np.isfinite(Xt.to_numpy(dtype=float)).all():
            raise ValueError("El vector transformado contiene valores NaN o infinitos.")
        return Xt, d

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        Xt, _ = self.transform_with_derived(X)
        return Xt


def load_and_deduplicate_raw(csv_path: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Carga el CSV crudo, elimina duplicados por id_registro y ordena cronológicamente."""
    raw = pd.read_csv(csv_path, parse_dates=["fecha_corte"])
    n_raw = int(len(raw))
    dedup = raw.drop_duplicates("id_registro").copy()
    n_dedup = int(len(dedup))
    dedup = dedup.sort_values(["fecha_corte", "id_registro"]).reset_index(drop=True)
    info = {
        "filas_crudas": n_raw,
        "duplicados_id_registro": n_raw - n_dedup,
        "filas_unicas": n_dedup,
        "positivos_unicos": int(dedup[TARGET_COL].sum()),
        "prevalencia_unica": round(float(dedup[TARGET_COL].mean()), 6),
        "fecha_min": dedup["fecha_corte"].min().strftime("%Y-%m-%d"),
        "fecha_max": dedup["fecha_corte"].max().strftime("%Y-%m-%d"),
        "semanas_totales": int(dedup["fecha_corte"].nunique()),
    }
    return dedup, info


def temporal_train_test_split(
    dedup_df: pd.DataFrame,
    test_weeks: int = 6,
    min_gap_days: int = 7,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Reserva las últimas `test_weeks` semanas (21-26) como test temporal independiente,
    garantizando una separación mínima de `min_gap_days` días (horizonte de 7 días)
    respecto al último corte de entrenamiento.
    """
    weeks = sorted(dedup_df["fecha_corte"].unique())
    if len(weeks) <= test_weeks:
        raise ValueError("No hay suficientes semanas para realizar la partición temporal.")

    test_start = pd.Timestamp(weeks[-test_weeks])
    max_train_allowed = test_start - pd.Timedelta(days=min_gap_days)

    train_df = dedup_df[dedup_df["fecha_corte"] <= max_train_allowed].copy().reset_index(drop=True)
    test_df = dedup_df[dedup_df["fecha_corte"] >= test_start].copy().reset_index(drop=True)

    gap_days = int((test_df["fecha_corte"].min() - train_df["fecha_corte"].max()).days)
    train_cats = set(clean_raw_dataframe(train_df)["categoria"].unique())
    test_cats = set(clean_raw_dataframe(test_df)["categoria"].unique())
    train_months = sorted(train_df["fecha_corte"].dt.month.unique().tolist())
    test_months = sorted(test_df["fecha_corte"].dt.month.unique().tolist())

    meta = {
        "train_filas": int(len(train_df)),
        "train_positivos": int(train_df[TARGET_COL].sum()),
        "train_prevalencia": round(float(train_df[TARGET_COL].mean()), 6),
        "train_fecha_min": train_df["fecha_corte"].min().strftime("%Y-%m-%d"),
        "train_fecha_max": train_df["fecha_corte"].max().strftime("%Y-%m-%d"),
        "train_semanas": int(train_df["fecha_corte"].nunique()),
        "test_filas": int(len(test_df)),
        "test_positivos": int(test_df[TARGET_COL].sum()),
        "test_prevalencia": round(float(test_df[TARGET_COL].mean()), 6),
        "test_fecha_min": test_df["fecha_corte"].min().strftime("%Y-%m-%d"),
        "test_fecha_max": test_df["fecha_corte"].max().strftime("%Y-%m-%d"),
        "test_semanas": int(test_df["fecha_corte"].nunique()),
        "separacion_dias": gap_days,
        "categorias_nuevas_en_test": sorted(list(test_cats - train_cats)),
        "meses_train": train_months,
        "meses_test": test_months,
        "meses_nuevos_en_test": sorted(list(set(test_months) - set(train_months))),
    }
    return train_df, test_df, meta


def chronological_cv_splits(
    train_df: pd.DataFrame,
    n_splits: int = 3,
    val_weeks_per_fold: int = 4,
    min_gap_days: int = 7,
) -> list[tuple[np.ndarray, np.ndarray, dict[str, Any]]]:
    """
    Genera folds cronológicos de ventana expansiva dentro del entrenamiento temporal
    respetando separación >= min_gap_days entre la última fecha del fold de train y
    la primera fecha de validación.
    """
    weeks = sorted(train_df["fecha_corte"].unique())
    needed = n_splits * val_weeks_per_fold + 4
    if len(weeks) < needed:
        raise ValueError("Semanas insuficientes para los folds cronológicos solicitados.")

    splits = []
    start_val_idx = len(weeks) - n_splits * val_weeks_per_fold
    for fold in range(n_splits):
        v_start_idx = start_val_idx + fold * val_weeks_per_fold
        v_end_idx = v_start_idx + val_weeks_per_fold - 1
        val_start_dt = pd.Timestamp(weeks[v_start_idx])
        val_end_dt = pd.Timestamp(weeks[v_end_idx])
        train_max_dt = val_start_dt - pd.Timedelta(days=min_gap_days)

        idx_tr = train_df.index[train_df["fecha_corte"] <= train_max_dt].to_numpy()
        idx_va = train_df.index[
            (train_df["fecha_corte"] >= val_start_dt) & (train_df["fecha_corte"] <= val_end_dt)
        ].to_numpy()

        info = {
            "fold": fold + 1,
            "train_filas": int(len(idx_tr)),
            "val_filas": int(len(idx_va)),
            "train_hasta": train_df.loc[idx_tr, "fecha_corte"].max().strftime("%Y-%m-%d"),
            "val_desde": val_start_dt.strftime("%Y-%m-%d"),
            "val_hasta": val_end_dt.strftime("%Y-%m-%d"),
            "val_positivos": int(train_df.loc[idx_va, TARGET_COL].sum()),
            "val_negativos": int((train_df.loc[idx_va, TARGET_COL] == 0).sum()),
        }
        splits.append((idx_tr, idx_va, info))
    return splits


def build_input_schema(reference_medians: dict[str, Any] | None = None) -> dict[str, Any]:
    """Construye el contrato formal de entradas crudas para API, formularios y CSV."""
    refs = reference_medians or {}
    return {
        "version_esquema": "1.0.0",
        "nota_semantica": (
            "Las entradas representan un corte semanal (snapshot) por producto y bodega en unidades "
            "operativas reales. 'ventas_ult_7d' corresponde al promedio diario de ventas de los últimos 7 días."
        ),
        "target_prohibido": TARGET_COL,
        "linaje_columnas": LINEAGE_COLS,
        "campos": [
            {"nombre": "id_registro", "etiqueta": "ID de registro", "grupo": "contexto", "tipo": "string", "obligatorio": True, "ejemplo": "SIM-0001"},
            {"nombre": "fecha_corte", "etiqueta": "Fecha de corte semanal", "grupo": "contexto", "tipo": "date", "formato": "YYYY-MM-DD", "obligatorio": True, "ejemplo": "2026-06-21"},
            {"nombre": "id_producto", "etiqueta": "ID de producto (SKU)", "grupo": "producto", "tipo": "string", "obligatorio": True, "ejemplo": "P0042"},
            {"nombre": "categoria", "etiqueta": "Categoría", "grupo": "producto", "tipo": "categorical", "valores_permitidos": VALID_CATEGORIAS, "obligatorio": True, "ejemplo": "Alimentos"},
            {"nombre": "clase_abc", "etiqueta": "Clasificación ABC", "grupo": "producto", "tipo": "ordinal", "valores_permitidos": VALID_CLASE_ABC, "obligatorio": True, "ejemplo": "A"},
            {"nombre": "bodega", "etiqueta": "Bodega", "grupo": "contexto", "tipo": "categorical", "valores_permitidos": VALID_BODEGAS, "obligatorio": True, "ejemplo": "Bodega Central"},
            {"nombre": "id_proveedor", "etiqueta": "ID de proveedor", "grupo": "proveedor", "tipo": "string", "obligatorio": True, "ejemplo": "PRV012"},
            {"nombre": "nit", "etiqueta": "NIT sintético (opcional)", "grupo": "proveedor", "tipo": "string", "obligatorio": False, "formato": "NNNNNNNNN-D", "ejemplo": "860123456-7"},
            {"nombre": "stock_actual", "etiqueta": "Stock actual", "unidad": "unidades", "grupo": "inventario", "tipo": "float", "min": 0.0, "max": 1000000.0, "obligatorio": True, "ejemplo": refs.get("stock_actual", 199.0)},
            {"nombre": "stock_minimo", "etiqueta": "Stock mínimo de seguridad", "unidad": "unidades", "grupo": "inventario", "tipo": "float", "min": 0.01, "max": 1000000.0, "obligatorio": True, "ejemplo": refs.get("stock_minimo", 119.0)},
            {"nombre": "ventas_prom_diaria_30d", "etiqueta": "Ventas promedio diarias (30 días)", "unidad": "unidades/día", "grupo": "inventario", "tipo": "float", "min": 0.01, "max": 100000.0, "obligatorio": True, "ejemplo": refs.get("ventas_prom_diaria_30d", 18.89)},
            {"nombre": "ventas_ult_7d", "etiqueta": "Ventas promedio diarias (últimos 7 días)", "unidad": "unidades/día", "grupo": "inventario", "tipo": "float", "min": 0.0, "max": 100000.0, "obligatorio": True, "ejemplo": refs.get("ventas_ult_7d", 18.27)},
            {"nombre": "promocion_activa", "etiqueta": "Promoción activa", "grupo": "contexto", "tipo": "binary", "valores_permitidos": [0, 1], "obligatorio": True, "ejemplo": 0},
            {"nombre": "pedido_en_transito", "etiqueta": "Pedido en tránsito", "grupo": "proveedor", "tipo": "binary", "valores_permitidos": [0, 1], "obligatorio": True, "ejemplo": 0},
            {"nombre": "lead_time_dias", "etiqueta": "Lead time de reposición", "unidad": "días", "grupo": "proveedor", "tipo": "float", "min": 1.0, "max": 90.0, "valores_prohibidos": [99], "obligatorio": True, "ejemplo": refs.get("lead_time_dias", 10.0)},
            {"nombre": "lead_time_std_dias", "etiqueta": "Desviación estándar de lead time", "unidad": "días", "grupo": "proveedor", "tipo": "float", "min": 0.0, "max": 60.0, "obligatorio": True, "ejemplo": refs.get("lead_time_std_dias", 1.97)},
            {"nombre": "tasa_incumplimiento_prov", "etiqueta": "Tasa de incumplimiento del proveedor", "unidad": "proporción (0-1)", "grupo": "proveedor", "tipo": "float", "min": 0.0, "max": 1.0, "obligatorio": True, "ejemplo": refs.get("tasa_incumplimiento_prov", 0.134)},
            {"nombre": "dias_desde_ultima_reposicion", "etiqueta": "Días desde última reposición", "unidad": "días", "grupo": "proveedor", "tipo": "int", "min": 0, "max": 365, "obligatorio": True, "ejemplo": refs.get("dias_desde_ultima_reposicion", 23)},
            {"nombre": "mermas_30d_unid", "etiqueta": "Mermas acumuladas (30 días)", "unidad": "unidades", "grupo": "inventario", "tipo": "float", "min": 0.0, "max": 100000.0, "obligatorio": True, "ejemplo": refs.get("mermas_30d_unid", 3)},
            {"nombre": "ajustes_manuales_30d", "etiqueta": "Ajustes manuales (30 días)", "unidad": "eventos", "grupo": "contexto", "tipo": "int", "min": 0, "max": 10000, "obligatorio": True, "ejemplo": refs.get("ajustes_manuales_30d", 1)},
            {"nombre": "costo_unitario", "etiqueta": "Costo unitario", "unidad": "COP", "grupo": "producto", "tipo": "float", "min": 1.0, "max": 100000000.0, "obligatorio": True, "ejemplo": refs.get("costo_unitario", 7869.0)},
        ],
        "derivadas_backend": DERIVED_COLS,
        "limites_lote": {
            "max_tamano_bytes": 2 * 1024 * 1024,
            "max_filas": 2000,
            "codificacion": "UTF-8",
            "separador": ",",
        },
    }


def is_valid_synthetic_nit(value: str) -> bool:
    """Valida formato flexible de NIT sintético (ej. 800123456-7 o 9-10 dígitos)."""
    v = str(value).strip()
    if not v:
        return True
    return bool(re.fullmatch(r"\d{7,12}-?\d", v))
