"""
src/inferencia.py
Módulo de carga segura de artefactos, validación estricta de entradas crudas,
inferencia individual/lote y sanitización CSV contra inyección de fórmulas.
"""
from __future__ import annotations

import csv
import io
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.preprocesamiento import (
    RAW_ALL_INPUT_COLS,
    RAW_REQUIRED_COLS,
    TARGET_COL,
    VALID_BODEGAS,
    VALID_CATEGORIAS,
    VALID_CLASE_ABC,
    compute_derived_features,
    clean_raw_dataframe,
    extract_lineage,
    is_valid_synthetic_nit,
)

ETIQUETA_RIESGO = "Riesgo de quiebre detectado"
ETIQUETA_NO_RIESGO = "Riesgo de quiebre no detectado"
NOTA_PROTOTIPO = "Prototipo académico B192 — datos 100 % sintéticos. No destinado a decisiones operativas reales."
MAX_CSV_BYTES = 2 * 1024 * 1024
MAX_CSV_ROWS = 2000

_VALID_CAT_LOWER = {c.lower(): c for c in VALID_CATEGORIAS}
_VALID_BOD_LOWER = {b.lower(): b for b in VALID_BODEGAS}
_VALID_BOD_LOWER["bod. central"] = "Bodega Central"


class ValidationError(ValueError):
    """Error de validación de esquema o rango de entrada (HTTP 400)."""

    def __init__(self, message: str, details: list[dict[str, Any]] | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or []


class PayloadTooLargeError(ValueError):
    """Error por exceso de tamaño o número de filas (HTTP 413)."""


class ModelUnavailableError(RuntimeError):
    """Error cuando los artefactos del modelo no están cargados (HTTP 503)."""


def sanitize_csv_cell(value: Any) -> str:
    """
    Neutraliza inyección de fórmulas en hojas de cálculo (Excel / LibreOffice / Sheets)
    anteponiendo comilla simple a valores que comiencen por =, +, -, @, tab o retorno.
    """
    if value is None:
        return ""
    s = str(value)
    if s and s[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + s
    return s


def _parse_finite_float(val: Any, field: str, min_val: float, max_val: float, allow_equal_min: bool = True) -> float:
    if val is None or isinstance(val, bool) or str(val).strip() == "":
        raise ValidationError(f"El campo '{field}' es obligatorio y debe ser numérico.")
    try:
        num = float(val)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"El campo '{field}' debe ser un número válido.") from exc
    if not math.isfinite(num):
        raise ValidationError(f"El campo '{field}' no admite valores NaN o infinitos.")
    if allow_equal_min:
        if num < min_val or num > max_val:
            raise ValidationError(f"El campo '{field}' debe estar entre {min_val} y {max_val}.")
    else:
        if num <= min_val or num > max_val:
            raise ValidationError(f"El campo '{field}' debe ser mayor que {min_val} y menor o igual a {max_val}.")
    return num


def _parse_binary(val: Any, field: str) -> int:
    if val is None or isinstance(val, bool):
        if isinstance(val, bool):
            return int(val)
        raise ValidationError(f"El campo '{field}' es obligatorio (0 o 1).")
    s = str(val).strip()
    if s in {"0", "0.0"}:
        return 0
    if s in {"1", "1.0"}:
        return 1
    raise ValidationError(f"El campo '{field}' debe ser binario (0 o 1).")


def _parse_int(val: Any, field: str, min_val: int, max_val: int) -> int:
    num = _parse_finite_float(val, field, float(min_val), float(max_val), allow_equal_min=True)
    if not num.is_integer():
        raise ValidationError(f"El campo '{field}' debe ser un número entero.")
    return int(num)


def _parse_non_empty_str(val: Any, field: str, max_len: int = 64) -> str:
    if val is None:
        raise ValidationError(f"El campo '{field}' es obligatorio.")
    s = str(val).strip()
    if not s or s.lower() in {"nan", "none", "null"}:
        raise ValidationError(f"El campo '{field}' no puede estar vacío.")
    if len(s) > max_len:
        raise ValidationError(f"El campo '{field}' excede la longitud máxima ({max_len}).")
    return s


def validate_single_record(raw: dict[str, Any]) -> dict[str, Any]:
    """Valida y normaliza un registro crudo individual según el contrato de entrada."""
    if not isinstance(raw, dict):
        raise ValidationError("El cuerpo JSON debe ser un objeto con los campos de entrada.")
    if TARGET_COL in raw:
        raise ValidationError(
            f"No se permite enviar la variable objetivo '{TARGET_COL}' en las entradas de predicción."
        )

    cleaned: dict[str, Any] = {}
    cleaned["id_registro"] = _parse_non_empty_str(raw.get("id_registro"), "id_registro")
    cleaned["id_producto"] = _parse_non_empty_str(raw.get("id_producto"), "id_producto")
    cleaned["id_proveedor"] = _parse_non_empty_str(raw.get("id_proveedor"), "id_proveedor")

    fecha_raw = _parse_non_empty_str(raw.get("fecha_corte"), "fecha_corte", max_len=20)
    try:
        fecha_dt = datetime.strptime(fecha_raw, "%Y-%m-%d")
    except ValueError as exc:
        raise ValidationError("El campo 'fecha_corte' debe tener formato YYYY-MM-DD válido.") from exc
    cleaned["fecha_corte"] = fecha_dt.strftime("%Y-%m-%d")

    cat_raw = _parse_non_empty_str(raw.get("categoria"), "categoria")
    cat_key = cat_raw.lower()
    if cat_key not in _VALID_CAT_LOWER:
        raise ValidationError(
            f"Categoría inválida '{cat_raw}'. Valores permitidos: {', '.join(VALID_CATEGORIAS)}."
        )
    cleaned["categoria"] = _VALID_CAT_LOWER[cat_key]

    bod_raw = _parse_non_empty_str(raw.get("bodega"), "bodega")
    bod_key = bod_raw.lower()
    if bod_key not in _VALID_BOD_LOWER:
        raise ValidationError(
            f"Bodega inválida '{bod_raw}'. Valores permitidos: {', '.join(VALID_BODEGAS)}."
        )
    cleaned["bodega"] = _VALID_BOD_LOWER[bod_key]

    abc_raw = _parse_non_empty_str(raw.get("clase_abc"), "clase_abc", max_len=5).upper()
    if abc_raw not in VALID_CLASE_ABC:
        raise ValidationError(f"Clasificación ABC inválida '{abc_raw}'. Valores permitidos: A, B, C.")
    cleaned["clase_abc"] = abc_raw

    nit_raw = "" if raw.get("nit") is None else str(raw.get("nit")).strip()
    if nit_raw.lower() in {"nan", "none", "null"}:
        nit_raw = ""
    if not is_valid_synthetic_nit(nit_raw):
        raise ValidationError("El campo 'nit' tiene formato inválido (use p. ej. 860123456-7).")
    cleaned["nit"] = nit_raw

    cleaned["stock_actual"] = _parse_finite_float(raw.get("stock_actual"), "stock_actual", 0.0, 1_000_000.0)
    cleaned["stock_minimo"] = _parse_finite_float(
        raw.get("stock_minimo"), "stock_minimo", 0.0, 1_000_000.0, allow_equal_min=False
    )
    cleaned["ventas_prom_diaria_30d"] = _parse_finite_float(
        raw.get("ventas_prom_diaria_30d"), "ventas_prom_diaria_30d", 0.0, 100_000.0, allow_equal_min=False
    )
    cleaned["ventas_ult_7d"] = _parse_finite_float(raw.get("ventas_ult_7d"), "ventas_ult_7d", 0.0, 100_000.0)
    cleaned["promocion_activa"] = _parse_binary(raw.get("promocion_activa"), "promocion_activa")
    cleaned["pedido_en_transito"] = _parse_binary(raw.get("pedido_en_transito"), "pedido_en_transito")

    lt = _parse_finite_float(raw.get("lead_time_dias"), "lead_time_dias", 1.0, 90.0)
    if lt == 99.0:
        raise ValidationError("El valor 99 en 'lead_time_dias' corresponde al código centinela histórico no válido.")
    cleaned["lead_time_dias"] = lt

    cleaned["lead_time_std_dias"] = _parse_finite_float(
        raw.get("lead_time_std_dias"), "lead_time_std_dias", 0.0, 60.0
    )
    cleaned["tasa_incumplimiento_prov"] = _parse_finite_float(
        raw.get("tasa_incumplimiento_prov"), "tasa_incumplimiento_prov", 0.0, 1.0
    )
    cleaned["dias_desde_ultima_reposicion"] = _parse_int(
        raw.get("dias_desde_ultima_reposicion"), "dias_desde_ultima_reposicion", 0, 365
    )
    cleaned["mermas_30d_unid"] = _parse_finite_float(raw.get("mermas_30d_unid"), "mermas_30d_unid", 0.0, 100_000.0)
    cleaned["ajustes_manuales_30d"] = _parse_int(raw.get("ajustes_manuales_30d"), "ajustes_manuales_30d", 0, 10_000)
    cleaned["costo_unitario"] = _parse_finite_float(
        raw.get("costo_unitario"), "costo_unitario", 1.0, 100_000_000.0
    )
    return cleaned


class InferenceService:
    """Servicio de inferencia que encapsula preprocesador, modelo y metadatos verificados."""

    def __init__(self, modelo_dir: Path):
        self.modelo_dir = Path(modelo_dir)
        self.preprocesador = None
        self.modelo = None
        self.columnas: list[str] = []
        self.esquema_entrada: dict[str, Any] = {}
        self.metadatos: dict[str, Any] = {}
        self.loaded = False
        self.load_error: str | None = None
        self.load()

    def load(self) -> None:
        required_files = [
            "preprocesador.joblib",
            "modelo.joblib",
            "columnas.json",
            "esquema_entrada.json",
            "metadatos.json",
        ]
        try:
            for fn in required_files:
                if not (self.modelo_dir / fn).is_file():
                    raise FileNotFoundError(f"Artefacto faltante: {fn}")
            self.preprocesador = joblib.load(self.modelo_dir / "preprocesador.joblib")
            self.modelo = joblib.load(self.modelo_dir / "modelo.joblib")
            with open(self.modelo_dir / "columnas.json", encoding="utf-8") as f:
                self.columnas = json.load(f)
            with open(self.modelo_dir / "esquema_entrada.json", encoding="utf-8") as f:
                self.esquema_entrada = json.load(f)
            with open(self.modelo_dir / "metadatos.json", encoding="utf-8") as f:
                self.metadatos = json.load(f)
            self.loaded = True
            self.load_error = None
        except Exception as exc:
            self.loaded = False
            self.load_error = str(exc)

    def ensure_ready(self) -> None:
        if not self.loaded or self.preprocesador is None or self.modelo is None:
            raise ModelUnavailableError("El servicio de inferencia no está disponible en este momento.")

    def predict_single(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.ensure_ready()
        cleaned = validate_single_record(payload)
        df = pd.DataFrame([cleaned], columns=RAW_ALL_INPUT_COLS)
        X_vec, df_inter = self.preprocesador.transform_with_derived(df)
        if list(X_vec.columns) != self.columnas:
            raise RuntimeError("Inconsistencia interna en el orden de columnas del vector.")
        pred = int(self.modelo.predict(X_vec)[0])
        row_d = df_inter.iloc[0]
        derivadas = {
            "cobertura_dias": round(float(row_d["cobertura_dias"]), 2),
            "ratio_stock_minimo": round(float(row_d["ratio_stock_minimo"]), 2),
            "tendencia_ventas_7d": round(float(row_d["tendencia_ventas_7d"]), 2),
            "tasa_merma_30d": round(float(row_d["tasa_merma_30d"]), 4),
            "presion_reposicion": round(float(row_d["presion_reposicion"]), 2),
            "mes": int(row_d["mes"]),
        }
        return {
            "ok": True,
            "quiebre_stock_7d": pred,
            "etiqueta": ETIQUETA_RIESGO if pred == 1 else ETIQUETA_NO_RIESGO,
            "horizonte_dias": 7,
            "identificador": {
                "id_registro": cleaned["id_registro"],
                "id_producto": cleaned["id_producto"],
                "id_proveedor": cleaned["id_proveedor"],
                "bodega": cleaned["bodega"],
                "fecha_corte": cleaned["fecha_corte"],
            },
            "derivadas": derivadas,
            "modelo": self.metadatos.get("algoritmo_activo", "LinearSVC"),
            "version": self.metadatos.get("version_modelo", "2.0.0-temporal"),
            "nota": NOTA_PROTOTIPO,
        }

    def predict_batch_csv(self, raw_bytes: bytes) -> dict[str, Any]:
        self.ensure_ready()
        if not raw_bytes:
            raise ValidationError("El archivo CSV está vacío.")
        if len(raw_bytes) > MAX_CSV_BYTES:
            raise PayloadTooLargeError(
                f"El archivo excede el tamaño máximo permitido de {MAX_CSV_BYTES // (1024 * 1024)} MB."
            )

        try:
            text = raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValidationError("El archivo debe estar codificado en UTF-8 válido.") from exc

        # Verificar encabezados duplicados antes de pandas (que renombra con .1, .2)
        first_line = text.splitlines()[0] if text.splitlines() else ""
        if not first_line.strip():
            raise ValidationError("El archivo CSV no contiene encabezados.")
        raw_headers = [h.strip() for h in next(csv.reader([first_line]))]
        if len(raw_headers) != len(set(raw_headers)):
            seen = set()
            dups = [h for h in raw_headers if (h in seen or seen.add(h))]
            raise ValidationError(f"El CSV contiene columnas duplicadas: {', '.join(sorted(set(dups)))}.")

        if TARGET_COL in raw_headers:
            raise ValidationError(
                f"El CSV no debe incluir la columna objetivo '{TARGET_COL}'."
            )

        missing_cols = [c for c in RAW_REQUIRED_COLS if c not in raw_headers]
        if missing_cols:
            raise ValidationError(
                f"Faltan {len(missing_cols)} columnas obligatorias: {', '.join(missing_cols)}.",
                details=[{"columna_faltante": c} for c in missing_cols],
            )

        try:
            df_raw = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
        except Exception as exc:
            raise ValidationError("No fue posible analizar el archivo CSV. Verifique separador ',' y comillas.") from exc

        if len(df_raw) == 0:
            raise ValidationError("El archivo CSV no contiene filas de datos.")
        if len(df_raw) > MAX_CSV_ROWS:
            raise PayloadTooLargeError(
                f"El archivo contiene {len(df_raw)} filas y supera el máximo permitido de {MAX_CSV_ROWS} filas."
            )

        if "nit" not in df_raw.columns:
            df_raw["nit"] = ""

        cleaned_rows: list[dict[str, Any]] = []
        row_errors: list[dict[str, Any]] = []
        for idx, row in df_raw.iterrows():
            row_dict = row.to_dict()
            try:
                cleaned_rows.append(validate_single_record(row_dict))
            except ValidationError as exc:
                row_errors.append({"fila": int(idx) + 1, "error": exc.message})
                if len(row_errors) >= 25:
                    break

        if row_errors:
            raise ValidationError(
                f"Se encontraron errores de validación en {len(row_errors)} fila(s) (mostrando hasta 25).",
                details=row_errors,
            )

        df_clean = pd.DataFrame(cleaned_rows, columns=RAW_ALL_INPUT_COLS)
        X_vec, _ = self.preprocesador.transform_with_derived(df_clean)
        if list(X_vec.columns) != self.columnas:
            raise RuntimeError("Inconsistencia interna en el orden de columnas del vector.")
        preds = self.modelo.predict(X_vec)

        lineage_df = extract_lineage(df_clean)
        resultados = []
        csv_rows = []
        for i, pred_val in enumerate(preds):
            p_int = int(pred_val)
            etiqueta = ETIQUETA_RIESGO if p_int == 1 else ETIQUETA_NO_RIESGO
            lin = lineage_df.iloc[i]
            rec = {
                "fila": i + 1,
                "id_registro": str(lin.get("id_registro", "")),
                "fecha_corte": str(lin.get("fecha_corte", "")),
                "id_producto": str(lin.get("id_producto", "")),
                "bodega": str(df_clean.iloc[i]["bodega"]),
                "id_proveedor": str(lin.get("id_proveedor", "")),
                "nit": str(lin.get("nit", "")),
                "quiebre_stock_7d": p_int,
                "etiqueta": etiqueta,
            }
            resultados.append(rec)
            csv_rows.append({
                "fila": rec["fila"],
                "id_registro": sanitize_csv_cell(rec["id_registro"]),
                "fecha_corte": sanitize_csv_cell(rec["fecha_corte"]),
                "id_producto": sanitize_csv_cell(rec["id_producto"]),
                "bodega": sanitize_csv_cell(rec["bodega"]),
                "id_proveedor": sanitize_csv_cell(rec["id_proveedor"]),
                "nit": sanitize_csv_cell(rec["nit"]),
                "quiebre_stock_7d": p_int,
                "etiqueta": sanitize_csv_cell(etiqueta),
            })

        total_filas = len(resultados)
        total_riesgo = sum(1 for r in resultados if r["quiebre_stock_7d"] == 1)
        total_no_riesgo = total_filas - total_riesgo
        pct_riesgo = round((total_riesgo / total_filas) * 100.0, 2) if total_filas > 0 else 0.0

        csv_buf = io.StringIO()
        pd.DataFrame(csv_rows).to_csv(csv_buf, index=False)

        return {
            "ok": True,
            "total_filas": total_filas,
            "total_en_riesgo": total_riesgo,
            "total_sin_riesgo": total_no_riesgo,
            "porcentaje_en_riesgo": pct_riesgo,
            "horizonte_dias": 7,
            "modelo": self.metadatos.get("algoritmo_activo", "LinearSVC"),
            "version": self.metadatos.get("version_modelo", "2.0.0-temporal"),
            "nota": NOTA_PROTOTIPO,
            "resultados": resultados,
            "csv_resultado": csv_buf.getvalue(),
        }
