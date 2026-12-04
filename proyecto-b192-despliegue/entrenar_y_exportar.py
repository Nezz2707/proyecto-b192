"""
entrenar_y_exportar.py
Script reproducible de entrenamiento, evaluación temporal, verificación de paridad
y exportación de artefactos de inferencia en modelo/ y examples/plantilla.csv.

Uso:
  python entrenar_y_exportar.py
"""
from __future__ import annotations

import importlib.metadata
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.modelado import (  # noqa: E402
    MODEL_SPECS,
    SEED,
    evaluate_historical_baseline,
    run_temporal_evaluation,
)
from src.preprocesamiento import (  # noqa: E402
    RAW_ALL_INPUT_COLS,
    TARGET_COL,
    build_input_schema,
)


def main() -> None:
    datos_dir = ROOT / "datos"
    modelo_dir = ROOT / "modelo"
    examples_dir = ROOT / "examples"
    modelo_dir.mkdir(parents=True, exist_ok=True)
    examples_dir.mkdir(parents=True, exist_ok=True)

    hist_res = evaluate_historical_baseline(datos_dir)
    temp_res = run_temporal_evaluation(datos_dir)

    prep = temp_res["preprocesador_final"]
    clf = temp_res["modelo_final"]
    train_df = temp_res["train_df"]
    test_df = temp_res["test_df"]

    columnas = list(prep.feature_names_out_)
    esquema = build_input_schema(prep.raw_reference_medians_)

    # Verificar paridad vector/predicción antes y después de serializar
    sample_raw = test_df.drop(columns=[TARGET_COL]).iloc[:25].copy()
    vec_mem = prep.transform(sample_raw)
    pred_mem = clf.predict(vec_mem)
    assert list(vec_mem.columns) == columnas, "El orden de columnas no coincide con columnas.json"
    assert np.isfinite(vec_mem.to_numpy(dtype=float)).all(), "Vector con NaN o Inf"

    # Seleccionar ejemplos sintéticos coherentes del test temporal (no vistos en entrenamiento)
    test_preds = clf.predict(prep.transform(test_df.drop(columns=[TARGET_COL])))
    pos_candidates = test_df[(test_df[TARGET_COL] == 1) & (test_preds == 1)].copy()
    neg_candidates = test_df[(test_df[TARGET_COL] == 0) & (test_preds == 0)].copy()

    def row_to_example(row: pd.Series) -> dict:
        out = {}
        for c in RAW_ALL_INPUT_COLS:
            val = row[c]
            if c == "fecha_corte":
                out[c] = pd.Timestamp(val).strftime("%Y-%m-%d")
            elif pd.isna(val):
                out[c] = "" if c == "nit" else prep.raw_reference_medians_.get(c, 0)
            elif c == "categoria":
                cleaned = str(val).strip().title()
                out[c] = "Desconocida" if cleaned in {"", "Nan", "None"} else cleaned
            elif c == "bodega":
                cleaned = str(val).strip().lower()
                out[c] = "Bodega Central" if cleaned == "bod. central" else cleaned.title()
            elif c in {"promocion_activa", "pedido_en_transito", "dias_desde_ultima_reposicion", "ajustes_manuales_30d"}:
                out[c] = int(val)
            elif isinstance(val, (np.floating, float)):
                out[c] = round(float(val), 3 if c == "tasa_incumplimiento_prov" else 2)
            else:
                out[c] = str(val)
        return out

    ejemplos_ui = {
        "riesgo_alto": row_to_example(pos_candidates.iloc[0]),
        "estable": row_to_example(neg_candidates.iloc[0]),
    }

    # Exportar plantilla CSV con 4 ejemplos sintéticos válidos (2 en riesgo, 2 estables)
    plantilla_rows = [
        row_to_example(pos_candidates.iloc[0]),
        row_to_example(neg_candidates.iloc[0]),
        row_to_example(pos_candidates.iloc[1]),
        row_to_example(neg_candidates.iloc[1]),
    ]
    pd.DataFrame(plantilla_rows, columns=RAW_ALL_INPUT_COLS).to_csv(
        examples_dir / "plantilla.csv", index=False, encoding="utf-8"
    )

    metadatos = {
        "version_modelo": "2.0.0-temporal",
        "fecha_entrenamiento": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "alcance": "Prototipo académico B192 — datos 100 % sintéticos. No destinado a decisiones operativas reales.",
        "algoritmo_activo": "LinearSVC",
        "parametros": MODEL_SPECS["LinearSVC"]["params"],
        "semilla": SEED,
        "variable_objetivo": {
            "nombre": TARGET_COL,
            "definicion": "1 = quiebre simulado en menos de 7 días antes de reposición; 0 = no quiebre según la etiqueta.",
            "horizonte_dias": 7,
        },
        "num_caracteristicas": len(columnas),
        "columnas_modelo": columnas,
        "ajuste_dominio_preprocesamiento": (
            "Vallas IQR (k=2.0 sobre log1p por categoría) aplicadas solo en cola superior "
            "(upper_only_iqr=True) para preservar registros válidos de stock bajo (0-15 unidades); "
            "protección de denominadores cero en derivadas; linaje separado del vector."
        ),
        "versiones_librerias": {
            "python": sys.version.split()[0],
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
            "flask": importlib.metadata.version("flask"),
        },
        "datos_crudos": temp_res["raw_info"],
        "particion_temporal": temp_res["split_temporal"],
        "cv_cronologica_folds": temp_res["cv_folds_info"],
        "metricas_cv_cronologica": temp_res["cv_metricas"],
        "metricas_test_temporal": temp_res["test_temporal_metricas"],
        "bootstrap_test_temporal_LinearSVC": temp_res["bootstrap_LinearSVC"],
        "permutacion_LinearSVC_top10": temp_res["permutacion_LinearSVC_top10"],
        "ablacion_LinearSVC": temp_res["ablacion_LinearSVC"],
        "comparacion_umbrales_validacion": temp_res["comparacion_umbrales_validacion"],
        "decision_seleccion": temp_res["seleccion_modelo"],
        "comparacion_historica_separada": hist_res,
        "ejemplos_ui": ejemplos_ui,
        "limitaciones": [
            "Datos 100 % sintéticos generados por 01_generar_dataset.py (26 semanas, 400 productos, 60 proveedores).",
            "El mes 6 (junio) aparece en test temporal (Semanas 21-26) y no en train (Semanas 1-20).",
            "LinearSVC no entrega probabilidades calibradas de forma nativa; la interfaz muestra diagnóstico binario sin exponer decision_function como probabilidad.",
            "Las derivadas cobertura_dias y presion_reposicion reflejan directamente la estructura stock/demanda del generador sintético.",
            "Sin conexión ERP/WMS, persistencia operativa ni control de acceso empresarial.",
        ],
    }

    joblib.dump(prep, modelo_dir / "preprocesador.joblib")
    joblib.dump(clf, modelo_dir / "modelo.joblib")
    with open(modelo_dir / "columnas.json", "w", encoding="utf-8") as f:
        json.dump(columnas, f, ensure_ascii=False, indent=2)
    with open(modelo_dir / "esquema_entrada.json", "w", encoding="utf-8") as f:
        json.dump(esquema, f, ensure_ascii=False, indent=2)
    with open(modelo_dir / "metadatos.json", "w", encoding="utf-8") as f:
        json.dump(metadatos, f, ensure_ascii=False, indent=2)

    # Prueba de deserialización en un proceso limpio independiente
    check_code = (
        "import joblib, json, pandas as pd, numpy as np; "
        "p = joblib.load('modelo/preprocesador.joblib'); "
        "m = joblib.load('modelo/modelo.joblib'); "
        "cols = json.load(open('modelo/columnas.json', encoding='utf-8')); "
        "df = pd.read_csv('examples/plantilla.csv'); "
        "X = p.transform(df); "
        "assert list(X.columns) == cols; "
        "preds = m.predict(X); "
        "print('CLEAN_PROCESS_PARITY_OK', preds.tolist())"
    )
    proc = subprocess.run(
        [sys.executable, "-c", check_code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    print(proc.stdout.strip())

    # Verificar paridad exacta contra predicciones en memoria
    prep_disk = joblib.load(modelo_dir / "preprocesador.joblib")
    clf_disk = joblib.load(modelo_dir / "modelo.joblib")
    vec_disk = prep_disk.transform(sample_raw)
    pred_disk = clf_disk.predict(vec_disk)
    assert np.allclose(vec_mem.to_numpy(), vec_disk.to_numpy()), "Paridad de vector fallida"
    assert np.array_equal(pred_mem, pred_disk), "Paridad de predicción fallida"

    print("Artefactos exportados en modelo/:")
    for p in sorted(modelo_dir.iterdir()):
        print(f"  - {p.name} ({p.stat().st_size} bytes)")
    print("Métricas test temporal LinearSVC:", metadatos["metricas_test_temporal"]["LinearSVC"])


if __name__ == "__main__":
    main()
