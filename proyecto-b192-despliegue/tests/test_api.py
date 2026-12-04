from __future__ import annotations

import csv
import io
import json
import subprocess
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest

from app import create_app
from src.inferencia import ETIQUETA_NO_RIESGO, ETIQUETA_RIESGO, MAX_CSV_BYTES, MAX_CSV_ROWS

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture()
def client():
    app = create_app(ROOT / "modelo", ROOT / "examples")
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


@pytest.fixture()
def metadata():
    return json.loads((ROOT / "modelo" / "metadatos.json").read_text(encoding="utf-8"))


def test_pages_and_health_ok(client):
    for route in ["/", "/lote", "/modelo"]:
        resp = client.get(route)
        assert resp.status_code == 200
        assert "Prototipo académico B192" in resp.get_data(as_text=True)

    health = client.get("/health")
    assert health.status_code == 200
    data = health.get_json()
    assert data["ok"] is True
    assert data["artefactos_cargados"] is True
    assert data["modelo"] == "LinearSVC"

    tpl = client.get("/api/plantilla.csv")
    assert tpl.status_code == 200
    assert "id_registro,fecha_corte,id_producto" in tpl.get_data(as_text=True)


def test_clean_subprocess_deserialization_and_parity(metadata):
    code = (
        "import joblib, json, pandas as pd; "
        "p = joblib.load('modelo/preprocesador.joblib'); "
        "m = joblib.load('modelo/modelo.joblib'); "
        "df = pd.read_csv('examples/plantilla.csv'); "
        "X = p.transform(df); "
        "print(json.dumps(m.predict(X).tolist()))"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True, check=True)
    direct_preds = json.loads(proc.stdout.strip())
    assert direct_preds == [1, 0, 1, 0]

    # Verificar coherencia con API individual y lote
    app = create_app(ROOT / "modelo", ROOT / "examples")
    with app.test_client() as c:
        df_tpl = pd.read_csv(ROOT / "examples" / "plantilla.csv", dtype=str, keep_default_na=False)
        api_ind_preds = []
        for _, row in df_tpl.iterrows():
            r = c.post("/api/predecir", json=row.to_dict())
            assert r.status_code == 200
            api_ind_preds.append(r.get_json()["quiebre_stock_7d"])
        assert api_ind_preds == direct_preds

        csv_bytes = (ROOT / "examples" / "plantilla.csv").read_bytes()
        r_batch = c.post(
            "/api/predecir-lote",
            data={"archivo": (io.BytesIO(csv_bytes), "plantilla.csv")},
            content_type="multipart/form-data",
        )
        assert r_batch.status_code == 200
        batch_data = r_batch.get_json()
        assert batch_data["total_filas"] == 4
        assert batch_data["total_en_riesgo"] == 2
        assert [x["quiebre_stock_7d"] for x in batch_data["resultados"]] == direct_preds


def test_individual_positive_and_negative_examples(client, metadata):
    pos = metadata["ejemplos_ui"]["riesgo_alto"]
    r_pos = client.post("/api/predecir", json=pos)
    assert r_pos.status_code == 200
    d_pos = r_pos.get_json()
    assert d_pos["quiebre_stock_7d"] == 1
    assert d_pos["etiqueta"] == ETIQUETA_RIESGO

    neg = metadata["ejemplos_ui"]["estable"]
    r_neg = client.post("/api/predecir", json=neg)
    assert r_neg.status_code == 200
    d_neg = r_neg.get_json()
    assert d_neg["quiebre_stock_7d"] == 0
    assert d_neg["etiqueta"] == ETIQUETA_NO_RIESGO


@pytest.mark.parametrize(
    "mutator",
    [
        lambda p: p.pop("stock_actual"),
        lambda p: p.__setitem__("stock_actual", -5),
        lambda p: p.__setitem__("stock_minimo", 0),
        lambda p: p.__setitem__("ventas_prom_diaria_30d", 0),
        lambda p: p.__setitem__("lead_time_dias", 99),
        lambda p: p.__setitem__("categoria", "ElectrodomesticosInexistente"),
        lambda p: p.__setitem__("bodega", "Bodega Fantasma"),
        lambda p: p.__setitem__("clase_abc", "D"),
        lambda p: p.__setitem__("fecha_corte", "2026-99-99"),
        lambda p: p.__setitem__("tasa_incumplimiento_prov", 1.5),
        lambda p: p.__setitem__("quiebre_stock_7d", 1),
    ],
)
def test_individual_validation_errors(client, metadata, mutator):
    payload = dict(metadata["ejemplos_ui"]["estable"])
    mutator(payload)
    resp = client.post("/api/predecir", json=payload)
    assert resp.status_code == 400
    assert resp.get_json()["ok"] is False


def test_individual_rejects_nan_and_inf_json(client, metadata):
    payload = dict(metadata["ejemplos_ui"]["estable"])
    raw_json = json.dumps(payload).replace(str(payload["stock_actual"]), "NaN", 1)
    resp = client.post("/api/predecir", data=raw_json, content_type="application/json")
    assert resp.status_code == 400

    raw_inf = json.dumps(payload).replace(str(payload["stock_actual"]), "Infinity", 1)
    resp_inf = client.post("/api/predecir", data=raw_inf, content_type="application/json")
    assert resp_inf.status_code == 400


def test_batch_csv_order_lineage_and_formula_sanitization(client):
    df = pd.read_csv(ROOT / "examples" / "plantilla.csv", dtype=str, keep_default_na=False)
    df.loc[0, "id_registro"] = "=CMD|' /C calc'!A0"
    df.loc[1, "id_producto"] = "+SUM(1,2)"
    df.loc[2, "id_proveedor"] = "@MALICIOUS"

    buf = io.StringIO()
    df.to_csv(buf, index=False)
    resp = client.post(
        "/api/predecir-lote",
        data={"archivo": (io.BytesIO(buf.getvalue().encode("utf-8")), "lote.csv")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert [r["fila"] for r in data["resultados"]] == [1, 2, 3, 4]

    parsed_out = list(csv.DictReader(io.StringIO(data["csv_resultado"])))
    assert parsed_out[0]["id_registro"].startswith("'=CMD")
    assert parsed_out[1]["id_producto"].startswith("'+SUM")
    assert parsed_out[2]["id_proveedor"].startswith("'@MALICIOUS")


def test_batch_csv_error_cases(client):
    # Sin archivo
    assert client.post("/api/predecir-lote").status_code == 400

    # Extensión inválida
    r_ext = client.post(
        "/api/predecir-lote",
        data={"archivo": (io.BytesIO(b"a,b\n1,2\n"), "datos.txt")},
        content_type="multipart/form-data",
    )
    assert r_ext.status_code == 400

    # Bytes corruptos no UTF-8
    r_corrupt = client.post(
        "/api/predecir-lote",
        data={"archivo": (io.BytesIO(b"\xff\xfe\x00\x00"), "corrupto.csv")},
        content_type="multipart/form-data",
    )
    assert r_corrupt.status_code == 400

    # Columnas faltantes
    r_missing = client.post(
        "/api/predecir-lote",
        data={"archivo": (io.BytesIO(b"id_registro,fecha_corte\nR1,2026-06-01\n"), "faltantes.csv")},
        content_type="multipart/form-data",
    )
    assert r_missing.status_code == 400

    # Columnas duplicadas y columna objetivo prohibida
    tpl_text = (ROOT / "examples" / "plantilla.csv").read_text(encoding="utf-8")
    lines = tpl_text.splitlines()
    dup_csv = (lines[0] + ",stock_actual\n" + lines[1] + ",10\n").encode("utf-8")
    assert client.post(
        "/api/predecir-lote",
        data={"archivo": (io.BytesIO(dup_csv), "dup.csv")},
        content_type="multipart/form-data",
    ).status_code == 400

    target_csv = (lines[0] + ",quiebre_stock_7d\n" + lines[1] + ",1\n").encode("utf-8")
    assert client.post(
        "/api/predecir-lote",
        data={"archivo": (io.BytesIO(target_csv), "target.csv")},
        content_type="multipart/form-data",
    ).status_code == 400

    # Exceso de tamaño (> 2 MB -> 413)
    big_bytes = b"x" * (MAX_CSV_BYTES + 128)
    r_big = client.post(
        "/api/predecir-lote",
        data={"archivo": (io.BytesIO(big_bytes), "grande.csv")},
        content_type="multipart/form-data",
    )
    assert r_big.status_code == 413

    # Exceso de filas (> 2000 -> 413)
    many_rows = "\n".join([lines[0]] + [lines[1]] * (MAX_CSV_ROWS + 5))
    r_many = client.post(
        "/api/predecir-lote",
        data={"archivo": (io.BytesIO(many_rows.encode("utf-8")), "muchas.csv")},
        content_type="multipart/form-data",
    )
    assert r_many.status_code == 413


def test_missing_artifacts_returns_503(tmp_path, metadata):
    app_broken = create_app(tmp_path / "modelo_inexistente", ROOT / "examples")
    app_broken.config["TESTING"] = True
    with app_broken.test_client() as c:
        h = c.get("/health")
        assert h.status_code == 503
        assert h.get_json()["artefactos_cargados"] is False

        p = c.post("/api/predecir", json=metadata["ejemplos_ui"]["estable"])
        assert p.status_code == 503

        csv_bytes = (ROOT / "examples" / "plantilla.csv").read_bytes()
        b = c.post(
            "/api/predecir-lote",
            data={"archivo": (io.BytesIO(csv_bytes), "plantilla.csv")},
            content_type="multipart/form-data",
        )
        assert b.status_code == 503
