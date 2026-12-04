"""
app.py
Aplicación web monolítica Flask para el Prototipo Académico B192 (Fase 6 CRISP-DM).
Expone tres vistas HTML (/, /lote, /modelo) y API REST (/api/predecir, /api/predecir-lote, /health).
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_from_directory
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge

from src.inferencia import (
    MAX_CSV_BYTES,
    MAX_CSV_ROWS,
    NOTA_PROTOTIPO,
    InferenceService,
    ModelUnavailableError,
    PayloadTooLargeError,
    ValidationError,
)
from src.preprocesamiento import VALID_BODEGAS, VALID_CATEGORIAS, VALID_CLASE_ABC

BASE_DIR = Path(__file__).resolve().parent


def create_app(modelo_dir: Path | str | None = None, examples_dir: Path | str | None = None) -> Flask:
    """Fábrica de la aplicación Flask configurable para producción y pruebas."""
    app = Flask(
        __name__,
        template_folder=str(BASE_DIR / "templates"),
        static_folder=str(BASE_DIR / "static"),
    )
    app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", os.urandom(24).hex())
    app.config["MAX_CONTENT_LENGTH"] = MAX_CSV_BYTES
    app.config["JSON_AS_ASCII"] = False
    app.config["DEBUG"] = False

    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO"),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logger = logging.getLogger("b192_app")

    resolved_modelo = Path(modelo_dir) if modelo_dir is not None else BASE_DIR / "modelo"
    resolved_examples = Path(examples_dir) if examples_dir is not None else BASE_DIR / "examples"
    service = InferenceService(resolved_modelo)
    app.extensions["inference_service"] = service

    @app.after_request
    def add_security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        return response

    @app.errorhandler(RequestEntityTooLarge)
    def handle_413(_exc):
        return (
            jsonify({
                "ok": False,
                "error": f"La carga supera el límite máximo de {MAX_CSV_BYTES // (1024 * 1024)} MB.",
            }),
            413,
        )

    @app.errorhandler(500)
    def handle_500(_exc):
        logger.error("Error interno no controlado en solicitud %s %s", request.method, request.path)
        return jsonify({"ok": False, "error": "Error interno del servidor."}), 500

    @app.route("/", methods=["GET"])
    def vista_individual():
        esquema = service.esquema_entrada
        defaults = {}
        for campo in esquema.get("campos", []):
            defaults[campo["nombre"]] = campo.get("ejemplo", "")
        ejemplos = service.metadatos.get("ejemplos_ui", {})
        return render_template(
            "index.html",
            active_page="individual",
            service_ready=service.loaded,
            metadatos=service.metadatos,
            defaults=defaults,
            ejemplos=ejemplos,
            categorias=VALID_CATEGORIAS,
            bodegas=VALID_BODEGAS,
            clases_abc=VALID_CLASE_ABC,
            nota_banner=NOTA_PROTOTIPO,
        )

    @app.route("/lote", methods=["GET"])
    def vista_lote():
        return render_template(
            "lote.html",
            active_page="lote",
            service_ready=service.loaded,
            metadatos=service.metadatos,
            max_mb=MAX_CSV_BYTES // (1024 * 1024),
            max_filas=MAX_CSV_ROWS,
            nota_banner=NOTA_PROTOTIPO,
        )

    @app.route("/modelo", methods=["GET"])
    def vista_modelo():
        return render_template(
            "modelo.html",
            active_page="modelo",
            service_ready=service.loaded,
            metadatos=service.metadatos,
            esquema=service.esquema_entrada,
            nota_banner=NOTA_PROTOTIPO,
        )

    @app.route("/health", methods=["GET"])
    def health():
        if not service.loaded:
            logger.warning("Health check fallido: artefactos de modelo no disponibles.")
            return (
                jsonify({
                    "ok": False,
                    "estado": "no_disponible",
                    "artefactos_cargados": False,
                }),
                503,
            )
        return (
            jsonify({
                "ok": True,
                "estado": "saludable",
                "artefactos_cargados": True,
                "modelo": service.metadatos.get("algoritmo_activo"),
                "version": service.metadatos.get("version_modelo"),
            }),
            200,
        )

    @app.route("/api/plantilla.csv", methods=["GET"])
    def descargar_plantilla():
        if not (resolved_examples / "plantilla.csv").is_file():
            return jsonify({"ok": False, "error": "Plantilla no disponible."}), 404
        return send_from_directory(
            resolved_examples,
            "plantilla.csv",
            as_attachment=True,
            download_name="plantilla_b192.csv",
            mimetype="text/csv; charset=utf-8",
        )

    @app.route("/api/predecir", methods=["POST"])
    def api_predecir():
        try:
            payload = request.get_json(silent=False)
        except BadRequest:
            return jsonify({"ok": False, "error": "El cuerpo de la petición debe ser JSON válido."}), 400

        if not isinstance(payload, dict):
            return jsonify({"ok": False, "error": "Se esperaba un objeto JSON con los campos de entrada."}), 400

        try:
            res = service.predict_single(payload)
            return jsonify(res), 200
        except ModelUnavailableError as exc:
            logger.error("Inferencia individual rechazada: modelo no disponible.")
            return jsonify({"ok": False, "error": str(exc)}), 503
        except ValidationError as exc:
            return jsonify({"ok": False, "error": exc.message, "detalles": exc.details}), 400
        except Exception:
            logger.exception("Fallo inesperado en /api/predecir")
            return jsonify({"ok": False, "error": "Error interno procesando la predicción."}), 500

    @app.route("/api/predecir-lote", methods=["POST"])
    def api_predecir_lote():
        if "archivo" not in request.files:
            return jsonify({"ok": False, "error": "No se adjuntó ningún archivo CSV en el campo 'archivo'."}), 400

        archivo = request.files["archivo"]
        filename = (archivo.filename or "").strip()
        if not filename.lower().endswith(".csv"):
            return jsonify({"ok": False, "error": "El archivo debe tener extensión .csv."}), 400

        try:
            raw_bytes = archivo.read(MAX_CSV_BYTES + 1)
            if len(raw_bytes) > MAX_CSV_BYTES:
                raise PayloadTooLargeError(
                    f"El archivo excede el tamaño máximo permitido de {MAX_CSV_BYTES // (1024 * 1024)} MB."
                )
            res = service.predict_batch_csv(raw_bytes)
            return jsonify(res), 200
        except ModelUnavailableError as exc:
            logger.error("Inferencia por lote rechazada: modelo no disponible.")
            return jsonify({"ok": False, "error": str(exc)}), 503
        except PayloadTooLargeError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 413
        except ValidationError as exc:
            return jsonify({"ok": False, "error": exc.message, "detalles": exc.details}), 400
        except Exception:
            logger.exception("Fallo inesperado en /api/predecir-lote")
            return jsonify({"ok": False, "error": "Error interno procesando el archivo CSV."}), 500

    return app


app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
