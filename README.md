# Prototipo Académico B192 — Predicción Preventiva de Quiebre de Stock (7 días)

Aplicación web monolítica (Flask + Gunicorn + scikit-learn) correspondiente a la **Fase 6 (Deployment)** de CRISP-DM para el proyecto académico **Sistema de Gestión de Inventario y Proveedores Externos Empresariales B192** (caso de estudio: Almacenes Éxito S.A.).

> **Aviso obligatorio:** Prototipo académico con **datos 100 % sintéticos**. No está conectado a sistemas ERP/WMS de Almacenes Éxito S.A. ni destinado a decisiones operativas reales.

---

## 1. Arquitectura y Estructura del Repositorio

```text
proyecto-b192-despliegue/
├── app.py                     # Servidor Flask (vistas /, /lote, /modelo y API REST)
├── entrenar_y_exportar.py     # Entrenamiento temporal, evaluación y exportación de artefactos
├── requirements.txt           # Dependencias con versiones exactas verificadas
├── render.yaml                # Blueprint de despliegue para Render
├── .python-version            # Versión fijada de Python (3.13.5)
├── .gitignore                 # Excluye caches, .venv y datos/ privados
├── src/
│   ├── __init__.py
│   ├── preprocesamiento.py    # Pipeline reproducible desde datos crudos + partición temporal
│   ├── modelado.py            # Reproducción histórica, evaluación temporal, bootstrap, ablación
│   └── inferencia.py          # Validación estricta, inferencia y sanitización CSV
├── scripts/
│   └── 04_modelado.py         # Ejecución CLI de evaluación comparativa (Fase 4)
├── modelo/                    # Artefactos preentrenados incluidos en el repositorio
│   ├── modelo.joblib
│   ├── preprocesador.joblib
│   ├── columnas.json
│   ├── esquema_entrada.json
│   └── metadatos.json
├── examples/
│   └── plantilla.csv          # Plantilla CSV UTF-8 con ejemplos sintéticos válidos
├── templates/                 # Vistas HTML5 (base.html, index.html, lote.html, modelo.html)
├── static/                    # Estilos CSS y cliente JavaScript (Fetch API)
├── tests/                     # Pruebas automatizadas con pytest
└── docs/
    ├── diagnostico_y_cambios.md
    ├── informe_cierre_fase6.md
    ├── protocolo_usabilidad.md
    └── registro_usabilidad.csv
```

> Nota: La carpeta `datos/` (datasets originales y matrices históricas de Fase 3) se mantiene exclusivamente en local mediante `.gitignore` para no publicar datasets académicos privados en GitHub. Los artefactos en `modelo/` permiten iniciar el servicio inmediatamente tras clonar el repositorio sin necesidad de reentrenar en el arranque.

---

## 2. Requisitos e Instalación Local

- **Python:** `3.13.5` (compatible con `requirements.txt`).
- **Dependencias fijadas:** `Flask==3.1.3`, `gunicorn==27.0.1`, `pandas==3.1.2`, `numpy==2.5.5`, `scikit-learn==1.9.1`, `joblib==1.6.0`, `pytest==9.2.0`.

```bash
python -m venv .venv
# En Windows PowerShell:
.venv\Scripts\Activate.ps1
# En Linux/macOS:
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

---

## 3. Comandos Reproducibles

### 3.1 Entrenamiento y exportación de artefactos (requiere `datos/` local)

```bash
python scripts/04_modelado.py
python entrenar_y_exportar.py
```

### 3.2 Ejecución local (desarrollo / verificación en Windows o Linux)

```bash
python app.py
```

### 3.3 Ejecución en producción (Linux / Render)

```bash
gunicorn app:app --bind 0.0.0.0:$PORT
```

### 3.4 Pruebas automatizadas (`pytest`)

```bash
pytest -v
```

---

## 4. Contrato de API y Vistas Web

- **`GET /`**: Predicción individual por grupos de negocio (producto, inventario/demanda, reposición/proveedor, contexto), cálculo de las 5 derivadas y `mes` en backend, ejemplos sintéticos y diagnóstico binario (`Riesgo de quiebre detectado` / `Riesgo de quiebre no detectado`).
- **`GET /lote`**: Carga CSV UTF-8 crudo (máximo **2 MB** y **2.000 filas**), plantilla descargable (`/api/plantilla.csv`), errores por fila y descarga CSV sanitizada contra inyección de fórmulas preservando orden y linaje.
- **`GET /modelo`**: Ficha técnica alimentada dinámicamente desde `modelo/metadatos.json` separando métricas de evaluación temporal (`Semanas 21–26`) de la comparación histórica (`Fase 4`).
- **`GET /health`**: Estado de disponibilidad (`HTTP 200` si los artefactos están cargados; `HTTP 503` si faltan).
- **`POST /api/predecir`**: Inferencia individual en JSON (`HTTP 200`, `400`, `503`).
- **`POST /api/predecir-lote`**: Inferencia masiva en `multipart/form-data` (`HTTP 200`, `400`, `413`, `503`).

---

## 5. Guía Paso a Paso para Publicar en GitHub y Render

1. **Crear repositorio en GitHub:** Cree un repositorio vacío (sin inicializar con otro README si va a subir este directorio).
2. **Inicializar Git localmente y verificar exclusiones:**
   ```bash
   cd proyecto-b192-despliegue
   git init -b main
   git status   # Verifique que datos/ y .venv/ NO aparezcan y modelo/ SÍ aparezca
   git add .
   git commit -m "Prototipo B192 Fase 6 listo para despliegue en Render"
   git remote add origin https://github.com/<usuario>/<repositorio>.git
   git push -u origin main
   ```
3. **Conectar con Render (`render.yaml`):**
   - Inicie sesión en [dashboard.render.com](https://dashboard.render.com).
   - Seleccione **New + → Blueprint** (o **New Web Service** conectando el repositorio de GitHub).
   - Render detectará `render.yaml` (`runtime: python`, `PYTHON_VERSION=3.13.5`, `buildCommand: pip install -r requirements.txt`, `startCommand: gunicorn app:app --bind 0.0.0.0:$PORT`, `healthCheckPath: /health`).
   - Nota sobre el plan: `render.yaml` declara `plan: free` (sujeto a disponibilidad y límites del plan gratuito vigente de Render, incluido reposo tras inactividad y disco efímero).
4. **Verificar el servicio publicado:**
   - Una vez finalice el despliegue, abra `https://<tu-servicio>.onrender.com/health` y confirme `"ok": true`.
   - Valide las vistas `/`, `/lote` (subiendo `examples/plantilla.csv`) y `/modelo`.

---

## 6. Estado de Entrega

- **Implementado y probado localmente:** Flujo completo de preprocesamiento, entrenamiento temporal, exportación `joblib`, aplicación Flask, pruebas `pytest` y verificación de interfaz.
- **Publicación en GitHub / Render:** Lista para publicación manual (`URL pública pendiente` hasta autorización y conexión de cuenta).
- **Usabilidad humana:** Protocolo y plantilla listos en `docs/protocolo_usabilidad.md`; ejecución con 5–8 participantes reales pendiente tras disponer de URL pública.
