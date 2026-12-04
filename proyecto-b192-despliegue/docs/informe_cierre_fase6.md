# Informe de Cierre — Fase 6 (Deployment) CRISP-DM · Proyecto B192

**Proyecto:** Sistema de Gestión de Inventario y Proveedores Externos Empresariales B192  
**Caso de estudio académico:** Almacenes Éxito S.A.  
**Naturaleza del sistema:** Prototipo académico con datos **100 % sintéticos**. No destinado a decisiones operativas reales ni conectado a ERP/WMS.  
**Fecha de cierre técnico local:** 2026-12-04  

---

## 1. Plan de Despliegue y Arquitectura

Se implementó una aplicación web monolítica en Python (`Flask` + `Gunicorn`) que atiende en un único servicio las vistas HTML y la API REST de inferencia:

- **Vistas:** `/` (Predicción individual por grupos de negocio con cálculo backend de derivadas), `/lote` (carga CSV UTF-8 cruda, plantilla descargable, validación por fila y descarga CSV sanitizada contra inyección de fórmulas preservando orden y linaje) y `/modelo` (ficha técnica dinámica desde `modelo/metadatos.json`).
- **Endpoints:** `POST /api/predecir` (JSON), `POST /api/predecir-lote` (multipart CSV), `GET /health` (200 si artefactos cargados, 503 si no disponibles) y `GET /api/plantilla.csv`.
- **Artefactos serializados incluidos en repositorio (`modelo/`):** `modelo.joblib`, `preprocesador.joblib`, `columnas.json`, `esquema_entrada.json` y `metadatos.json`.
- **Plataforma prevista:** GitHub + Render mediante `render.yaml` (`runtime: python`, `PYTHON_VERSION=3.13.5`, `buildCommand: pip install -r requirements.txt`, `startCommand: gunicorn app:app --bind 0.0.0.0:$PORT`, `healthCheckPath: /health`). El archivo `render.yaml` declara `plan: free` (sujeto a disponibilidad y límites vigentes de Render: reposo tras inactividad y disco efímero).
- **Estado de publicación externa:** **Pendiente de autorización explícita y credenciales de usuario** para subir a GitHub y conectar Render (`URL pública pendiente`).

---

## 2. Resumen Técnico: Versiones, Decisiones y Métricas Verificadas

### 2.1 Entorno y dependencias verificadas

| Componente | Versión fijada |
|---|---|
| Python | `3.13.5` |
| Flask | `3.1.3` |
| Gunicorn | `27.0.1` |
| scikit-learn | `1.9.1` |
| pandas | `3.1.2` |
| NumPy | `2.5.5` |
| joblib | `1.6.0` |
| pytest | `9.2.0` |

### 2.2 Decisiones de corrección aplicadas antes de Fase 6

1. **Formalización en Fase 1:** Se adoptó `quiebre_stock_7d` (1 = agotamiento simulado en menos de 7 días antes de reposición; 0 = no quiebre según etiqueta) con alcance exclusivo de apoyo preventivo académico, dejando fuera CRUD transaccional y RBAC empresarial.
2. **Adenda documental:** Se corrigieron las afirmaciones incompatibles de `Sustentacion_Datasheet_B192.docx` (150.000 registros reales ERP/WMS, 24 meses, SMOTE, XGBoost, regresión `Dias_Retraso`), preservando intactos los archivos originales.
3. **Preprocesamiento completo reproducible (`src/preprocesamiento.py`):** Se descartó el doble `StandardScaler` del Anexo A de Fase 6 y se encapsuló el flujo completo desde datos crudos (limpieza determinista, vallas IQR superiores `k=2.0` sobre `log1p` para no invalidar stocks bajos reales de 0–15 unidades, imputación por proveedor/categoría con respaldo global, 5 derivadas con protección de denominadores cero, `mes`, `log1p + StandardScaler`, binarias, ordinal `C<B<A` y OHE con `handle_unknown="ignore"`), separando el linaje (`id_registro`, `fecha_corte`, `id_producto`, `id_proveedor`, `nit`).
4. **Evaluación temporal independiente:** Partición cronológica sobre 6.000 registros únicos: Semanas 1–20 (`2026-01-04` a `2026-05-17`, 4.583 filas, 20,93 % positivos) para entrenamiento/CV cronológica de 3 folds y Semanas 21–26 (`2026-05-24` a `2026-06-28`, 1.417 filas, 22,72 % positivos) para test temporal reservado (separación de 7 días).

### 2.3 Comparación separada de métricas (Histórico vs. Evaluación Temporal Actual)

**A. Reproducción histórica (split aleatorio 80/20 de Fase 3: 4.800 train / 1.200 test)**

| Modelo | PR-AUC | ROC-AUC | Recall | Precision | F1 | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| DummyClassifier (prior) | 21,33 % | 50,00 % | 0,00 % | 0,00 % | 0,00 % | 78,67 % |
| LinearSVC | 85,22 % | 93,82 % | 87,11 % | 65,20 % | 74,58 % | 87,33 % |
| KNeighborsClassifier | 75,59 % | 88,37 % | 50,39 % | 83,23 % | 62,77 % | 87,25 % |
| RandomForestClassifier (`seed=42`) | 85,61 % | 94,29 % | 70,31 % | 76,92 % | 73,47 % | 89,17 % |

**B. Evaluación temporal actual (CV cronológica en Semanas 1–20 y Test temporal Semanas 21–26, N=1.417)**

| Modelo | Recall CV (Media ± DE) | PR-AUC Test | ROC-AUC Test | Recall Test | Precision Test | Especificidad | F1 Test | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DummyClassifier | 0,00 % ± 0,00 | 22,72 % | 50,00 % | 0,00 % | 0,00 % | 100,00 % | 0,00 % | 77,28 % |
| **LinearSVC (Seleccionado)** | **90,98 % ± 2,38** | **89,23 %** | **96,03 %** | **91,30 %** | 71,53 % | 89,32 % | **80,22 %** | 89,77 % |
| KNeighborsClassifier | 48,36 % ± 1,68 | 75,99 % | 89,42 % | 45,96 % | 85,55 % | 97,72 % | 59,80 % | 85,96 % |
| RandomForestClassifier | 72,05 % ± 2,73 | 87,70 % | 95,76 % | 71,74 % | 83,09 % | 95,71 % | 77,00 % | 90,26 % |

- **Matriz de confusión LinearSVC (Test temporal, N=1.417):** `TN = 978`, `FP = 117`, `FN = 28`, `TP = 294`.
- **Incertidumbre (Bootstrap agrupado por `id_producto`, 500 remuestreos):** Recall IC 95 % `[88,24 %, 94,26 %]`; PR-AUC IC 95 % `[86,37 %, 91,61 %]`; F1 IC 95 % `[77,08 %, 83,08 %]`.
- **Importancia por permutación y ablación:** Las variables más influyentes fueron `presion_reposicion` (Δ PR-AUC `0,6242`), `stock_actual` (`0,4208`), `ventas_prom_diaria_30d` (`0,2614`) y `stock_minimo` (`0,2310`). Al excluir `cobertura_dias` y `presion_reposicion` (ablación), el modelo mantuvo señal predictiva (`Recall = 91,30 %`, `PR-AUC = 87,98 %`, `F1 = 77,88 %`).
- **Criterio de selección cumplido:** `LinearSVC` supera el umbral objetivo de `>= 85 %` de Recall en validación cronológica (`90,98 %`) y obtiene los mayores `PR-AUC`, `ROC-AUC`, `Recall` y `F1` en el test temporal.

---

## 3. Lista de Verificación de Pruebas y Evidencias Reales

| Verificación | Estado | Evidencia real observada (2026-12-04) |
|---|---|---|
| Entrenamiento y paridad en proceso limpio | **Aprobado** | `python entrenar_y_exportar.py` -> `CLEAN_PROCESS_PARITY_OK [1, 0, 1, 0]` y 5 artefactos exportados en `modelo/`. |
| Suite automatizada (`pytest -v`) | **Aprobado** | 23/23 pruebas aprobadas (`tests/test_preprocesamiento.py` y `tests/test_api.py`): esquema, NaN/Inf, denominadores cero, target prohibido, sanitización CSV, 400/413/503 y paridad API. |
| Arranque limpio sin `datos/` | **Aprobado** | Copia temporal sin `datos/`, `.venv/` ni `.git` ejecutó `create_app()`, `/health` (200) y `/`. |
| Navegador escritorio y móvil (`/`, `/lote`, `/modelo`) | **Aprobado** | Verificado en `http://127.0.0.1:5055/` (1280×800 y 390×844): ejemplos de riesgo/estable, restablecer, lote CSV con `plantilla.csv` (4 filas, 2 en riesgo), `/modelo` y 0 errores de consola/red. |
| Despliegue público GitHub / Render | **Pendiente** | Requiere autorización explícita y credenciales para publicar el repositorio y conectar el servicio web. |
| Usabilidad con participantes reales | **Pendiente** | Protocolo y plantilla listos en `docs/protocolo_usabilidad.md` y `docs/registro_usabilidad.csv`; pendiente de 5–8 participantes tras obtener URL. |

---

## 4. Plan de Monitoreo, Mantenimiento y Reversión

- **Responsable sugerido:** Líder técnico / desarrollador ML del equipo B192 (en coordinación con el responsable de inventario académico para revisión de umbrales).
- **Monitoreo operativo propuesto (sin prometer disco persistente ni reentrenamiento automático):**
  1. **Disponibilidad:** Sondeo periódico a `GET /health` (alerta si retorna HTTP 503 o falla de respuesta > 45 s tras *cold start*).
  2. **Errores y latencia:** Revisión de logs de aplicación/Render contabilizando tasa de HTTP 400 (errores de esquema en lotes), HTTP 413 (excesos de carga), HTTP 500 y latencia p95 por petición.
  3. **Deriva de esquema y distribución:** Comparar mensualmente rangos de entrada, proporción de categorías desconocidas y tasa de predicciones positivas frente al baseline de `metadatos.json` (22,72 % en test temporal).
  4. **Evaluación posterior con etiqueta observada:** Si en una futura fase se recolectan etiquetas reales de quiebre a 7 días (`quiebre_stock_7d` observado), calcular Recall, Precision, F1 y PR-AUC retrospectivos fuera de línea antes de decidir cualquier recalibración o reentrenamiento manual controlado.
- **Plan de reversión (*Rollback*):**
  - En código/artefactos: revertir al último commit estable etiquetado en Git (`git revert <commit>` o restaurar la carpeta `modelo/` desde el tag anterior estable) y verificar `pytest -v` y `/health`.
  - En Render: usar **Events → Rollback** hacia el último despliegue verificado con `/health` = HTTP 200.

---

## 5. Revisión del Proyecto y Limitaciones

1. **Datos 100 % sintéticos:** Las métricas validan consistencia con el generador de 26 semanas (`01_generar_dataset.py`), no desempeño empírico en Almacenes Éxito S.A.
2. **Desplazamiento del mes 6:** Junio solo aparece en las semanas de prueba (21–26).
3. **Sin probabilidades calibradas en interfaz:** Se entrega clasificación binaria (`Riesgo de quiebre detectado` / `Riesgo de quiebre no detectado`), evitando exponer `decision_function` como probabilidad.
4. **Sin persistencia ni seguridad empresarial:** No se guardan archivos subidos ni predicciones en base de datos, y no incluye RBAC ni conexión ERP/WMS.
