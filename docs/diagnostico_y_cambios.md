# Diagnóstico Técnico, Inventario y Registro de Cambios (Iteración Correctiva Pre-Fase 6)

**Proyecto:** Sistema de Gestión de Inventario y Proveedores Externos Empresariales B192 (Caso de Estudio Académico: Almacenes Éxito S.A.)  
**Alcance:** Prueba de concepto académica con datos **100 % sintéticos**. No constituye un sistema productivo oficial ni cuenta con integración ERP/WMS.  
**Fecha de diagnóstico:** 2026-12-04  

---

## 1. Inventario Completo y Verificación de Duplicados

Se extrajeron de manera segura (validando rutas contra *zip-slip* y conservando intactos los archivos originales) `Proyecto Exito Crisp_DM B192.zip` y su comprimido interno `Segunda_Entrega_B192_ED_Prepro.zip`, además de analizar `Resumen_Proyecto_B192_CRISP_DM.docx` y `Instruccion_Implementacion_Fase_6_B192.md`.

### 1.1 Inventario por fase e insumos externos

| Origen / Fase | Archivo | Rol y evidencia |
|---|---|---|
| Raíz | `Instruccion_Implementacion_Fase_6_B192.md` | Especificación maestra obligatoria para iteración correctiva y despliegue. |
| Raíz | `Resumen_Proyecto_B192_CRISP_DM.docx` | Síntesis de continuidad entre fases 1–6 (guía sujeta a verificación con código/datos). |
| Raíz ZIP | `readme_proyecto_crisp_dm_almacenes_xito_grupo_b192.md` | Índice documental de las seis fases y paquete técnico. |
| Fase 1 | `Plan_Comprension_CRISP_DM_Version_Mejorada.docx` | Problemática, objetivos de negocio, alcance y brecha explícita de objetivo analítico pendiente (§3.2, §5.3). |
| Fase 1 | `Auditoria_Business_Understanding_CRISP_DM.pdf` | Auditoría metodológica de Fase 1; señala falta de objetivo analítico y criterios medibles. |
| Fase 1 | `Exito S.A (Fase uno, fase dos y diseño).pptx` | Presentación ejecutiva; mezcla en diapositiva 3 variables inexistentes (`demanda_historica`, `clima`, `festivo`). |
| Fase 2 | `Auditoria_Tecnica_CrispDM_Proyecto_B192.docx` | Dictamen *Aprobado con condiciones* para Fases 2–3; exige partición temporal, linaje y serialización `joblib`. |
| Fase 2 | `Exito S.A(fase dos y diseño).pptx` | Resumen de EDA y diseño preliminar. |
| Fase 2 | `Informe_Diseño_Interfaces_y_Modelado_Funcional_CRISP-DM_B192.pdf` | Wireframes, mockups y casos de uso; referencia variables ajenas al dataset real (`clima`, `festivo`, `costo_almacenamiento`). |
| Fase 2 / ZIP | `01_generar_dataset.py` | Generador determinista (`seed=42`): 400 productos, 60 proveedores, 4 bodegas, 26 semanas (`2026-01-04` a `2026-06-28`), 6.000 únicos + 90 duplicados. |
| Fase 2 / ZIP | `02_eda.py` y `fig1_faltantes.png`–`fig6_relaciones.png` | Análisis exploratorio de calidad, nulos, centinelas, NIT duplicados y asimetrías. |
| Fase 2 / ZIP | `dataset_inventario_B192_raw.csv` | Dataset crudo de **6.090 filas × 22 columnas** (6.000 `id_registro` únicos, 1.281 positivos únicos = 21,35 %). |
| Fase 3 | `Fase_3_Data_Preparation_CRISP_DM_B192.docx` | Informe consolidado de limpieza, ingeniería de características y limitaciones de trazabilidad. |
| Fase 3 | `Prepocesamiento del data set Crisp-Dm.pdf` | Informe metodológico consolidado Fases 2–3. |
| Fase 3 / ZIP | `03_preprocesamiento.py` | Limpieza determinista, split aleatorio 80/20 (`random_state=42`), vallas IQR (`k=2`), imputación, 5 derivadas y transformación. |
| Fase 3 / ZIP | `train_procesado.csv`, `test_procesado.csv`, `columnas_finales.csv`, `reporte_nit_duplicados.csv` | Matrices históricas transformadas: 4.800 × 33 (1.025 pos, 21,35 %) y 1.200 × 33 (256 pos, 21,33 %); 32 predictores + `quiebre_stock_7d`. |
| Fase 4 | `Fase_4_Modelado_CRISP_DM_B192.docx` | Entrenamiento y comparación histórica (`Dummy`, `LinearSVC`, `KNN`, `RandomForest`) con CV 3 folds sobre matrices preprocesadas. |
| Fase 4 | `Auditoria_Fase4_Modelado_B192.docx` | 10 hallazgos (H-01 a H-10); cuadre aritmético 100 %, advierte fuga temporal, falta de script y ausencia de permutación/incertidumbre. |
| Fase 4 | `Plan_Ejecucion_Fase4_Modelado_B192.docx` | Plan inicial genérico con referencias previas a XGBoost/SMOTE/regresión. |
| Fase 4 | `Sustentacion_Datasheet_B192.docx` | **Documento contradictorio crítico**: afirma 150.000 registros reales ERP/WMS de 24 meses, SMOTE, XGBoost y regresión `Dias_Retraso`. |
| Fase 4–5 | `Proyecto B192 - Fase 4 y Fase 5 CRISP-DM.pptx` | Presentación consolidada de modelado y evaluación. |
| Fase 5 | `Fase_5_Evaluacion_CRISP_DM_B192.docx` | **Dictamen histórico**: *NO ES VIABLE avanzar a Fase 6 en condiciones originales*; recomienda iteración correctiva en Fases 1, 3 y 4. |
| Fase 6 | `Fase_6_Despliegue_Actualizada_Proyecto_B192_CRISP_DM.docx` | Plan actualizado con Anexo A; contiene un defecto técnico en Anexo A (aplica segundo `StandardScaler` sobre CSV ya escalados y expone 32 features transformadas). |
| Fase 6 | `Auditoria_Fase_6_Deployment_CRISP_DM_B192.docx` | Dictamen *Cumplimiento parcial*; exige empaquetar preprocesador completo desde crudo, contrato de API y distinguir plan de ejecución real. |

### 1.2 Comparación de archivos duplicados (SHA-256)

Se compararon mediante hash SHA-256 los 16 archivos repetidos entre `Fase_2/Segunda_Entrega_B192_ED_Prepro_ fase 2/`, `Fase_3/Segunda_Entrega_B192_ED_Prepro_fase_3/`, `Fase_4/` vs `Fase_5/` (`Proyecto B192 - Fase 4 y Fase 5 CRISP-DM.pptx`) y el contenido interno de `Segunda_Entrega_B192_ED_Prepro.zip`:

- **Resultado:** Los 16 grupos de archivos duplicados presentan **1 único hash SHA-256 por archivo** (identidad byte a byte del 100 %). Se adoptan los scripts y CSV de `Segunda_Entrega_B192_ED_Prepro.zip` como copia técnica de referencia equivalente.

---

## 2. Contradicciones, Vacíos y Adenda de Corrección Documental

### 2.1 Adenda correctiva al Datasheet y documentos incompatibles

Se conservan los archivos históricos originales sin alterarlos, y se emite formalmente esta adenda correctiva:

1. **Origen y volumen de datos:** `Sustentacion_Datasheet_B192.docx` afirma que los datos provienen de sistemas ERP/WMS reales de Almacenes Éxito S.A. con 150.000 registros en 24 meses. **Evidencia técnica:** `01_generar_dataset.py` y `dataset_inventario_B192_raw.csv` prueban que el conjunto de datos es **100 % sintético**, con **6.090 filas crudas (6.000 registros únicos tras deduplicación por `id_registro`)**, 400 productos, 60 proveedores, 4 bodegas y **26 cortes semanales** (`2026-01-04` a `2026-06-28`).
2. **Unidad de análisis:** No son transacciones individuales de entrada/salida sino **snapshots semanales por producto y bodega**.
3. **Objetivo analítico:** `Sustentacion_Datasheet_B192.docx` menciona `Riesgo_Desabastecimiento` y regresión `Dias_Retraso`; `Exito S.A (Fase uno, fase dos y diseño).pptx` y `Informe_Diseño_Interfaces...pdf` mencionan `demanda_historica`, `clima` y `festivo`. **Evidencia técnica:** El único objetivo real implementado en los datos es la clasificación binaria **`quiebre_stock_7d`** (`1` = el stock simulado se agota en menos de 7 días y antes de que llegue la reposición simulada; `0` = no ocurre quiebre simulado en la ventana).
4. **Algoritmos y balanceo:** No se ejecutaron XGBoost, Ridge ni sobremuestreo SMOTE. Se entrenaron y compararon `DummyClassifier(strategy='prior')`, `LinearSVC` (`class_weight='balanced'`), `KNeighborsClassifier` y `RandomForestClassifier` (`class_weight='balanced_subsample'`).
5. **Anexo A de Fase 6:** El código de ejemplo en `Fase_6_Despliegue_Actualizada_Proyecto_B192_CRISP_DM.docx` ajustaba un `SimpleImputer + StandardScaler` sobre `train_procesado.csv` (ya transformado y escalado) y exponía las 32 columnas procesadas al usuario final. En esta implementación **se descarta ese atajo** y se construye el preprocesador completo desde los **datos crudos en unidades operativas reales**.

---

## 3. Iteración Correctiva sobre Fases 1, 3 y 4 y Nueva Decisión de Continuidad

### 3.1 Preservación del dictamen de Fase 5 y nueva decisión de continuidad

- **Dictamen histórico preservado (`Fase_5_Evaluacion_CRISP_DM_B192.docx`):** *No es viable avanzar a despliegue en las condiciones originales* (ausencia de objetivo formal en Fase 1, fuga temporal del split aleatorio, pérdida de linaje, falta de preprocesador persistido y contradicciones del datasheet).
- **Nueva decisión de continuidad (limitada a demostración académica):** Tras ejecutar la iteración correctiva documentada a continuación en Fases 1, 3 y 4, se declara **viable únicamente como prototipo académico demostrable en web**, sin validez operativa real ni integración con sistemas de Almacenes Éxito S.A.

### 3.2 Correcciones en Fase 1 (Comprensión del Negocio)

- **Objetivo analítico formalizado:** Clasificación binaria supervisada de **`quiebre_stock_7d`** como apoyo preventivo de alertas simuladas a 7 días.
- **Criterio de decisión propuesto antes de reevaluar:** Priorizar **Recall de clase 1** buscando alcanzar **>= 85 % en validación temporal**, evaluando F1-Score, falsas alarmas (FP / especificidad) y superando claramente a `DummyClassifier` en sensibilidad y `average_precision` (PR-AUC).
- **Exclusiones explícitas:** Quedan fuera del prototipo la gestión transaccional CRUD de inventarios, integración ERP/WMS, autenticación empresarial, RBAC y auditoría de movimientos físicos.

### 3.3 Correcciones en Fase 3 (Preparación de Datos — `src/preprocesamiento.py`)

1. **Módulo importable reproducible (`PreprocesadorInventario`):** Encapsula limpieza determinista, reglas de dominio, vallas IQR, imputación jerárquica, ingeniería de 5 derivadas + `mes`, transformación `log1p + StandardScaler`, `OrdinalEncoder` (`C < B < A`) y `OneHotEncoder(handle_unknown="ignore")`, serializable en `modelo/preprocesador.joblib` y utilizable desde un proceso limpio sin reentrenar.
2. **Separación de linaje:** Se extraen `id_registro`, `fecha_corte`, `id_producto`, `id_proveedor` y `nit` como metadatos de linaje fuera del vector predictor. Se prohíbe explícitamente la columna `quiebre_stock_7d` en entradas de inferencia.
3. **Ajuste de dominio en vallas IQR (Hallazgo técnico crítico):** El script original `03_preprocesamiento.py` aplicaba vallas IQR bilaterales (`l < q1 - 2*IQR` y `l > q3 + 2*IQR`) sobre `log1p(stock_actual)`. En inspección directa sobre los datos crudos, la valla inferior (`lo = 23.99` en Alimentos, `18.43` en Bebidas) invalidaba como `NaN` 5 registros genuinos de stock muy bajo (5–12 unidades, **todos con `quiebre_stock_7d = 1`**) y los imputaba por la mediana de categoría (~200–350 unidades), ocultando quiebres reales tanto en entrenamiento como en inferencia en vivo. Por coherencia de dominio y dado que el generador solo inyectó errores de captura multiplicativos hacia arriba (`50x`, `100x`, `10x`), se ajusta la regla a **vallas IQR unilaterales superiores (`l > q3 + 2.0 * IQR`)**.
4. **Protección de denominadores cero y valores inválidos:**
   - Si `stock_actual < 0`, `lead_time_dias == 99`, `lead_time_dias <= 0`, `ventas_prom_diaria_30d <= 0`, `stock_minimo <= 0` o `costo_unitario <= 0` en datos crudos históricos, se invalidan a `NaN` para imputación en `PreprocesadorInventario`.
   - En la API de inferencia en vivo se rechazan con **HTTP 400** valores negativos, centinela `99`, denominadores no positivos, `NaN/Inf`, categorías inválidas o fechas malformadas (no se predice silenciosamente sobre entradas corruptas).
   - En el cálculo de derivadas (`cobertura_dias`, `ratio_stock_minimo`, `tendencia_ventas_7d`, `tasa_merma_30d`, `presion_reposicion`), los denominadores se protegen con cota mínima (`EPS = 1e-6`, y `cobertura_dias.clip(lower=0.5)` para `presion_reposicion`), y las entradas a `log1p` se acotan con `clip(lower=0.0)`.
   - `OrdinalEncoder` usa `handle_unknown="use_encoded_value", unknown_value=-1` y `OneHotEncoder` usa `handle_unknown="ignore"`.
5. **Aclaración semántica de `ventas_ult_7d`:** Según `01_generar_dataset.py` (línea 65), `ventas_ult_7d` representa el **promedio diario de ventas de la última semana** (unidades/día), no la suma acumulada de 7 días. Se conserva el nombre técnico del contrato CSV y se aclara explícitamente en formularios, plantilla y documentación.
6. **Partición temporal independiente:**
   - Se conserva la reproducción del baseline histórico sobre `train_procesado.csv` (4.800) y `test_procesado.csv` (1.200) únicamente como referencia histórica separada.
   - Para el modelo de despliegue se parte de los **6.000 registros únicos deduplicados** ordenados cronológicamente:
     - **Entrenamiento temporal (Semanas 1–20):** `2026-01-04` a `2026-05-17`, **4.583 filas** (959 positivos = **20,93 %**).
     - **Test temporal reservado (Semanas 21–26):** `2026-05-24` a `2026-06-28`, **1.417 filas** (322 positivos = **22,72 %**).
     - **Separación temporal:** **7 días exactos** entre el último corte de train (`2026-05-17`) y el primero de test (`2026-05-24`), equivalente al horizonte de 7 días de `quiebre_stock_7d`.
     - **Nota de cambio de distribución (`mes`):** En Semanas 1–20 solo aparecen los meses `1..5`; el mes `6` (junio) aparece por primera vez en el test temporal (Semanas 21–26). Dado que `mes` entra como variable numérica escalada linealmente, el modelo extrapola sin fallar, y este desplazamiento temporal queda documentado como limitación.
     - **Validación cruzada cronológica dentro de train:** 3 folds de ventana expansiva por semanas (val: Semanas 9–12, 13–16 y 17–20; separación de 7 días entre fin de train del fold y val del fold), ajustando vallas, imputadores, escaladores y codificadores **exclusivamente** en el entrenamiento de cada fold.

### 3.4 Correcciones en Fase 4 (Modelado — `scripts/04_modelado.py`)

- Se reconstruye de forma reproducible el script de modelado (`scripts/04_modelado.py`) evaluando `DummyClassifier(strategy='prior')`, `LinearSVC(C=0.1, class_weight='balanced', max_iter=10000, dual='auto', random_state=42)`, `KNeighborsClassifier(n_neighbors=9, weights='distance', p=2)` y `RandomForestClassifier(n_estimators=80, max_depth=None, min_samples_leaf=2, max_features='sqrt', class_weight='balanced_subsample', random_state=42)`.
- Se añaden análisis de incertidumbre (bootstrap por bloque semanal en test temporal), importancia por permutación, ablación de variables derivadas ligadas al generador (`cobertura_dias`, `presion_reposicion`), comparación de umbrales sobre validación y calibración opcional (sin exponer `decision_function` como probabilidad en la UI).
