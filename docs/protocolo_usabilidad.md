# Protocolo de Pruebas de Usabilidad Formativa — Proyecto B192

**Estado actual:** **PENDIENTE DE EJECUCIÓN HUMANA** (diseño y plantilla listos; no se han simulado ni completado resultados de participantes).  
**Objetivo:** Verificar que usuarios sin formación técnica en ciencia de datos puedan abrir la aplicación, realizar una predicción individual y por lote, interpretar el diagnóstico binario y consultar la ficha del modelo sin asistencia del equipo desarrollador.  
**Muestra prevista:** 5 a 8 participantes reales (evaluación formativa del prototipo académico; no constituye demostración estadística general).  

---

## 1. Tareas Estandarizadas (5 Tareas)

| N.º | Tarea | Criterio observable de éxito |
|---|---|---|
| 1 | Abrir la URL de la aplicación desplegada. | La vista principal `/` carga en **< 45 s** (incluyendo posible *cold start* en plan gratuito) sin errores HTTP. |
| 2 | Ejecutar una predicción individual ajustando valores o cargando un ejemplo. | Envía el formulario y obtiene en pantalla el resultado binario (`Riesgo de quiebre detectado` o `Riesgo de quiebre no detectado`) sin ayuda. |
| 3 | Interpretar con sus propias palabras el diagnóstico obtenido. | Explica correctamente si el modelo detectó o no riesgo de quiebre en los **próximos 7 días** y reconoce que es una señal preventiva sintética (no garantía ni porcentaje). |
| 4 | Descargar o cargar la plantilla CSV en `/lote` y procesar el lote. | Visualiza el resumen (conteos y `% de registros clasificados en riesgo`), la tabla con identificadores y ubica el botón de descarga CSV. |
| 5 | Consultar la vista `/modelo` («Acerca del modelo»). | Identifica el algoritmo activo (`LinearSVC`), las métricas de evaluación temporal y declara que los datos son **100 % sintéticos**. |

---

## 2. Criterios Cuantitativos de Aceptación

- **Tasa de éxito global:** `>= 80 %` sobre el total de ejecuciones (`tareas completadas sin intervención / (participantes × 5)`).
- **Promedio de errores por tarea:** `<= 2,0` errores por participante en cada tarea (se contabiliza como error: clic equivocado de navegación/botón, envío inválido sin leer el mensaje o solicitud de ayuda verbal al evaluador).
- **Tiempo inicial de carga (Tarea 1):** `< 45 s`.
- **Satisfacción percibida media:** `>= 4,0 / 5,0` en los 5 ítems Likert.

---

## 3. Cuestionario de Satisfacción (Escala Likert 1 a 5) y Pregunta Abierta

Escala: `1 = Totalmente en desacuerdo` · `2 = En desacuerdo` · `3 = Neutral` · `4 = De acuerdo` · `5 = Totalmente de acuerdo`.

1. La aplicación fue fácil de usar desde el primer momento.
2. Los textos, etiquetas, unidades y botones se entienden con claridad.
3. El resultado de la predicción (Riesgo detectado / no detectado) es claro y útil para apoyar una revisión preventiva.
4. Me sentí cómodo/a navegando entre las tres vistas (`Predicción individual`, `Predicción por lote`, `Acerca del modelo`).
5. Utilizaría una herramienta similar (validada con datos reales) para apoyar el control preventivo de inventario.

**Pregunta abierta de cierre:** *¿Qué elemento le resultó confuso o qué cambiaría para mejorar la aplicación?*

---

## 4. Plantilla de Registro

Los registros individuales se diligencian en [registro_usabilidad.csv](file:///c:/Users/nexoa/Downloads/Proyecto_B192/proyecto-b192-despliegue/docs/registro_usabilidad.csv) únicamente tras ejecutar sesiones reales con participantes.
