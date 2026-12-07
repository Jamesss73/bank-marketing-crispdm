# Bank Marketing — CRISP-DM Phase 6

Aplicación Streamlit de demostración para **puntuar contactos históricos comparables** y ordenar registros según las puntuaciones de los modelos entrenados en Phase 4.

**No es un sistema validado para producción bancaria.** No se deben cargar datos personales reales ni interpretar las puntuaciones como probabilidades calibradas o recomendaciones de contacto.

## Archivos principales

- `app.py`: interfaz Streamlit, predicción individual y priorización por CSV.
- `predictor.py`: validación de datos, ingeniería de variables, transformación y puntuaciones.
- `models/`: modelos entrenados, preprocesador y metadatos de fases 3 y 4.
- `data/ejemplo_entradas.csv`: entradas históricas públicas de muestra, sin etiqueta `y`.
- `tests/verify_predictions.py`: comprobación automática contra predicciones registradas de validación.
- `requirements.txt`: versiones necesarias para cargar los modelos serializados.

## Ejecución local

Se recomienda **Python 3.13** (en Streamlit Cloud, seleccionar Python 3.13 en opciones avanzadas).

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

La aplicación se abre normalmente en `http://localhost:8501/`.

## Pruebas de reproducibilidad

```bash
python tests/verify_predictions.py
```

La prueba verifica que el preprocesamiento produce las **40 columnas en el orden esperado** y que las puntuaciones de ambos modelos coinciden con valores de referencia calculados sobre registros de la validación original.

## Publicación en Streamlit Community Cloud

1. Crear un repositorio en GitHub (público si se desea enlace público).
2. Subir **el contenido descomprimido** de este proyecto (no el ZIP como único archivo). Mantener la carpeta `models/` con sus archivos `.joblib`.
3. Iniciar sesión en <https://share.streamlit.io/> con GitHub.
4. Elegir **Create app → Yup, I have an app** y seleccionar repositorio y rama `main`.
5. Entry point: `app.py`. En opciones avanzadas elegir **Python 3.13**, si está disponible.
6. Pulsar **Deploy**, esperar a que termine y probar predicción individual y CSV de ejemplo.
7. Guardar la URL pública `https://...streamlit.app/` para el informe final.

La app no envía datos a un servicio externo de predicción; el procesamiento ocurre en el servidor que ejecuta Streamlit. **No usarla con datos sensibles**: el proveedor de alojamiento procesa las entradas y este prototipo no incluye controles de acceso ni almacenamiento seguro.

## Esquema CSV

Columnas obligatorias, sin variable objetivo: `age, job, marital, education, default, housing, loan, previous, poutcome, campaign, pdays`.

- `campaign` cuenta contactos **incluyendo la llamada prevista**. El código deriva `contactos_previos_campana = campaign - 1`.
- `pdays = 999` es un código especial; el modelo recibe `pdays_registrado = int(pdays != 999)`.
- Si `previous=0`, `poutcome=nonexistent`. Si `previous>0`, `poutcome` es `success` o `failure`.
- Las categorías se escriben como en el dataset original (por ejemplo, `admin.`, `university.degree`, `unknown`).

## Política de priorización demostrativa

La salida CSV ordena los registros por puntuación y marca los primeros `ceil(20 % * N)`; si existe un empate en el límite, mantiene el **orden original del archivo**. Esta regla se definió para el prototipo y **no es la regla utilizada en la evaluación histórica de Phase 4**, cuyo diagnóstico reportó un intervalo ante empates.

## Limitaciones de la investigación

- Entrenamiento 28.831 registros, validación 6.178 y prueba 6.179, orden cronológico.
- Modelo seleccionado por validación: RF limitado, AP validación 0,1964.
- Regresión logística: AP validación 0,1862, pero mejor AP en prueba (0,5402 frente a 0,4729).
- Las tasas de contratación cambiaron marcadamente entre los periodos.
- No se demostró un beneficio económico, generalización a otros bancos ni impacto causal.
- No se dispone de calibración formal; mostrar **puntuaciones** en lugar de probabilidades calibradas.

## Mantenimiento

El plan formal de monitoreo y mantenimiento estará incluido en el **informe final CRISP-DM**, con indicadores, umbrales justificables, responsables, reglas de revisión y procedimientos de actualización. Este repositorio solo implementa validación de entradas y pruebas de reproducibilidad de inferencia; **no implementa un sistema de monitoreo de rendimiento en producción**.

## Procedencia

Modelos y preprocesamiento exportados desde los notebooks del proyecto. Dataset público: <https://archive.ics.uci.edu/dataset/222/bank+marketing>.
