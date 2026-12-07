"""Interfaz Streamlit para demostración reproducible — CRISP-DM Phase 6."""

import io
import pandas as pd
import sklearn
import streamlit as st

from predictor import (
    MODEL_FILES, RAW_COLS, allowed_categories, load_artifacts,
    predict_scores, prioritize,
)

st.set_page_config(
    page_title="Bank Marketing | CRISP-DM",
    page_icon="📊",
    layout="wide",
)

st.title("Bank Marketing · Sistema predictivo")
st.caption("CRISP-DM Phase 6 — Deployment | Demostración técnica de priorización de contactos")
st.warning(
    "**Prototipo demostrativo, no apto para decisiones bancarias reales.** "
    "Las puntuaciones no han sido calibradas como probabilidades y no demuestran "
    "incrementos de contratación ni ahorro económico."
)

if sklearn.__version__ != "1.6.1":
    st.error(
        f"La aplicación requiere scikit-learn 1.6.1. "
        f"Versión activa: {sklearn.__version__}. "
        "Instale las dependencias de requirements.txt y reinicie la aplicación."
    )
    st.stop()

try:
    transformer, models, metadata = load_artifacts()
    categories = allowed_categories(transformer)
except Exception as exc:
    st.error("No fue posible cargar los modelos exportados. Revise los archivos de models/ y requirements.txt.")
    st.exception(exc)
    st.stop()

with st.sidebar:
    st.header("Configuración")
    selected = st.selectbox("Modelo", options=list(MODEL_FILES))
    st.caption("El Random Forest limitado fue el candidato seleccionado antes de evaluar el conjunto de prueba.")
    st.divider()
    st.metric("Atributos transformados", metadata["numero_columnas"])
    st.caption("Datos históricos: banco portugués, 2008–2010. Fuente: UCI Bank Marketing.")

single, batch, info = st.tabs(["Predicción individual", "Priorización por CSV", "Alcance y metodología"])

with single:
    st.subheader("Puntuación de un registro")
    st.caption("Introduzca únicamente información considerada disponible antes de una llamada. Las categorías conservan los nombres originales del dataset.")
    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input("Edad", min_value=17, max_value=98, value=40, step=1)
            job = st.selectbox("Ocupación (job)", categories["job"], index=categories["job"].index("admin."))
            marital = st.selectbox("Estado civil (marital)", categories["marital"], index=categories["marital"].index("married"))
            education = st.selectbox("Educación (education)", categories["education"], index=categories["education"].index("university.degree"))
        with c2:
            default = st.selectbox("Crédito en incumplimiento (default)", categories["default"], index=categories["default"].index("no"))
            housing = st.selectbox("Préstamo hipotecario (housing)", categories["housing"], index=categories["housing"].index("no"))
            loan = st.selectbox("Préstamo personal (loan)", categories["loan"], index=categories["loan"].index("no"))
            previous = st.number_input("Contactos en campañas anteriores (previous)", min_value=0, max_value=100, value=0, step=1)
        with c3:
            poutcome = st.selectbox("Resultado de campaña anterior (poutcome)", categories["poutcome"], index=categories["poutcome"].index("nonexistent"), help="Con previous=0, seleccione nonexistent; con previous>0, failure o success.")
            before = st.number_input("Contactos anteriores en la campaña actual", min_value=0, max_value=100, value=0, step=1,
                                     help="Internamente se reconstruye campaign = contactos anteriores + 1.")
            has_pdays = st.checkbox("Hay días registrados desde una campaña anterior (pdays ≠ 999)", value=False)
            pdays = st.number_input("Días registrados (pdays)", min_value=0, max_value=27, value=7, step=1, disabled=not has_pdays)
        sent = st.form_submit_button("Generar puntuación", type="primary")
    if sent:
        row = pd.DataFrame([{
            "age": age, "job": job, "marital": marital, "education": education,
            "default": default, "housing": housing, "loan": loan,
            "previous": previous, "poutcome": poutcome,
            "campaign": before + 1, "pdays": pdays if has_pdays else 999,
        }])
        try:
            scores, warnings = predict_scores(row, selected)
            st.metric("Puntuación estimada", f"{scores.iloc[0]:.4f}")
            st.info("Esta puntuación permite ordenar registros similares. No debe interpretarse como una probabilidad calibrada ni utilizarse como decisión individual de contacto.")
            with st.expander("Comparar con el otro modelo"):
                other = next(name for name in MODEL_FILES if name != selected)
                other_scores, _ = predict_scores(row, other)
                st.metric(other, f"{other_scores.iloc[0]:.4f}")
            for msg in warnings:
                st.warning(msg)
        except Exception as exc:
            st.error(str(exc))

with batch:
    st.subheader("Ordenar contactos por puntuación")
    st.caption("El CSV debe incluir los 11 atributos originales requeridos. No debe incluir información posterior a la llamada.")
    st.code(", ".join(RAW_COLS), language=None)
    example_path = "data/ejemplo_entradas.csv"
    with open(example_path, "rb") as f:
        st.download_button("Descargar CSV de ejemplo", data=f.read(), file_name="ejemplo_entradas.csv", mime="text/csv")
    csv_upload = st.file_uploader("Cargar CSV", type=["csv"])
    if csv_upload is not None:
        try:
            raw = pd.read_csv(csv_upload, sep=None, engine="python", encoding="utf-8-sig")
            if len(raw) > 10000:
                st.error("El prototipo acepta hasta 10.000 registros por archivo.")
            else:
                if "y" in raw.columns:
                    st.warning("La columna 'y' se ignorará: las respuestas conocidas nunca son entradas del modelo.")
                    raw = raw.drop(columns=["y"])
                results, warnings, count = prioritize(raw, selected)
                c1, c2 = st.columns(2)
                c1.metric("Registros cargados", len(raw))
                c2.metric("Contactos priorizados (20 %)", count)
                st.caption("Orden descendente por puntuación; los empates se resuelven por orden de aparición en el CSV. Esta regla es solo para la demostración y no modifica la evaluación histórica de Phase 4.")
                st.dataframe(results, hide_index=True, use_container_width=True)
                for msg in warnings:
                    st.warning(msg)
                csv = results.to_csv(index=False).encode("utf-8-sig")
                st.download_button("Descargar resultados ordenados", csv, "contactos_priorizados.csv", "text/csv", type="primary")
        except Exception as exc:
            st.error(str(exc))

with info:
    st.subheader("Trazabilidad y limitaciones")
    st.markdown("""
    - **Fuente:** UCI Bank Marketing, registros de campañas 2008–2010.
    - **Momento de predicción:** antes de cada llamada registrada, bajo supuestos de disponibilidad de atributos.
    - **Entrenamiento:** 28.831 registros; **validación:** 6.178; **prueba:** 6.179. Partición cronológica.
    - **Modelo seleccionado:** Random Forest, 200 árboles, `max_depth=6`, `min_samples_leaf=5`.
    - **Comparador:** regresión logística, mantenida como referencia; superó al RF limitado en la prueba final.
    - **Preprocesamiento:** 11 atributos preparados como 40 columnas. Se excluyó `duration` por fuga de información.
    - **Validación final:** RF AP=0,4729, ROC-AUC=0,6171; regresión logística AP=0,5402, ROC-AUC=0,6398.
    - **Limitaciones:** cambios temporales importantes, disponibilidad no verificada de algunas variables, sin evaluación prospectiva, sin costos reales y sin análisis de calibración de probabilidades.
    - **Seguridad:** no introducir datos personales reales ni utilizar esta aplicación para decidir contactos bancarios.
    """)
    st.caption("Para reproducir la inferencia y las comprobaciones, consulte README.md y los notebooks originales de las fases 3 y 4.")
