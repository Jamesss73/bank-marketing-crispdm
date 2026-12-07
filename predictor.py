"""Inferencia de Bank Marketing. Solo carga artefactos previamente entrenados.

Escenario: estimar una puntuación antes de cada llamada registrada; no usar como
probabilidad calibrada ni como recomendación bancaria automática.
"""

from functools import lru_cache
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "models"
CAT_COLS = ["job", "marital", "education", "default", "housing", "loan", "poutcome"]
RAW_COLS = ["age", "job", "marital", "education", "default", "housing", "loan", "previous", "poutcome", "campaign", "pdays"]
MODEL_FILES = {
    "Random Forest limitado (seleccionado)": "random_forest_limitado.joblib",
    "Regresión logística (comparador)": "regresion_logistica.joblib",
}


@lru_cache(maxsize=1)
def load_artifacts():
    metadata = json.loads((ARTIFACTS / "model_metadata.json").read_text(encoding="utf-8"))
    transformer = joblib.load(ARTIFACTS / "preprocessor.joblib")
    models = {key: joblib.load(ARTIFACTS / filename) for key, filename in MODEL_FILES.items()}
    features = list(transformer.get_feature_names_out())
    if features != metadata["columnas_preparadas"]:
        raise ValueError("Las columnas del preprocesador no coinciden con los metadatos guardados.")
    for name, model in models.items():
        if model.n_features_in_ != len(features):
            raise ValueError(f"El modelo {name} no coincide con las {len(features)} variables preparadas.")
    return transformer, models, metadata


def allowed_categories(transformer):
    encoder = transformer.named_transformers_["categoricas"]
    return {col: [str(x) for x in cats] for col, cats in zip(CAT_COLS, encoder.categories_)}


def validate_inputs(raw: pd.DataFrame, categories: dict):
    """Devuelve (datos_normalizados, avisos). Rechaza errores, sin eliminar filas."""
    missing = [c for c in RAW_COLS if c not in raw.columns]
    if missing:
        raise ValueError("Faltan columnas: " + ", ".join(missing))
    if raw.empty:
        raise ValueError("El archivo CSV no contiene registros.")

    df = raw[RAW_COLS].copy()
    warnings = []
    numeric_cols = ["age", "previous", "campaign", "pdays"]
    for col in numeric_cols:
        num = pd.to_numeric(df[col], errors="coerce")
        if num.isna().any() or not np.isfinite(num.to_numpy(dtype=float)).all():
            raise ValueError(f"La columna '{col}' contiene números vacíos o inválidos.")
        if (num % 1 != 0).any():
            raise ValueError(f"La columna '{col}' debe contener números enteros.")
        df[col] = num.astype("int64")

    invalid = ((df.age < 1) | (df.age > 120) | (df.previous < 0) |
               (df.campaign < 1) | (df.pdays < 0))
    if invalid.any():
        raise ValueError(f"Existen {invalid.sum()} filas con edades o conteos fuera de rango.")

    for col in CAT_COLS:
        # No se convierten los nulos a la categoría literal 'unknown' automáticamente.
        if df[col].isna().any():
            raise ValueError(f"La columna '{col}' contiene valores faltantes.")
        df[col] = df[col].astype(str).str.strip()
        unknown = ~df[col].isin(categories[col])
        if unknown.any():
            ex = df.loc[unknown, col].drop_duplicates().head(4).tolist()
            raise ValueError(f"Categorías fuera de las observadas en entrenamiento para '{col}': {ex}. Use las categorías originales, incluido 'unknown' cuando corresponda.")

    inconsistent = ((df.previous == 0) & (df.poutcome != "nonexistent")) | ((df.previous > 0) & (df.poutcome == "nonexistent"))
    if inconsistent.any():
        raise ValueError("'previous' y 'poutcome' son inconsistentes. Si previous=0, poutcome debe ser 'nonexistent'; si previous>0, debe ser success o failure.")

    if ((df.previous == 0) & (df.pdays != 999)).any():
        raise ValueError("Si previous=0, pdays debe ser 999.")
    if ((df.age < 17) | (df.age > 98)).any():
        warnings.append("Algunas edades están fuera del rango observado en el conjunto histórico (17–98 años).")
    if (df.previous > 7).any():
        warnings.append("Hay valores de previous fuera del máximo observado en los datos históricos (7).")
    if (df.campaign > 56).any():
        warnings.append("Hay valores de campaign fuera del máximo observado en los datos históricos (56).")
    if ((df.pdays > 27) & (df.pdays != 999)).any():
        warnings.append("Hay valores de 'pdays' distintos de 999 y superiores al máximo ordinario observado (27 días).")
    return df, warnings


def transform_inputs(raw: pd.DataFrame, transformer, metadata):
    df, warnings = validate_inputs(raw, allowed_categories(transformer))
    prepared = df.copy()
    prepared["contactos_previos_campana"] = prepared["campaign"] - 1
    prepared["pdays_registrado"] = (prepared["pdays"] != 999).astype(int)

    result = transformer.transform(prepared)
    if hasattr(result, "toarray"):
        result = result.toarray()
    if result.shape[1] != len(metadata["columnas_preparadas"]):
        raise ValueError("El preprocesamiento no produjo 40 variables.")
    X = pd.DataFrame(result, columns=metadata["columnas_preparadas"], index=df.index)
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("La transformación produjo valores inválidos.")
    return X, warnings


def predict_scores(raw: pd.DataFrame, model_name: str):
    transformer, models, metadata = load_artifacts()
    if model_name not in models:
        raise ValueError("Modelo no reconocido.")
    X, warnings = transform_inputs(raw, transformer, metadata)
    scores = models[model_name].predict_proba(X)[:, 1]
    return pd.Series(scores, index=raw.index, name="puntuacion"), warnings


def prioritize(raw: pd.DataFrame, model_name: str, fraction=0.20):
    """Orden estable; empates por orden de aparición del CSV (solo demostración)."""
    if not 0 < fraction <= 1:
        raise ValueError("La fracción debe estar entre 0 y 1.")
    scores, warnings = predict_scores(raw, model_name)
    output = raw.copy().reset_index(drop=True)
    output.insert(0, "id_fila_original", np.arange(1, len(output) + 1))
    output["puntuacion"] = scores.to_numpy()
    output = output.sort_values("puntuacion", ascending=False, kind="stable").reset_index(drop=True)
    k = int(np.ceil(len(output) * fraction))
    output.insert(1, "priorizado_top_20", (np.arange(len(output)) < k))
    if k < len(output) and output.loc[k-1, "puntuacion"] == output.loc[k, "puntuacion"]:
        warnings.append("Hay empates en el límite de priorización. Se usa el orden original del CSV para resolverlos. Esta regla de demostración no se utilizó en la evaluación de Phase 4.")
    return output, warnings, k
