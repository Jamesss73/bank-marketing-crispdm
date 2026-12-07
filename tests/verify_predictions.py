"""Reproducibilidad de predicción con entradas públicas de validación."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from predictor import RAW_COLS, load_artifacts, predict_scores, prioritize, transform_inputs


def main():
    if sklearn.__version__ != '1.6.1':
        raise RuntimeError(f'Instale scikit-learn==1.6.1 (actual: {sklearn.__version__})')
    raw = pd.read_csv(ROOT / 'data' / 'ejemplo_entradas.csv').iloc[:5].copy()
    transformer, models, metadata = load_artifacts()
    X, warnings = transform_inputs(raw, transformer, metadata)
    assert X.shape == (5, 40)
    assert X.columns.tolist() == metadata['columnas_preparadas']
    assert not warnings, warnings

    expected = json.loads((ROOT / 'tests' / 'expected_validation_scores.json').read_text())
    for label, fixture_key in [
        ('Random Forest limitado (seleccionado)', 'random_forest_limitado'),
        ('Regresión logística (comparador)', 'regresion_logistica'),
    ]:
        got, _ = predict_scores(raw, label)
        np.testing.assert_allclose(got.to_numpy(), expected[fixture_key], rtol=0, atol=1e-12)
        print(f'OK: {label} — puntuaciones reproducidas.')

    ranked, warnings, count = prioritize(raw, 'Random Forest limitado (seleccionado)')
    assert count == 1  # ceil(20 % de 5 registros)
    assert ranked['priorizado_top_20'].sum() == 1
    assert ranked['puntuacion'].is_monotonic_decreasing
    print('OK: priorización y orden de puntuaciones.')
    print('Verificación terminada correctamente.')


if __name__ == '__main__':
    main()
