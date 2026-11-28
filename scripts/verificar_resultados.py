"""Audita predicciones guardadas sin volver a entrenar los modelos."""
from pathlib import Path
import json
import hashlib
import sys
import numpy as np
import pandas as pd
import joblib
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.punto10 import test_metrics

checks = []
for dataset in ['adult', 'ames']:
    out = ROOT/'reports'/dataset
    meta = json.loads((out/'datos.json').read_text())
    raw = ROOT/'data/raw'/f'{dataset}.csv.gz'
    assert hashlib.sha256(raw.read_bytes()).hexdigest() == meta['raw_sha256']
    frame = pd.read_csv(raw)
    if dataset == 'adult':
        y = frame.pop('class').eq('>50K').astype(int)
        task = 'clasificacion'
    else:
        y = frame.pop('SalePrice')
        frame = frame.drop(columns=['Id'])
        task = 'regresion'
    split = np.load(ROOT/'data/processed'/f'{dataset}_split.npz')
    train, test = split['desarrollo'], split['prueba']
    assert not set(train) & set(test)
    assert set(train) | set(test) == set(range(len(frame)))
    table = pd.read_csv(out/'comparacion.csv').set_index('modelo')
    assert table.shape[0] == 4 and np.isfinite(table.to_numpy()).all()
    selected = json.loads((out/'seleccion.json').read_text())['modelo']
    assert selected == table.score_seleccion_cv3.idxmax()
    for family, row in table.iterrows():
        model = joblib.load(ROOT/'data/processed/models'/dataset/f'{family}.joblib')
        saved = pd.read_csv(out/f'{family}_predicciones.csv')
        np.testing.assert_array_equal(saved.fila_original.to_numpy(), test)
        np.testing.assert_allclose(saved.observado.to_numpy(), y.iloc[test].to_numpy())
        pred = model.predict(frame.iloc[test])
        np.testing.assert_allclose(saved.predicho.to_numpy(), pred, rtol=1e-9, atol=1e-7)
        for metric, value in test_metrics(model, frame.iloc[test], y.iloc[test], task).items():
            np.testing.assert_allclose(row['test_'+metric], value, rtol=1e-10)
        cv = pd.read_csv(out/f'{family}_cv.csv', index_col=0)
        for metric, scores in cv.iterrows():
            for field, value in scores.items():
                np.testing.assert_allclose(row[f'cv5_{metric}_{field}'], value)
    checks.append({'dataset':dataset,'modelos':4,'estado':'aprobado',
                   'controles':['hash raw','particiones disjuntas y completas','predicciones reproducidas desde modelos',
                                'metricas recalculadas','CV tabla consistente','seleccion por CV3']})
result={'revision':'Comprobación de resultados y revisión del código', 'checks':checks,
        'no_reentrenamiento':True}
(ROOT/'reports/verificacion_resultados.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False))
