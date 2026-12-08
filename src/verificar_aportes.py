"""Comprueba compatibilidad con P1 y con la corrida P10; solo datos pequeños."""
import ast
import json
import runpy
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.base import is_regressor
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import KFold, StratifiedKFold, learning_curve
from .toolkit import plot_learning_curves, explore_2d

ROOT = Path(__file__).resolve().parents[1]


def main():
    """Compara tablas numéricas y verifica etiquetas y tamaños inválidos de explore_2d."""
    nb = json.loads((ROOT / 'EJ 1/01_redes.ipynb').read_text(encoding='utf-8'))
    source = ''.join(nb['cells'][4]['source'])
    tree = ast.parse(source)
    assert len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef)
    scope = dict(np=np, pd=pd, plt=plt, is_regressor=is_regressor,
                 KFold=KFold, StratifiedKFold=StratifiedKFold,
                 learning_curve=learning_curve, SEMILLA=42)
    exec(compile(tree, 'aporte_p1', 'exec'), scope)
    old_p10 = runpy.run_path(str(ROOT / 'reports/codigo_ejecutado/toolkit.py'))
    for generator, estimator in [
        (make_classification, RandomForestClassifier(n_estimators=5, random_state=42)),
        (make_regression, RandomForestRegressor(n_estimators=5, random_state=42)),
    ]:
        X, y = generator(n_samples=90, n_features=5, random_state=42)
        original = scope['plot_learning_curves'](estimator, X, y)
        integrated = plot_learning_curves(estimator, X, y, formato='p1')
        pd.testing.assert_frame_equal(original.curvas, integrated.curvas)
        historical = old_p10['plot_learning_curves'](estimator, X, y)
        current = plot_learning_curves(estimator, X, y)
        pd.testing.assert_frame_equal(historical.learning_table, current.learning_table)
        plt.close('all')
    X = np.random.default_rng(42).normal(size=(30, 4))
    plain = explore_2d(X)
    labeled = explore_2d(X, labels=['A', 'B'] * 15)
    for key in plain.projections:
        np.testing.assert_array_equal(plain.projections[key], labeled.projections[key])
    assert len(plain.axes) == 3 and plain.pca_variance.shape == (2,)
    for kwargs in [dict(X=X, labels=[1]), dict(X=X, perplexity=30),
                   dict(X=[[1, np.nan], [2, 3], [4, 5]])]:
        try:
            explore_2d(**kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError('Entrada inválida aceptada')
    plt.close('all')
    print('Compatibilidad P1/P10 y explore_2d: OK')


if __name__ == '__main__':
    main()
