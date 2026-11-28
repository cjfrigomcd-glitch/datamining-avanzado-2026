"""Pruebas pequeñas de integración; no sustituyen las corridas Adult/Ames."""
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.datasets import make_regression, make_classification
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from .punto10 import preprocessor, model_spaces
from .toolkit import evaluate_model, explain_model, plot_learning_curves


def main():
    import matplotlib.pyplot as plt
    for task, generator, estimator in [
        ("clasificacion", make_classification, RandomForestClassifier(n_estimators=8, random_state=42)),
        ("regresion", make_regression, RandomForestRegressor(n_estimators=8, random_state=42)),
    ]:
        a, y = generator(n_samples=90, n_features=5, random_state=42)
        X = pd.DataFrame(a, columns=list("abcde"))
        X["grupo"] = np.where(np.arange(90)%2, "A", "B")
        X.loc[::7, "a"] = np.nan
        X.loc[::11, "grupo"] = np.nan
        pipe = Pipeline([("preproceso", preprocessor(X)), ("modelo", estimator)])
        result = evaluate_model(pipe, X, y, k=3, task=task, n_jobs=1, return_train_score=True)
        assert np.isfinite(result.to_numpy()).all() and result.shape == (3, 4)
        if task == "regresion":
            errors = []
            for tr, va in KFold(3, shuffle=True, random_state=42).split(X):
                model = clone(pipe).fit(X.iloc[tr], y[tr])
                errors.append(root_mean_squared_error(y[va], model.predict(X.iloc[va])))
            np.testing.assert_allclose(result.loc["rmse", "media"], np.mean(errors))
            np.testing.assert_allclose(result.loc["rmse", "desvio"], np.std(errors, ddof=1))
        pipe.fit(X.iloc[:70], y[:70])
        # Categoría nueva en validación y extremos no deben alterar la imputación aprendida.
        med = pipe.named_steps["preproceso"].named_transformers_["num"].named_steps["imputar"].statistics_.copy()
        test = X.iloc[70:].copy(); test["grupo"] = "DESCONOCIDA"; test["b"] = 1e9
        assert np.isfinite(pipe.predict(test)).all()
        np.testing.assert_array_equal(med, pipe.named_steps["preproceso"].named_transformers_["num"].named_steps["imputar"].statistics_)
        ax = explain_model(pipe, X.iloc[70:], y[70:], n_repeats=2)
        assert set(ax.importance_table.variable) == set(X.columns)
        plt.close(ax.figure)
        ax = plot_learning_curves(pipe, X, y, cv=3, train_sizes=(.5, 1.))
        assert ax.learning_table.shape[0] == 2
        plt.close(ax.figure)
        # Todos los nombres de hiperparámetros se resuelven en el Pipeline real.
        for family, (est, grid) in model_spaces(task).items():
            candidate = Pipeline([("preproceso", preprocessor(X)), ("modelo", est)])
            candidate.set_params(**{k: v[0] for k, v in grid.items()})
        print(task, 'OK', flush=True)
    print('Verificación de integración aprobada')


if __name__ == '__main__':
    main()
