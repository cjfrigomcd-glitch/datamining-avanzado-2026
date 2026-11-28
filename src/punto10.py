"""Ejercicio 10, etapas I-VII. Implementación del proyecto integrador.

Ejecutar desde la raíz: python -m src.punto10 --root .
La selección usa solamente CV de desarrollo; test se consulta después de elegir.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.metadata
import json
import platform
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.datasets import fetch_openml
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor,
                              GradientBoostingClassifier, GradientBoostingRegressor)
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             root_mean_squared_error, mean_absolute_error, r2_score,
                             ConfusionMatrixDisplay)
from sklearn.model_selection import (train_test_split, StratifiedKFold, KFold,
                                     RandomizedSearchCV)
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC, SVR

from .toolkit import evaluate_model, explain_model, plot_learning_curves

SEED = 42


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def preprocessor(X):
    """Define tratamientos por dtype; no ajusta ninguna transformación."""
    num = X.select_dtypes(include="number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    return ColumnTransformer([
        ("num", Pipeline([("imputar", SimpleImputer(strategy="median", keep_empty_features=True)),
                           ("escalar", StandardScaler())]), num),
        ("cat", Pipeline([("imputar", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
                           ("codificar", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat),
    ])


def model_spaces(task):
    """Espacios finitos explícitos; se muestrean 4 combinaciones por familia."""
    if task == "clasificacion":
        return {
            "SVM": (LinearSVC(random_state=SEED, dual="auto", max_iter=10000),
                    {"modelo__C": [.01, .1, 1., 10.], "modelo__class_weight": [None, "balanced"]}),
            "RandomForest": (RandomForestClassifier(random_state=SEED, n_jobs=1),
                    {"modelo__n_estimators": [150, 250], "modelo__max_depth": [None, 15],
                     "modelo__min_samples_leaf": [1, 3], "modelo__max_features": ["sqrt", .7]}),
            "GradientBoosting": (GradientBoostingClassifier(random_state=SEED),
                    {"modelo__n_estimators": [100, 200], "modelo__learning_rate": [.05, .1],
                     "modelo__max_depth": [2, 3], "modelo__subsample": [.8, 1.]}),
            "MLP": (MLPClassifier(random_state=SEED, early_stopping=True, max_iter=400,
                                  n_iter_no_change=20),
                    {"modelo__hidden_layer_sizes": [(32,), (64, 32)],
                     "modelo__alpha": [.0001, .01], "modelo__learning_rate_init": [.0005, .001]}),
        }
    return {
        "SVM": (TransformedTargetRegressor(regressor=SVR(kernel="rbf"), transformer=StandardScaler()),
                {"modelo__regressor__C": [1., 10., 100.],
                 "modelo__regressor__epsilon": [.05, .1],
                 "modelo__regressor__gamma": ["scale", .01]}),
        "RandomForest": (RandomForestRegressor(random_state=SEED, n_jobs=1),
                {"modelo__n_estimators": [150, 250], "modelo__max_depth": [None, 15],
                 "modelo__min_samples_leaf": [1, 3], "modelo__max_features": [.7, 1.]}),
        "GradientBoosting": (GradientBoostingRegressor(random_state=SEED),
                {"modelo__n_estimators": [100, 200], "modelo__learning_rate": [.05, .1],
                 "modelo__max_depth": [2, 3], "modelo__subsample": [.8, 1.]}),
        "MLP": (TransformedTargetRegressor(
                    regressor=MLPRegressor(random_state=SEED, early_stopping=True,
                                           max_iter=600, n_iter_no_change=30),
                    transformer=StandardScaler()),
                {"modelo__regressor__hidden_layer_sizes": [(32,), (64, 32)],
                 "modelo__regressor__alpha": [.0001, .01],
                 "modelo__regressor__learning_rate_init": [.0005, .001]}),
    }


def prepare_data(name, root):
    """Descarga según consigna; guarda snapshot original y esquema, sin entrenar."""
    kwargs = {"version": 2} if name == "adult" else {}
    identity_path = root / "data/raw" / f"{name}_identidad.json"
    if identity_path.exists():
        identity = json.loads(identity_path.read_text(encoding="utf-8"))
        bunch = fetch_openml(data_id=int(identity["id"]), as_frame=True,
                            data_home=str(root / "data/raw/openml"))
    else:
        bunch = fetch_openml("adult" if name == "adult" else "house_prices",
                             as_frame=True, data_home=str(root / "data/raw/openml"), **kwargs)
    X, y = bunch.data.copy(), bunch.target.copy()
    original = X.assign(**{y.name: y})
    raw = root / "data/raw" / f"{name}.csv.gz"
    snapshot = original.to_csv(index=False)
    if raw.exists():
        with gzip.open(raw, "rt", encoding="utf-8", newline="") as stream:
            if stream.read() != snapshot:
                raise RuntimeError(f"{raw} difiere de los datos descargados. Se preserva: use otra carpeta --root para un experimento nuevo.")
    else:
        with gzip.open(raw, "wt", encoding="utf-8", newline="") as stream:
            stream.write(snapshot)
    save_json(identity_path, {"id": bunch.details["id"], "version": bunch.details["version"]})
    # Conversión de representación, sin aprender estadísticas del conjunto completo.
    for c in X.select_dtypes(exclude="number"):
        X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
    excluded = []
    if name == "ames" and "Id" in X:
        excluded = ["Id"]
        X = X.drop(columns=excluded)  # identificador de fila, decisión de esta implementación
    task = "clasificacion" if name == "adult" else "regresion"
    if task == "clasificacion":
        assert set(y.unique()) == {"<=50K", ">50K"}
        y = y.eq(">50K").astype(int).rename("ingreso_alto")
    else:
        y = pd.to_numeric(y).rename("SalePrice")
    assert not y.isna().any()
    meta = {"dataset": name, "openml": dict(bunch.details), "rows": len(X),
            "predictors": len(X.columns), "excluded": excluded,
            "target": y.name, "task": task, "raw_sha256": hashlib.sha256(raw.read_bytes()).hexdigest(),
            "exact_duplicate_rows_X_y": int(original.duplicated().sum()),
            "duplicates_policy": "Se conservan registros; no se dispone de identificador de persona en Adult.",
            "categorical_na_policy": "Imputación modal según consigna; en Ames algunos NA pueden representar ausencia de atributo, limitación de esta base."}
    return X, y, meta


def eda(X, y, task, out):
    """Etapa I: perfiles y relaciones descriptivas, no causalidad ni selección."""
    profile = pd.DataFrame({"tipo": X.dtypes.astype(str), "faltantes": X.isna().sum(),
                            "faltantes_pct": X.isna().mean()*100,
                            "valores_distintos": X.nunique()})
    profile.to_csv(out / "perfil.csv", index_label="variable")
    X.describe().T.to_csv(out / "numericas.csv", index_label="variable")
    y.describe().to_csv(out / "objetivo_resumen.csv")
    fig, ax = plt.subplots(figsize=(6, 4))
    if task == "clasificacion":
        counts = y.value_counts().sort_index()
        pd.DataFrame({"personas": counts, "porcentaje": counts / len(y) * 100}).to_csv(out / "clases.csv")
        counts.rename(index={0: "<=50K", 1: ">50K"}).plot.bar(ax=ax, rot=0)
        ax.set(title="Adult: distribución del ingreso", ylabel="Personas")
        X[["age", "education-num", "hours-per-week"]].assign(ingreso=y).groupby("ingreso").agg(
            ["mean", "median"]).to_csv(out / "relaciones_numericas.csv")
        X[["occupation"]].assign(ingreso_alto=y).groupby("occupation", dropna=False).agg(
            personas=("ingreso_alto", "size"), proporcion=("ingreso_alto", "mean")).to_csv(out / "ocupacion.csv")
        pd.DataFrame({"porcentaje_ceros": X[["capital-gain", "capital-loss"]].eq(0).mean()*100}).to_csv(out / "ceros.csv")
    else:
        ax.hist(y, bins=35)
        ax.set(title="Ames: distribución del precio", xlabel="SalePrice", ylabel="Viviendas")
        X.select_dtypes(include="number").corrwith(y).sort_values(ascending=False).to_csv(
            out / "correlaciones_objetivo.csv", header=["correlacion_Pearson"])
        fig2, axes = plt.subplots(1, 3, figsize=(12, 3.5))
        for col, axis in zip(["OverallQual", "GrLivArea", "YearBuilt"], axes):
            axis.scatter(X[col], y, alpha=.4, s=8)
            axis.set(xlabel=col, ylabel="SalePrice")
        fig2.tight_layout(); fig2.savefig(out / "relaciones_ames.png", dpi=140); plt.close(fig2)
    fig.tight_layout(); fig.savefig(out / "objetivo.png", dpi=140); plt.close(fig)


def test_metrics(model, X, y, task):
    pred = model.predict(X)
    if task == "clasificacion":
        score = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(X)
        return {"accuracy": accuracy_score(y, pred), "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, score)}
    return {"rmse": root_mean_squared_error(y, pred), "mae": mean_absolute_error(y, pred), "r2": r2_score(y, pred)}


def run_dataset(name, root, jobs):
    out = root / "reports" / name
    out.mkdir(parents=True, exist_ok=True)
    models_dir = root / "data/processed/models" / name
    models_dir.mkdir(parents=True, exist_ok=True)
    X, y, meta = prepare_data(name, root)
    task = meta["task"]
    # Partición reproducible reservada para evaluación final; EDA previa vio datos completos.
    dev_idx, test_idx = train_test_split(np.arange(len(X)), test_size=.2, random_state=SEED,
                                        stratify=y if task == "clasificacion" else None)
    Xdev, Xtest, ydev, ytest = X.iloc[dev_idx], X.iloc[test_idx], y.iloc[dev_idx], y.iloc[test_idx]
    hashes = pd.util.hash_pandas_object(X, index=False)
    overlap = len(set(hashes.iloc[dev_idx]) & set(hashes.iloc[test_idx]))
    splitter = (StratifiedKFold if task == "clasificacion" else KFold)(
        n_splits=3, shuffle=True, random_state=SEED)
    score = "roc_auc" if task == "clasificacion" else "neg_root_mean_squared_error"
    spaces = model_spaces(task)
    # No reutilizar resultados por mera existencia: el manifiesto liga datos,
    # código, partición, espacios y entorno. Las corridas previas se preservan.
    signature = {
        "raw_sha256": meta["raw_sha256"], "openml_id": meta["openml"]["id"],
        "seed": SEED, "search_folds": 3, "validation_folds": 5, "n_iter": 4,
        "dev_indices": hashlib.sha256(dev_idx.tobytes()).hexdigest(),
        "test_indices": hashlib.sha256(test_idx.tobytes()).hexdigest(),
        "source_hashes": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in [Path(__file__), Path(__file__).with_name("toolkit.py")]},
        "packages": {p: importlib.metadata.version(p) for p in ["numpy", "pandas", "scipy", "scikit-learn", "joblib"]},
        "python": platform.python_version(),
    }
    fingerprint = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    manifest = out / "manifiesto_ejecucion.json"
    if manifest.exists():
        previous = json.loads(manifest.read_text(encoding="utf-8"))
        if previous["fingerprint"] != fingerprint:
            raise RuntimeError("Datos, código o entorno distintos a la corrida guardada. No se sobrescribe: use --root con otra carpeta.")
    elif list(out.glob("*_ajuste.json")) or list(models_dir.glob("*.joblib")):
        raise RuntimeError("Hay resultados previos sin manifiesto compatible. Se conservan; consulte el notebook o use una carpeta nueva.")
    else:
        save_json(manifest, {"fingerprint": fingerprint, "detalle": signature})
    complete_files = [out / "completado.json", out / "comparacion.csv",
                      out / "importancia.csv", out / "curvas.csv"]
    complete_files += [models_dir / f"{family}.joblib" for family in spaces]
    if all(p.exists() for p in complete_files):
        print(f"{name}: resultados completos con huella compatible; no se repite entrenamiento.", flush=True)
        return
    np.savez(root / "data/processed" / f"{name}_split.npz", desarrollo=dev_idx, prueba=test_idx)
    save_json(out / "datos.json", meta)
    eda(X, y, task, out)
    save_json(out / "particion.json", {"seed": SEED, "desarrollo": len(dev_idx), "prueba": len(test_idx),
                                      "patrones_X_distintos_compartidos": overlap,
                                      "nota": "EDA descriptiva sobre todos los datos; test excluido de ajuste y selección. No se garantiza independencia por individuo en Adult."})
    save_json(out / "espacios_busqueda.json", {name: {"estimador": repr(est), "parametros": grid}
                                               for name, (est, grid) in spaces.items()})
    rows, fitted = [], {}
    for family, (est, grid) in spaces.items():
        print(f"{name}: optimizando {family}", flush=True)
        save_json(root / "reports/estado.json", {"dataset": name, "etapa": "II-V", "modelo": family})
        checkpoint = models_dir / f"{family}.joblib"
        details_path = out / f"{family}_ajuste.json"
        if checkpoint.exists() and details_path.exists() and (out / f"{family}_cv.csv").exists():
            model = joblib.load(checkpoint)
            info = json.loads(details_path.read_text())
            cv_table = pd.read_csv(out / f"{family}_cv.csv", index_col=0)
        else:
            started = time.monotonic()
            pipe = Pipeline([("preproceso", preprocessor(Xdev)), ("modelo", est)])
            search = RandomizedSearchCV(pipe, grid, n_iter=4, scoring=score, cv=splitter,
                                        n_jobs=jobs, pre_dispatch=jobs, random_state=SEED,
                                        error_score="raise", refit=True, return_train_score=True)
            search.fit(Xdev, ydev)
            model = search.best_estimator_
            pd.DataFrame(search.cv_results_).to_csv(out / f"{family}_busqueda.csv", index=False)
            # CV descriptiva con parámetros elegidos: no es nested CV ni evaluación independiente.
            cv_table = evaluate_model(clone(model), Xdev, ydev, k=5, task=task,
                                      n_jobs=jobs, return_train_score=True)
            cv_table.to_csv(out / f"{family}_cv.csv")
            info = {"parametros": search.best_params_, "score_seleccion_cv3": search.best_score_,
                    "scoring": score, "segundos_busqueda_y_cv5": time.monotonic()-started,
                    "cv5_limite": "Parámetros seleccionados en el mismo desarrollo; posible optimismo. Prueba separada para evaluación final."}
            save_json(details_path, info)
            joblib.dump(model, checkpoint)
        fitted[family] = model
        row = {"modelo": family, "score_seleccion_cv3": info["score_seleccion_cv3"],
               "segundos": info["segundos_busqueda_y_cv5"]}
        for metric, values in cv_table.iterrows():
            for field, value in values.items():
                row[f"cv5_{metric}_{field}"] = value
        rows.append(row)
    best = max(rows, key=lambda row: row["score_seleccion_cv3"])["modelo"]
    # Congelamos la elección ANTES de calcular métricas de prueba de cualquier familia.
    save_json(out / "seleccion.json", {"modelo": best, "criterio": score,
                                       "regla": "Máximo score medio de búsqueda CV3 en desarrollo; test no participa."})
    for row in rows:
        row.update({"test_"+k: v for k, v in test_metrics(fitted[row["modelo"]], Xtest, ytest, task).items()})
        pd.DataFrame({"fila_original": test_idx, "observado": ytest.to_numpy(),
                      "predicho": fitted[row["modelo"]].predict(Xtest)}).to_csv(
                          out / f"{row['modelo']}_predicciones.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "comparacion.csv", index=False)
    dummy = DummyClassifier(strategy="prior") if task == "clasificacion" else DummyRegressor(strategy="mean")
    dummy.fit(np.zeros((len(ydev), 1)), ydev)
    save_json(out / "baseline.json", test_metrics(dummy, np.zeros((len(ytest), 1)), ytest, task))
    print(f"{name}: seleccionado {best}; interpretación", flush=True)
    save_json(root / "reports/estado.json", {"dataset": name, "etapa": "VI", "modelo": best})
    ax = explain_model(fitted[best], Xtest, ytest, scoring=score, n_jobs=jobs)
    ax.importance_table.to_csv(out / "importancia.csv", index=False)
    ax.figure.savefig(out / "importancia.png", dpi=140); plt.close(ax.figure)
    ax = plot_learning_curves(clone(fitted[best]), Xdev, ydev, scoring=score, n_jobs=jobs)
    ax.learning_table.to_csv(out / "curvas.csv", index=False)
    ax.figure.savefig(out / "curvas.png", dpi=140); plt.close(ax.figure)
    if task == "clasificacion":
        ConfusionMatrixDisplay.from_estimator(fitted[best], Xtest, ytest, display_labels=["<=50K", ">50K"])
        plt.tight_layout(); plt.savefig(out / "confusion.png", dpi=140); plt.close()
    else:
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.scatter(ytest, fitted[best].predict(Xtest), alpha=.5, s=12)
        lo, hi = float(ytest.min()), float(ytest.max())
        ax.plot([lo, hi], [lo, hi], "k--")
        from matplotlib.ticker import FuncFormatter
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, pos: f"{value/1000:.0f}"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, pos: f"{value/1000:.0f}"))
        ax.set(xlabel="Precio observado (miles)", ylabel="Precio predicho (miles)", title=f"Ames: {best}, prueba")
        fig.tight_layout(); fig.savefig(out / "predicciones.png", dpi=140); plt.close(fig)
    save_json(out / "completado.json", {"estado": "completo", "seleccion": best})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--dataset", choices=["adult", "ames", "ambos"], default="ambos")
    args = parser.parse_args()
    root = args.root.resolve()
    for path in ["data/raw", "data/processed", "reports"]:
        (root/path).mkdir(parents=True, exist_ok=True)
    if not (root / "reports/entorno.json").exists():
        save_json(root / "reports/entorno.json", {"python": platform.python_version(), "seed": SEED,
            "packages": {p: importlib.metadata.version(p) for p in ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "joblib"]}})
    for dataset in (["adult", "ames"] if args.dataset == "ambos" else [args.dataset]):
        run_dataset(dataset, root, args.jobs)
    save_json(root / "reports/estado.json", {"etapa": "ejecucion_completa", "pendiente": "revisión y reporte"})


if __name__ == "__main__":
    main()
