"""
toolkit.py — Caja de herramientas del grupo
Examen Data Mining Avanzado 2026 — Universidad Austral

Acá viven TODAS las funciones reutilizables del examen. Cada integrante agrega
la suya en su sección. Los notebooks las usan con, por ejemplo:

    from src.toolkit import evaluate_model

Reglas del grupo (acordadas en la primera reunión):
- Cada función empieza con un comentario (docstring) que dice qué recibe y qué devuelve.
- Semilla por defecto: random_state=42.
- Nadie cambia lo que una función recibe o devuelve sin avisar al grupo.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import is_classifier, is_regressor
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate
 # ejericio 6
from sklearn.metrics import silhouette_score 


# ═════════════════════════════════════════════════════════════════════════════
# EJERCICIO 4 — evaluate_model
# Autora: Yuri Vielma
# La usan: Ejercicio 7 (Yuri Vielma), Ejercicio 8 (Alexandra Cremydas),
#          Ejercicio 10 (Julian Frigo)
# ═════════════════════════════════════════════════════════════════════════════

# Métricas de cada tipo de problema: nombre en la tabla → nombre que entiende scikit-learn.
# Los errores (rmse, mae) scikit-learn los devuelve en NEGATIVO ("neg_..."), porque
# quiere que en todas las métricas "más alto = mejor". Más abajo les damos vuelta el signo.
_METRICAS = {
    "clasificacion": {
        "accuracy": "accuracy",
        "f1": "f1",
        "roc_auc": "roc_auc",
    },
    "regresion": {
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
        "r2": "r2",
    },
}


def evaluate_model(model, X, y, k=5, task="clasificacion", random_state=42, n_jobs=-1,
                   return_train_score=False):
    """
    Evalúa un modelo con validación cruzada k-fold y resume cada métrica
    con su media y su desvío entre los k folds.

    Recibe:
        model: un modelo de scikit-learn SIN entrenar, o un Pipeline
               (preparación de datos + modelo). Con un Pipeline, la preparación
               se ajusta solo con la parte de entrenamiento de cada fold
               (así se evita el data leakage).
        X: tabla con las variables (DataFrame o array).
        y: la respuesta que se quiere predecir.
           - En clasificación tiene que ser binaria con valores 0 y 1,
             donde 1 = la clase positiva (la que se quiere detectar).
        k: en cuántas partes se cortan los datos (por defecto 5, mínimo 2).
        task: "clasificacion" o "regresion". Define qué métricas se calculan
              y cómo se cortan los datos. Da igual mayúsculas, tildes o espacios
              ("Clasificación" también sirve).
        random_state: semilla para mezclar las filas antes de cortarlas (por defecto 42).
        n_jobs: cuántos núcleos usar (-1 = todos; acelera el Ejercicio 8).
        return_train_score: si es True, agrega la media y el desvío en
              entrenamiento, para comparar con validación y detectar sobreajuste.

    Devuelve:
        Una tabla (DataFrame) con una fila por métrica y las columnas
        "media" y "desvio" (de validación):
            - Clasificación: accuracy, f1, roc_auc.
            - Regresión: rmse, mae, r2 (rmse y mae ya en positivo).
        Con return_train_score=True, además "media_train" y "desvio_train".

    Ejemplo:
        tabla = evaluate_model(modelo, X, y, k=5)
        tabla.loc["accuracy", "media"]   # un solo número (lo usa el Ejercicio 8)

    Notas:
        - Clasificación: StratifiedKFold (cada fold mantiene la proporción de clases).
          Regresión: KFold. En los dos casos, con shuffle=True y la semilla dada.
        - El desvío es el muestral (divide por k - 1), el que calcula pandas.
        - Si el modelo no coincide con task (por ejemplo, un modelo de regresión
          con task="clasificacion"), se frena con un mensaje que dice qué corregir.
    """
    # ─── 1. Revisar lo que recibimos (fallar rápido, con mensajes claros) ───
    # Aceptamos task escrito de distintas formas: "Clasificación", " regresion ", "REGRESIÓN"…
    # strip() saca espacios de los costados, lower() pasa a minúsculas y replace() saca la tilde.
    task = str(task).strip().lower().replace("ó", "o")
    if task not in _METRICAS:
        raise ValueError(f"task tiene que ser 'clasificacion' o 'regresion'; se recibió {task!r}.")
    # ¿El modelo es del mismo tipo que el task? Si no coinciden, los números saldrían sin sentido.
    # is_regressor / is_classifier le preguntan al modelo de qué tipo es (con un Pipeline, miran el último paso).
    if task == "clasificacion" and is_regressor(model):
        raise ValueError("El modelo es de regresión, pero task='clasificacion' (el valor por defecto). "
                         "Agregá task='regresion' a la llamada.")
    if task == "regresion" and is_classifier(model):
        raise ValueError("El modelo es de clasificación, pero task='regresion'. "
                         "Poné task='clasificacion' (o sacá task de la llamada).")
    if not isinstance(k, (int, np.integer)) or k < 2:
        raise ValueError(f"k tiene que ser un número entero mayor o igual a 2; se recibió {k!r}.")
    if len(X) != len(y):
        raise ValueError(f"X tiene {len(X)} filas pero y tiene {len(y)}; tienen que coincidir.")
    if len(y) < k:
        raise ValueError(f"Hay {len(y)} filas: no alcanzan para cortarlas en k={k} partes.")
    if task == "clasificacion":
        valores_y = sorted(pd.unique(np.asarray(y)).tolist())
        if valores_y != [0, 1]:
            raise ValueError(
                "En clasificación, y tiene que tener exactamente los valores 0 y 1 "
                f"(1 = clase positiva); se encontró {valores_y}. "
                "Convertí la respuesta a 0/1 antes de llamar a la función."
            )

    # ─── 2. Elegir cómo cortar los datos ───
    # shuffle=True mezcla las filas antes de cortar, por si el dataset viene ordenado
    # (por ejemplo, todos los casos de una clase primero).
    if task == "clasificacion":
        cortador = StratifiedKFold(n_splits=k, shuffle=True, random_state=random_state)
    else:
        cortador = KFold(n_splits=k, shuffle=True, random_state=random_state)

    # ─── 3. Validación cruzada ───
    # cross_validate entrena una copia limpia del modelo en cada fold y mide
    # todas las métricas de una vez. error_score="raise": si algo falla, que avise.
    metricas = _METRICAS[task]
    resultados = cross_validate(
        model, X, y,
        cv=cortador,
        scoring=metricas,
        n_jobs=n_jobs,
        return_train_score=return_train_score,
        error_score="raise",
    )

    # ─── 4. Armar la tabla: media y desvío de cada métrica ───
    filas = {}
    for nombre, codigo_sklearn in metricas.items():
        signo = -1 if codigo_sklearn.startswith("neg_") else 1   # damos vuelta los errores
        valid = signo * pd.Series(resultados[f"test_{nombre}"])
        fila = {"media": valid.mean(), "desvio": valid.std()}    # std de pandas: divide por k - 1
        if return_train_score:
            train = signo * pd.Series(resultados[f"train_{nombre}"])
            fila.update({"media_train": train.mean(), "desvio_train": train.std()})
        filas[nombre] = fila

    tabla = pd.DataFrame.from_dict(filas, orient="index")
    tabla.index.name = "metrica"
    return tabla


# EJERCICIO 7: 
def explain_model(model, X_test, y_test, *, scoring=None, n_repeats=5,
                  random_state=42, n_jobs=1, top_n=20):
    """Recibe un modelo ajustado y datos; devuelve un gráfico de permutación.

    Permuta columnas originales: si model es un Pipeline, evalúa el flujo completo.
    La tabla completa queda disponible como ax.importance_table para guardarla.
    El scoring por defecto es AUC en clasificación binaria y RMSE negativo
    en regresión. Una importancia positiva indica pérdida al permutar.
    """
    import matplotlib.pyplot as plt
    from sklearn.inspection import permutation_importance

    if scoring is None:
        scoring = "roc_auc" if is_classifier(model) else "neg_root_mean_squared_error"
    result = permutation_importance(
        model, X_test, y_test, scoring=scoring, n_repeats=n_repeats,
        random_state=random_state, n_jobs=n_jobs,
    )
    names = list(X_test.columns) if hasattr(X_test, "columns") else [
        f"x{i}" for i in range(np.asarray(X_test).shape[1])
    ]
    table = pd.DataFrame({"variable": names, "importancia": result.importances_mean,
                          "desvio": result.importances_std}).sort_values(
                              "importancia", ascending=False)
    visible = table.head(top_n).iloc[::-1]
    _, ax = plt.subplots(figsize=(8, max(4, len(visible) * .28)))
    ax.barh(visible["variable"], visible["importancia"], xerr=visible["desvio"])
    ax.axvline(0, color="black", linewidth=.7)
    ax.set(xlabel=f"Pérdida de score al permutar ({scoring})",
           title="Importancia por permutación de variables originales")
    ax.figure.tight_layout()
    ax.importance_table = table
    return ax


def plot_learning_curves(model, X, y, cv=3, *, scoring=None,
                         train_sizes=None, random_state=42,
                         n_jobs=1, formato="integrador"):
    """Recibe estimador sin ajustar/datos y devuelve gráfico train/validación.

    Clona y reajusta el Pipeline en cada tamaño/fold. La tabla se adjunta como
    ax.learning_table. Los errores negativos de sklearn se muestran positivos.
    Estas curvas no vuelven a optimizar los hiperparámetros en cada tamaño.
    Integra el aporte EJ 1/01_redes.ipynb (commit a772e06, subido por Juan Pressacco).
    formato='p1' conserva accuracy, cinco tamaños 0.3..1, desvío ddof=0
    y devuelve Figure con fig.curvas (filas/train/valid), como la mini-práctica.
    El formato por defecto conserva AUC, cuatro tamaños y ddof=1 del punto 10.
    scoring y train_sizes explícitos prevalecen. No cambia resultados guardados.
    """
    import matplotlib.pyplot as plt
    from sklearn.model_selection import learning_curve

    if formato not in {"integrador", "p1"}:
        raise ValueError("formato debe ser 'integrador' o 'p1'")
    classification = is_classifier(model)
    if scoring is None:
        scoring = ("accuracy" if formato == "p1" else "roc_auc") if classification else "neg_root_mean_squared_error"
    if train_sizes is None:
        train_sizes = np.linspace(.3, 1., 5) if formato == "p1" else (.25, .5, .75, 1.)
    ddof = 0 if formato == "p1" else 1
    splitter = (StratifiedKFold if classification else KFold)(
        n_splits=cv, shuffle=True, random_state=random_state)
    sizes, train, valid = learning_curve(
        model, X, y, cv=splitter, scoring=scoring,
        train_sizes=np.asarray(train_sizes), shuffle=True,
        random_state=random_state, n_jobs=n_jobs, error_score="raise",
    )
    sign = -1 if scoring.startswith("neg_") else 1
    train, valid = sign * train, sign * valid
    table = pd.DataFrame({"n_train": sizes, "train_media": train.mean(axis=1),
                          "train_desvio": train.std(axis=1, ddof=ddof),
                          "valid_media": valid.mean(axis=1),
                          "valid_desvio": valid.std(axis=1, ddof=ddof)})
    _, ax = plt.subplots(figsize=(7, 4))
    for prefix, label in [("train", "Entrenamiento"), ("valid", "Validación")]:
        ax.errorbar(sizes, table[prefix + "_media"],
                    yerr=table[prefix + "_desvio"], label=label, marker="o")
    ax.set(xlabel="Filas de entrenamiento por fold", ylabel=scoring.removeprefix("neg_"),
           title="Curvas de aprendizaje (media y desvío entre folds)")
    ax.legend()
    ax.figure.tight_layout()
    ax.learning_table = table
    ax.figure.curvas = table[["n_train", "train_media", "valid_media"]].rename(
        columns={"n_train": "filas", "train_media": "train", "valid_media": "valid"})
    if formato == "p1":
        return ax.figure
    return ax


def explore_2d(X, labels=None, *, random_state=42, perplexity=None):
    """Recibe matriz numérica finita y etiquetas opcionales; devuelve Figure.

    Encapsula los pasos del aporte EJ 5/05_dimension.ipynb (subido por Juan Pressacco,
    commit a772e06): StandardScaler, PCA, Kernel PCA RBF y t-SNE.
    fig.projections contiene las tres matrices; fig.pca_variance la proporción
    de varianza explicada por PC1/PC2; fig.perplexity el valor utilizado.
    Es exploración sobre X completo, no una transformación para validar modelos.
    Las etiquetas solo colorean; no intervienen en el ajuste. No imputa faltantes.
    """
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA, KernelPCA
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler

    values = np.asarray(X, dtype=float)
    if values.ndim != 2 or min(values.shape) < 2 or len(values) < 3:
        raise ValueError("X requiere al menos 3 filas y 2 columnas numéricas")
    if not np.isfinite(values).all():
        raise ValueError("X no puede contener faltantes ni valores infinitos")
    if labels is not None and len(labels) != len(values):
        raise ValueError("labels debe tener una etiqueta por fila")
    if perplexity is None:
        perplexity = min(30., max(1., (len(values) - 1) / 3))
    if not 0 < perplexity < len(values):
        raise ValueError("perplexity debe ser positiva y menor que el número de filas")
    scaled = StandardScaler().fit_transform(values)
    pca = PCA(n_components=2, random_state=random_state)
    projections = {
        "PCA": pca.fit_transform(scaled),
        "Kernel PCA (RBF)": KernelPCA(n_components=2, kernel="rbf", random_state=random_state).fit_transform(scaled),
        "t-SNE": TSNE(n_components=2, perplexity=perplexity, init="pca",
                      learning_rate="auto", random_state=random_state).fit_transform(scaled),
    }
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2))
    codes = None if labels is None else pd.factorize(np.asarray(labels))[0]
    for ax, (name, xy) in zip(axes, projections.items()):
        color = {} if codes is None else {"c": codes, "cmap": "tab10"}
        ax.scatter(xy[:, 0], xy[:, 1], s=8, alpha=.85, **color)
        ax.set(title=name, xticks=[], yticks=[])
    fig.tight_layout()
    fig.projections = projections
    fig.pca_variance = pca.explained_variance_ratio_
    fig.perplexity = perplexity
    return fig


# =====================================================================
# EJERCICIO 6 - profile_clusters
# Autora: Alexandra Cremydas
# =====================================================================

def profile_clusters(X, labels, X_metric=None):
    """Resume cada grupo con los datos originales (sin escalar).

    Entradas:
        X: tabla original con gastos reales (sin escalar).
        labels: grupo asignado a cada cliente.
        X_metric: datos escalados (ej. X_scaled) para la silueta; si se omite,
            usa las columnas numéricas de X.

    Salida:
        (tabla_resumen, desvios_pct, silhouette_global): clientes y promedios
        por grupo, % de desvío frente al total y silueta general.
    """


    # Normaliza índices para alinear filas de X y labels sin desfasajes
    X_df = pd.DataFrame(X).reset_index(drop=True)
    labels_s = pd.Series(labels).reset_index(drop=True)

    # (a) Promedio por variable en cada cluster (en unidades originales)
    medias_grupo = X_df.groupby(labels_s).mean(numeric_only=True)
    # Cuenta cuántos clientes cae en cada cluster
    conteos = labels_s.value_counts().rename("n_clientes")
    # Une cantidad de clientes y promedios en una sola tabla
    tabla_resumen = pd.concat([conteos, medias_grupo], axis=1)
    tabla_resumen.index.name = "cluster"

    # (b) Promedio general de todo el dataset para calcular desvíos relativos
    media_global = X_df.mean(numeric_only=True)
    # Calcula ((media_grupo - media_global) / media_global) * 100
    desvios_pct = ((medias_grupo.subtract(media_global, axis=1)).div(media_global, axis=1)) * 100

    # (c) Coeficiente de silueta global
    if X_metric is None:
        base_sil = X_df.select_dtypes(include=[np.number])
    else:
        base_sil = X_metric
    silhouette_global = float(silhouette_score(base_sil, labels_s))

    return tabla_resumen, desvios_pct, silhouette_global
