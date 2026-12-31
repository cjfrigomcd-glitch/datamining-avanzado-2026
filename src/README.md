# `src/` — Caja de herramientas del grupo

Funciones reutilizables del examen. Viven todas en `toolkit.py` y se importan desde cualquier notebook:

```python
from src.toolkit import evaluate_model, explain_model
```

| Función | Ejercicio | Autor/a | Estado |
|---|---|---|---|
| `evaluate_model` | 4 | Yuri Vielma | ✅ Lista |
| `explain_model` | 7 | Julian Frigo | ✅ Lista |
| `plot_learning_curves` | 1 | Juan Pressacco | ✅ Lista |
| `explore_2d` | 5 | Juan Pressacco | ✅ Lista |
| `profile_clusters` | 6 | Alexandra Cremydas | ✅ Lista |
| [Algoritmo genético binario](../notebooks/08_AG.ipynb) | 8 | Alexandra Cremydas | Implementado en el notebook |

**Reglas del grupo**
- Cada función tiene un docstring que dice qué recibe y qué devuelve. Se ve con `help(nombre_de_la_funcion)`.
- Semilla por defecto: `random_state=42`.
- Nadie cambia lo que una función recibe o devuelve sin avisar al grupo, porque otros ejercicios dependen de eso.

---

## `evaluate_model`

Evalúa un modelo con **validación cruzada k-fold** y devuelve la **media y el desvío** de cada métrica entre los k folds. Es la forma común de evaluar en los Ejercicios 4, 7, 8 y 10.

### Cómo usarla

```python
from src.toolkit import evaluate_model

tabla = evaluate_model(modelo, X, y)                      # clasificación (por defecto)
tabla = evaluate_model(modelo, X, y, task="regresion")    # regresión
```

**Lo importante:**
- Devuelve una tabla con una fila por métrica y las columnas `media` y `desvio`.
  - Clasificación: accuracy, F1 y AUC.
  - Regresión: RMSE, MAE y R² (RMSE y MAE en positivo).
- **Se usa para Clasificación y Regresión.** Clasifica por defecto, para regresión hay que agregar `task="regresion"`. Si se olvidan, la función avisa con un mensaje de error.
- En clasificación, `y` (la columna de las clases en el DS) tiene que ser 0/1 (1 = la clase que se quiere detectar).
- Por defecto usa `k=5` y `random_state=42`. Si necesitan que corra más rápido (por ejemplo, el genético del Ej. 8), pueden poner `k=3`.
- Acepta un `Pipeline`. El escalado y la selección de variables van **adentro**, así no hay leakage.
- Con `return_train_score=True` también da la nota en training, para ver si el modelo sobreajusta.
- Para sacar un solo número: `tabla.loc["accuracy", "media"]`.

### Parámetros

| Parámetro | Por defecto | Qué es |
|---|---|---|
| `model` | — | Un modelo de scikit-learn **sin entrenar**, o un `Pipeline` |
| `X`, `y` | — | `X`: las variables. `y`: la respuesta que se quiere predecir |
| `k` | `5` | Cantidad de folds (mínimo 2) |
| `task` | `"clasificacion"` | `"clasificacion"` o `"regresion"` (da igual mayúsculas o tildes) |
| `random_state` | `42` | Semilla para mezclar las filas antes de cortar |
| `n_jobs` | `-1` | Núcleos a usar (`-1` = todos) |
| `return_train_score` | `False` | Si es `True`, agrega `media_train` y `desvio_train` |

### Ejemplo con `Pipeline`

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

modelo = Pipeline([
    ("escalar", StandardScaler()),
    ("modelo", LogisticRegression(max_iter=1000)),
])
tabla = evaluate_model(modelo, X, y)
```

Documentación completa: `help(evaluate_model)`. 

---

## `explain_model`

Calcula la **importancia por permutación** de cada variable y devuelve un **gráfico de barras ordenado** (la más importante arriba). Se usa para interpretar el modelo final en los Ejercicios 7 y 10.

### Cómo usarla

```python
from src.toolkit import explain_model

grafico = explain_model(modelo_entrenado, X_test, y_test)
tabla = grafico.importance_table      # los números del gráfico
```

**Lo importante:**
- El modelo tiene que estar **ya entrenado** (al revés que en `evaluate_model`). Puede ser un `Pipeline`: el gráfico muestra las variables originales.
- Funciona con **regresión y clasificación** y detecta sola cuál es: en regresión mide cuánto **sube el RMSE** al mezclar cada variable; en clasificación, cuánto **cae el AUC**.
- La tabla tiene las columnas `variable`, `importancia` y `desvio`, ordenada de mayor a menor, con **todas** las variables (el gráfico muestra hasta 20).
- Para guardar el gráfico: `grafico.figure.savefig("reports/nombre.png")`.
- Después de `y_test`, los parámetros van con su nombre: `n_repeats=10`, no `10` solo.

### Parámetros

| Parámetro | Por defecto | Qué es |
|---|---|---|
| `model` | — | Un modelo de scikit-learn **ya entrenado**, o un `Pipeline` entrenado |
| `X_test`, `y_test` | — | Los datos de prueba |
| `scoring` | automático | Métrica: AUC en clasificación, RMSE en regresión |
| `n_repeats` | `5` | Cuántas veces se mezcla cada variable |
| `random_state` | `42` | Semilla de las mezclas |
| `n_jobs` | `1` | Núcleos a usar (`-1` = todos) |
| `top_n` | `20` | Cuántas variables muestra el gráfico, como máximo |

Documentación completa: `help(explain_model)`.

---

## `plot_learning_curves` y `explore_2d`

- **`plot_learning_curves(model, X, y)`** — recibe un modelo **sin entrenar** y devuelve un gráfico del rendimiento en entrenamiento y validación según la cantidad de datos.
- **`explore_2d(X, labels)`** — recibe una tabla numérica sin faltantes y, si se quiere, las etiquetas para colorear. Devuelve una figura con PCA, Kernel PCA y t-SNE.

Los detalles se ven con `help(plot_learning_curves)` y `help(explore_2d)`.
