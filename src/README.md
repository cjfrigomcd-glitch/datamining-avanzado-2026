# `src/` — Caja de herramientas del grupo

Funciones reutilizables del examen. Viven todas en `toolkit.py` y se importan desde cualquier notebook:

```python
from src.toolkit import evaluate_model
```

| Función | Ejercicio | Autor/a | Estado |
|---|---|---|---|
| `evaluate_model` | 4 | Yuri Vielma | ✅ Lista |
| `explain_model` | 7 | Integración del proyecto | Implementada; pendiente contraste con aporte P7 |
| `plot_learning_curves` | 1 | Integración del proyecto | Integrada; `formato="p1"` conserva la interfaz del aporte y el modo predeterminado conserva P10 |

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
| `X`, `y` | — | columnas de Variables y respuesta |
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

`explore_2d(X, labels=None)` encapsula el aporte de P5; devuelve figura con
`projections`, `pca_variance` y `perplexity`. Ver `reports/revision_aportes.md`.
