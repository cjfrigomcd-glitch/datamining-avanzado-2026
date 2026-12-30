# Data Mining Avanzado · Examen grupal 2026

Maestría en Ciencia de Datos, Universidad Austral. El grupo estudió distintos métodos de aprendizaje automático y reunió las funciones de las mini-prácticas en un proyecto común. El ejercicio 10 muestra cómo aplicar ese trabajo a dos problemas: identificar ingresos anuales superiores a USD 50.000 en Adult Income y estimar el precio de venta de viviendas en Ames.

## Guía de lectura

La tabla enlaza las versiones de consulta de cada ejercicio. Los notebooks incluyen salidas guardadas que se pueden leer en GitHub. La reflexión del ejercicio 11 forma parte del informe escrito.

| Ejercicio | Notebook | Responsable |
| --- | --- | --- |
| 1 | [Redes neuronales y curvas de aprendizaje](notebooks/03_redes_integrado.ipynb) | Juan Pressacco |
| 2 | [Arquitecturas profundas y pronóstico de pasajeros](notebooks/02_arquitecturas_profundas.ipynb) | Hugo Raúl Robledo |
| 3 | [Máquinas de vectores de soporte](notebooks/04_svm_revisado.ipynb) | Juan Pressacco |
| 4 | [Validación de modelos y fuga de información](notebooks/ej4_validacion_y_leakage.ipynb) | Yuri Vielma |
| 5 | [Reducción de dimensionalidad](notebooks/05_dimension_integrado.ipynb) | Juan Pressacco |
| 6 | [Segmentación de clientes mayoristas](notebooks/ejericio6.ipynb) | Alexandra Cremydas |
| 7 | [Ensambles e interpretación de modelos](notebooks/ej7_ensambles.ipynb) | Yuri Vielma |
| 8 | [Selección de variables con algoritmos genéticos](notebooks/ejericio8%20%281%20semilla%29.ipynb) | Alexandra Cremydas |
| 9 | [Análisis de supervivencia y abandono de clientes](notebooks/09_analisis_de_supervivencia.ipynb) | Hugo Raúl Robledo |
| 10 | [Proyecto integrador sobre Adult y Ames](notebooks/02_punto10_resultados.ipynb) | Julián Frigo |

## Organización del repositorio

- [notebooks/](notebooks/) reúne los análisis. La tabla anterior identifica qué archivo abrir cuando también hay copias de trabajo en la raíz o en las carpetas por ejercicio.
- [src/toolkit.py](src/toolkit.py) contiene las funciones compartidas de evaluación, curvas de aprendizaje, importancia de variables, proyección en dos dimensiones y perfiles de grupos.
- [src/punto10.py](src/punto10.py) prepara los datos, compara las cuatro familias de modelos y genera los resultados de Adult y Ames.
- [data/](data/) separa los datos originales de los procesados. El programa descarga las bases en la primera ejecución.
- [reports/](reports/) contiene tablas, gráficos y registros de ejecución. El [informe técnico del punto 10](reports/reporte_punto10.pdf) resume ese ejercicio. El PDF grupal corresponde a la exportación final del documento compartido.

## Resultados del proyecto integrador

Comparamos SVM, Random Forest, Gradient Boosting y redes multicapa. Elegimos los modelos dentro del conjunto de desarrollo y luego los evaluamos sobre una prueba reservada. Gradient Boosting obtuvo el mejor resultado en las dos tareas: AUC de 0,926 en Adult y RMSE de USD 26.661 en Ames. Se pueden consultar las cuatro familias en las tablas de [Adult](reports/adult/comparacion.csv) y [Ames](reports/ames/comparacion.csv). Los resultados de validación en cinco particiones se calcularon después de elegir los parámetros sobre esos mismos datos de desarrollo.

## Reproducir el análisis

Desde la raíz del repositorio, en un entorno de Python compatible con las [versiones de la corrida](requirements.txt):

```bash
python -m pip install -r requirements.txt
python -m src.verificar
python -m src.punto10 --root ../experimento_nuevo --jobs 3
```

La primera ejecución necesita acceso a Internet. El último comando vuelve a entrenar y guarda las salidas en la carpeta indicada. Se puede agregar `--dataset adult` o `--dataset ames` para ejecutar una sola tarea. Para consultar los resultados existentes, abrir el notebook del ejercicio 10. Ese notebook lee las tablas y gráficos guardados en el repositorio.

Los ejercicios 1, 3 y 5 tienen un [entorno de dependencias propio](requirements-aportes.txt). Algunas prácticas usan paquetes adicionales: PyTorch en el ejercicio 2, ucimlrepo en el 6, SHAP en el 7, PyGAD en el 8 y lifelines en el 9.

## Usar las funciones con otra base

Primero se define qué columna se quiere predecir y qué datos estarán disponibles al hacer la predicción. Hay que apartar la prueba final y retirar de los predictores los identificadores y cualquier columna que revele la respuesta. El siguiente ejemplo parte de una tabla de desarrollo con predictores numéricos y categóricos y un objetivo numérico:

```python
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from src.punto10 import preprocessor
from src.toolkit import evaluate_model

modelo = Pipeline([
    ("preparacion", preprocessor(X_desarrollo)),
    ("regresion", RandomForestRegressor(random_state=42)),
])
resultados = evaluate_model(modelo, X_desarrollo, y_desarrollo, task="regresion", k=5)
print(resultados)
```

Para clasificación binaria se usa un clasificador, se codifica la clase de interés como 1 y se indica `task="clasificacion"`. Si hay varias observaciones por persona o un orden temporal, la separación de los datos debe respetar esas condiciones. Después de elegir el modelo se evalúa una vez sobre la prueba reservada. La [guía del proyecto integrador](reports/Punto10_guia.html) permite recorrer los pasos con ejemplos de ambas bases.
