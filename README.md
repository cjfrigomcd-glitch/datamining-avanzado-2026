# Punto 10: de los datos a los resultados

Proyecto integrador de Data Mining Avanzado, Universidad Austral, 2026.
Adult predice ingreso superior a USD 50.000; Ames predice precio de vivienda.

## Empezar aquí

**Para estudiar en grupo**, descargar [la guía interactiva](reports/Punto10_guia.html) con Download raw file y abrirla en el navegador. Funciona sin conexión. Incluye diccionario, filas reales, código y resultados. El botón Imprimir permite guardarla en A4.

**Para revisar la entrega del punto 10**, abrir [el notebook ejecutado](notebooks/02_punto10_resultados.ipynb) en GitHub o Jupyter. Para volver a ejecutar sus controles se necesita el repositorio completo, incluido MANIFEST.json.
Sus celdas muestran los resultados guardados; ejecutarlas no vuelve a entrenar.
El notebook `01_exploracion.ipynb` conserva el trabajo que se hizo paso a paso.
Es un antecedente sin modificar: contiene una explicación guardada como celda de
código. Para ejecutar la lectura guiada usar el notebook `02`, no "Ejecutar todo"
sobre ese antecedente.

**Para volver a calcular:** seguir las tres instrucciones de abajo desde la carpeta
que contiene este README. No hace falta editar el código de los modelos.

```bash
python -m pip install -r requirements.txt
python -m src.verificar
python -m src.punto10 --root ../experimento_nuevo --jobs 3
```

En la VM ya preparada, usar `/home/ds/.venv/bin/python` en lugar de `python`.
Las pruebas pequeñas deben aprobar antes de ejecutar los modelos. La descarga
inicial necesita Internet. Los entrenamientos pueden tardar varios minutos.
Los resultados numéricos no se obtienen por ejecutar el notebook de resultados: los
produce el tercer comando. `--dataset adult` o `--dataset ames` limita la corrida.

## El recorrido, en siete pasos

| Paso | Pregunta que responde | Archivo de salida en reports/adult o reports/ames |
|---|---|---|
| I. Explorar | ¿Qué datos hay, qué falta y cómo se relacionan con el objetivo? | perfil.csv, objetivo.png y relaciones |
| II. Preparar | ¿Cómo tratar números, categorías y faltantes? | Pipeline guardado junto con cada modelo |
| III. Comparar | ¿Qué alternativas vamos a probar? | espacios_busqueda.json |
| IV. Optimizar | ¿Qué combinación funciona mejor dentro de cada familia? | *_busqueda.csv y *_ajuste.json |
| V. Validar | ¿Qué resultados obtiene y cuánto varían entre particiones? | *_cv.csv y comparacion.csv |
| VI. Interpretar | ¿Qué variables utiliza y qué pasa al agregar datos? | importancia.png y curvas.png |
| VII. Comunicar | ¿Qué elegimos y por qué? | seleccion.json y reporte_punto10.pdf |

**El flujo:** datos originales → exploración → separación desarrollo/prueba →
preparación y modelos dentro de validación cruzada → selección → evaluación final
→ interpretación y reporte. El orden sigue las etapas de la consigna; la partición
se realiza antes de aprender cualquier transformación.

## Dónde está cada cosa

- `src/toolkit.py`: las tres funciones que pide integrar el examen.
- `src/punto10.py`: ejecuta el recorrido completo; cada función tiene una tarea.
- `src/verificar.py`: controles pequeños de integración y métricas.
- `notebooks/`: lectura guiada y exploración previa.
- `data/raw/`: snapshots originales y caché OpenML; no se suben a Git.
- `data/processed/`: posiciones de las particiones y modelos; no se suben a Git.
- `reports/`: resultados, gráficos, parámetros y versiones; son la evidencia.

Los modelos se guardan para continuar una corrida interrumpida. No copiar esos
archivos a otro experimento con datos o parámetros distintos. Para un experimento
nuevo, usar una carpeta de salida nueva con `--root ../experimento_nuevo`.

La corrida entregada se ejecutó antes de incorporar el control de huellas:
se conserva íntegra con su código en `reports/codigo_ejecutado/`. **No se reanuda
con la versión nueva en esta misma carpeta.** Se consulta con el notebook de resultados.
Para recalcular, el comando de arriba crea otro experimento sin tocar esta entrega.
En corridas nuevas, repetir el comando con la misma carpeta reanuda solamente si
coinciden datos, código y entorno; si ya terminó, no vuelve a entrenar.

**Créditos:** no dejar la VM encendida más de dos horas sin autorización explícita.
Antes de entrenar, comprobar cuánto lleva encendida y programar un corte acordado.
Apagarla al terminar; cerrar Jupyter o detener Python no apaga la VM. El tiempo de
esta corrida no garantiza el de otro dataset o configuración. Los resultados se
guardan por modelo, por lo que no hay que comenzar de cero ante una interrupción.

## Cómo leer los resultados

`comparacion.csv` tiene una fila por modelo. Las columnas `cv5_*_media` y
`cv5_*_desvio` resumen cinco particiones; `test_*` son métricas sobre prueba.
AUC, accuracy, F1 y R²: más alto es mejor. RMSE y MAE: más bajo es mejor.
El desvío entre folds no es un intervalo de confianza.

Vocabulario breve: **fold** es una parte de los datos que se deja fuera de un ajuste
para evaluarlo; **hiperparámetro** es una opción que elegimos antes de entrenar;
**pipeline** encadena preparación y modelo; **baseline** es una regla sencilla con
la cual comparar; **test/prueba** es el conjunto separado para la evaluación final.
**Entrenar** significa ajustar el modelo a los datos; leer un gráfico no lo entrena.

Elegimos por AUC de CV3 en Adult y por RMSE de CV3 en Ames, antes de consultar test.
La CV5 se calcula después de elegir parámetros en el mismo desarrollo y puede
ser optimista: no es una validación anidada. La prueba no se usa para cambiar el
modelo elegido. La exploración inicial sí había visto los datos completos.

Cada búsqueda prueba 4 combinaciones de los valores listados en
`espacios_busqueda.json`. Es una búsqueda acotada, no garantiza el óptimo.
La SVM de Adult es lineal; no se comparan kernels en ese dataset. Ames usa SVR RBF.
En SVR y MLP de Ames el precio se estandariza dentro de cada ajuste y las
predicciones se devuelven a la escala original. No se escala el precio con test.

## Usarlo con otro dataset

El notebook lector es específico de Adult/Ames; las funciones son reutilizables.
Para una tabla propia, definir `X` como predictores y `y` como objetivo. Retirar
identificadores y cualquier columna que revele la respuesta. En clasificación,
esta versión requiere dos clases codificadas 0/1 y documentar cuál representa 1.

```python
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from src.punto10 import preprocessor
from src.toolkit import evaluate_model

# X e y contienen SOLO el conjunto de desarrollo de la nueva tabla.
modelo = Pipeline([
    ('preproceso', preprocessor(X)),
    ('modelo', RandomForestRegressor(random_state=42, n_jobs=1)),
])
tabla = evaluate_model(modelo, X, y, task='regresion', k=5, n_jobs=3)
print(tabla)
```

Si hay series temporales, varias filas por persona o más de dos clases, este
esquema requiere adaptación: no basta con cambiar el archivo de entrada.

## Autoría, fuentes y alcance

Fuente del alcance: `Examen_Data_Mining_Avanzado_2026.pdf`, copia local F0048,
pp. 8-10; funciones en pp. 4, 5 y 7. SHA256 en `CONTRATO.md`.
Los resultados proceden de ejecuciones registradas en `reports/`.

`evaluate_model` es el aporte de Yuri Vielma en commit 6b77f91, conservado.
`explain_model` y `plot_learning_curves` son implementaciones de integración
del integrador. P1 quedó integrado con un modo compatible; P7 sigue pendiente de recibir.
La revisión de aportes y los pedidos al grupo están en `reports/revision_aportes.md`.
El grupo debe revisar las interpretaciones y poder explicar las decisiones y resultados. No se inventa la
reflexión profesional de la p. 11 ni se envía nada al campus.

Python y dependencias se registran en `requirements.txt` y `reports/entorno.json`.
La comprobación corresponde al entorno de la VM; una instalación desde cero en
otro sistema debe validarse allí. No se incluyen credenciales ni material docente.

El generador scripts/preparar_entrega.py reconstruye este informe revisado, no un reporte genérico: exige que los CSV/JSON coincidan con MANIFEST.json. Si cambian los resultados, hay que revisar la interpretación antes de regenerarlo. Requiere reportlab para el PDF; no es necesario para entrenar ni para leer el notebook.

## Aportes integrados el 08/12/2026

Los originales de EJ 1, EJ 3 y EJ 5 se conservan. Para revisar las copias integradas:

- `notebooks/03_redes_integrado.ipynb`: curvas con toolkit, red alta sin penalización L2 y lectura sin etiquetas forzadas.
- `notebooks/04_svm_revisado.ipynb`: 21 fronteras y conteos de soportes, sin confundirlos con generalización.
- `notebooks/05_dimension_integrado.ipynb`: `explore_2d` común, PCA/Kernel PCA/t-SNE.

Estos tres notebooks sí ejecutan mini-prácticas al correr sus celdas. Sus salidas se
conservan para leer sin repetir. No cambian los resultados de Adult/Ames.
La comprobación local usa Python 3.12 y las versiones de `reports/aportes/entorno_local.json`;
`requirements.txt` sigue describiendo la corrida histórica de la VM.
Para replicar solo estas mini-prácticas, crear un entorno separado con Python 3.12
e instalar `python -m pip install -r requirements-aportes.txt`.

```bash
python -m src.verificar_aportes
# Solo si se desea recalcular las mini-prácticas (no Adult/Ames):
python scripts/ejecutar_aportes.py --ejercicios 1 3 5
```

El toolkit conserva el comportamiento P10 por defecto. Para P1:
`fig = plot_learning_curves(model, X, y, formato="p1")`; la tabla queda en `fig.curvas`.
Para P5: `fig = explore_2d(X, labels=y)`; consultar `fig.pca_variance` y `fig.projections`.
La proyección 2D en Adult/Ames es opcional y no se agregó a la corrida histórica.
