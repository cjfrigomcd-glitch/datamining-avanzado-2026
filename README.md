# Data Mining Avanzado 2026 · Ejercicio 10

Proyecto grupal de la Universidad Austral: pipeline reutilizable para Adult Income (clasificación) y Ames House Prices (regresión).

## Estado

Estructura inicial preparada. Todavía no se descargaron datos, implementaron funciones ni entrenaron modelos. El usuario comprobó en la VM Python 3.14.4, las versiones de las bibliotecas y su importación conjunta. Este repositorio aún no constituye una solución ejecutable del examen.

## Organización

- `data/raw/`: datos originales; conservar sin modificar, fuera de Git.
- `data/processed/`: datos derivados, fuera de Git.
- `src/toolkit.py`: funciones reutilizables que importarán los notebooks.
- `notebooks/`: análisis, en el orden de la consigna.
- `reports/`: gráficos, tablas y reporte final.
- `requirements.txt`: versiones reportadas por el entorno de la VM e importadas correctamente.
- `CONTRATO.md`: alcance, fuentes y comprobaciones pendientes.

## Secuencia de trabajo

1. Análisis exploratorio de ambos datasets.
2. Preprocesamiento con ColumnTransformer y Pipeline, ajustado dentro de los folds.
3. Comparación de SVM, Random Forest, Gradient Boosting y MLP; espacios de búsqueda explícitos.
4. Optimización con GridSearchCV o RandomizedSearchCV.
5. Validación k-fold mediante evaluate_model(), con media y desvío de métricas.
6. Interpretación con explain_model() y plot_learning_curves().
7. Reporte comparativo y justificación de la selección.

Fuente: Examen_Data_Mining_Avanzado_2026.pdf, pp. 8–10, copia local aportada por el usuario. La reflexión final solicitada al grupo está en p. 11. Los originales académicos no se incluyen en este repositorio.

## Colaboración propuesta

Una rama por tarea y una solicitud de cambios (pull request) para integrar en `main`. Evitar editar simultáneamente el mismo notebook. Registrar decisiones, fuentes y resultados reales; cada integrante debe poder explicar el trabajo. Los integrantes y responsables se completarán con el grupo.

## Ejecución

El entorno utilizado tiene Python 3.14.4. `requirements.txt` registra las bibliotecas principales, no un bloqueo exhaustivo de dependencias transitivas. El usuario verificó versiones e importaciones en canaritos-b-v2; todavía no se probó una instalación desde cero ni el entrenamiento.

Cuando exista una primera ejecución validada se documentarán aquí: preparación del entorno, descarga de datos, orden de notebooks, rutas de resultados y aplicación a un dataset nuevo mediante configuración de objetivo, tarea y tipos de columnas.

## Reproducibilidad

Registrar versiones reales, identificadores de datasets, semillas, particiones, parámetros y métricas. Las funciones de evaluación y curvas de aprendizaje deberán admitir clasificación y regresión. No se incluyen credenciales ni datos históricos de Laboratorio.
