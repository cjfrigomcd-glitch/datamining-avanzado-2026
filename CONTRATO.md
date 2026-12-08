# Alcance del proyecto integrador

## Requisitos

Aplicar las etapas I-VII del ejercicio 10 a Adult Income y Ames House Prices:
exploración, preprocesamiento, comparación de cuatro familias, búsqueda de
hiperparámetros, validación, interpretación y reporte.

Fuente: Examen_Data_Mining_Avanzado_2026.pdf, páginas físicas 8-10.
SHA256 de la copia consultada:
8e18afb1896693ac7c179ad750d39c10fe5da4fc5692cd3c749419af8d7ce4f6.
Funciones relacionadas: páginas 4, 5 y 7.

## Decisiones del experimento

- Partición desarrollo/prueba 80/20, semilla 42; estratificación en Adult.
- Preparación dentro de Pipeline y ColumnTransformer: mediana y escalado
  numérico; moda y one-hot categórico.
- Cuatro combinaciones por familia, búsqueda CV3. Selección por AUC en Adult
  y por RMSE en Ames. CV5 posterior con evaluate_model.
- Adult usa SVM lineal; Ames usa SVR RBF. RF, GB y MLP completan ambas tareas.
- El objetivo se escala dentro del ajuste de SVR/MLP en Ames; las predicciones
  vuelven a la escala original. Id no se usa como predictor.
- Test no participa de ajuste ni selección. La EDA previa vio el conjunto
  completo; CV5 posterior a búsqueda no equivale a validación anidada.
- Los duplicados se conservan y se informa su presencia entre particiones.

## Verificación y conservación

Se comprobaron los ocho modelos, las particiones, las predicciones guardadas y
sus métricas, y la ejecución del notebook lector. Las pruebas de integración
incluyen categorías nuevas, imputación y cálculo directo de RMSE por fold.

La implementación actual rechaza reutilizar corridas con datos, código o
entorno diferentes. Los resultados iniciales se conservan; el README explica
cómo crear otro experimento sin sobrescribirlos.

## Integración del grupo

evaluate_model conserva el aporte de Yuri Vielma. El aporte P1 se conserva en
EJ 1/01_redes.ipynb y fue integrado mediante formato="p1", comprobando
compatibilidad numérica con su interfaz y con la histórica del integrador. explain_model está implementada para
el proyecto, pendiente de contraste con el aporte P7 cuando esté disponible.
Las conclusiones deben ser comprendidas y revisadas por todo el grupo.

Revisión 08/12/2026: aportes recibidos en a772e06. Se incorpora explore_2d (P5),
se crean copias revisadas de P1/P3/P5 y se preservan originales/resultados P10.
Hallazgos, fuentes y pendientes en reports/revision_aportes.md.
