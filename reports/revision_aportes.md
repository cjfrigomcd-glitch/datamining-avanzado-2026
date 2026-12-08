# Revisión e integración de los aportes del grupo

Revisión del 08/12/2026 sobre `main` en `a772e06`. Se recibieron los notebooks y
documentos de EJ 1, EJ 3 y EJ 5, subidos por Juan Pressacco; la función
`evaluate_model` de Yuri Vielma ya estaba integrada. Los originales se conservan
sin cambios. Las correcciones de código se encuentran en `src/toolkit.py` y en
los notebooks derivados 03, 04 y 05. Los documentos Word requieren revisión de
sus autores antes de incorporarlos al PDF final; no se sustituyeron silenciosamente.

## Ejercicio 1: redes y curvas

- Se integra la función de curvas en el toolkit común. `formato="p1"` devuelve
  una figura con `fig.curvas`, usa accuracy en clasificación y cinco tamaños de
  30% a 100%. El formato predeterminado del integrador conserva AUC, cuatro tamaños,
  un eje con `learning_table` y el desvío muestral. La diferencia es deliberada.
- La consigna (p. 4) pide una arquitectura alta sin regularización. El original
  usa `alpha=1e-6`: es una penalización pequeña, no cero. El notebook derivado
  usa `alpha=0` y sus resultados son una corrida nueva de la mini-práctica.
- El original clasifica como subajuste a la red con menor accuracy de entrenamiento
  y luego como sobreajuste a toda red con train >= 0.99. Eso fuerza la conclusión:
  ser la peor de tres redes o llegar a 100% no basta para justificar esas etiquetas.
  La copia integrada informa las curvas y la brecha sin imponer el diagnóstico.
- `early_stopping=False` no obliga a realizar 300 épocas: `max_iter` es un máximo
  y sigue existiendo el criterio de convergencia del entrenamiento. Se corrige la
  explicación en el notebook derivado; confirmar convergencia antes de atribuir
  toda diferencia a la arquitectura.
  La ejecución local emitió `ConvergenceWarning` en varios ajustes al llegar a
  300 iteraciones. Se conservan los avisos: estas curvas corresponden a ese
  presupuesto de entrenamiento, no a redes cuya convergencia esté garantizada.
- En Word, la red de 32 neuronas tiene **2.410** parámetros: correcto. La de 5 tiene
  **385**: correcto. Para 64 entradas, capas 128 y 64, y 10 salidas, la cuenta es
  `(64+1)*128 + (128+1)*64 + (64+1)*10 = 17.226`: correcto.
- El Word afirma que agregar datos no mejora la red pequeña, pero su figura muestra
  validación aproximadamente de 0,74 a 0,91: corregir esa contradicción concreta.
- Revisar las simplificaciones del texto teórico: una salida 0,73 no acredita
  confianza calibrada; ReLU con derivada 1 en su rama positiva no implica que todo
  el gradiente llegue intacto a cualquier capa. Precisar la pérdida como entropía
  cruzada / log-verosimilitud negativa cuando se minimiza. La comparación con el
  estudiante es una analogía, no una definición matemática.

## Ejercicio 3: SVM

- La práctica implementa 21 combinaciones: tres lineales (gamma no interviene),
  nueve polinómicas y nueve RBF. Marca vectores soporte y usa semilla 42.
- La tabla cuenta soportes sobre entrenamiento; no mide generalización ni tiempo.
  Por eso se retira de la copia derivada la afirmación de que el mínimo de soportes
  identifica al modelo «más eficiente» o «mejor». No se necesita cambiar el SVM de
  Adult/Ames por este ejemplo: sus datasets, tareas y criterios son distintos.
- Pedir al autor precisar en Word la afirmación de que convexidad implica un
  único mínimo y siempre la misma frontera. La unicidad necesita condiciones
  adicionales; no queda justificada por citar convexidad sin más. No se localizó
  en los materiales consultados el desarrollo que respalda esa afirmación.
- Aclarar que epsilon es la tolerancia a cada lado de la función: el ancho total
  del tubo es 2*epsilon. «Error cero dentro del tubo» se refiere a la pérdida
  epsilon-insensible, no a que predicción y observación sean idénticas.
- Un vector soporte puede estar sobre el margen, dentro de él o mal clasificado;
  no todos están exactamente sobre el borde. La copia derivada lo aclara.

## Ejercicio 5: visualización

- El original hace PCA, Kernel PCA y t-SNE, pero no define `explore_2d(X, labels=None)`
  como exige p. 6. Se encapsula esa secuencia en el toolkit y se agrega un notebook
  que la importa. Las etiquetas solo colorean; no se usan para ajustar proyecciones.
- El porcentaje de PCA es **varianza de los datos estandarizados**, no porcentaje
  universal de «información» ni precisión para clasificar. Se corrige la explicación.
- Perplejidad 30 es la elección del ejemplo; no es un máximo universal recomendado.
- El Word afirma que UMAP preserva mucho mejor la estructura global y que el mapa
  confirma grupos. La fuente local F0023, *Cap. 16 Visualizacion_moderna*, pp. 6-8,
  muestra que la comparación depende de parámetros/datos y que una proyección puede
  crear aglomeraciones incluso con ruido. Revisar esas afirmaciones absolutas.
- `explore_2d` es opcional para el punto 10 (p. 9): queda disponible, pero no se
  ejecuta sobre Adult/Ames por rutina ni se presenta como parte de su corrida previa.

## Qué pedir concretamente al grupo

1. **Responsable del punto 7:** notebook de California Housing con RF/GB,
   comparación RMSE mediante `evaluate_model`, función `explain_model`, gráficos,
   interpretación de ambos rankings y fuentes. Es el aporte que falta para cerrar
   la integración obligatoria del punto 10. La implementación provisional ya funciona.
2. **Autor de 1, 3 y 5:** revisar estas observaciones y corregir sus textos Word;
   confirmar las interpretaciones con las salidas de los notebooks integrados.
   Los originales recibidos tenían cero salidas guardadas, aunque Word incluía figuras.
3. **Todos los autores:** confirmar autoría/liderazgo de los archivos subidos y aportar referencias completas con título, autor, año y página o
   enlace verificable para cada respuesta. Los textos de 3 y 5 incluyen menciones
   autor-año, pero no una bibliografía completa al final; el de 1 alude a «clases»
   sin localizar las páginas. No se comprobó la correspondencia de cada afirmación
   con las obras externas mencionadas: deben aportar los originales o enlaces.
4. **Para el examen completo:** faltan en este repositorio los desarrollos de 2, 6,
   7, 8 y 9, y el desarrollo teórico/mini-práctica completa del 4 (sí está su función).
   Pedir los archivos o la ubicación si ya los tienen en otro lugar. Esa ausencia
   no implica que no hayan sido hechos. No todos son dependencias obligatorias de P10.
5. **Cierre grupal:** nombres y líder de cada ejercicio para portada; PDF unificado
   con máximo cuatro páginas por pregunta sin código; reflexión profesional de una
   página con un caso real del grupo (qué reutilizar y si priorizan despliegue,
   monitoreo o MLOps, con justificación). Revisar conclusiones entre todos.

## Comprobaciones y alcance

`python -m src.verificar_aportes` compara numéricamente el modo P1 con su función
original y el modo P10 con la función histórica, usando datasets pequeños de
clasificación y regresión. Comprueba también que las etiquetas no cambien las
proyecciones y que se rechacen entradas inválidas. `python -m src.verificar`
comprueba preparación, métricas y continuidad.

Los notebooks 03-05 se generan con `python scripts/preparar_aportes.py` (borra las
salidas de esas copias, no entrena) y se ejecutan con
`python scripts/ejecutar_aportes.py`. Su entorno real queda en
`reports/aportes/entorno_local.json`; es distinto del entorno histórico de la VM.
Las salidas nuevas no sustituyen Adult/Ames ni su `reports/entorno.json`.
Las tres mini-prácticas integradas se ejecutaron localmente: P1 tardó unos 24 s,
P3 unos 10 s y P5 unos 14 s. Son tiempos observados, no garantías para otra máquina.
En P1, validación final fue 0,9093 / 0,9694 / 0,9727; el último modelo usa alpha=0.
En P5, PC1+PC2 explica 0,21595 de la varianza estandarizada. Los CSV y gráficos
se guardan en `reports/aportes/`. Las pruebas de compatibilidad, integración y
continuidad pasaron. El notebook lector P10 también se ejecutó sin entrenar.

Fuentes de requisitos: *Examen_Data_Mining_Avanzado_2026.pdf*, F0048, pp. 1-2,
4-7 y 8-11, hash registrado en CONTRATO.md. Fuente local sobre visualización:
F0023, pp. 6-8, SHA256 bfda329fb4f4f0eb8939f6b73c68f1b61afa252803f1b6667822a4112ac8d8b7.
El resto de los hallazgos surge del código, los textos recibidos y la comparación
con la consigna; no constituye aprobación docente ni validación de autoría.
