# Resultados verificados del punto 10

Corrida del 28/11/2026 sobre Adult y Ames, completada en la VM. No hace falta
volver a entrenar para consultar este material.

1. Abrir `reporte_punto10.pdf`: síntesis técnica de cuatro páginas.
2. Abrir `../notebooks/02_punto10_resultados.ipynb`: explicación paso a paso con
   tablas y gráficos. Está ejecutado; Ejecutar todo no entrena.
3. Para detalles, `adult/` y `ames/` contienen búsquedas, parámetros, métricas,
   predicciones, perfiles, curvas e importancias.

`codigo_ejecutado/` conserva la implementación que produjo los resultados, con comentarios editados.
`../src/` incorpora después controles de huellas para evitar reanudar con datos,
código o entorno incompatibles. La corrida original se preserva; no se adopta
automáticamente como compatible con esos controles nuevos. Para un experimento
nuevo seguir README y usar otra carpeta.

`verificacion_resultados.json` documenta comprobaciones realizadas sin reentrenar.
Las funciones nuevas P1/P7 deben contrastarse con los aportes definitivos del
grupo. El reporte es un informe técnico, no una reflexión personal
de los integrantes ni una entrega enviada al campus.

Actualización 08/12/2026: P1 ya tiene modo compatible integrado; P5 también está
encapsulado. P7 sigue pendiente. El detalle vigente está en revision_aportes.md.
