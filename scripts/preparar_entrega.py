"""Construye notebook lector y PDF desde resultados existentes; no entrena."""
from pathlib import Path
import csv
import json
import hashlib
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def verificar_insumos():
    """Este informe contiene interpretaciones revisadas de una corrida concreta."""
    manifest = jread(ROOT / 'MANIFEST.json')
    for key in ('reports/muestras_punto10.json', 'reports/codigo_ejecutado/punto10.py',
                'reports/codigo_ejecutado/toolkit.py'):
        if hashlib.sha256((ROOT / key).read_bytes()).hexdigest() != manifest.get(key):
            raise RuntimeError(f'Cambió {key}. Revisar los insumos antes de regenerar.')
    for dataset in ['adult', 'ames']:
        for path in (REPORTS / dataset).iterdir():
            if path.suffix in {'.csv', '.json'}:
                key = path.relative_to(ROOT).as_posix()
                if hashlib.sha256(path.read_bytes()).hexdigest() != manifest.get(key):
                    raise RuntimeError('Resultados distintos del informe revisado: revisar interpretaciones antes de regenerar el reporte.')


def records(dataset, filename):
    with (REPORTS / dataset / filename).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def jread(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def notebook():
    """Regenera y ejecuta el análisis local sin ajustar modelos ni modificar el PDF."""
    import sys
    import tempfile
    from textwrap import dedent

    import nbformat as nb
    from jupyter_client import KernelManager
    from jupyter_client.kernelspec import KernelSpecManager
    from nbclient import NotebookClient

    verificar_insumos()
    doc = nb.v4.new_notebook()
    doc.metadata.kernelspec = dict(display_name="Python 3", language="python", name="python3")

    def md(text):
        """Agrega texto de análisis al documento."""
        doc.cells.append(nb.v4.new_markdown_cell(dedent(text).strip()))

    def code(text):
        """Agrega código de lectura y verificación al documento."""
        doc.cells.append(nb.v4.new_code_cell(dedent(text).strip()))

    def extracto(inicio, fin, archivo="punto10.py"):
        """Inserta líneas de la versión ejecutada, con su localizador."""
        path = REPORTS / "codigo_ejecutado" / archivo
        lines = path.read_text(encoding="utf-8").splitlines()
        source = dedent("\n".join(lines[inicio-1:fin]))
        md(f"[{archivo} · líneas {inicio}–{fin}](../reports/codigo_ejecutado/{archivo}#L{inicio}-L{fin})"
           f"\n\n```python\n{source}\n```")

    md("""
    # Ejercicio 10 · Ingresos y precios de viviendas

    **¿Qué cambia al pasar de clasificar personas a estimar precios?** Conservamos el mismo tratamiento de las columnas y comparamos cuatro familias de modelos. En Adult interesa distinguir quién supera los USD 50.000 anuales. En Ames interesa cuánto se aleja el precio estimado del de venta.

    La corrida del **28/11/2026** seleccionó **Gradient Boosting** en ambas tareas. En prueba obtuvo un AUC de **0,9257** en Adult y una raíz del error cuadrático medio (RMSE) de **26.661** en Ames.

    **Cómo leer el análisis.** Los bloques con enlace muestran el [código que produjo los resultados](../reports/codigo_ejecutado/). Las celdas ejecutables importan el toolkit actual, leen los archivos guardados y comprueban las cifras sin descargar datos ni entrenar modelos. La consigna es *Examen Data Mining Avanzado 2026*, pp. 1–3 y 8–10.
    """)
    code("""
    from pathlib import Path
    import json
    import sys
    import numpy as np
    import pandas as pd
    from IPython.display import Image, Markdown, display

    raiz = Path.cwd()
    if raiz.name == "notebooks":
        raiz = raiz.parent
    informes = raiz / "reports"
    assert (informes / "entorno.json").exists(), "Abrir desde la raíz del proyecto o notebooks/"
    sys.path.insert(0, str(raiz))
    from src.toolkit import evaluate_model, explain_model, plot_learning_curves

    def datos(ruta):
        '''Lee un archivo JSON relativo a reports y devuelve su contenido.'''
        return json.loads((informes / ruta).read_text(encoding="utf-8"))

    def tabla(base, nombre, **opciones):
        '''Devuelve una tabla guardada para la base indicada.'''
        return pd.read_csv(informes / base / (nombre + ".csv"), **opciones)

    def grafico(base, nombre, ancho=530):
        '''Inserta en el notebook el PNG original a la escala indicada.'''
        display(Image(filename=str(informes / base / (nombre + ".png")), width=ancho))

    bases = ("adult", "ames")
    entorno = datos("entorno.json")
    print("Corrida original · Python", entorno["python"], "· semilla", entorno["seed"])
    print(entorno["packages"])
    """)
    md("""
    ## I. Qué información tenemos

    **Adult Income** (UCI, OpenML 1590, v2) contiene 48.842 registros con 14 predictores. La clase positiva corresponde a `>50K`. **Ames House Prices** (OpenML 42165, v1) contiene 1.460 ventas. Excluimos el identificador `Id` y quedaron 79 predictores. En cada ejemplo la última columna es la respuesta y se mantiene separada al ajustar.
    """)
    extracto(100, 104)
    extracto(111, 120)
    code("""
    import hashlib
    manifiesto = json.loads((raiz / "MANIFEST.json").read_text(encoding="utf-8"))
    for archivo in ("muestras_punto10.json", "codigo_ejecutado/punto10.py", "codigo_ejecutado/toolkit.py"):
        huella = hashlib.sha256((informes / archivo).read_bytes()).hexdigest()
        assert huella == manifiesto["reports/" + archivo], archivo
    muestras = datos("muestras_punto10.json")
    for base in bases:
        meta = datos(f"{base}/datos.json")
        assert muestras[base]["raw_sha256"] == meta["raw_sha256"]
        muestra = pd.DataFrame(muestras[base]["filas"])
        display(Markdown(f"**{base.title()}** · Primeras cinco filas del CSV original, columnas seleccionadas"))
        display(muestra.fillna("Sin dato"))
    """)
    md("### Tipos y faltantes por variable\n\nEl perfil completo se calculó antes de imputar. Para facilitar la lectura, las columnas con mayor porcentaje de faltantes aparecen primero.")
    extracto(133, 136)
    code("""
    for base in bases:
        perfil = tabla(base, "perfil", index_col="variable")
        meta = datos(f"{base}/datos.json")
        assert len(perfil) == meta["predictors"]
        assert {"class", "ingreso_alto", "SalePrice", "Id"}.isdisjoint(perfil.index)
        np.testing.assert_allclose(perfil.faltantes_pct, 100 * perfil.faltantes / meta["rows"])
        print(base.title(), "· columnas por tipo", perfil.tipo.value_counts().to_dict())
        with pd.option_context("display.max_rows", None):
            display(perfil.sort_values("faltantes_pct", ascending=False).round(2))
    """)
    md("### Adult · ¿Alcanza con acertar la clase más frecuente?")
    code("""
    display(tabla("adult", "clases", index_col=0).round(2))
    grafico("adult", "objetivo", 410)
    display(tabla("adult", "relaciones_numericas", header=[0, 1], index_col=0).round(2))
    """)
    md("""
    Solo el **23,93 %** supera el umbral. Predecir siempre la clase mayoritaria daría alrededor del 76 % de aciertos sin detectar ningún ingreso alto. Por eso usamos el área bajo la curva ROC (AUC) para medir qué tan bien se ordenan las dos clases y también informamos F1 para evaluar las decisiones sobre la clase positiva.

    El grupo de ingresos altos trabaja en promedio 45,45 horas semanales frente a 38,84. Sin embargo, la mediana es 40 en ambos grupos. La diferencia de promedios por sí sola ofrece poca orientación para clasificar a una persona que trabaja 40 horas.

    ### Ames · ¿Cómo se distribuyen los precios?
    """)
    code("""
    display(tabla("ames", "objetivo_resumen", index_col=0).round(2).T)
    grafico("ames", "objetivo", 410)
    display(tabla("ames", "correlaciones_objetivo", index_col=0).head(5).round(3))
    grafico("ames", "relaciones_ames", 860)
    """)
    md("""
    La media de 180.921 supera la mediana de 163.000. La cola de precios altos llega a 755.000. Elegimos RMSE porque da peso a los errores grandes y lo acompañamos del error absoluto medio (MAE) para ver cuánto se desvía una estimación en promedio. La calidad general (`OverallQual`) y la superficie habitable (`GrLivArea`) muestran las mayores correlaciones positivas con el precio, 0,791 y 0,709.

    ## II. Cómo preparamos las columnas

    Reservamos el 20 % para prueba y mantuvimos la proporción de clases en Adult. La exploración descriptiva abarcó toda la base. El ajuste y la selección solo usaron desarrollo.
    """)
    extracto(181, 182)
    code("""
    cortes = pd.DataFrame({b: datos(f"{b}/particion.json") for b in bases}).drop(index="nota")
    for b in bases:
        assert cortes.loc["desarrollo", b] + cortes.loc["prueba", b] == datos(f"{b}/datos.json")["rows"]
    display(cortes)
    """)
    md("""
    Adult conserva 52 repeticiones exactas de filas completas. Hay 19 perfiles distintos con predictores idénticos a ambos lados de la partición. Sin identificador personal, no podemos asegurar independencia por persona.

    En cada partición de validación, el pipeline estima medianas y escalas numéricas, modas y categorías usando solo el bloque que entrena. Convierte las categorías en indicadores binarios y tolera categorías nuevas. En Ames, `PoolQC` tiene 99,52 % de faltantes. Si el vacío indica ausencia de piscina, sustituirlo por la moda borra esa distinción. También conservamos el tipo numérico de códigos como `MSSubClass`.
    """)
    extracto(48, 57)
    extracto(208, 208)
    md("""
    ## III. Qué alternativas comparamos

    Con el mismo preprocesamiento probamos SVM, bosque aleatorio, Gradient Boosting y una red multicapa (MLP). Para limitar el costo en Adult usamos una SVM lineal. En Ames usamos regresión de soporte vectorial (SVR) con núcleo radial. SVR y MLP de Ames estandarizan el precio dentro de cada ajuste y devuelven predicciones en la escala original.

    Cada fila detalla los valores admisibles de un hiperparámetro. En la red, `[64, 32]` representa dos capas ocultas. Los valores fijos de cada estimador figuran en `espacios_busqueda.json` de cada base.
    """)
    code("""
    espacios = {b: datos(f"{b}/espacios_busqueda.json") for b in bases}
    for b in bases:
        opciones = [(modelo, clave.split("__")[-1], str(valores))
                    for modelo, especificacion in espacios[b].items()
                    for clave, valores in especificacion["parametros"].items()]
        display(Markdown("**" + b.title() + "**"))
        display(pd.DataFrame(opciones, columns=["Familia", "Parámetro", "Valores"]).set_index("Familia"))
    """)
    md("""
    ## IV. Cómo elegimos los hiperparámetros

    `RandomizedSearchCV` tomó cuatro combinaciones por familia y evaluó cada una en tres particiones de desarrollo (CV3), con semilla 42. Seleccionamos el mayor AUC en Adult y el menor RMSE en Ames. El programa maximiza el RMSE con signo negativo. Para leerlo en unidades de precio invertimos el signo al mostrarlo.
    """)
    extracto(190, 193)
    extracto(209, 213)
    code("""
    resultados = {b: tabla(b, "comparacion", index_col="modelo") for b in bases}
    elegidos = {}
    for b in bases:
        puntajes = resultados[b]["score_seleccion_cv3"]
        elegidos[b] = puntajes.idxmax()
        assert elegidos[b] == datos(f"{b}/seleccion.json")["modelo"]
        filas = []
        for modelo, valor in puntajes.items():
            pruebas = tabla(b, modelo + "_busqueda")
            assert len(pruebas) == 4
            np.testing.assert_allclose(pruebas.mean_test_score.max(), valor)
            ajuste = datos(f"{b}/{modelo}_ajuste.json")["parametros"]
            detalle = ", ".join(f"{k.split('__')[-1]}={v}" for k, v in ajuste.items())
            filas.append([modelo, valor if b == "adult" else -valor, detalle])
        metrica = "AUC" if b == "adult" else "RMSE"
        display(Markdown(f"**{b.title()} · CV3**"))
        with pd.option_context("display.max_colwidth", None):
            display(pd.DataFrame(filas, columns=["Familia", metrica, "Mejor configuración"])
                    .set_index("Familia").round(4))
    """)
    md("""
    **Gradient Boosting** ganó en las dos búsquedas. En Adult alcanzó 0,9231 de AUC frente a 0,9154 del bosque. En Ames alcanzó 29.048 de RMSE frente a 31.045 de SVR. Coincidieron los parámetros elegidos en ambas tareas, con 200 árboles de profundidad máxima 3, tasa de aprendizaje 0,1 y submuestras del 80 %. La búsqueda cubrió una parte del espacio posible.

    ## V. Cuánto varían los resultados

    Para cada familia, `evaluate_model` (ejercicio 4, Yuri Vielma) evalúa la configuración elegida en cinco particiones (CV5). Cada fila pasa una vez por validación. Informamos media y desvío estándar muestral entre particiones. Como reutilizamos desarrollo después de optimizar, esta evaluación puede ser optimista. El desvío describe variabilidad entre cortes y no equivale a un intervalo de confianza.
    """)
    extracto(216, 217)
    extracto(130, 145, "toolkit.py")
    code("""
    metricas = {"adult": ["roc_auc", "accuracy", "f1"], "ames": ["rmse", "mae", "r2"]}
    for b in bases:
        resumen = pd.DataFrame(index=resultados[b].index)
        for m in metricas[b]:
            dec = 0 if m in ("rmse", "mae") else 4
            medias = resultados[b][f"cv5_{m}_media"]
            desvios = resultados[b][f"cv5_{m}_desvio"]
            resumen[m] = [f"{v:.{dec}f} ± {s:.{dec}f}" for v, s in zip(medias, desvios)]
        display(Markdown(f"**{b.title()} · CV5** (media ± desvío)"))
        display(resumen)
    """)
    md("""
    En Adult el AUC medio del modelo elegido fue 0,9242 con un desvío de 0,0035. En Ames el RMSE medio fue 27.070 con un desvío de 7.225. La composición de cada partición influye mucho en el error observado en Ames, por lo que conviene evitar pronósticos demasiado precisos sobre el error futuro.

    ## VI. Qué variables utiliza el modelo y cómo aprende

    La corrida empleó las implementaciones del integrador de `explain_model` y `plot_learning_curves`. La primera desordena una columna original de prueba cinco veces y mide cuánto empeora el resultado. La segunda reajusta el pipeline en desarrollo con cuatro tamaños y tres particiones, manteniendo los hiperparámetros elegidos.
    """)
    extracto(246, 246)
    extracto(172, 175, "toolkit.py")
    extracto(249, 249)
    extracto(208, 216, "toolkit.py")
    for base, titulo, lectura in [
        ("adult", "Adult · pérdida de AUC", """
        Al permutar el estado civil, el AUC baja en promedio 0,0875. Le siguen las ganancias de capital y el nivel educativo numérico. Con más ejemplos, el AUC de validación sube de 0,9172 a 0,9238 y el de entrenamiento baja de 0,9500 a 0,9335. La brecha se achica.
        """),
        ("ames", "Ames · aumento del RMSE", """
        Al desordenar la calidad general el RMSE aumenta en unas 21.780 unidades de precio. Al desordenar la superficie habitable aumenta en 14.374. En el último punto de la curva el RMSE de entrenamiento es 8.064 frente a 29.092 de validación. Esa distancia sugiere sobreajuste incluso con la mayor muestra disponible por partición.
        """),
    ]:
        md("### " + titulo)
        code(f"""
        display(tabla("{base}", "importancia").head(5).round(4))
        grafico("{base}", "importancia", 540)
        grafico("{base}", "curvas", 540)
        """)
        md(lectura)
    md("""
    Las importancias describen cómo depende el modelo de cada variable. Dos predictores asociados pueden compartir información. Estas cifras no permiten atribuir efectos causales ni justifican usar atributos personales para tomar decisiones sobre individuos.

    ## VII. Comparación final sobre prueba

    Fijamos la elección por CV3 antes de comparar todas las familias en prueba. Las referencias usan la clase mayoritaria en Adult y el precio medio de desarrollo en Ames. Verificamos las métricas que se pueden reconstruir con las predicciones guardadas. Para AUC se necesitan puntuaciones continuas, por lo que se lee el valor registrado en la corrida.
    """)
    extracto(231, 236)
    extracto(163, 168)
    code("""
    from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score, root_mean_squared_error

    controles = {"adult": {"accuracy": accuracy_score, "f1": f1_score},
                 "ames": {"rmse": root_mean_squared_error, "mae": mean_absolute_error, "r2": r2_score}}
    for b in bases:
        prueba = resultados[b][["test_" + m for m in metricas[b]]].copy()
        prueba.columns = metricas[b]
        for modelo in prueba.index:
            pred = tabla(b, modelo + "_predicciones")
            assert len(pred) == pred.fila_original.nunique() == cortes.loc["prueba", b]
            for m, funcion in controles[b].items():
                np.testing.assert_allclose(funcion(pred.observado, pred.predicho), prueba.loc[modelo, m])
        prueba.loc["Referencia"] = datos(f"{b}/baseline.json")
        display(Markdown(f"**{b.title()} · {len(pred)} observaciones de prueba**"))
        display(prueba.round({"rmse": 2, "mae": 2, "r2": 4, "roc_auc": 4, "accuracy": 4, "f1": 4}))
        grafico(b, "confusion" if b == "adult" else "predicciones", 425)
    """)
    md("""
    **Adult.** Gradient Boosting acierta el 87,21 % frente al 76,07 % de la referencia. El F1, que combina precisión y sensibilidad para ingresos altos, pasa de 0 a 0,7003. El AUC de 0,9257 indica buena capacidad para ordenar casos. Para decidir a quién clasificar como positivo habría que conocer los costos de ambos tipos de error.

    **Ames.** Gradient Boosting reduce el RMSE de 87.619 a 26.661. El MAE de 15.667 expresa el desvío absoluto promedio en unidades de precio. El RMSE más alto refleja la influencia de errores grandes. El R² de 0,9073 compara el error cuadrático con el de usar la media de la propia prueba. Antes de usar el modelo en otra ciudad o período habría que validarlo allí y confirmar qué atributos están disponibles al momento de estimar.

    **Decisión.** Conservamos Gradient Boosting para ambas tareas por su desempeño en desarrollo. La prueba respalda esa elección en esta partición. La búsqueda limitada y la variabilidad observada en Ames impiden afirmar que siempre será la mejor familia.

    ### Fuentes y reproducción

    - *Examen Data Mining Avanzado 2026*, pp. 1–3 y 8–10. Datos y huellas de [Adult](../reports/adult/datos.json) y [Ames](../reports/ames/datos.json). [Muestras de los CSV originales](../reports/muestras_punto10.json).
    - [Programa de la corrida](../reports/codigo_ejecutado/punto10.py), [funciones utilizadas](../reports/codigo_ejecutado/toolkit.py), [entorno](../reports/entorno.json) y resultados de [Adult](../reports/adult/) y [Ames](../reports/ames/). El [toolkit actual](../src/toolkit.py) incorpora cambios posteriores. Los extractos identifican la versión histórica.
    - Para comprobar el análisis local, instalar las dependencias de [requirements.txt](../requirements.txt) en un entorno compatible y ejecutar todas las celdas desde la raíz del repositorio o `notebooks/`.
    - Para un experimento nuevo, desde la raíz ejecutar `python -m src.punto10 --root corrida_nueva --jobs 3` en una carpeta de salida nueva. Este comando sí descarga y entrena. Comparar los identificadores de OpenML y las versiones con la corrida original. El [README](../README.md) detalla el procedimiento.
    """)

    for i, cell in enumerate(doc.cells):
        cell.id = f"punto10-{i:02d}"
    with tempfile.TemporaryDirectory(prefix="dm-p10-") as folder:
        spec = Path(folder) / "dm-p10"
        spec.mkdir()
        (spec / "kernel.json").write_text(json.dumps({
            "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "Python 3", "language": "python"}), encoding="utf-8")
        manager = KernelManager(kernel_name="dm-p10",
                                kernel_spec_manager=KernelSpecManager(kernel_dirs=[folder]))
        try:
            NotebookClient(doc, km=manager, timeout=120, record_timing=False,
                           resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
        finally:
            if manager.has_kernel:
                manager.shutdown_kernel(now=True)
    nb.validate(doc)
    nb.write(doc, ROOT / "notebooks/02_punto10_resultados.ipynb")


def pdf():
    verificar_insumos()
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name='BodySmall', fontName='Helvetica', fontSize=9, leading=12, spaceAfter=7))
    styles.add(ParagraphStyle(name='SmallNote', fontName='Helvetica', fontSize=7.5, leading=10, spaceAfter=5))
    story=[]
    def p(text, style='BodySmall'):
        story.append(Paragraph(text, styles[style]))
    def h(text): p(text, 'Heading2')
    def table(rows, widths=None, font=8):
        t=Table(rows, colWidths=widths, repeatRows=1, hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#17394f')),
             ('TEXTCOLOR',(0,0),(-1,0),colors.white),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),
             ('FONTSIZE',(0,0),(-1,-1),font),('BOTTOMPADDING',(0,0),(-1,-1),6),
             ('TOPPADDING',(0,0),(-1,-1),6),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#eff4f7'),colors.white]),
             ('VALIGN',(0,0),(-1,-1),'TOP')]))
        story.append(t); story.append(Spacer(1,8))
    def metrics(dataset, names, decimals):
        rows=records(dataset, 'comparacion.csv')
        cv=[['Modelo']+[m.upper()+' CV5' for m in names]]
        test=[['Modelo']+[m.upper()+' prueba' for m in names]]
        for row in rows:
            cv.append([row['modelo']]+[f"{float(row['cv5_'+m+'_media']):,.{d}f} ± {float(row['cv5_'+m+'_desvio']):,.{d}f}" for m,d in zip(names,decimals)])
            test.append([row['modelo']]+[f"{float(row['test_'+m]):,.{d}f}" for m,d in zip(names,decimals)])
        table(cv, [110,132,132,132],font=8)
        table(test,[110,132,132,132],font=8)
    p('Punto 10 | Pipeline reutilizable', 'Title')
    p('Data Mining Avanzado · Universidad Austral · 28/11/2026', 'SmallNote')
    p('Proyecto integrador. Responsable del punto: Julián Frigo. '
      'Resultados reales de ejecución en VM. No sustituye la explicación personal de los integrantes.')
    h('I. Datos y exploración')
    table([['Dataset','Filas','Predictores','Objetivo'],['Adult (OpenML 1590 v2)','48.842','14','Ingreso >50K (1)'],
           ['Ames (OpenML 42165 v1)','1.460','79 sin Id','SalePrice']], [165,65,85,191])
    p('Adult tiene 6 variables numéricas y 8 categóricas. La clase >50K reúne el 23,93% de las personas. '
      'Los faltantes se concentran en workclass (5,73%), occupation (5,75%) y native-country (1,75%); '
      'el objetivo no tiene faltantes. Capital-gain vale cero en 91,74% y capital-loss en 95,33%. '
      'El grupo >50K presenta mayor edad, educación numérica y promedio de horas; la mediana de horas es 40 en ambos grupos. '
      'Exec-managerial y Prof-specialty tienen 47,78% y 45,11% de ingresos altos. Son asociaciones, no causas.')
    p('En Ames el precio medio es 180.921 y la mediana 163.000, con rango 34.900-755.000. '
      'Se conservan los extremos y se excluye Id como identificador. Los perfiles completos de tipos y faltantes '
      'y las relaciones con OverallQual, GrLivArea y YearBuilt están en el notebook y los CSV de exploración.')
    h('II. Preparación y partición')
    p('Desarrollo/prueba: Adult 39.073/9.769; Ames 1.168/292. Semilla 42; estratificación en Adult. '
      'Las numéricas se imputan con mediana y se estandarizan; las categóricas se imputan con moda y se codifican '
      'one-hot. ColumnTransformer y Pipeline ajustan estas transformaciones dentro de cada fold. '
      'SVR y MLP de Ames escalan el objetivo dentro del ajuste y revierten la escala al predecir.')
    h('III-IV. Comparación y búsqueda')
    p('Se comparan SVM, Random Forest, Gradient Boosting y MLP. RandomizedSearchCV prueba 4 combinaciones por '
      'familia con 3 folds. Adult usa LinearSVC y selecciona por AUC; Ames usa SVR RBF y selecciona por RMSE. '
      'Los espacios completos y combinaciones evaluadas se conservan en espacios_busqueda.json y *_busqueda.csv.')
    p('Rangos: SVM Adult C={0,01;0,1;1;10}, pesos normales/balanceados. SVR Ames C={1;10;100}, '
      'epsilon={0,05;0,1}, gamma={scale;0,01}. RF: 150/250 árboles, profundidad libre/15, hoja mínima 1/3, '
      'fracción de variables sqrt/0,7 (Adult) o 0,7/1 (Ames). GB: 100/200 árboles, tasa 0,05/0,1, '
      'profundidad 2/3 y submuestra 0,8/1. MLP: (32) o (64,32), alpha 0,0001/0,01, tasa 0,0005/0,001.', 'SmallNote')
    p('Fuentes: examen local F0048 pp. 8-10; funciones requeridas pp. 4, 5 y 7. '
      'Datos: OpenML IDs anteriores, snapshots y hashes en data/raw y reports/*/datos.json. '
      'Evidencia numérica: reports/adult y reports/ames. No se atribuyen decisiones de implementación al profesor.', 'SmallNote')
    story.append(PageBreak())
    p('V. Resultados | Adult', 'Title')
    p('CV5: media ± desvío muestral. Prueba: 9.769 filas. Métricas entre 0 y 1; mayor es mejor.')
    metrics('adult',['accuracy','f1','roc_auc'],[4,4,4])
    h('Selección y lectura')
    p('Se elige Gradient Boosting por mayor AUC media de búsqueda CV3: 0,9231. La decisión se guarda antes '
      'de calcular las métricas de prueba. En prueba alcanza accuracy 0,8721, F1 0,7003 y AUC 0,9257. '
      'La regla de predecir siempre la clase mayoritaria logra accuracy 0,7607, F1 0 y AUC 0,5.')
    p('La accuracy sola puede ocultar el desempeño sobre la clase minoritaria. Por eso se informan F1 y AUC '
      'además de accuracy. Los valores de prueba describen esta partición; no demuestran una ventaja universal '
      'ni significación estadística frente a las otras familias.')
    story.append(Image(str(REPORTS/'adult/confusion.png'),width=290,height=235))
    p('Parámetros elegidos: 200 árboles, learning_rate=0,1, max_depth=3, subsample=0,8. '
      'Se mantiene el umbral de clasificación por defecto; no se ajusta con prueba.', 'SmallNote')
    story.append(PageBreak())
    p('V. Resultados | Ames', 'Title')
    p('CV5: media ± desvío muestral. Prueba: 292 viviendas. RMSE y MAE en unidades de SalePrice; menor es mejor. '
      'R²: mayor es mejor. Las tablas usan coma como separador de miles y punto decimal.')
    metrics('ames',['rmse','mae','r2'],[0,0,4])
    h('Selección y lectura')
    p('Se elige Gradient Boosting por menor RMSE medio de búsqueda CV3: 29.048. En prueba: '
      'RMSE 26.661, MAE 15.667 y R² 0,9073. La referencia que predice el promedio de desarrollo obtiene '
      'RMSE 87.619 y MAE 62.576. La mejora es sustancial en esta partición.')
    p('La diferencia entre RMSE y MAE indica que los errores grandes pesan en el resultado. '
      'El desvío de RMSE entre folds es considerable (7.225 en GB): el rendimiento cambia según qué viviendas '
      'quedan en validación. No se eliminaron viviendas caras para mejorar artificialmente la métrica.')
    story.append(Image(str(REPORTS/'ames/predicciones.png'),width=260,height=260))
    p('Parámetros elegidos: 200 árboles, learning_rate=0,1, max_depth=3, subsample=0,8. '
      'La diagonal representa predicción igual al precio observado.', 'SmallNote')
    story.append(PageBreak())
    p('VI-VII. Interpretación y cierre', 'Title')
    h('Qué variables utiliza el mejor modelo')
    p('Permutación de columnas originales en prueba, 5 repeticiones. En Adult destacan marital-status '
      '(caída de AUC 0,0875), capital-gain (0,0560) y education-num (0,0356). En Ames destacan OverallQual '
      '(aumento de RMSE 21.780), GrLivArea (14.374) y 2ndFlrSF (4.982). '
      'Esto describe dependencia predictiva del modelo; no efectos causales. Las variables correlacionadas '
      'pueden repartirse importancia. No se retocó el modelo después de mirar estos gráficos.')
    table([[Image(str(REPORTS/'adult/curvas.png'),width=245,height=140),
            Image(str(REPORTS/'ames/curvas.png'),width=245,height=140)]], [253,253], font=7)
    p('En Adult, al aumentar datos por fold de 6.512 a 26.048, AUC de validación pasa de 0,9172 a 0,9238 '
      'y la distancia con entrenamiento disminuye. En Ames, RMSE de validación baja de 32.753 a 29.092 '
      'pero queda por encima del RMSE de entrenamiento (8.064 al mayor tamaño): persiste sobreajuste. '
      'Las curvas mantienen parámetros fijos; no repiten la búsqueda para cada tamaño.')
    h('Límites y conclusión técnica')
    p('Gradient Boosting es la elección técnica de esta búsqueda para ambos problemas. Se probaron pocas '
      'combinaciones y una sola semilla; ampliar el espacio podría cambiar el ranking. La CV5 usa parámetros '
      'elegidos sobre el mismo desarrollo: no es nested CV y puede ser optimista. Prueba queda fuera de ajuste '
      'y selección, aunque la exploración inicial vio los datos completos.')
    p('Adult conserva registros repetidos; existen 19 patrones de predictores compartidos entre desarrollo '
      'y prueba. Sin identificador de persona no se garantiza independencia individual. En Ames, la imputación '
      'modal sigue la base de la consigna, pero algunos faltantes pueden representar ausencia de un atributo; '
      'una adaptación del dominio requiere revisar su diccionario antes de cambiar esa decisión.')
    h('Reproducir sin perder avances')
    p('Abrir notebooks/02_punto10_resultados.ipynb para leer sin entrenar. README explica instalación, pruebas '
      'y ejecución. Se guardan semillas, particiones, versiones, parámetros, predicciones, snapshots y modelos. '
      'La versión ejecutada está en reports/codigo_ejecutado; la versión actual agrega validación de huellas '
      'para impedir mezclar corridas. Si cambia el experimento se usa otra carpeta; no se borran resultados.')
    p('evaluate_model conserva el aporte de Yuri Vielma (6b77f91). explain_model y plot_learning_curves son '
      'funciones del integrador. P1 fue integrado con modo compatible y P5 encapsulado; P7 aún no fue recibido. La corrida original se conserva. '
      'Cada integrante debe poder explicar las decisiones y las conclusiones. '
      'La reflexión profesional de p. 11 no se inventó. No se realizó envío al campus.', 'SmallNote')
    def footer(canvas, doc):
        canvas.setFont('Helvetica',7)
        canvas.setFillColor(colors.HexColor('#586b79'))
        canvas.drawString(44,25,'Punto 10 · Informe técnico · Corrida 28/11/2026')
        canvas.drawRightString(A4[0]-44,25,f'{doc.page} / 4')
    doc=SimpleDocTemplate(str(REPORTS/'reporte_punto10.pdf'),pagesize=A4,
                         rightMargin=44,leftMargin=44,topMargin=35,bottomMargin=40)
    doc.build(story,onFirstPage=footer,onLaterPages=footer)


if __name__ == '__main__':
    notebook()
    pdf()
    print('Notebook lector y PDF preparados sin entrenamiento.')
