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
    verificar_insumos()
    cells = []
    def md(text):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": text})
    def code(text):
        cells.append({"cell_type": "code", "metadata": {}, "source": text,
                      "execution_count": None, "outputs": []})
    md("# Punto 10 - recorrido de los datos a los resultados\n\n"
       "**Este notebook es un lector: Ejecutar todo no entrena ni consume horas de modelos.** "
       "Los resultados provienen de la corrida guardada del 28/11/2026. "
       "El programa que los calculó está en `reports/codigo_ejecutado/`; la versión actual "
       "de `src/punto10.py` incorpora controles adicionales de reanudación.\n\n"
       "Recorrido: **I explorar → II preparar → III comparar → IV optimizar → V validar → VI interpretar → VII comunicar.** "
       "Fuente de requisitos: examen local F0048 pp. 8-10. Implementación del proyecto integrador.")
    code("from pathlib import Path\nimport json\nimport pandas as pd\nfrom IPython.display import display, Image, Markdown\n"
         "root = Path.cwd()\nif not (root / 'reports').is_dir():\n    root = root.parent\n"
         "assert (root / 'reports').is_dir(), 'Abrir desde la carpeta del proyecto o notebooks'\n"
         "reports = root / 'reports'\ndef leer(dataset, archivo):\n    return pd.read_csv(reports / dataset / archivo)\n"
         "def mostrar_json(ruta):\n    display(json.loads(ruta.read_text(encoding='utf-8')))\n"
         "mostrar_json(reports / 'entorno.json')")
    md("## I. Explorar\n\nAdult: 48.842 filas, 14 predictores; objetivo 1 = ingreso >50K. "
       "Ames: 1.460 filas, 79 predictores después de excluir `Id`. Los originales se conservan. "
       "Las relaciones describen asociaciones, no causalidad. Los ceros no se convierten en faltantes.")
    code("for dataset in ['adult', 'ames']:\n    display(Markdown('### ' + dataset.title()))\n"
         "    display(leer(dataset, 'perfil.csv'))\n    display(Image(filename=str(reports/dataset/'objetivo.png')))\n"
         "display(leer('adult', 'ceros.csv'))\ndisplay(leer('adult', 'ocupacion.csv'))\n"
         "display(Image(filename=str(reports/'ames'/'relaciones_ames.png')))")
    md("## II. Preparar sin aprender de prueba\n\n"
       "Separamos 80% para desarrollo y 20% para prueba, con semilla 42 y estratificación en Adult. "
       "Dentro de cada fold: números → mediana → estandarización; categorías → moda → one-hot. "
       "`ColumnTransformer` une las columnas y `Pipeline` agrega el modelo. "
       "SVR/MLP de Ames escalan el objetivo dentro de cada ajuste y devuelven precios en la escala original. "
       "No eliminamos automáticamente valores extremos. La exploración previa vio todos los datos.")
    code("for dataset in ['adult', 'ames']:\n    mostrar_json(reports/dataset/'particion.json')")
    md("## III. Comparar familias\n\nSVM, Random Forest, Gradient Boosting y MLP. "
       "La SVM de Adult es lineal para acotar cómputo; Ames usa SVR con kernel RBF. "
       "La comparación no agota las variantes de cada familia. Los valores siguientes son el espacio "
       "disponible; se probaron cuatro combinaciones por familia.")
    code("for dataset in ['adult', 'ames']:\n    mostrar_json(reports/dataset/'espacios_busqueda.json')")
    md("## IV. Optimizar\n\n`RandomizedSearchCV`: cuatro combinaciones, tres folds, semilla 42. "
       "Adult selecciona por mayor AUC; Ames por menor RMSE. sklearn guarda el RMSE de búsqueda "
       "con signo negativo para poder maximizar el score. Test no participa en esta elección.")
    code("for dataset in ['adult', 'ames']:\n    mostrar_json(reports/dataset/'seleccion.json')\n"
         "    mostrar_json(reports/dataset/'GradientBoosting_ajuste.json')")
    md("## V. Validar\n\nLa función `evaluate_model` de Yuri devuelve media y desvío de cinco folds. "
       "Esta CV se hace después de elegir parámetros sobre el mismo desarrollo: puede ser optimista "
       "y no es validación anidada. Las columnas `test_` evalúan la partición separada. "
       "Un desvío entre folds no equivale a un intervalo de confianza.")
    code("for dataset in ['adult', 'ames']:\n    display(Markdown('### ' + dataset.title()))\n"
         "    display(leer(dataset, 'comparacion.csv'))\n    mostrar_json(reports/dataset/'baseline.json')")
    md("## VI. Interpretar\n\nLa permutación mide cuánto empeora el score al desordenar una columna "
       "original. No mide causalidad; variables relacionadas pueden compartir importancia. "
       "Las curvas vuelven a ajustar el pipeline con distintos tamaños, manteniendo parámetros. "
       "En Adult la distancia entre entrenamiento y validación se reduce. En Ames queda una "
       "distancia amplia: el ajuste de entrenamiento es mejor que la generalización.")
    code("for dataset in ['adult', 'ames']:\n    display(Markdown('### ' + dataset.title()))\n"
         "    display(Image(filename=str(reports/dataset/'importancia.png')))\n"
         "    display(Image(filename=str(reports/dataset/'curvas.png')))")
    md("## VII. Comunicar y continuar\n\nGradient Boosting fue elegido en ambos problemas por CV3. "
       "Consultar `reports/reporte_punto10.pdf` para las tablas y la conclusión técnica. "
       "Los resultados son de una búsqueda acotada y una partición fija; no acreditan superioridad universal.\n\n"
       "**Antes de entregar:** el grupo revisa las interpretaciones y contrasta las funciones de integración "
       "P7 cuando llegue el aporte; P1 ya tiene modo compatible integrado. La reflexión profesional de p. 11 debe "
       "aportarla el grupo, no se inventa aquí.\n\n"
       "**Para repetir:** leer README. Si los datos, el código o el entorno cambian, usar otra carpeta "
       "de experimento. No borrar resultados existentes para forzar una corrida. "
       "No superar dos horas de VM encendida sin autorización explícita; el notebook lector no entrena.")
    obj = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    for i, cell in enumerate(cells):
        cell["id"] = f"punto10-{i:02d}"
    (ROOT/'notebooks/02_punto10_resultados.ipynb').write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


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
