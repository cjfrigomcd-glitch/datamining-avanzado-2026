"""Crea copias integradas de las mini-prácticas, sin editar los originales ni entrenar."""
from pathlib import Path
import json
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]


def load(relative, title):
    """Lee el aporte y antepone procedencia y acceso al toolkit común."""
    nb = nbf.read(ROOT / relative, as_version=4)
    for cell in nb.cells:
        if cell.cell_type == 'code':
            cell.outputs = []
            cell.execution_count = None
    nb.cells[:0] = [nbf.v4.new_markdown_cell(
        f'# {title}\n\nCopia de integración del aporte `{relative}` recibido en commit '
        '`a772e06`. El original se conserva. Las correcciones se detallan en '
        '`reports/revision_aportes.md`. Este notebook sí realiza la mini-práctica; '
        'no vuelve a entrenar Adult/Ames.'), nbf.v4.new_code_cell(
        'from pathlib import Path\nimport sys\nroot = Path.cwd()\n'
        'if not (root / "src").exists():\n    root = root.parent\n'
        'sys.path.insert(0, str(root))\n'
        'out = root / "reports" / "aportes"\nout.mkdir(parents=True, exist_ok=True)')]
    return nb


def main():
    """Genera tres notebooks revisables con el orden original de las mini-prácticas."""
    nb = load('EJ 1/01_redes.ipynb', 'Ejercicio 1 - curvas con el toolkit común')
    # +2 por las celdas iniciales; índices siguientes remiten al notebook original.
    nb.cells[4 + 2].source = 'from src.toolkit import plot_learning_curves'
    nb.cells[5 + 2].source = ('### Paso 3: construir cada red\n\nCapas define las neuronas ocultas; alpha '
        'penaliza pesos grandes. max_iter=300 es un máximo, no una duración garantizada: '
        'el criterio de convergencia puede detener antes aun con early_stopping=False. '
        'El escalado se aprende dentro de cada fold mediante Pipeline.')
    nb.cells[7 + 2].source = ('### Paso 4: leer las curvas\n\nInformamos acierto de entrenamiento, '
        'validación y brecha. No etiquetamos automáticamente como subajuste a la peor red '
        'ni como sobreajuste a cualquier red que llegue a 100% en entrenamiento.')
    nb.cells[8 + 2].source = '''def lectura(curvas):
    """Recibe curva; devuelve una lectura descriptiva y la brecha final."""
    ultima = curvas.iloc[-1]
    brecha = float(ultima['train'] - ultima['valid'])
    return 'comparar nivel, brecha y evolución de la curva', brecha'''
    nb.cells[9 + 2].source = ('### Paso 5: tres arquitecturas\n\nBaja: (5,), alpha=0.0001. '
        'Media: (32,), alpha=0.0001. Alta: (128,64), alpha=0 para cumplir '
        'el pedido de ausencia de penalización L2. Esta última cambia respecto del '
        'aporte recibido (alpha=0.000001); sus cifras anteriores no se reutilizan.')
    nb.cells[10 + 2].source = nb.cells[10 + 2].source.replace('1e-6', '0.0')
    nb.cells[12 + 2].source = nb.cells[12 + 2].source.replace(
        'plot_learning_curves(modelo, X, y)', 'plot_learning_curves(modelo, X, y, formato="p1")').replace(
        '    plt.show()', '    fig.savefig(out / f"red_{nombre}.png", dpi=130)\n    plt.show()')
    nb.cells[14 + 2].source = '''tabla = pd.DataFrame(filas).set_index('arquitectura')
tabla.to_csv(out / 'redes.csv')
display(tabla.round(4))
print('Parámetros (incluye sesgos):', {
    nombre: sum((a + 1) * b for a, b in zip(
        [64] + list(modelo.named_steps['red'].hidden_layer_sizes),
        list(modelo.named_steps['red'].hidden_layer_sizes) + [10]))
    for nombre, modelo in redes.items()})'''
    nb.cells[15 + 2].source = ('## Interpretación que debe revisar el grupo\n\nComparar el nivel de '
        'entrenamiento de la red pequeña con las otras y observar si mejora con más datos. '
        'Una brecha positiva indica peor resultado en validación; no demuestra por sí sola '
        'memorización ni permite atribuir toda la diferencia a capacidad. Convergencia, '
        'regularización y tamaño también intervienen. Si aparecen avisos de convergencia '
        'al llegar a 300 iteraciones, las curvas describen ese presupuesto limitado; '
        'no se puede atribuir toda la diferencia a capacidad. La tabla se calcula arriba, sin '
        'forzar categorías mediante umbrales elegidos después de ver el resultado.')
    nbf.write(nb, ROOT / 'notebooks/03_redes_integrado.ipynb')

    nb = load('EJ 3/03_svm.ipynb', 'Ejercicio 3 - fronteras SVM')
    nb.cells[5 + 2].source = nb.cells[5 + 2].source.replace(
        'que están justo en el borde y sostienen la frontera de decisión.',
        'que determinan la solución; pueden estar sobre el margen, dentro de él o mal clasificados.')
    nb.cells[7 + 2].source = nb.cells[7 + 2].source.replace(
        '    x0, x1', '    """Recibe eje, SVC ajustado y datos 2D; dibuja frontera y soportes."""\n    x0, x1')
    nb.cells[11 + 2].source = nb.cells[11 + 2].source.replace('plt.show()', 'fig.savefig(out / "svm_lineal.png", dpi=130)\nplt.show()')
    nb.cells[13 + 2].source = nb.cells[13 + 2].source.replace('    plt.show()', '    fig.savefig(out / f"svm_{kernel}.png", dpi=130)\n    plt.show()')
    nb.cells[15 + 2].source += '\ntabla.to_csv(out / "svm_soportes.csv", index=False)'
    nb.cells[16 + 2].source = ('## Qué permite concluir esta mini-práctica\n\nLa tabla describe '
        'cuántos vectores soporte utiliza cada combinación sobre los mismos 300 datos. '
        'El mínimo de soportes no equivale a mejor precisión en datos nuevos ni a menor '
        'tiempo medido: no se estimaron esas magnitudes. La práctica muestra cómo C y gamma '
        'modifican la frontera; el punto 10 elige mediante validación cruzada. '
        'En un kernel lineal gamma no interviene.')
    nbf.write(nb, ROOT / 'notebooks/04_svm_revisado.ipynb')

    nb = nbf.v4.new_notebook(cells=[
        nbf.v4.new_markdown_cell('# Ejercicio 5 - proyecciones reutilizables\n\n'
            'Adaptación de `EJ 5/05_dimension.ipynb`, commit a772e06, preservado. '
            'Los pasos PCA, Kernel PCA y t-SNE quedan encapsulados en `src/toolkit.py`.'),
        nbf.v4.new_code_cell('from pathlib import Path\nimport sys\nroot = Path.cwd()\n'
            'if not (root / "src").exists():\n    root = root.parent\n'
            'sys.path.insert(0, str(root))\nimport pandas as pd\nimport matplotlib.pyplot as plt\n'
            'from sklearn.datasets import load_digits\nfrom src.toolkit import explore_2d\n'
            'out = root / "reports/aportes"\nout.mkdir(parents=True, exist_ok=True)'),
        nbf.v4.new_markdown_cell('## Datos y proyecciones\n\nLa función estandariza los píxeles '
            'y ajusta las tres proyecciones. Las etiquetas solo colorean. Perplejidad 30 es '
            'la elección de este experimento, no un máximo universal.'),
        nbf.v4.new_code_cell('X, y = load_digits(return_X_y=True)\n'
            'fig = explore_2d(X, labels=y)\nfig.savefig(out / "digits_2d.png", dpi=130)\nplt.show()\n'
            'tabla = pd.DataFrame({"componente": ["PC1", "PC2"], "varianza": fig.pca_variance})\n'
            'tabla.loc[2] = ["PC1+PC2", fig.pca_variance.sum()]\n'
            'tabla.to_csv(out / "pca_varianza.csv", index=False)\ndisplay(tabla)'),
        nbf.v4.new_markdown_cell('## Lectura y límites\n\nEl porcentaje PCA es varianza de los '
            'píxeles estandarizados, no porcentaje de toda la información útil para clasificar. '
            'Comparar la mezcla de colores dentro de cada panel; una separación visual no mide '
            'desempeño predictivo. Las islas no prueban grupos reales y UMAP no preserva siempre '
            'mejor la estructura global que t-SNE. Fuente local: Cap. 16 Visualizacion_moderna, '
            'pp. 6-8 (F0023). En Adult/Ames explore_2d es opcional y no se añade por rutina '
            'a los resultados del punto 10.')])
    nbf.write(nb, ROOT / 'notebooks/05_dimension_integrado.ipynb')


if __name__ == '__main__':
    main()
