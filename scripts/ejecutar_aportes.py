"""Ejecuta solo mini-prácticas integradas, con el Python activo y un hilo por proceso."""
from pathlib import Path
import argparse
import importlib.metadata
import json
import os
import platform
import sys
import tempfile
import time
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager

ROOT = Path(__file__).resolve().parents[1]


def main():
    """Recibe números de mini-prácticas; guarda notebooks ejecutados y entorno local."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--ejercicios', nargs='+', choices=['1', '3', '5'], default=['1', '3', '5'])
    args = parser.parse_args()
    names = {'1': '03_redes_integrado', '3': '04_svm_revisado', '5': '05_dimension_integrado'}
    for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
        os.environ[key] = '1'
    os.environ['PYTHONUTF8'] = '1'
    with tempfile.TemporaryDirectory(prefix='dm-kernel-') as folder:
        spec = Path(folder) / 'dm-review'
        spec.mkdir()
        (spec / 'kernel.json').write_text(json.dumps({
            'argv': [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
            'display_name': 'Python revisión local', 'language': 'python'}), encoding='utf-8')
        for exercise in args.ejercicios:
            path = ROOT / 'notebooks' / (names[exercise] + '.ipynb')
            nb = nbformat.read(path, as_version=4)
            manager = KernelManager(kernel_name='dm-review',
                kernel_spec_manager=KernelSpecManager(kernel_dirs=[folder]))
            print('Ejecutando', path.name, flush=True)
            started = time.monotonic()
            try:
                NotebookClient(nb, km=manager, timeout=600,
                               resources={'metadata': {'path': str(ROOT)}}).execute()
            finally:
                if manager.has_kernel:
                    manager.shutdown_kernel(now=True)
            # Conservar advertencias y resultados sin publicar rutas personales.
            for cell in nb.cells:
                for output in cell.get('outputs', []):
                    if output.output_type == 'stream':
                        output.text = output.text.replace(sys.prefix, '[entorno local]')
            nb.metadata.kernelspec = {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}
            nbformat.write(nb, path)
            print('OK', path.name, round(time.monotonic() - started, 1), 'segundos', flush=True)
    out = ROOT / 'reports/aportes'
    out.mkdir(exist_ok=True)
    (out / 'entorno_local.json').write_text(json.dumps({
        'python': platform.python_version(), 'sistema': platform.system(),
        'ejercicios_ejecutados': args.ejercicios,
        'nota': 'Verificación local; no reejecuta ni reemplaza la corrida Adult/Ames del 28/11.',
        'paquetes': {name: importlib.metadata.version(name) for name in
            ['numpy', 'pandas', 'scipy', 'scikit-learn', 'matplotlib', 'nbclient', 'nbformat', 'ipykernel']}
    }, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
