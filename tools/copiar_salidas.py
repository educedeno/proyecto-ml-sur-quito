"""
Copia las salidas de un notebook ya ejecutado a otro regenerado desde las fuentes .py.

Sirve para corregir solo textos (celdas markdown) sin volver a ejecutar todo el notebook:
las celdas de código cuyo código es idéntico reciben las salidas ya calculadas.
Si alguna celda de código cambió, avisa y no copia (hay que ejecutar de nuevo).

Uso:
  python tools/copiar_salidas.py ejecutado.ipynb regenerado.ipynb
"""
import sys

import nbformat

ejec = nbformat.read(sys.argv[1], as_version=4)
nuevo = nbformat.read(sys.argv[2], as_version=4)
cod_e = [c for c in ejec.cells if c.cell_type == "code"]
cod_n = [c for c in nuevo.cells if c.cell_type == "code"]
if len(cod_e) != len(cod_n) or any(a.source != b.source for a, b in zip(cod_e, cod_n)):
    sys.exit("El código cambió: hay que ejecutar el notebook de nuevo.")
for a, b in zip(cod_e, cod_n):
    b.outputs, b.execution_count = a.outputs, a.execution_count
nuevo.metadata = ejec.metadata
nbformat.write(nuevo, sys.argv[2])
print(f"Salidas copiadas en {len(cod_n)} celdas de código -> {sys.argv[2]}")
