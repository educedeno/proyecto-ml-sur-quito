"""Convierte un script en formato '# %%' (celdas) a .ipynb.

Uso: python tools/py2nb.py notebooks/02_eda.py
"""
import re
import sys
from pathlib import Path

import nbformat

src_path = Path(sys.argv[1])
src = src_path.read_text(encoding="utf-8")
cells = []
for block in re.split(r"^# %%", src, flags=re.M)[1:]:
    if block.startswith(" [markdown]"):
        body = block[len(" [markdown]"):].strip("\n")
        lines = [l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.splitlines()]
        cells.append(nbformat.v4.new_markdown_cell("\n".join(lines)))
    else:
        cells.append(nbformat.v4.new_code_cell(block.strip("\n")))
nb = nbformat.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"}})
out = src_path.with_suffix(".ipynb")
nbformat.write(nb, out)
print(f"{out} ({len(cells)} celdas)")
