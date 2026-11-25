"""Une las secciones (00-04) en el notebook final de entrega.

Uso: python tools/build_final.py  ->  notebooks/proyecto_ml_sur_quito.py y .ipynb
"""
import subprocess
import sys
from pathlib import Path

NB = Path(__file__).resolve().parents[1] / "notebooks"
partes = ["00_intro.py", "01_limpieza.py", "02_eda.py", "03_modelado.py", "04_cierre.py"]
salida = NB / "proyecto_ml_sur_quito.py"
salida.write_text("\n\n".join((NB / p).read_text(encoding="utf-8").strip() for p in partes) + "\n", encoding="utf-8")
subprocess.run([sys.executable, str(Path(__file__).parent / "py2nb.py"), str(salida)], check=True)
