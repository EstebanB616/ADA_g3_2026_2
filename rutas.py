"""Carpeta donde los scripts leen y escriben sus CSV y PNG.

Por defecto es la carpeta del proyecto, así que cada script suelto funciona como siempre.
ejecutar_todo.py define la variable de entorno RUTA_RESULTADOS para dejar todo en resultados/.
"""

import os
from pathlib import Path

PROYECTO = Path(__file__).parent
SALIDA = Path(os.environ.get("RUTA_RESULTADOS") or PROYECTO)
SALIDA.mkdir(parents=True, exist_ok=True)
