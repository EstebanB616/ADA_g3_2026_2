"""Carpetas del repositorio y carpeta donde los scripts leen y escriben sus CSV y PNG.

codigo/ (esta carpeta) tiene los .py; datos/ tiene el JSON del proyecto, el DAG base y las muestras; csv_informe/
tiene los CSV que cita el informe. Por defecto los scripts leen y escriben sus CSV en csv_informe/, así que cada
script suelto funciona como siempre. ejecutar_todo.py define la variable de entorno RUTA_RESULTADOS para dejar
todo en resultados/.
"""

import os
from pathlib import Path

CODIGO = Path(__file__).parent
RAIZ = CODIGO.parent
DATOS = RAIZ / "datos"
CSV_INFORME = RAIZ / "csv_informe"
SALIDA = Path(os.environ.get("RUTA_RESULTADOS") or CSV_INFORME)
SALIDA.mkdir(parents=True, exist_ok=True)
