"""Proyecto Ruta: corre las pruebas, las verificaciones, los experimentos, las mediciones y las gráficas.

Se corre con: python ejecutar_todo.py (desde codigo/, o con la ruta: python codigo/ejecutar_todo.py)
Todo queda en la carpeta resultados/ de la raíz del repositorio: los CSV, las gráficas en resultados/graficas/,
la salida de cada paso en un .txt y el resumen en resultados/resumen.txt. Los CSV de csv_informe/, que son los
que cita el documento, no se tocan.

Las mediciones de tiempo cambian de una corrida a otra: conviene no usar el equipo mientras corre.
Si un paso falla, se detiene ahí. Los pasos son independientes del directorio desde donde se llame.
"""

import importlib.util
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

CODIGO = Path(__file__).parent
RESULTADOS = CODIGO.parent / "resultados"
GRAFICAS = ("a_tiempo_vs_n", "b_dp_tiempo_vs_B", "c_cociente", "d_loglog", "e_semilog_fuerza_bruta",
            "f_peor_caso_voraz", "g_dag", "h_dag_cocientes", "i_dag_razones", "j_v2_perdida", "k_v2_tiempos", "l_ponderado")

# (nombre, argumentos de Python, archivos que debe escribir, comienzos de las líneas que van al resumen)
PASOS = [
    ("pruebas", ["-m", "unittest", "pruebas_ruta"], [], ("Ran ", "OK", "FAILED")),
    ("verificar_cota", ["verificar_cota.py"], [], ("Resumen de", "- el voraz", "- ninguna")),
    ("verificar_cota_ponderada", ["verificar_cota_ponderada.py"], ["cota_ponderada.csv"],
     ("Los dos métodos", "Con a_j = 1, el voraz")),
    ("comparar_v2", ["comparar_v2.py"], ["barrido_v2_json.csv", "sinteticas_v2.csv"], ("W <= piso", "Guardado en")),
    ("medir_ruta", ["medir_ruta.py"],  # incluye la comparación de V3 (comparar_dag.py)
     [f"{tipo}_{grupo}.csv" for grupo in ("ruta", "peor_caso", "dag", "v2", "ponderado") for tipo in ("mediciones", "medianas")]
     + ["razones_dag.csv"],
     ("DAG base", "  exacto    :", "  heurística:", "  media ")),
    ("graficar_ruta", ["graficar_ruta.py"],
     [f"graficas/{nombre}.png" for nombre in GRAFICAS]
     + [f"cocientes_{grupo}.csv" for grupo in ("ruta", "peor_caso", "dag", "v2", "ponderado")],
     ("Gráficas en",)),
]


def correr(nombre: str, argumentos: list[str], archivos: list[str], claves: tuple) -> tuple[bool, float, list[str]]:
    """Corre un paso, guarda su salida y comprueba que escribió sus archivos en esta corrida."""
    entorno = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1")
    entorno.pop("RUTA_RESULTADOS", None)
    if nombre != "pruebas":  # las pruebas no escriben nada y leen medianas_v2.csv de csv_informe/
        entorno["RUTA_RESULTADOS"] = str(RESULTADOS)
    registro = RESULTADOS / f"{nombre}.txt"
    marca = RESULTADOS / ".inicio"  # su fecha es la del comienzo del paso, según el mismo sistema de archivos
    marca.touch()
    inicio = time.perf_counter()
    with registro.open("w", encoding="utf-8") as salida:
        codigo = subprocess.run([sys.executable, *argumentos], cwd=CODIGO, env=entorno,
                                stdout=salida, stderr=subprocess.STDOUT).returncode
    segundos = time.perf_counter() - inicio
    lineas = registro.read_text(encoding="utf-8", errors="replace").splitlines()
    destacadas = [linea.strip() for linea in lineas if linea.startswith(claves)]
    if codigo != 0:
        return False, segundos, [f"terminó con código {codigo}; últimas líneas:", *lineas[-8:]]
    desde = marca.stat().st_mtime
    faltan = [a for a in archivos if not (RESULTADOS / a).is_file() or (RESULTADOS / a).stat().st_mtime < desde]
    if faltan:
        return False, segundos, [f"no escribió: {', '.join(faltan)}"]
    return True, segundos, destacadas


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    RESULTADOS.mkdir(exist_ok=True)
    hay_graficas = all(importlib.util.find_spec(m) for m in ("numpy", "matplotlib"))
    resumen = [f"ejecutar_todo.py, {datetime.now():%Y-%m-%d %H:%M}",
               f"Python {platform.python_version()} en {platform.platform()}", ""]
    print("\n".join(resumen), flush=True)

    def anotar(linea: str) -> None:
        resumen.append(linea)
        print(linea, flush=True)

    total = time.perf_counter()
    correcto = True
    escritos = []
    for numero, (nombre, argumentos, archivos, claves) in enumerate(PASOS, 1):
        if nombre == "graficar_ruta" and not hay_graficas:
            anotar(f"[{numero}/{len(PASOS)}] {nombre}: OMITIDO, faltan numpy o matplotlib "
                   f"(pip install -r requirements.txt)")
            correcto = False
            continue
        print(f"[{numero}/{len(PASOS)}] {nombre}... (salida en resultados/{nombre}.txt)", flush=True)
        bien, segundos, destacadas = correr(nombre, argumentos, archivos, claves)
        anotar(f"[{numero}/{len(PASOS)}] {nombre}: {'bien' if bien else 'FALLÓ'} en {segundos:.1f} s")
        for linea in destacadas:
            anotar(f"      {linea}")
        if not bien:
            correcto = False
            anotar("Se detuvo: los pasos siguientes no se corrieron.")
            break
        escritos += archivos
    (RESULTADOS / ".inicio").unlink(missing_ok=True)

    anotar("")
    anotar(f"Archivos escritos en resultados/: {sum(a.endswith('.csv') for a in escritos)} CSV, "
           f"{sum(a.endswith('.png') for a in escritos)} PNG")
    anotar(f"Tiempo total: {time.perf_counter() - total:.1f} s")
    anotar("TODO CORRECTO" if correcto else "HUBO PROBLEMAS (ver arriba)")
    (RESULTADOS / "resumen.txt").write_text("\n".join(resumen) + "\n", encoding="utf-8")
    return 0 if correcto else 1


if __name__ == "__main__":
    sys.exit(main())
