"""Proyecto Ruta: medición de tiempos de los algoritmos de las secciones 16, 17 y 19.

Se corre con: python medir_ruta.py
Escribe mediciones_ruta.csv (una fila por repetición) y medianas_ruta.csv (una por tamaño).
El barrido del peor caso del voraz (secciones 19.3 y 19.5) va aparte, en mediciones_peor_caso.csv
y medianas_peor_caso.csv. Para medir solo ese, sin sobrescribir los otros: python medir_ruta.py peor
El experimento de V3 (sección 29.5) va aparte: python medir_ruta.py dag
escribe mediciones_dag.csv y medianas_dag.csv y, con comparar_dag.py, razones_dag.csv.
El tiempo del exacto de V2 (sección 33) va aparte: python medir_ruta.py v2
escribe mediciones_v2.csv y medianas_v2.csv.
El voraz ponderado de V1 y la heurística de V3 con el desempate de la guía (segunda entrega) van aparte:
python medir_ruta.py ponderado escribe mediciones_ponderado.csv y medianas_ponderado.csv.

Se miden las mismas implementaciones en Python puro que se analizaron, sin vectorizar,
para que las curvas se puedan comparar con los T(n) deducidos.
"""

import csv
import gc
import math
import platform
import random
import statistics
import sys
import time
from pathlib import Path

from algoritmos_ruta import (
    cobertura_min_costo,
    dp_cadena,
    exacto_dag,
    fuerza_bruta_cadena,
    heuristica_dag,
    heuristica_dag_guia,
    ruta_mas_larga,
    v2_exacto,
    voraz_cobertura,
    voraz_cobertura_conteos,
    voraz_cobertura_ponderada,
)
import comparar_dag
from generadores_ruta import (
    InstanciaV2,
    cobertura_con_unitarios,
    costos_independientes,
    generar_cadena,
    generar_cobertura,
    generar_dag,
    peor_caso_voraz,
)
from rutas import SALIDA

REPETICIONES = 5
REPETICIONES_FB_GRANDE = 3  # fuerza bruta con n = 20 y n = 22
P_COBERTURA = 0.23  # el p del JSON (sección 23.2)

DP_B_FIJO = 1000
DP_N_CON_B_FIJO = [100, 200, 400, 800, 1600, 3200]
DP_N_FIJO = 500
DP_B_CON_N_FIJO = [500, 1000, 2000, 4000, 8000]
VORAZ_R_FIJO = 12
VORAZ_N_CON_R_FIJO = [400, 800, 1600, 3200, 6400, 12800]
VORAZ_N_FIJO = 200
VORAZ_R_CON_N_FIJO = [12, 24, 48, 96, 192]
FB_N = [10, 12, 14, 16, 18, 20, 22]
PEOR_R = [16, 32, 64, 128, 256]  # peor_caso_voraz(r / 2), así que N = 2r
DAG_N_EXACTO = [10, 12, 14, 16, 18, 20, 22]  # m = 2n
DAG_N_HEURISTICA = [100, 200, 400, 800, 1600, 3200]  # m = 2n
DAG_N_RUTA = [1000, 2000, 4000, 8000, 16000, 32000]  # m = 3n
PONDERADO_N = [400, 800, 1600, 3200, 6400, 12800]   # con r = VORAZ_R_FIJO
PONDERADO_R = [12, 24, 48, 96, 192]                  # con N = VORAZ_N_FIJO
PONDERADO_A_MAXIMO = 10                              # costos de auditoría uniformes en 1..10
V2_ETAPAS = 50                          # n, las mismas etapas en todos los puntos
V2_CANDIDATOS = 40                      # N
V2_R = [8, 10, 12, 14, 16, 18]          # con B_c = V2_BC_FIJO
V2_BC_FIJO = 200
V2_R_FIJO = 12
V2_BC = list(range(200, 3201, 200))     # con r = V2_R_FIJO
V2_A_MAXIMO = 10                        # costos de auditoría uniformes en 1..V2_A_MAXIMO

CARPETA = SALIDA
ARCHIVO_MEDICIONES = CARPETA / "mediciones_ruta.csv"
ARCHIVO_MEDIANAS = CARPETA / "medianas_ruta.csv"
ARCHIVO_MEDICIONES_PEOR = CARPETA / "mediciones_peor_caso.csv"
ARCHIVO_MEDIANAS_PEOR = CARPETA / "medianas_peor_caso.csv"
ARCHIVO_MEDICIONES_DAG = CARPETA / "mediciones_dag.csv"
ARCHIVO_MEDIANAS_DAG = CARPETA / "medianas_dag.csv"
ARCHIVO_MEDICIONES_V2 = CARPETA / "mediciones_v2.csv"
ARCHIVO_MEDIANAS_V2 = CARPETA / "medianas_v2.csv"
ARCHIVO_MEDICIONES_PONDERADO = CARPETA / "mediciones_ponderado.csv"
ARCHIVO_MEDIANAS_PONDERADO = CARPETA / "medianas_ponderado.csv"


def semilla(algoritmo: str, n: int, parametro: int) -> random.Random:
    """Generador con semilla fija por tamaño: la misma terna da siempre la misma instancia."""
    return random.Random(f"{algoritmo}-{n}-{parametro}")


def cronometrar(funcion, *argumentos) -> tuple[float, object]:
    """Segundos de una sola llamada y su resultado, con time.perf_counter y el recolector apagado."""
    gc.collect()
    gc.disable()
    try:
        inicio = time.perf_counter()
        resultado = funcion(*argumentos)
        return time.perf_counter() - inicio, resultado
    finally:
        gc.enable()


def casos() -> list[tuple[str, int, int, int, object, tuple]]:
    """Lista de (algoritmo, n, B o r, repeticiones, función, argumentos) en el orden de medición."""
    lista = []
    for n in DP_N_CON_B_FIJO:
        inst = generar_cadena(n, semilla("dp_cadena", n, DP_B_FIJO))
        lista.append(("dp_cadena", n, DP_B_FIJO, REPETICIONES, dp_cadena, (inst.c, inst.d, DP_B_FIJO)))
    for B in DP_B_CON_N_FIJO:
        inst = generar_cadena(DP_N_FIJO, semilla("dp_cadena", DP_N_FIJO, B))
        lista.append(("dp_cadena", DP_N_FIJO, B, REPETICIONES, dp_cadena, (inst.c, inst.d, B)))
    for n in VORAZ_N_CON_R_FIJO:
        inst = generar_cobertura(n, VORAZ_R_FIJO, P_COBERTURA, semilla("voraz_cobertura", n, VORAZ_R_FIJO))
        lista.append(("voraz_cobertura", n, VORAZ_R_FIJO, REPETICIONES, voraz_cobertura, (inst.S, inst.r)))
    for r in VORAZ_R_CON_N_FIJO:
        inst = generar_cobertura(VORAZ_N_FIJO, r, P_COBERTURA, semilla("voraz_cobertura", VORAZ_N_FIJO, r))
        lista.append(("voraz_cobertura", VORAZ_N_FIJO, r, REPETICIONES, voraz_cobertura, (inst.S, inst.r)))
    for n in FB_N:
        inst = generar_cadena(n, semilla("fuerza_bruta_cadena", n, 0))
        repeticiones = REPETICIONES_FB_GRANDE if n >= 20 else REPETICIONES
        lista.append(("fuerza_bruta_cadena", n, inst.B, repeticiones, fuerza_bruta_cadena, (inst.c, inst.d, inst.B)))
    return lista


def casos_peor_caso() -> list[tuple[str, int, int, int, object, tuple]]:
    """Los dos voraces sobre la misma instancia de peor caso de cada tamaño. No hay semilla."""
    lista = []
    for r in PEOR_R:
        inst = peor_caso_voraz(r // 2)
        for algoritmo, funcion in (("voraz_cobertura", voraz_cobertura), ("voraz_conteos", voraz_cobertura_conteos)):
            lista.append((algoritmo, len(inst.S), r, REPETICIONES, funcion, (inst.S, inst.r)))
    return lista


def medir(lista: list, archivo_mediciones: Path, archivo_medianas: Path) -> None:
    """Cronometra cada caso de la lista y escribe sus dos CSV."""
    filas = []
    medianas = []
    for algoritmo, n, parametro, repeticiones, funcion, argumentos in lista:
        tiempos = []
        for repeticion in range(1, repeticiones + 1):
            segundos, resultado = cronometrar(funcion, *argumentos)
            tiempos.append(segundos)
            filas.append([algoritmo, n, parametro, repeticion, f"{segundos:.6f}"])
        mediana = statistics.median(tiempos)
        # El costo del voraz es Θ(r + k·(N + σ)) (sección 19.3): se guardan k y σ para normalizarlo.
        k = sigma = ""
        if funcion in (voraz_cobertura, voraz_cobertura_conteos):
            k = len(resultado)
            sigma = sum(len(s) for s in argumentos[0])
        medianas.append([algoritmo, n, parametro, repeticiones, f"{mediana:.6f}", k, sigma])
        extra = f"  k = {k}  σ = {sigma}" if k != "" else ""
        print(f"{algoritmo:20} n = {n:6}  B o r = {parametro:5}  mediana = {mediana:.4f} s{extra}", flush=True)

    with archivo_mediciones.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(["algoritmo", "n", "B o r", "repeticion", "segundos"])
        escritor.writerows(filas)
    with archivo_medianas.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(["algoritmo", "n", "B o r", "repeticiones", "mediana_segundos", "k", "sigma"])
        escritor.writerows(medianas)
    print(f"\nGuardado en {archivo_mediciones.name} y {archivo_medianas.name}")


def subconjuntos_factibles(c: list[int], B: int) -> int:
    """F: cuántos subconjuntos tienen costo total <= B. Se cuenta con una DP, sin enumerarlos."""
    formas = [1] + [0] * B
    for ci in c:
        for b in range(B, ci - 1, -1):
            formas[b] += formas[b - ci]
    return sum(formas)


def casos_dag() -> list[tuple[str, int, int, object]]:
    """(algoritmo, n, m, instancia) de V3: una instancia de generar_dag por algoritmo y tamaño."""
    lista = []
    for algoritmo, tamanos, aristas_por_etapa in (("exacto_dag", DAG_N_EXACTO, 2),
                                                  ("heuristica_dag", DAG_N_HEURISTICA, 2),
                                                  ("ruta_mas_larga", DAG_N_RUTA, 3)):
        for n in tamanos:
            m = aristas_por_etapa * n
            lista.append((algoritmo, n, m, generar_dag(n, m, semilla(algoritmo, n, m))))
    return lista


def medir_dag() -> None:
    """V3: el exacto, la heurística y RUTA-MÁS-LARGA (sin acelerar nada) sobre DAG por capas.

    En las medianas van, además, m, B, la L obtenida y, según el algoritmo: k = etapas aceleradas,
    F = subconjuntos factibles (el exacto es Θ(n·2^n + F·(n + m))) y la L de la heurística sobre la
    misma instancia del exacto, que no se cronometra.
    """
    filas = []
    medianas = []
    for algoritmo, n, m, inst in casos_dag():
        if algoritmo == "ruta_mas_larga":
            funcion, argumentos = ruta_mas_larga, (inst.t, inst.d, inst.E, [False] * (n + 1))
        else:
            funcion = exacto_dag if algoritmo == "exacto_dag" else heuristica_dag
            argumentos = (inst.t, inst.c, inst.d, inst.E, inst.B)
        tiempos = []
        for repeticion in range(1, REPETICIONES + 1):
            segundos, resultado = cronometrar(funcion, *argumentos)
            tiempos.append(segundos)
            filas.append([algoritmo, n, m, repeticion, f"{segundos:.6f}"])
        mediana = statistics.median(tiempos)
        L = resultado[0]
        k = F = L_h = ""
        if algoritmo != "ruta_mas_larga":
            k = len(resultado[1])
        if algoritmo == "exacto_dag":
            F = subconjuntos_factibles(inst.c, inst.B)
            L_h = heuristica_dag(*argumentos)[0]
        medianas.append([algoritmo, n, m, inst.B, REPETICIONES, f"{mediana:.6f}", L, k, F, L_h])
        print(f"{algoritmo:16} n = {n:6}  m = {m:6}  mediana = {mediana:.4f} s  L = {L}  "
              f"k = {k}  F = {F}  L heur = {L_h}", flush=True)

    with ARCHIVO_MEDICIONES_DAG.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(["algoritmo", "n", "m", "repeticion", "segundos"])
        escritor.writerows(filas)
    with ARCHIVO_MEDIANAS_DAG.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(["algoritmo", "n", "m", "B", "repeticiones", "mediana_segundos", "L", "k", "F",
                           "L_heuristica"])
        escritor.writerows(medianas)
    print(f"\nGuardado en {ARCHIVO_MEDICIONES_DAG.name} y {ARCHIVO_MEDIANAS_DAG.name}\n")
    comparar_dag.main()


def instancia_v2(serie: str, r: int, Bc: int) -> InstanciaV2:
    """Instancia de V2 para medir. Las etapas no cambian y la cobertura depende solo de serie y r.

    serie = "con_unitarios": α = 2^r. Cualquier otra: cobertura de generar_cobertura.
    """
    etapas = generar_cadena(V2_ETAPAS, semilla("v2_etapas", V2_ETAPAS, 0), correlacion="correlada")
    generar = cobertura_con_unitarios if serie == "con_unitarios" else generar_cobertura
    tipo = "con_unitarios" if serie == "con_unitarios" else "aleatoria"
    S = generar(V2_CANDIDATOS, r, P_COBERTURA, semilla(f"v2_categorias_{tipo}", V2_CANDIDATOS, r)).S
    a = costos_independientes(V2_CANDIDATOS, semilla(f"v2_costos_{tipo}", V2_CANDIDATOS, r), V2_A_MAXIMO)
    return InstanciaV2(etapas.c, etapas.d, S, a, r, Bc)


def casos_v2() -> list[tuple[str, InstanciaV2]]:
    """(serie, instancia): el barrido de r en dos series y el de B_c."""
    lista = [(serie, instancia_v2(serie, r, V2_BC_FIJO)) for serie in ("aleatoria", "con_unitarios") for r in V2_R]
    return lista + [("presupuesto", instancia_v2("presupuesto", V2_R_FIJO, Bc)) for Bc in V2_BC]


def medir_v2() -> None:
    """V2: el exacto completo y, aparte, solo su primera fase (la DP sobre máscaras).

    En las medianas van además a*, σ = Σ|S_j| y α = máscaras alcanzables, calculados fuera del
    cronómetro, porque el exacto es Θ(2^r + σ + α·N + n·(B_c - a* + 1)).
    """
    filas = []
    medianas = []
    for serie, inst in casos_v2():
        f = cobertura_min_costo(inst.S, inst.a, inst.r)[0]
        a_estrella, sigma = f[-1], sum(len(s) for s in inst.S)
        alfa = sum(x < math.inf for x in f)
        for funcion, argumentos in ((v2_exacto, (inst.c, inst.d, inst.S, inst.a, inst.r, inst.Bc)),
                                    (cobertura_min_costo, (inst.S, inst.a, inst.r))):
            tiempos = []
            for repeticion in range(1, REPETICIONES + 1):
                segundos, _ = cronometrar(funcion, *argumentos)
                tiempos.append(segundos)
                filas.append([serie, funcion.__name__, inst.r, inst.Bc, repeticion, f"{segundos:.6f}"])
            mediana = statistics.median(tiempos)
            medianas.append([serie, funcion.__name__, len(inst.c), len(inst.S), inst.r, inst.Bc, REPETICIONES,
                             f"{mediana:.6f}", a_estrella, sigma, alfa])
            print(f"{serie:13} {funcion.__name__:19} r = {inst.r:2}  B_c = {inst.Bc:4}  mediana = {mediana:.4f} s  "
                  f"a* = {a_estrella}  sigma = {sigma}  alfa = {alfa}", flush=True)

    with ARCHIVO_MEDICIONES_V2.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(["serie", "funcion", "r", "Bc", "repeticion", "segundos"])
        escritor.writerows(filas)
    with ARCHIVO_MEDIANAS_V2.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(["serie", "funcion", "n", "N", "r", "Bc", "repeticiones", "mediana_segundos",
                           "a_estrella", "sigma", "alfa"])
        escritor.writerows(medianas)
    print(f"\nGuardado en {ARCHIVO_MEDICIONES_V2.name} y {ARCHIVO_MEDIANAS_V2.name}")


def casos_ponderado() -> list[tuple[str, int, int, object, tuple]]:
    """(algoritmo, n, r o m, función, argumentos): V1 ponderado en dos barridos y la heurística de la guía en V3.

    El voraz ponderado usa la misma cobertura que el voraz sin costos (sección 19) y costos de
    auditoría uniformes en 1..PONDERADO_A_MAXIMO. La heurística de la guía corre sobre las mismas
    instancias de V3 que heuristica_dag (misma semilla), así que sus tiempos son comparables.
    """
    lista = []
    for n, r in [(n, VORAZ_R_FIJO) for n in PONDERADO_N] + [(VORAZ_N_FIJO, r) for r in PONDERADO_R]:
        inst = generar_cobertura(n, r, P_COBERTURA, semilla("voraz_cobertura", n, r))
        a = costos_independientes(n, semilla("ponderado_costos", n, r), PONDERADO_A_MAXIMO)
        lista.append(("voraz_ponderado", n, r, voraz_cobertura_ponderada, (inst.S, a, r)))
    for n in DAG_N_HEURISTICA:
        m = 2 * n
        inst = generar_dag(n, m, semilla("heuristica_dag", n, m))
        lista.append(("heuristica_guia", n, m, heuristica_dag_guia, (inst.t, inst.c, inst.d, inst.E, inst.B)))
    return lista


def medir_ponderado() -> None:
    """V1 ponderado y la heurística de la guía: tiempo, k, σ (o m) y la T dominante de cada caso.

    T es r + k·(N + σ) para el voraz ponderado (sección 26) y (k + 1)·(n + m) para la heurística
    de V3 (sección 29), con k = |C| o k = etapas aceleradas.
    """
    filas = []
    medianas = []
    for algoritmo, n, parametro, funcion, argumentos in casos_ponderado():
        tiempos = []
        for repeticion in range(1, REPETICIONES + 1):
            segundos, resultado = cronometrar(funcion, *argumentos)
            tiempos.append(segundos)
            filas.append([algoritmo, n, parametro, repeticion, f"{segundos:.6f}"])
        mediana = statistics.median(tiempos)
        if algoritmo == "voraz_ponderado":
            k, tamano = len(resultado), sum(len(s) for s in argumentos[0])
            T = parametro + k * (n + tamano)
        else:
            k, tamano = len(resultado[1]), parametro
            T = (k + 1) * (n + tamano)
        medianas.append([algoritmo, n, parametro, REPETICIONES, f"{mediana:.6f}", k, tamano, T])
        print(f"{algoritmo:16} n = {n:6}  r o m = {parametro:6}  mediana = {mediana:.4f} s  k = {k}  "
              f"σ o m = {tamano}  T = {T}", flush=True)

    with ARCHIVO_MEDICIONES_PONDERADO.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(["algoritmo", "n", "r o m", "repeticion", "segundos"])
        escritor.writerows(filas)
    with ARCHIVO_MEDIANAS_PONDERADO.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(["algoritmo", "n", "r o m", "repeticiones", "mediana_segundos", "k", "sigma_o_m", "T"])
        escritor.writerows(medianas)
    print(f"\nGuardado en {ARCHIVO_MEDICIONES_PONDERADO.name} y {ARCHIVO_MEDIANAS_PONDERADO.name}")


def main() -> None:
    modo = sys.argv[1:]
    if modo not in ([], ["peor"], ["dag"], ["v2"], ["ponderado"]):
        sys.exit("Uso: python medir_ruta.py [peor | dag | v2 | ponderado]")
    print(f"Python {platform.python_version()} en {platform.platform()}, {platform.processor()}")
    if not modo:
        medir(casos(), ARCHIVO_MEDICIONES, ARCHIVO_MEDIANAS)
    if modo in ([], ["peor"]):
        medir(casos_peor_caso(), ARCHIVO_MEDICIONES_PEOR, ARCHIVO_MEDIANAS_PEOR)
    if modo in ([], ["dag"]):
        medir_dag()
    if modo in ([], ["v2"]):
        medir_v2()
    if modo in ([], ["ponderado"]):
        medir_ponderado()


if __name__ == "__main__":
    sys.exit(main())
