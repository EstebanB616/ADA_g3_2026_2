"""Proyecto Ruta: razón L heurística / L óptima de V3 (sección 29.5).

Se corre con: python comparar_dag.py   (medir_ruta.py dag también lo ejecuta)
Resuelve con los dos algoritmos el DAG base [D14] y 200 instancias de generar_dag con n uniforme en
10..14 y m = 2n, todas encadenadas desde la semilla 2026. Escribe razones_dag.csv, una fila por
instancia, e imprime la distribución de la razón. No mide tiempos.
"""

import csv
import random
import statistics
from fractions import Fraction

from algoritmos_ruta import exacto_dag, heuristica_dag, ruta_mas_larga
from generadores_ruta import InstanciaDAG, dag_base_v3, generar_dag
from rutas import SALIDA

SEMILLA = 2026
INSTANCIAS = 200
N_MINIMO = 10
N_MAXIMO = 14
ARCHIVO_RAZONES = SALIDA / "razones_dag.csv"
# Intervalos de la razón: (etiqueta, cota superior incluida). El primero es la razón exactamente 1.
INTERVALOS = [
    ("1", Fraction(1)),
    ("(1; 1,02]", Fraction(102, 100)),
    ("(1,02; 1,05]", Fraction(105, 100)),
    ("(1,05; 1,10]", Fraction(110, 100)),
    ("(1,10; 1,20]", Fraction(120, 100)),
    ("> 1,20", None),
]


def resolver(inst: InstanciaDAG) -> tuple[int, tuple[int, list[int]], tuple[int, list[int]]]:
    """(L sin acelerar, (L óptima, etapas), (L heurística, etapas))."""
    sin_acelerar = ruta_mas_larga(inst.t, inst.d, inst.E, [False] * (len(inst.t) + 1))[0]
    argumentos = (inst.t, inst.c, inst.d, inst.E, inst.B)
    return sin_acelerar, exacto_dag(*argumentos), heuristica_dag(*argumentos)


def instancias() -> list[InstanciaDAG]:
    azar = random.Random(SEMILLA)
    salida = []
    for _ in range(INSTANCIAS):
        n = azar.randint(N_MINIMO, N_MAXIMO)
        salida.append(generar_dag(n, 2 * n, azar))
    return salida


def contar_por_intervalo(razones: list[Fraction]) -> list[int]:
    conteos = [0] * len(INTERVALOS)
    for razon in razones:
        conteos[next(i for i, (_, tope) in enumerate(INTERVALOS) if tope is None or razon <= tope)] += 1
    return conteos


def base() -> None:
    inst = dag_base_v3()
    sin_acelerar, (optima, A), (heuristica, A_h) = resolver(inst)
    print(f"DAG base [D14]: n = {len(inst.t)}, m = {len(inst.E)}, B = {inst.B}, L sin acelerar = {sin_acelerar}")
    for nombre, L, etapas in (("exacto", optima, A), ("heurística", heuristica, A_h)):
        print(f"  {nombre:10}: L = {L}, costo = {sum(inst.c[i - 1] for i in etapas)}, etapas = {etapas}")
    print(f"  razón = {heuristica / optima:.4f}")


def aleatorias() -> None:
    filas = []
    razones = []
    for numero, inst in enumerate(instancias(), 1):
        sin_acelerar, (optima, _), (heuristica, _) = resolver(inst)
        assert optima <= heuristica <= sin_acelerar, f"resultado imposible: {inst}"
        razones.append(Fraction(heuristica, optima))
        filas.append([numero, len(inst.t), len(inst.E), inst.B, sin_acelerar, optima, heuristica,
                      f"{heuristica / optima:.6f}"])
    with ARCHIVO_RAZONES.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(["instancia", "n", "m", "B", "L_sin_acelerar", "L_optima", "L_heuristica", "razon"])
        escritor.writerows(filas)

    valores = [float(r) for r in razones]
    print(f"{INSTANCIAS} instancias con n de {N_MINIMO} a {N_MAXIMO} y m = 2n (semilla {SEMILLA})")
    for (etiqueta, _), cuantas in zip(INTERVALOS, contar_por_intervalo(razones)):
        print(f"  {etiqueta:14} {cuantas:4}  ({100 * cuantas / INSTANCIAS:.1f} %)")
    print(f"  media {statistics.mean(valores):.4f}, mediana {statistics.median(valores):.4f}, "
          f"máxima {max(valores):.4f}")
    for n in range(N_MINIMO, N_MAXIMO + 1):
        de_n = [float(r) for r, fila in zip(razones, filas) if fila[1] == n]
        print(f"  n = {n}: {len(de_n)} instancias, óptima en {sum(r == 1 for r in de_n)}, "
              f"media {statistics.mean(de_n):.4f}, máxima {max(de_n):.4f}")
    print(f"Guardado en {ARCHIVO_RAZONES.name}")


def main() -> None:
    base()
    aleatorias()


if __name__ == "__main__":
    main()
