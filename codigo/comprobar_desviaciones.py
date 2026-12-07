"""Proyecto Ruta: comprobaciones de las dos desviaciones de la sección 25.

Se corre con: python comprobar_desviaciones.py  (después de medir_ruta.py)
1. DP con B fijo: ¿por qué sube el costo por celda con n?
2. Voraz con N fijo: ¿por qué baja el costo por unidad de r + k(N + σ) con r?
"""

import csv
import statistics

from algoritmos_ruta import dp_cadena, dp_cadena_1d
from generadores_ruta import generar_cadena, generar_cobertura
from medir_ruta import P_COBERTURA, cronometrar, semilla
from rutas import SALIDA

B = 1000


def mediana(funcion, *argumentos) -> float:
    return statistics.median(cronometrar(funcion, *argumentos)[0] for _ in range(5))


def dp_conteo_exacto(c: list[int], d: list[int]) -> tuple[int, int, float]:
    """M y U de la sección 16.5 y la fracción de celdas con valor mayor que 256."""
    previa = [0] * (B + 1)
    M = U = grandes = 0
    for ci, di in zip(c, d):
        actual = previa[:]
        for b in range(B + 1):
            if ci <= b:
                M += 1
                v = previa[b - ci] + di
                if v > actual[b]:
                    actual[b] = v
                    U += 1
            grandes += actual[b] > 256
        previa = actual
    return M, U, grandes / (len(c) * (B + 1))


def voraz_conteo_exacto(S: list[set[int]], r: int) -> tuple[int, int]:
    """k y el T exacto de la sección 19.3: 19r + 5N + 5σ + 12 + 8k + 7kN + 5kσ + 2G + 2W + 5E."""
    N, sigma = len(S), sum(len(s) for s in S)
    cubierto = [False] * (r + 1)
    faltan, k, G, W, E = r, 0, 0, 0, 0
    while faltan:
        k += 1
        mejor = elegido = 0
        for j, s in enumerate(S, 1):
            g = sum(1 for e in s if not cubierto[e])
            G += g
            if g > mejor:
                mejor, elegido, W = g, j, W + 1
        E += len(S[elegido - 1])
        for e in S[elegido - 1]:
            if not cubierto[e]:
                cubierto[e] = True
                faltan -= 1
    return k, 19 * r + 5 * N + 5 * sigma + 12 + 8 * k + 7 * k * N + 5 * k * sigma + 2 * G + 2 * W + 5 * E


def main() -> None:
    medianas = {(f["algoritmo"], int(f["n"]), int(f["B o r"])): float(f["mediana_segundos"])
                for f in csv.DictReader(open(SALIDA / "medianas_ruta.csv", encoding="utf-8"))}

    print(f"1. DP con B = {B}: ns por celda en una corrida nueva, y conteo exacto con los tiempos del CSV")
    for n in (100, 400, 1600, 3200):
        inst = generar_cadena(n, semilla("dp_cadena", n, B))
        M, U, grandes = dp_conteo_exacto(inst.c, inst.d)
        exacto = 9 * n * B + 14 * n + 5 * B + 10 + 9 * M + 2 * U
        celdas = n * B
        print(f"   n = {n:4}: tabla {mediana(dp_cadena, inst.c, inst.d, B) / celdas * 1e9:5.1f} | "
              f"1D {mediana(dp_cadena_1d, inst.c, inst.d, B) / celdas * 1e9:5.1f} | "
              f"d×1000 {mediana(dp_cadena, inst.c, [x * 1000 for x in inst.d], B) / celdas * 1e9:5.1f} ns  "
              f"U/nB = {U / celdas:.2f}  celdas > 256: {grandes:.2f}  "
              f"ns por operación exacta = {medianas[('dp_cadena', n, B)] / exacto * 1e9:.2f}")

    print("2. Voraz con N = 200: ns por operación exacta de 19.3, con los tiempos del CSV")
    for r in (12, 24, 48, 96, 192):
        inst = generar_cobertura(200, r, P_COBERTURA, semilla("voraz_cobertura", 200, r))
        k, exacto = voraz_conteo_exacto(inst.S, r)
        print(f"   r = {r:3}: k = {k}  ns por operación exacta = "
              f"{medianas[('voraz_cobertura', 200, r)] / exacto * 1e9:.2f}")


if __name__ == "__main__":
    main()
