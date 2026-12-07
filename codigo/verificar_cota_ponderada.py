"""Verificación empírica de la cota de V1: a(C) <= H(Δ)·OPT_a (secciones 26.4 y 26.5).

Se corre con: python verificar_cota_ponderada.py   (tarda unos 2 minutos)
a(C) es el costo de la cobertura del voraz ponderado y OPT_a el costo mínimo (a* en el documento).
OPT_a se calcula de dos formas, recorriendo los 2^N subconjuntos de candidatos y con la DP sobre
máscaras de categorías, y se exige que coincidan. Las razones son fracciones exactas.

Distribuciones de costos (los costos se llaman a_j [D13]):
- unitaria: a_j = 1. Es el control: usa exactamente las instancias de verificar_cota.py (sección 21),
  con N hasta 20, y debe reproducir sus tablas.
- independiente: a_j uniforme en 1..A_MAXIMO.
- correlacionada: a_j = máx(1, |S_j| + uniforme en {0, 1, 2}).
- adversaria: la familia de 26.4 con r en R_FAMILIA. No tiene azar: una instancia por r.

Las tres primeras tienen 2000 instancias. Los conjuntos S_j salen de generar_cobertura con la
semilla y el orden de la sección 21; los costos, de otro generador, así que no cambian los S_j.
Las dos ponderadas usan N hasta 18, de modo que sus instancias con N <= 15 tienen los mismos S_j
que el control. Escribe cota_ponderada.csv, una fila por instancia.
"""

import csv
import random
import sys
import time
from fractions import Fraction
from pathlib import Path

import verificar_cota
from algoritmos_ruta import (
    cobertura_min_costo,
    fuerza_bruta_cobertura,
    fuerza_bruta_cobertura_ponderada,
    voraz_cobertura,
    voraz_cobertura_ponderada,
)
from generadores_ruta import (
    adversaria_cobertura,
    adversaria_ponderada,
    costos_correlacionados,
    costos_independientes,
    generar_cobertura,
)
from rutas import SALIDA
from verificar_cota import PROBABILIDAD, REPETICIONES, SEMILLA, TAMANOS_N, TAMANOS_R, armonico, decimal

ARCHIVO = SALIDA / "cota_ponderada.csv"
TAMANOS_N_PONDERADAS = (5, 10, 15, 18)
A_MAXIMO = 10
R_FAMILIA = range(3, 11)
R_TABLA_FAMILIA = range(3, 9)  # la tabla de 26.4
R_MAXIMO_DP = 20               # la DP sobre máscaras usa arreglos de tamaño 2^r
DISTRIBUCIONES = ("unitaria", "independiente", "correlacionada")


def instancias(distribucion: str):
    """Genera (N, r, repetición, S, a) de las 2000 instancias de una distribución aleatoria."""
    azar_conjuntos = random.Random(SEMILLA)
    azar_costos = random.Random(f"cota-{distribucion}-{SEMILLA}")
    for N in TAMANOS_N if distribucion == "unitaria" else TAMANOS_N_PONDERADAS:
        for r in TAMANOS_R:
            for repeticion in range(REPETICIONES):
                S = generar_cobertura(N, r, PROBABILIDAD, azar_conjuntos).S
                if distribucion == "unitaria":
                    a = [1] * N
                elif distribucion == "independiente":
                    a = costos_independientes(N, azar_costos, A_MAXIMO)
                else:
                    a = costos_correlacionados(S, azar_costos)
                yield N, r, repeticion, S, a


def medir(S: list[set[int]], a: list[int], r: int, distribucion: str) -> dict:
    """Voraz, OPT_a por dos métodos y la razón a(C)/OPT_a. Se detiene si algo no cuadra."""
    C = voraz_cobertura_ponderada(S, a, r)
    C_opt = fuerza_bruta_cobertura_ponderada(S, a, r)
    assert C is not None and C_opt is not None, "la instancia debe ser factible"
    costo = sum(a[j - 1] for j in C)
    optimo = sum(a[j - 1] for j in C_opt)
    if r <= R_MAXIMO_DP:
        optimo_dp = cobertura_min_costo(S, a, r)[0][-1]
        assert optimo == optimo_dp, f"los dos OPT_a no coinciden: {optimo} y {optimo_dp}; S = {S}, a = {a}"
    delta = max(len(s) for s in S)
    fila = {"distribucion": distribucion, "N": len(S), "r": r, "Delta": delta, "a_C": costo, "OPT_a": optimo,
            "razon": Fraction(costo, optimo), "H_delta": armonico(delta), "k": len(C), "tam_C_opt": len(C_opt),
            "dos_metodos": r <= R_MAXIMO_DP, "S": S, "a": a, "C": C, "C_opt": C_opt}
    assert fila["razon"] <= fila["H_delta"], f"cota violada: {fila}"
    return fila


def como_seccion_21(fila: dict) -> dict:
    """La fila con los nombres de verificar_cota.py. Solo tiene sentido con a_j = 1."""
    return {"N": fila["N"], "r": fila["r"], "voraz": fila["k"], "OPT": fila["tam_C_opt"], "razon": fila["razon"],
            "H_delta": fila["H_delta"], "H_r": armonico(fila["r"]), "S": fila["S"], "C_voraz": fila["C"],
            "C_opt": fila["C_opt"]}


def comprobar_control(fila: dict) -> None:
    """Con a_j = 1 deben salir las mismas coberturas que en la sección 21."""
    assert fila["C"] == voraz_cobertura(fila["S"], fila["r"]), f"el voraz difiere: {fila}"
    assert fila["C_opt"] == fuerza_bruta_cobertura(fila["S"], fila["r"]), f"el óptimo difiere: {fila}"


def correr(distribucion: str) -> tuple[list[dict], list[dict]]:
    """(todas las filas, la primera de cada par (N, r)) de una distribución aleatoria."""
    todas, ejemplos = [], []
    for _, r, repeticion, S, a in instancias(distribucion):
        fila = medir(S, a, r, distribucion)
        if distribucion == "unitaria":
            comprobar_control(fila)
        todas.append(fila)
        if repeticion == 0:
            ejemplos.append(fila)
    return todas, ejemplos


def familia() -> list[dict]:
    """La familia ajustada de 26.4, una instancia por r."""
    return [medir(*adversaria_ponderada(r), r, "adversaria") for r in R_FAMILIA]


def adversarias_seccion_21() -> list[dict]:
    """Las instancias de 21.4 con a_j = 1. Con r > R_MAXIMO_DP solo se usa el recorrido de subconjuntos."""
    filas = []
    for k in range(2, 7):
        inst = adversaria_cobertura(k)
        filas.append(medir(inst.S, [1] * len(inst.S), inst.r, "unitaria"))
        comprobar_control(filas[-1])
    return filas


def imprimir_tabla(filas: list[dict]) -> None:
    print("| N | r | Δ | distribución | a(C) | OPT_a | razón | H(Δ) | k | \\|C*\\| |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for f in filas:
        print(f"| {f['N']} | {f['r']} | {f['Delta']} | {f['distribucion']} | {f['a_C']} | {f['OPT_a']} "
              f"| {decimal(f['razon'])} | {decimal(f['H_delta'])} | {f['k']} | {f['tam_C_opt']} |")


def resumir(filas: list[dict]) -> dict:
    peor = max(filas, key=lambda f: f["razon"])
    no_optimas = [f for f in filas if f["razon"] > 1]
    return {
        "instancias": len(filas),
        "no_optimas": len(no_optimas),
        "razon_media": sum(float(f["razon"]) for f in filas) / len(filas),
        "razon_maxima": peor["razon"],
        "H_de_la_maxima": peor["H_delta"],
        "razon_sobre_H": max((f["razon"] / f["H_delta"] for f in no_optimas), default=None),
        "razon_sobre_H_delta_3": max((f["razon"] / f["H_delta"] for f in filas if f["Delta"] >= 3), default=None),
        "alcanzan_H": sum(f["razon"] == f["H_delta"] for f in no_optimas),
        "k_mayor": sum(f["k"] > f["tam_C_opt"] for f in filas),
        "k_menor": sum(f["k"] < f["tam_C_opt"] for f in filas),
        "peor": peor,
    }


def decimal4(x: Fraction | None) -> str:
    """Cuatro decimales: con tres, 2520/2521 se imprimiría como 1,000."""
    return "—" if x is None else f"{float(x):.4f}".replace(".", ",")


def imprimir_resumen(por_distribucion: dict[str, list[dict]]) -> None:
    print("| distribución | instancias | no óptimas | razón media | razón máxima | H(Δ) de esa "
          "| máx. razón/H(Δ) sin ser óptimo | máx. razón/H(Δ) con Δ ≥ 3 | no óptimas con razón = H(Δ) "
          "| k > \\|C*\\| | k < \\|C*\\| |")
    print("|" + " --- |" * 11)
    for nombre, filas in por_distribucion.items():
        g = resumir(filas)
        print(f"| {nombre} | {g['instancias']} | {g['no_optimas']} | {decimal(g['razon_media'])} "
              f"| {decimal(g['razon_maxima'])} | {decimal(g['H_de_la_maxima'])} | {decimal4(g['razon_sobre_H'])} "
              f"| {decimal4(g['razon_sobre_H_delta_3'])} | {g['alcanzan_H']} | {g['k_mayor']} | {g['k_menor']} |")


def escribir(filas: list[dict], archivo: Path = ARCHIVO) -> None:
    columnas = ["distribucion", "N", "r", "Delta", "a_C", "OPT_a", "razon", "H_delta", "k", "tam_C_opt"]
    with archivo.open("w", newline="", encoding="utf-8") as salida:
        escritor = csv.writer(salida)
        escritor.writerow(columnas)
        for f in filas:
            escritor.writerow([f[c] for c in columnas])  # las fracciones quedan como "p/q"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # para poder redirigir la salida en Windows
    inicio = time.perf_counter()
    por_distribucion, ejemplos, segundos = {}, {}, {}
    for distribucion in DISTRIBUCIONES:
        antes = time.perf_counter()
        por_distribucion[distribucion], ejemplos[distribucion] = correr(distribucion)
        segundos[distribucion] = time.perf_counter() - antes
        print(f"{distribucion}: {len(por_distribucion[distribucion])} instancias en {segundos[distribucion]:.1f} s",
              flush=True)
    antes = time.perf_counter()
    por_distribucion["adversaria"] = familia()
    segundos["adversaria"] = time.perf_counter() - antes

    print(f"\n== Control (a_j = 1): tablas de la sección 21, semilla {SEMILLA}, p = {PROBABILIDAD}\n")
    verificar_cota.imprimir_tabla([como_seccion_21(f) for f in ejemplos["unitaria"]])
    verificar_cota.resumir_aleatorias([como_seccion_21(f) for f in por_distribucion["unitaria"]])
    print("\nInstancias adversarias de 21.4 (DP sobre máscaras solo con r <= " f"{R_MAXIMO_DP}):\n")
    verificar_cota.imprimir_tabla([como_seccion_21(f) for f in adversarias_seccion_21()])

    for distribucion in DISTRIBUCIONES:
        print(f"\n== Primera instancia de cada par (N, r), distribución {distribucion}\n")
        imprimir_tabla(ejemplos[distribucion])

    print("\n== Familia ajustada de 26.4, distribución adversaria\n")
    imprimir_tabla([f for f in por_distribucion["adversaria"] if f["r"] in R_TABLA_FAMILIA])

    print("\n== Resumen por distribución\n")
    imprimir_resumen(por_distribucion)
    print("\n== Solo las 1500 instancias con N <= 15: los mismos S_j en las tres distribuciones\n")
    imprimir_resumen({d: [f for f in por_distribucion[d] if f["N"] <= 15] for d in DISTRIBUCIONES})
    for distribucion in ("independiente", "correlacionada"):
        peor = resumir(por_distribucion[distribucion])["peor"]
        print(f"\nPeor razón, {distribucion}: {peor['razon']} con r = {peor['r']}, "
              f"S = {[sorted(s) for s in peor['S']]}, a = {peor['a']}, voraz {peor['C']}, óptimo {peor['C_opt']}")

    todas = [f for filas in por_distribucion.values() for f in filas]
    escribir(todas)
    print(f"\nLos dos métodos de OPT_a coincidieron en las {len(todas)} instancias y ninguna violó "
          f"a(C) <= H(Δ)·OPT_a.")
    print(f"Con a_j = 1, el voraz y el óptimo son los de la sección 21 en las {len(por_distribucion['unitaria'])}.")
    print("Tiempo: " + ", ".join(f"{n} {s:.1f} s" for n, s in segundos.items())
          + f"; total {time.perf_counter() - inicio:.1f} s")
    print(f"Guardado en {ARCHIVO.name}")


if __name__ == "__main__":
    main()
