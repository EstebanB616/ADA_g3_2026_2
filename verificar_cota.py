"""Verificación empírica de la cota del voraz de P2: |voraz| <= H(Δ)·OPT <= H(r)·OPT.

Se corre con: python verificar_cota.py
Reutiliza fuerza_bruta_cobertura (OPT exacto) y voraz_cobertura de algoritmos_ruta.py,
y los generadores de generadores_ruta.py.
"""

import random
from fractions import Fraction

from algoritmos_ruta import fuerza_bruta_cobertura, voraz_cobertura
from generadores_ruta import adversaria_cobertura, generar_cobertura

SEMILLA = 2026
PROBABILIDAD = 0.3
TAMANOS_N = (5, 10, 15, 20)
TAMANOS_R = (4, 6, 8, 10)
REPETICIONES = 125  # por cada par (N, r): 16 pares × 125 = 2000 instancias


def armonico(m: int) -> Fraction:
    """H(m) = 1 + 1/2 + ... + 1/m, exacto."""
    return sum((Fraction(1, i) for i in range(1, m + 1)), Fraction(0))


def medir(S: list[set[int]], r: int) -> dict:
    """Tamaño del voraz, OPT por fuerza bruta, razón y las cotas H(Δ) y H(r)."""
    voraz = voraz_cobertura(S, r)
    optimo = fuerza_bruta_cobertura(S, r)
    assert voraz is not None and optimo is not None, "la instancia debe ser factible"
    delta = max(len(s) for s in S)
    razon = Fraction(len(voraz), len(optimo))
    fila = {
        "N": len(S), "r": r, "voraz": len(voraz), "OPT": len(optimo), "razon": razon,
        "H_delta": armonico(delta), "H_r": armonico(r),
        "S": S, "C_voraz": voraz, "C_opt": optimo,
    }
    assert razon <= fila["H_delta"] <= fila["H_r"], f"cota violada: {fila}"
    return fila


def decimal(x: Fraction) -> str:
    return f"{float(x):.3f}".replace(".", ",")


def imprimir_tabla(filas: list[dict]) -> None:
    print("| N | r | voraz | OPT | razón | H(Δ) | H(r) |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for f in filas:
        print(f"| {f['N']} | {f['r']} | {f['voraz']} | {f['OPT']} | {decimal(f['razon'])} "
              f"| {decimal(f['H_delta'])} | {decimal(f['H_r'])} |")


def resumir_aleatorias(todas: list[dict]) -> None:
    no_optimas = [f for f in todas if f["razon"] > 1]
    peor = max(todas, key=lambda f: f["razon"])
    mas_cerca = max(no_optimas, key=lambda f: f["razon"] / f["H_delta"])
    print(f"\nResumen de {len(todas)} instancias aleatorias:")
    porcentaje = f"{100 * len(no_optimas) / len(todas):.1f}".replace(".", ",")
    print(f"- el voraz no fue óptimo en {len(no_optimas)} ({porcentaje} %)")
    print("- ninguna instancia violó la cota")
    for nombre, f in (("peor razón", peor), ("mayor razón / H(Δ) sin ser óptimo", mas_cerca)):
        print(f"- {nombre}: razón {decimal(f['razon'])}, H(Δ) = {decimal(f['H_delta'])}, "
              f"S = {[sorted(s) for s in f['S']]}, r = {f['r']}, "
              f"voraz {f['C_voraz']}, óptimo {f['C_opt']}")


def main() -> None:
    azar = random.Random(SEMILLA)
    ejemplos = []
    todas = []
    for N in TAMANOS_N:
        for r in TAMANOS_R:
            for repeticion in range(REPETICIONES):
                fila = medir(generar_cobertura(N, r, PROBABILIDAD, azar).S, r)
                todas.append(fila)
                if repeticion == 0:
                    ejemplos.append(fila)

    print(f"Primera instancia de cada par (N, r), semilla {SEMILLA}, p = {PROBABILIDAD}:\n")
    imprimir_tabla(ejemplos)
    resumir_aleatorias(todas)

    print("\nInstancias adversarias:\n")
    adversarias = [adversaria_cobertura(k) for k in range(2, 7)]
    imprimir_tabla([medir(instancia.S, instancia.r) for instancia in adversarias])


if __name__ == "__main__":
    main()
