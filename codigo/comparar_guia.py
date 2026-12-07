"""Proyecto Ruta: compara las dos heurísticas de V3, la entregada y la que usa el desempate de la guía.

Se corre con: python comparar_guia.py
Genera INSTANCIAS DAG al azar de 4 a 7 etapas (semilla SEMILLA), corre las dos heurísticas y el exacto, y cuenta:
en cuántas instancias dan un resultado distinto, en cuántas gana cada una (menor duración) y en cuántas
alcanza cada una el óptimo. No escribe archivos. Ninguna de las dos domina a la otra; el script solo cuenta.
"""

import random
import sys

from algoritmos_ruta import exacto_dag, heuristica_dag, heuristica_dag_guia

SEMILLA = 2026
INSTANCIAS = 3000
PROBABILIDAD_ARISTA = 0.35  # entre cada par u < v


def instancia(azar: random.Random, n: int) -> tuple[list[int], list[int], list[int], list[tuple[int, int]], int]:
    """DAG con aristas (u, v), u < v, con probabilidad PROBABILIDAD_ARISTA; t en 2..12, d en 0..t, c en 0..5."""
    E = [(u, v) for u in range(1, n + 1) for v in range(u + 1, n + 1) if azar.random() < PROBABILIDAD_ARISTA]
    t = [azar.randint(2, 12) for _ in range(n)]
    d = [azar.randint(0, x) for x in t]
    c = [azar.randint(0, 5) for _ in range(n)]
    return t, c, d, E, azar.randint(2, 12)


def main() -> None:
    azar = random.Random(SEMILLA)
    distintas = guia_gana = entregada_gana = guia_optima = entregada_optima = 0
    for _ in range(INSTANCIAS):
        t, c, d, E, B = instancia(azar, azar.randint(4, 7))
        entregada = heuristica_dag(t, c, d, E, B)
        guia = heuristica_dag_guia(t, c, d, E, B)
        optimo = exacto_dag(t, c, d, E, B)[0]
        distintas += entregada != guia
        guia_gana += guia[0] < entregada[0]
        entregada_gana += entregada[0] < guia[0]
        guia_optima += guia[0] == optimo
        entregada_optima += entregada[0] == optimo
    print(f"{INSTANCIAS} instancias (semilla {SEMILLA}, n de 4 a 7, p = {PROBABILIDAD_ARISTA})")
    print(f"resultado distinto (duración o etapas): {distintas}")
    print(f"gana la guía (menor duración): {guia_gana}; gana la entregada: {entregada_gana}")
    print(f"alcanza el óptimo: guía {guia_optima}; entregada {entregada_optima}")


if __name__ == "__main__":
    sys.exit(main())
