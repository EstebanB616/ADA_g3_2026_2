"""Proyecto Ruta: búsqueda exhaustiva de un DAG pequeño donde la heurística de V3 no es óptima (sección 29.4).

Se corre con: python buscar_contraejemplo.py
Recorre, para n = 2, 3, ... hasta encontrar alguna, todas las instancias de este espacio:

- DAG con aristas (i, j), i < j, débilmente conexos y que no son una cadena (ningún camino pasa por
  todas las etapas);
- t_i en 2..5, d_i en 1..t_i - 1, c_i en 1..3, con las razones d_i / c_i todas distintas, para que
  la regla de empate no intervenga (y entonces numerar en orden topológico no quita casos);
- B en min c_i .. (suma de c_i) - 1.

Entre las que la heurística no resuelve se queda con las que además tienen un paso que acelera una
etapa sin reducir L, y de esas con la de mayor L_heurística / L_óptima; desempata por menor suma de
t, suma de c y B, y después por orden de recorrido.
"""

from fractions import Fraction
from itertools import combinations, product

from algoritmos_ruta import exacto_dag, heuristica_dag

N_MAXIMO = 7
VALORES = [(t, d, c) for t in range(2, 6) for d in range(1, t) for c in range(1, 4)]


def formas(n: int) -> list[list[tuple[int, int]]]:
    """DAG con aristas i < j, débilmente conexos y sin un camino que pase por las n etapas."""
    pares = list(combinations(range(1, n + 1), 2))
    salida = []
    for k in range(len(pares) + 1):
        for E in combinations(pares, k):
            unidos = {1}
            for _ in range(n):
                unidos |= {w for u, v in E for w in (u, v) if u in unidos or v in unidos}
            es_cadena = all((i, i + 1) in E for i in range(1, n))  # con i < j, el único camino posible
            if len(unidos) == n and not es_cadena:
                salida.append(list(E))
    return salida


def paso_inutil(traza: list) -> bool:
    """Si algún paso de la heurística aceleró una etapa y dejó L igual."""
    return any(antes[0] == despues[0] for antes, despues in zip(traza, traza[1:]))


def buscar(n: int) -> tuple[int, int, int, tuple | None]:
    """(instancias revisadas, no óptimas, no óptimas con paso inútil, la elegida)."""
    revisadas = no_optimas = con_paso = 0
    mejor = None
    for E in formas(n):
        for valores in product(VALORES, repeat=n):
            if len({Fraction(d, c) for _, d, c in valores}) < n:
                continue
            t, d, c = (list(columna) for columna in zip(*valores))
            for B in range(min(c), sum(c)):
                revisadas += 1
                traza = []
                L_h, etapas = heuristica_dag(t, c, d, E, B, traza)
                L, optimas = exacto_dag(t, c, d, E, B)
                if L_h == L:
                    continue
                no_optimas += 1
                if not paso_inutil(traza):
                    continue
                con_paso += 1
                clave = (-Fraction(L_h, L), sum(t), sum(c), B)
                if mejor is None or clave < mejor[0]:
                    mejor = (clave, E, t, c, d, B, L_h, etapas, L, optimas)
    return revisadas, no_optimas, con_paso, mejor


def main() -> None:
    for n in range(2, N_MAXIMO + 1):
        revisadas, no_optimas, con_paso, mejor = buscar(n)
        print(f"n = {n}: {len(formas(n))} DAG, {revisadas} instancias, {no_optimas} no óptimas, "
              f"{con_paso} con un paso que no reduce L")
        if mejor:
            _, E, t, c, d, B, L_h, etapas, L, optimas = mejor
            print(f"  E = {E}\n  t = {t}, c = {c}, d = {d}, B = {B}")
            print(f"  heurística: L = {L_h} con {etapas}; óptimo: L = {L} con {optimas}")
            return


if __name__ == "__main__":
    main()
