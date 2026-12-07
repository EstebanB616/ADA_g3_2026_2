"""Proyecto Ruta: garantía de ½ de la heurística (sección 22) en los dos modos de generar_cadena [D15].

Se corre con: python verificar_mitad.py
"""

import random
from fractions import Fraction

from algoritmos_ruta import dp_cadena, razon_cadena, voraz_por_razon
from generadores_ruta import generar_cadena

SEMILLA = 2026
INSTANCIAS = 5000
N_MAXIMO = 12


def probar(correlacion: str) -> None:
    """Peor razón contra el óptimo de la DP, con n uniforme en 1..N_MAXIMO y los demás valores por defecto."""
    azar = random.Random(SEMILLA)
    peor = peor_solo = Fraction(1)
    peor_instancia = None
    sin_optimo = no_optimas = 0
    for _ in range(INSTANCIAS):
        n = azar.randint(1, N_MAXIMO)
        inst = generar_cadena(n, azar, correlacion=correlacion)
        optimo = dp_cadena(inst.c, inst.d, inst.B)[n][inst.B]
        if optimo == 0:
            sin_optimo += 1
            continue
        razon = Fraction(razon_cadena(inst.c, inst.d, inst.B)[1], optimo)
        solo = Fraction(voraz_por_razon(inst.c, inst.d, inst.B)[1], optimo)
        assert 2 * razon >= 1, f"garantía violada: {inst}"
        no_optimas += razon < 1
        peor_solo = min(peor_solo, solo)
        if razon < peor:
            peor, peor_instancia = razon, inst
    utiles = INSTANCIAS - sin_optimo
    print(f"{correlacion}: {utiles} instancias con óptimo > 0 ({sin_optimo} con óptimo 0)")
    print(f"  peor razón de la heurística: {peor} = {float(peor):.4f}")
    print(f"  peor razón del voraz por razón solo: {peor_solo} = {float(peor_solo):.4f}")
    print(f"  no óptimas: {no_optimas} ({100 * no_optimas / utiles:.1f} %)")
    print(f"  peor instancia: c = {peor_instancia.c}, d = {peor_instancia.d}, B = {peor_instancia.B}")


if __name__ == "__main__":
    for modo in ("independiente", "correlada"):
        probar(modo)
