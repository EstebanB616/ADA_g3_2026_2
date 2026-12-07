"""Proyecto Ruta: pérdida de reducción de V2 por cubrir la auditoría con el voraz (secciones 30 a 32).

Se corre con: python comparar_v2.py
1) El JSON (sección 31). Barre el presupuesto conjunto B_c del JSON desde a* hasta Σc_i + W, de 1 en 1, donde W es el costo
de la cobertura voraz. En Σc_i + a* el exacto ya acelera todo; hace falta llegar a Σc_i + W para
que H1 también lo haga. Escribe barrido_v2_json.csv. No mide tiempos.

Como la fila final de la DP de P1 (dp_cadena_1d) tiene la mejor reducción para todos los
presupuestos, las dos coberturas y la DP se calculan una sola vez.

2) Instancias sintéticas (sección 32). INSTANCIAS por cada distribución de costos de auditoría, con
B_c = 10 %, 20 %, ..., 100 % de Σc_i + W (hacia abajo). Las etapas son las mismas en las tres
distribuciones, y las categorías S_j son las mismas en la independiente y la correlacionada. Todo
sale de SEMILLA. Escribe sinteticas_v2.csv.
"""

import csv
import math
import random
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from algoritmos_ruta import (
    cobertura_min_costo,
    dp_cadena_1d,
    razon_cadena,
    voraz_cobertura_ponderada,
)
from generadores_ruta import (
    InstanciaV2,
    adversaria_ponderada,
    costos_correlacionados,
    costos_independientes,
    generar_cadena,
    generar_cobertura,
    instancia_v2_json,
)
from rutas import SALIDA

ARCHIVO_BARRIDO = SALIDA / "barrido_v2_json.csv"
ARCHIVO_SINTETICAS = SALIDA / "sinteticas_v2.csv"

SEMILLA = 2026
INSTANCIAS = 100
ETAPAS = 20                    # n, con generar_cadena en modo "correlada" [D15]
CANDIDATOS, CATEGORIAS, P = 40, 12, 0.23   # cobertura independiente y correlacionada
A_MAXIMO = 10                  # costos independientes: uniformes en 1..A_MAXIMO
CATEGORIAS_ADVERSARIA = 6      # familia de 26.4: a* = 61 y W = 147
PORCENTAJES = range(10, 101, 10)
DISTRIBUCIONES = ("independiente", "correlacionada", "adversaria")


@dataclass(frozen=True)
class Constantes:
    """a*, W = a(C_v), Δ = máx |S_j|, W_cota = ⌊H(Δ)·a*⌋ y la fila F de la DP hasta Σc_i + W."""

    a_estrella: int
    W: int
    Delta: int
    W_cota: int
    F: list[int]


def constantes(inst: InstanciaV2) -> Constantes:
    """Todo lo que no depende de B_c. La instancia debe ser factible."""
    a_estrella = cobertura_min_costo(inst.S, inst.a, inst.r)[0][-1]
    W = sum(inst.a[j - 1] for j in voraz_cobertura_ponderada(inst.S, inst.a, inst.r))
    Delta = max(len(s) for s in inst.S)
    W_cota = math.floor(sum(Fraction(1, k) for k in range(1, Delta + 1)) * a_estrella)
    return Constantes(a_estrella, W, Delta, W_cota, dp_cadena_1d(inst.c, inst.d, sum(inst.c) + W))


def cota_perdida(k: Constantes, Bc: int) -> int:
    """F[Bc - a*] - F[máx(0, Bc - ⌊H(Δ)·a*⌋)], válida para todo Bc >= W (sección 30.2)."""
    return k.F[Bc - k.a_estrella] - k.F[max(0, Bc - k.W_cota)]


def barrer(inst: InstanciaV2, k: Constantes) -> list[dict]:
    """Una fila por B_c. Donde H1 no encuentra solución (B_c < W), sus columnas quedan en None."""
    filas = []
    for Bc in range(k.a_estrella, sum(inst.c) + k.W + 1):
        exacto = k.F[Bc - k.a_estrella]
        fila = {"Bc": Bc, "exacto": exacto, "h1": None, "razon": None,
                "perdida_h1": None, "cota": None, "perdida_razon": None}
        if Bc >= k.W:
            fila["h1"] = k.F[Bc - k.W]
            fila["razon"] = razon_cadena(inst.c, inst.d, Bc - k.W)[1]
            fila["perdida_h1"] = exacto - fila["h1"]
            fila["cota"] = cota_perdida(k, Bc)
            fila["perdida_razon"] = exacto - fila["razon"]
        filas.append(fila)
    return filas


def resumir(inst: InstanciaV2, k: Constantes, filas: list[dict]) -> None:
    con_solucion = [f for f in filas if f["h1"] is not None]
    print(f"JSON: a* = {k.a_estrella}, W = {k.W}, Delta = {k.Delta}, piso(H(Delta)·a*) = {k.W_cota}, "
          f"suma c = {sum(inst.c)}, suma d = {sum(inst.d)}")
    print(f"Presupuestos de {filas[0]['Bc']} a {filas[-1]['Bc']}: {len(filas)}; sin solución en "
          f"{[f['Bc'] for f in filas if f['h1'] is None]}")
    for nombre, columna in (("H1", "perdida_h1"), ("razón", "perdida_razon"), ("cota", "cota")):
        valores = [f[columna] for f in con_solucion]
        mayor = max(valores)
        donde = [f["Bc"] for f in con_solucion if f[columna] == mayor]
        print(f"  {nombre:6}: suma {sum(valores):5}, media {sum(valores) / len(valores):6.3f}, "
              f"máxima {mayor:3} en {len(donde)} presupuestos (el primero, {donde[0]}), "
              f"cero en {sum(v == 0 for v in valores)}")
    relativas = [(Fraction(f["perdida_h1"], f["exacto"]), f["Bc"]) for f in con_solucion if f["exacto"] > 0]
    mayor = max(r for r, _ in relativas)
    print(f"  pérdida de H1 / exacto: máxima {float(mayor):.3f} en {[b for r, b in relativas if r == mayor]}")
    extra = [f["h1"] - f["razon"] for f in con_solucion]
    print(f"  H1 - razón: suma {sum(extra)}, máxima {max(extra)}, distinta de cero en {sum(v != 0 for v in extra)}")
    print(f"  cota alcanzada con pérdida > 0: {sum(f['perdida_h1'] == f['cota'] > 0 for f in con_solucion)}")
    del_json = next(f for f in filas if f["Bc"] == inst.Bc)
    print(f"  B_c = {inst.Bc} (JSON): {del_json}")


def escribir(filas: list[dict], archivo: Path = ARCHIVO_BARRIDO) -> None:
    with archivo.open("w", newline="", encoding="utf-8") as salida:
        escritor = csv.DictWriter(salida, fieldnames=list(filas[0]))
        escritor.writeheader()
        escritor.writerows(filas)  # None se escribe como campo vacío


def instancias_sinteticas(cuantas: int = INSTANCIAS, semilla: int = SEMILLA) -> dict[str, list[InstanciaV2]]:
    """cuantas instancias por distribución. B_c queda en 0: se fija después, según W.

    Hay un generador aleatorio por cada cosa que se sortea, así que pedir menos instancias da
    las primeras de la lista completa.
    """
    azar = {nombre: random.Random(f"v2-{nombre}-{semilla}")
            for nombre in ("etapas", "categorias", "independiente", "correlacionada")}
    salida = {nombre: [] for nombre in DISTRIBUCIONES}
    for _ in range(cuantas):
        etapas = generar_cadena(ETAPAS, azar["etapas"], correlacion="correlada")
        S = generar_cobertura(CANDIDATOS, CATEGORIAS, P, azar["categorias"]).S
        coberturas = {
            "independiente": (S, costos_independientes(CANDIDATOS, azar["independiente"], A_MAXIMO), CATEGORIAS),
            "correlacionada": (S, costos_correlacionados(S, azar["correlacionada"]), CATEGORIAS),
            "adversaria": (*adversaria_ponderada(CATEGORIAS_ADVERSARIA), CATEGORIAS_ADVERSARIA),
        }
        for nombre, (conjuntos, a, r) in coberturas.items():
            salida[nombre].append(InstanciaV2(etapas.c, etapas.d, conjuntos, a, r, 0))
    return salida


def evaluar(inst: InstanciaV2, k: Constantes, porcentaje: int) -> dict:
    """Una fila para B_c = ⌊porcentaje · (Σc_i + W) / 100⌋.

    estado: "infactible" (B_c < a*), "sin_solucion" (a* <= B_c < W) o "con_solucion".
    """
    Bc = porcentaje * (sum(inst.c) + k.W) // 100
    fila = {"porcentaje": porcentaje, "Bc": Bc, "estado": "infactible", "exacto": None, "h1": None,
            "razon": None, "perdida_h1": None, "cota": None, "perdida_razon": None}
    if Bc < k.a_estrella:
        return fila
    fila["exacto"] = k.F[Bc - k.a_estrella]
    if Bc < k.W:
        fila["estado"] = "sin_solucion"
        return fila
    fila["estado"] = "con_solucion"
    fila["h1"] = k.F[Bc - k.W]
    fila["razon"] = razon_cadena(inst.c, inst.d, Bc - k.W)[1]
    fila["perdida_h1"] = fila["exacto"] - fila["h1"]
    fila["cota"] = cota_perdida(k, Bc)
    fila["perdida_razon"] = fila["exacto"] - fila["razon"]
    return fila


def correr_sinteticas(cuantas: int = INSTANCIAS, semilla: int = SEMILLA) -> list[dict]:
    """Todas las filas. Comprueba en cada una W <= ⌊H(Δ)·a*⌋ y 0 <= pérdida <= cota."""
    filas = []
    for nombre, instancias in instancias_sinteticas(cuantas, semilla).items():
        for numero, inst in enumerate(instancias, 1):
            k = constantes(inst)
            assert k.a_estrella <= k.W <= k.W_cota, (nombre, numero, k.a_estrella, k.W, k.W_cota)
            for porcentaje in PORCENTAJES:
                fila = evaluar(inst, k, porcentaje)
                if fila["estado"] == "con_solucion":
                    assert 0 <= fila["perdida_h1"] <= fila["cota"], (nombre, numero, fila)
                    assert fila["razon"] <= fila["h1"], (nombre, numero, fila)
                filas.append({"distribucion": nombre, "instancia": numero, "a_estrella": k.a_estrella,
                              "W": k.W, "Delta": k.Delta, "W_cota": k.W_cota, "suma_c": sum(inst.c), **fila})
    return filas


def resumir_grupo(filas: list[dict]) -> dict:
    """Conteos por estado y pérdidas de las filas con solución. La relativa exige exacto > 0.

    En las filas sin solución la pérdida no está definida (sección 30.3): se reporta aparte el
    óptimo que se deja de obtener.
    """
    con = [f for f in filas if f["estado"] == "con_solucion"]
    dejados = [f["exacto"] for f in filas if f["estado"] == "sin_solucion"]
    relativas = [f["perdida_h1"] / f["exacto"] for f in con if f["exacto"] > 0]
    return {
        "casos": len(filas),
        "infactibles": sum(f["estado"] == "infactible" for f in filas),
        "sin_solucion": len(dejados),
        "dejado_media": sum(dejados) / len(dejados) if dejados else None,
        "dejado_maximo": max(dejados, default=None),
        "con_solucion": len(con),
        "media": sum(f["perdida_h1"] for f in con) / len(con) if con else None,
        "maxima": max((f["perdida_h1"] for f in con), default=None),
        "en_cero": sum(f["perdida_h1"] == 0 for f in con),
        "relativa_media": sum(relativas) / len(relativas) if relativas else None,
        "relativa_maxima": max(relativas, default=None),
        "con_relativa": len(relativas),
        "razon_media": sum(f["perdida_razon"] for f in con) / len(con) if con else None,
        "cota_media": sum(f["cota"] for f in con) / len(con) if con else None,
    }


def resumir_sinteticas(filas: list[dict]) -> None:
    def texto(g: dict) -> str:
        base = f"infactible {g['infactibles']:4}, sin solución {g['sin_solucion']:4}, con {g['con_solucion']:4}"
        if g["sin_solucion"]:
            base += f" (óptimo dejado: media {g['dejado_media']:.2f}, máx {g['dejado_maximo']})"
        if not g["con_solucion"]:
            return base
        relativa = (f"relativa {100 * g['relativa_media']:5.2f} % (máx {100 * g['relativa_maxima']:6.2f} %, "
                    f"{g['con_relativa']} casos)" if g["con_relativa"] else "relativa no definida")
        return (f"{base}; pérdida {g['media']:6.2f} (máx {g['maxima']:3}, cero {g['en_cero']:4}), {relativa}; "
                f"razón {g['razon_media']:6.2f}, cota {g['cota_media']:6.2f}")

    for nombre in DISTRIBUCIONES:
        propias = [f for f in filas if f["distribucion"] == nombre]
        una_por_instancia = [f for f in propias if f["porcentaje"] == 100]
        brechas = [f["W"] - f["a_estrella"] for f in una_por_instancia]
        peor = max(una_por_instancia, key=lambda f: Fraction(f["W"], f["a_estrella"]))
        print(f"\n{nombre}: {len(una_por_instancia)} instancias")
        print(f"  a* de {min(f['a_estrella'] for f in propias)} a {max(f['a_estrella'] for f in propias)}, "
              f"Delta de {min(f['Delta'] for f in propias)} a {max(f['Delta'] for f in propias)}")
        print(f"  W - a*: media {sum(brechas) / len(brechas):.2f}, máx {max(brechas)}, "
              f"cero en {sum(b == 0 for b in brechas)}; W/a* máx {peor['W'] / peor['a_estrella']:.3f} "
              f"(W = {peor['W']}, a* = {peor['a_estrella']}, Delta = {peor['Delta']})")
        for porcentaje in PORCENTAJES:
            print(f"  {porcentaje:3} %: {texto(resumir_grupo([f for f in propias if f['porcentaje'] == porcentaje]))}")
        print(f"  todos: {texto(resumir_grupo(propias))}")


def main() -> None:
    inst = instancia_v2_json()
    k = constantes(inst)
    filas = barrer(inst, k)
    escribir(filas)
    resumir(inst, k, filas)
    print(f"Guardado en {ARCHIVO_BARRIDO.name}")

    sinteticas = correr_sinteticas()
    escribir(sinteticas, ARCHIVO_SINTETICAS)
    resumir_sinteticas(sinteticas)
    print(f"\nW <= piso(H(Delta)·a*) y 0 <= pérdida <= cota se cumplieron en todas las filas.")
    print(f"Guardado en {ARCHIVO_SINTETICAS.name}")


if __name__ == "__main__":
    main()
