"""Proyecto Ruta: corre un caso de control y muestra el resultado, el tiempo y la traza (evidencia).

Uso:
    python ejecutar_caso.py v1 ARCHIVO.json          auditoría ponderada por costo (V1)
    python ejecutar_caso.py v2 ARCHIVO.json          un solo presupuesto para auditar y acelerar (V2)
    python ejecutar_caso.py v3 ARCHIVO.json          paralelo sin cruce (V3), con el «flujo» del archivo
    python ejecutar_caso.py v3 ARCHIVO.json --dag-base   V3 con las aristas de dag_v3_base.json [D14]
    python ejecutar_caso.py todos                    los siete casos de control; guarda evidencias/*.txt
    python ejecutar_caso.py auto ARCHIVO.json        la variante que dice parametros.variante (o las tres si no
                                                     la dice); muestra el resultado y guarda logs/<archivo>_<variante>.txt

ARCHIVO.json tiene el formato del JSON del proyecto (parametros, flujo, categorias_riesgo, etapas). Si la ruta no
existe tal cual, se busca por nombre en datos/ y en datos/muestras/, así que funciona desde cualquier carpeta:
    python ejecutar_caso.py v1 "entrada_G3_mochila_20_nodos .json"     python ejecutar_caso.py v2 g3_variante_2.json
Con la opción --sin-exacto, V3 omite el exacto (es O(2^n·(n + m)) y con 20 etapas tarda unos segundos).

Los algoritmos son deterministas: no usan azar, así que el resultado no depende de la semilla.
La semilla fija, SEMILLA, solo gobierna lo que se genera: el DAG base de V3 [D14] sale de dag_v3_base.json,
construido con esa misma semilla (generadores_ruta.py). El tiempo es la mediana de REPETICIONES corridas.
Este script no cambia ninguna función de algoritmos_ruta.py: solo las llama.
"""

import json
import math
import platform
import random
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from algoritmos_ruta import (
    cobertura_min_costo,
    dp_cadena,
    exacto_dag,
    heuristica_dag,
    heuristica_dag_guia,
    recuperar_cobertura,
    recuperar_etapas,
    ruta_critica_lexicografica,
    ruta_mas_larga,
    v2_exacto,
    v2_heuristica,
    voraz_cobertura_ponderada,
)

SEMILLA = 2026
REPETICIONES = 5
RAIZ = Path(__file__).parent.parent
DATOS = RAIZ / "datos"
ARCHIVO_JSON = DATOS / "entrada_G3_mochila_20_nodos .json"
ARCHIVO_DAG_BASE = DATOS / "dag_v3_base.json"
MUESTRAS = DATOS / "muestras"
EVIDENCIAS = RAIZ / "evidencias"
LOGS = RAIZ / "logs"
# Lo que dice parametros.variante en los archivos del grupo 3 -> variante que se corre
VARIANTES = {"auditoria_ponderada": "v1", "presupuesto_conjunto": "v2", "paralelo_sin_cruce": "v3"}
# (nombre, variante, archivo, ¿DAG base?)
CASOS = [
    ("json_v1", "v1", ARCHIVO_JSON, False),
    ("json_v2", "v2", ARCHIVO_JSON, False),
    ("json_v3_cadena", "v3", ARCHIVO_JSON, False),
    ("json_v3_dag_base", "v3", ARCHIVO_JSON, True),
    ("muestra_v1", "v1", MUESTRAS / "g3_variante_1.json", False),
    ("muestra_v2", "v2", MUESTRAS / "g3_variante_2.json", False),
    ("muestra_v3", "v3", MUESTRAS / "g3_variante_3.json", False),
]
EXACTO_MAXIMO = 22  # el exacto de V3 prueba 2^n subconjuntos; con n = 22 tarda unos 8 s


@dataclass
class Caso:
    """Un archivo leído: nombres de etapas y candidatos, y las listas que reciben los algoritmos (desde 1)."""

    etapas: list[str]
    t: list[int]
    c: list[int]
    d: list[int]
    E: list[tuple[int, int]]
    candidatos: list[str]
    a: list[int]
    S: list[set[int]]
    r: int
    parametros: dict


def cargar(ruta: Path, dag_base: bool = False) -> Caso:
    """Lee un JSON del proyecto. Los candidatos de auditoría son las `variaciones_auditoria` de cada etapa [D11].

    Con dag_base = True las aristas salen de dag_v3_base.json en lugar del «flujo» del archivo.
    """
    datos = json.loads(ruta.read_text(encoding="utf-8"))
    etapas = datos["etapas"]
    numero = {e["id"]: i for i, e in enumerate(etapas, 1)}
    flujo = json.loads(ARCHIVO_DAG_BASE.read_text(encoding="utf-8"))["flujo"] if dag_base else datos["flujo"]
    candidatos = [(f"{e['id']}:{v['id']}", v) for e in etapas for v in e["variaciones_auditoria"]]
    return Caso(
        [e["id"] for e in etapas],
        [e["duracion_normal"] for e in etapas],
        [e["costo_aceleracion"] for e in etapas],
        [e["reduccion_tiempo_si_acelera"] for e in etapas],
        [(numero[x["origen"]], numero[x["destino"]]) for x in flujo],
        [nombre for nombre, _ in candidatos],
        [v["costo"] for _, v in candidatos],
        [{int(x[1:]) for x in v["riesgos_cubiertos"]} for _, v in candidatos],
        len(datos["categorias_riesgo"]),
        datos["parametros"],
    )


def resolver(ruta: str) -> Path:
    """La ruta tal cual si existe; si no, el archivo con ese nombre en datos/ o en datos/muestras/."""
    for candidata in (Path(ruta), DATOS / ruta, MUESTRAS / ruta):
        if candidata.is_file():
            return candidata
    raise SystemExit(f"No se encontró {ruta!r} (ni en datos/ ni en datos/muestras/)")


def mediana_tiempo(funcion, *argumentos) -> tuple[float, object]:
    """Mediana en segundos de REPETICIONES llamadas y el resultado de la última."""
    tiempos = []
    for _ in range(REPETICIONES):
        inicio = time.perf_counter()
        resultado = funcion(*argumentos)
        tiempos.append(time.perf_counter() - inicio)
    return statistics.median(tiempos), resultado


def con_nombres(indices: list[int], nombres: list[str]) -> str:
    return "{" + ", ".join(nombres[i - 1] for i in indices) + "}"


def es_cadena(n: int, E: list[tuple[int, int]]) -> bool:
    return sorted(E) == [(i, i + 1) for i in range(1, n)]


def caso_v1(caso: Caso, salida: list[str]) -> None:
    """V1: voraz ponderado con su traza, el óptimo por la DP sobre máscaras y la cota H(Δ)·a*."""
    S, a, r, nombres = caso.S, caso.a, caso.r, caso.candidatos
    salida.append(f"Entrada: N = {len(S)} candidatos, r = {r} categorías, σ = {sum(len(s) for s in S)}")
    traza: list = []
    segundos, C = mediana_tiempo(voraz_cobertura_ponderada, S, a, r)
    voraz_cobertura_ponderada(S, a, r, traza)
    if C is None:
        salida.append("Infactible: alguna categoría no la cubre ningún candidato.")
        return
    salida.append("Traza del voraz (elección, g_j = categorías nuevas, a_j, a_j/g_j, categorías nuevas):")
    for paso, (j, g, costo, nuevas) in enumerate(traza, 1):
        salida.append(f"  {paso}. {nombres[j - 1]:14} g = {g}  a = {costo:3}  a/g = {costo / g:6.3f}  "
                      f"nuevas = {['R%d' % e for e in nuevas]}")
    costo_voraz = sum(a[j - 1] for j in C)
    f, padre = cobertura_min_costo(S, a, r)
    a_estrella = f[-1]
    Delta = max(len(s) for s in S)
    H = sum(1 / q for q in range(1, Delta + 1))
    salida.append(f"Voraz: {con_nombres(C, nombres)}  costo {costo_voraz}")
    salida.append(f"Óptimo (DP sobre máscaras): costo a* = {a_estrella}  {con_nombres(recuperar_cobertura(padre), nombres)}")
    salida.append(f"Garantía: Δ = {Delta}, H(Δ) = {H:.4f}, H(Δ)·a* = {H * a_estrella:.3f}; "
                  f"a(C) = {costo_voraz} {'<=' if costo_voraz <= H * a_estrella else '>'} H(Δ)·a*")
    salida.append(f"Tiempo del voraz (mediana de {REPETICIONES}): {segundos * 1e6:.1f} µs")


def caso_v2(caso: Caso, salida: list[str]) -> None:
    """V2: cobertura mínima + mochila con el resto, y la reducción que se pierde si la cobertura es la del voraz."""
    c, d, S, a, r = caso.c, caso.d, caso.S, caso.a, caso.r
    Bc = caso.parametros["presupuesto_conjunto_aceleracion_y_auditoria"]
    etapas, nombres = caso.etapas, caso.candidatos
    salida.append(f"Entrada: n = {len(c)} etapas, N = {len(S)} candidatos, r = {r}, B = {Bc}")
    if r > 22:  # sin óptimo: la DP de máscaras necesita 2^r posiciones
        for nombre, con_dp in (("razón", False), ("H1 (DP)", True)):
            solucion = v2_heuristica(c, d, S, a, r, Bc, con_dp=con_dp)
            if solucion is None:
                salida.append(f"{nombre:8}: sin solución")
                continue
            es, cs = solucion
            reduccion = sum(d[i - 1] for i in es)
            salida.append(f"{nombre:8}: acelerar {con_nombres(es, etapas)} (reducción {reduccion}, costo "
                          f"{sum(c[i - 1] for i in es)}); auditar {con_nombres(cs, nombres)} (costo "
                          f"{sum(a[j - 1] for j in cs)}); duración {sum(caso.t) - reduccion}")
        return

    f, padre = cobertura_min_costo(S, a, r)
    a_estrella = f[-1]
    if a_estrella > Bc:
        salida.append(f"Infactible: la cobertura de costo mínimo cuesta {a_estrella} > B = {Bc}.")
        return
    C = voraz_cobertura_ponderada(S, a, r)
    costo_voraz = sum(a[j - 1] for j in C)
    salida.append(f"Cobertura mínima: costo a* = {a_estrella}  {con_nombres(recuperar_cobertura(padre), nombres)}; "
                  f"queda {Bc - a_estrella} para acelerar")
    salida.append(f"Cobertura del voraz: costo {costo_voraz}  {con_nombres(C, nombres)}; "
                  f"queda {Bc - costo_voraz} para acelerar")
    ultima_fila = dp_cadena(c, d, Bc)[-1]
    reduccion = ultima_fila[Bc - a_estrella]
    salida.append(f"Última fila de la DP de P1 (reducción máxima con presupuesto b): F[{Bc - a_estrella}] = {reduccion} "
                  f"con la cobertura mínima")
    if costo_voraz > Bc:
        salida.append(f"Con el voraz la auditoría no cabe (costo {costo_voraz} > B = {Bc}): no hay solución.")
    else:
        con_voraz = ultima_fila[Bc - costo_voraz]
        salida.append(f"  F[{Bc - costo_voraz}] = {con_voraz} con la cobertura del voraz")
        salida.append(f"Reducción de tiempo que se pierde si la cobertura la hace el voraz: {reduccion - con_voraz}")
    for nombre, solucion in (("exacto", v2_exacto(c, d, S, a, r, Bc)), ("razón", v2_heuristica(c, d, S, a, r, Bc)),
                             ("H1 (DP)", v2_heuristica(c, d, S, a, r, Bc, con_dp=True))):
        if solucion is None:
            salida.append(f"{nombre:8}: sin solución")
        else:
            es, cs = solucion
            salida.append(f"{nombre:8}: acelerar {con_nombres(es, etapas)} (reducción {sum(d[i - 1] for i in es)}, "
                          f"costo {sum(c[i - 1] for i in es)}); auditar {con_nombres(cs, nombres)} "
                          f"(costo {sum(a[j - 1] for j in cs)})")
    segundos, _ = mediana_tiempo(v2_exacto, c, d, S, a, r, Bc)
    salida.append(f"Tiempo del exacto (mediana de {REPETICIONES}): {segundos * 1e3:.3f} ms")


def caso_v3(caso: Caso, salida: list[str], con_exacto: bool = True) -> None:
    """V3: duración sin acelerar, exacto, heurística entregada, heurística con el desempate de la guía y trazas."""
    t, c, d, E, B = caso.t, caso.c, caso.d, caso.E, caso.parametros["presupuesto_aceleracion_B"]
    n, nombres = len(t), caso.etapas
    L0, _, _ = ruta_mas_larga(t, d, E, [False] * (n + 1))
    salida.append(f"Entrada: n = {n} etapas, m = {len(E)} aristas, B = {B}; duración sin acelerar L = {L0}")

    def ruta_final(A: list[int]) -> str:
        enA = [False] * (n + 1)
        for i in A:
            enA[i] = True
        _, ruta = ruta_critica_lexicografica(t, d, E, enA)
        return " → ".join(nombres[i - 1] for i in ruta)

    def informe(nombre: str, L: int, A: list[int]) -> None:
        salida.append(f"{nombre}: duración {L}, acelerar {con_nombres(A, nombres)}, costo {sum(c[i - 1] for i in A)}; "
                      f"ruta crítica final {ruta_final(A)}")

    if con_exacto and n <= EXACTO_MAXIMO:
        if n <= 16:
            segundos, (Lx, Ax) = mediana_tiempo(exacto_dag, t, c, d, E, B)
            cuantas = f"mediana de {REPETICIONES}"
        else:  # con más etapas una sola corrida ya tarda segundos
            inicio = time.perf_counter()
            Lx, Ax = exacto_dag(t, c, d, E, B)
            segundos, cuantas = time.perf_counter() - inicio, "una corrida"
        informe("Exacto (2^n subconjuntos)", Lx, Ax)
        salida.append(f"  tiempo del exacto ({cuantas}): {segundos:.4f} s")
    else:
        salida.append("Exacto: omitido.")
    for nombre, funcion, forma in (("Heurística entregada (unión de críticas)", heuristica_dag, "críticas"),
                                   ("Heurística con desempate de la guía", heuristica_dag_guia, "ruta")):
        traza: list = []
        L, A = funcion(t, c, d, E, B, traza)
        informe(nombre, L, A)
        salida.append(f"  traza (L, {'etapas críticas' if forma == 'críticas' else 'ruta crítica lexicográfica'}, "
                      f"elegida, presupuesto restante):")
        for paso, (Lp, parte, elegido, resto) in enumerate(traza, 1):
            etiqueta = " ".join(nombres[i - 1] for i in parte)
            salida.append(f"    {paso}. L = {Lp:3}  [{etiqueta}]  elegida = "
                          f"{nombres[elegido - 1] if elegido else '—'}  resto = {resto}")
        segundos, _ = mediana_tiempo(funcion, t, c, d, E, B)
        salida.append(f"  tiempo (mediana de {REPETICIONES}): {segundos * 1e3:.3f} ms")
    if es_cadena(n, E):
        DP = dp_cadena(c, d, B)
        salida.append(f"Cadena: Σt − DP[n][B] = {sum(t)} − {DP[n][B]} = {sum(t) - DP[n][B]} "
                      f"(debe ser la duración del exacto) con etapas {con_nombres(recuperar_etapas(DP, c, B), nombres)}")


def ejecutar(variante: str, ruta: Path, dag_base: bool = False, con_exacto: bool = True) -> list[str]:
    """Líneas de evidencia de un caso."""
    random.seed(SEMILLA)
    caso = cargar(ruta, dag_base)
    salida = [f"Caso: {variante} sobre {ruta.name}" + (" con las aristas de dag_v3_base.json" if dag_base else ""),
              f"Python {platform.python_version()}; semilla {SEMILLA} (algoritmos deterministas)"]
    {"v1": caso_v1, "v2": caso_v2}.get(variante, lambda k, s: caso_v3(k, s, con_exacto))(caso, salida)
    return salida


def auto(ruta: Path) -> None:
    """Corre la variante que dice el archivo (las tres si no la dice) y guarda un log por variante en logs/."""
    variante = VARIANTES.get(json.loads(ruta.read_text(encoding="utf-8"))["parametros"].get("variante"))
    LOGS.mkdir(exist_ok=True)
    for v in ([variante] if variante else ["v1", "v2", "v3"]):
        try:
            texto = "\n".join(ejecutar(v, ruta)) + "\n"
        except KeyError as error:  # falta un campo de entrada que esa variante necesita
            texto = f"No se pudo correr {v} sobre {ruta.name}: falta el campo {error}\n"
        (LOGS / f"{ruta.stem.strip()}_{v}.txt").write_text(texto, encoding="utf-8")
        print(f"== {v} (guardado en logs/{ruta.stem.strip()}_{v}.txt)\n{texto}")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    argumentos = sys.argv[1:]
    if argumentos == ["todos"]:
        EVIDENCIAS.mkdir(exist_ok=True)
        for nombre, variante, ruta, dag_base in CASOS:
            texto = "\n".join(ejecutar(variante, ruta, dag_base)) + "\n"
            (EVIDENCIAS / f"{nombre}.txt").write_text(texto, encoding="utf-8")
            print(f"== {nombre} (guardado en evidencias/{nombre}.txt)\n{texto}")
        return 0
    if len(argumentos) == 2 and argumentos[0] == "auto":
        auto(resolver(argumentos[1]))
        return 0
    opciones = {a for a in argumentos if a.startswith("--")}
    posicionales = [a for a in argumentos if not a.startswith("--")]
    if len(posicionales) != 2 or posicionales[0] not in ("v1", "v2", "v3") or opciones - {"--dag-base", "--sin-exacto"}:
        print(__doc__)
        return 2
    print("\n".join(ejecutar(posicionales[0], resolver(posicionales[1]), "--dag-base" in opciones,
                              "--sin-exacto" not in opciones)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
