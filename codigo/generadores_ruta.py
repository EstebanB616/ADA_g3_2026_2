"""Proyecto Ruta: generadores de instancias sintéticas reproducibles [D8].

Los valores por defecto salen del JSON del proyecto: allí t_i va de 16 a 35, c_i de 5 a 17,
d_i es entre el 23,5 % y el 40 % de t_i, B = 72 de Σc_i = 224 (fracción 0,32)
y Σ|S_j| / (N·r) = 95/420 ≈ 0,23.
"""

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

# Modo "correlada" [D15]: d_i / c_i del JSON está entre 2/3 y 0,80.
RANGO_RHO = (0.67, 0.80)
DATOS = Path(__file__).parent.parent / "datos"
ARCHIVO_JSON = DATOS / "entrada_G3_mochila_20_nodos .json"
ARCHIVO_DAG_BASE = DATOS / "dag_v3_base.json"  # aristas del DAG base [D14]
SEMILLA_DAG_BASE = 2026
ANCHOS_DAG_BASE = (1, 3, 3, 3, 3, 3, 3, 1)  # etapas por capa, con las etapas del JSON en orden
M_DAG_BASE = 40  # m = 2n


@dataclass(frozen=True)
class InstanciaCadena:
    """Instancia de P1: duraciones t, costos c, reducciones d (0 <= d_i <= t_i) y presupuesto B."""

    t: list[int]
    c: list[int]
    d: list[int]
    B: int


@dataclass(frozen=True)
class InstanciaCobertura:
    """Instancia de P2: S[j - 1] son las categorías (de 1 a r) que cubre la interacción j."""

    S: list[set[int]]
    r: int


@dataclass(frozen=True)
class InstanciaDAG:
    """Instancia de V3: como InstanciaCadena, más las precedencias E (pares (u, v) desde 1)."""

    t: list[int]
    c: list[int]
    d: list[int]
    E: list[tuple[int, int]]
    B: int


@dataclass(frozen=True)
class InstanciaV2:
    """Instancia de V2: etapas (c, d), candidatos S con costos a, r categorías y presupuesto conjunto Bc."""

    c: list[int]
    d: list[int]
    S: list[set[int]]
    a: list[int]
    r: int
    Bc: int


def instancia_v2_json() -> InstanciaV2:
    """V2 del JSON del proyecto. Los candidatos van por etapa y, en cada una, parcial y completa [D11]."""
    datos = json.loads(ARCHIVO_JSON.read_text(encoding="utf-8"))
    etapas = datos["etapas"]
    variaciones = [v for e in etapas for v in e["variaciones_auditoria"]]
    return InstanciaV2(
        [e["costo_aceleracion"] for e in etapas],
        [e["reduccion_tiempo_si_acelera"] for e in etapas],
        [{int(riesgo[1:]) for riesgo in v["riesgos_cubiertos"]} for v in variaciones],
        [v["costo"] for v in variaciones],
        datos["parametros"]["numero_categorias_riesgo"],
        datos["parametros"]["presupuesto_conjunto_aceleracion_y_auditoria"],
    )


def _azar(semilla: int | random.Random) -> random.Random:
    """Un entero crea un generador nuevo; un random.Random se usa tal cual, para encadenar instancias."""
    return semilla if isinstance(semilla, random.Random) else random.Random(semilla)


def generar_cadena(
    n: int,
    semilla: int | random.Random,
    rango_t: tuple[int, int] = (16, 35),
    rango_c: tuple[int, int] = (5, 17),
    rango_proporcion_d: tuple[float, float] = (0.2, 0.4),
    fraccion_B: float = 0.32,
    correlacion: str = "independiente",
) -> InstanciaCadena:
    """Instancia aleatoria de P1 con n etapas.

    - t_i y c_i son enteros uniformes en rango_t y rango_c, ambos extremos incluidos.
    - correlacion = "independiente" (por defecto): d_i es un entero uniforme entre ⌈a·t_i⌉ y
      ⌊b·t_i⌋, con (a, b) = rango_proporcion_d. No depende de c_i. Como b <= 1, siempre
      d_i <= t_i. Si el intervalo queda vacío, d_i = ⌊b·t_i⌋.
    - correlacion = "correlada" [D15]: d_i = redondeo(ρ_i·c_i), con ρ_i uniforme en RANGO_RHO y
      las mitades hacia arriba, recortado a t_i. No usa rango_proporcion_d.
    - B = ⌊fraccion_B · Σc_i⌋: con 0 no cabe ninguna etapa de costo positivo; con 1 caben todas.
    """
    t_min, t_max = rango_t
    c_min, c_max = rango_c
    a, b = rango_proporcion_d
    if n < 1:
        raise ValueError("n debe ser al menos 1")
    if not (0 <= t_min <= t_max and 0 <= c_min <= c_max):
        raise ValueError("los rangos de t y c deben cumplir 0 <= mínimo <= máximo")
    if not 0 <= a <= b <= 1:
        raise ValueError("rango_proporcion_d debe cumplir 0 <= a <= b <= 1")
    if not 0 <= fraccion_B <= 1:
        raise ValueError("fraccion_B debe estar entre 0 y 1")
    if correlacion not in ("independiente", "correlada"):
        raise ValueError('correlacion debe ser "independiente" o "correlada"')

    azar = _azar(semilla)
    t, c, d = [], [], []
    for _ in range(n):
        ti = azar.randint(t_min, t_max)
        ci = azar.randint(c_min, c_max)
        if correlacion == "independiente":
            alto = math.floor(b * ti)
            bajo = min(math.ceil(a * ti), alto)
            di = azar.randint(bajo, alto)
        else:
            di = min(ti, math.floor(azar.uniform(*RANGO_RHO) * ci + 0.5))
        t.append(ti)
        c.append(ci)
        d.append(di)
    return InstanciaCadena(t, c, d, math.floor(fraccion_B * sum(c)))


def generar_cobertura(n: int, r: int, p: float, semilla: int | random.Random) -> InstanciaCobertura:
    """Instancia aleatoria y factible de P2 con n interacciones y r categorías.

    Cada categoría entra en cada interacción con probabilidad p, de forma independiente.
    Garantía de factibilidad: cada categoría que ninguna interacción cubre se agrega a una
    interacción elegida al azar. Esa reparación ocurre con probabilidad (1 − p)^n por categoría.
    """
    if n < 1 or r < 1:
        raise ValueError("n y r deben ser al menos 1")
    if not 0 <= p <= 1:
        raise ValueError("p debe estar entre 0 y 1")

    azar = _azar(semilla)
    S = [{e for e in range(1, r + 1) if azar.random() < p} for _ in range(n)]
    for e in range(1, r + 1):
        if not any(e in s for s in S):
            S[azar.randrange(n)].add(e)
    return InstanciaCobertura(S, r)


def costos_independientes(N: int, semilla: int | random.Random, a_max: int = 10) -> list[int]:
    """Costos de auditoría enteros uniformes en 1..a_max, sin relación con lo que cubren (sección 26.5)."""
    azar = _azar(semilla)
    return [azar.randint(1, a_max) for _ in range(N)]


def costos_correlacionados(S: list[set[int]], semilla: int | random.Random) -> list[int]:
    """a_j = |S_j| + un entero uniforme en {0, 1, 2}, y al menos 1 [D1] (sección 26.5).

    El mínimo de 1 solo cambia candidatos con S_j vacío, que ningún algoritmo elige.
    """
    azar = _azar(semilla)
    return [max(1, len(s) + azar.randint(0, 2)) for s in S]


def adversaria_ponderada(r: int) -> tuple[list[set[int]], list[int]]:
    """Familia de 26.4: devuelve (S, a). El voraz ponderado paga L·H(r) y el óptimo L + 1.

    r unitarios {i} con a_i = L/i, y R con a = L + 1, donde L = mcm(1, ..., r).
    No tiene semilla porque no hay nada al azar.
    """
    if r < 3:
        raise ValueError("r debe ser al menos 3")
    L = math.lcm(*range(1, r + 1))
    S = [{i} for i in range(1, r + 1)] + [set(range(1, r + 1))]
    return S, [L // i for i in range(1, r + 1)] + [L + 1]


def cobertura_con_unitarios(N: int, r: int, p: float, semilla: int | random.Random) -> InstanciaCobertura:
    """{1}, ..., {r} y N - r candidatos de generar_cobertura: todas las 2^r máscaras son alcanzables.

    Es el peor caso en tiempo de la DP sobre máscaras (sección 27.4), con α = 2^r.
    """
    if not 1 <= r < N:
        raise ValueError("se necesita 1 <= r < N")
    resto = generar_cobertura(N - r, r, p, semilla).S
    return InstanciaCobertura([{e} for e in range(1, r + 1)] + resto, r)


def adversaria_cobertura(k: int) -> InstanciaCobertura:
    """Instancia de P2 donde el voraz usa k interacciones y el óptimo 2 (sección 21.4).

    Hay dos filas de 2^k − 1 categorías, así que r = 2^(k+1) − 2 y n = k + 2.
    La interacción i <= k tiene 2^(i−1) categorías de cada fila; las dos últimas son las filas.
    """
    if k < 2:
        raise ValueError("k debe ser al menos 2")
    mitad = 2**k - 1
    fila_a = list(range(1, mitad + 1))
    fila_b = list(range(mitad + 1, 2 * mitad + 1))
    S = []
    inicio = 0
    for i in range(1, k + 1):
        ancho = 2 ** (i - 1)
        S.append(set(fila_a[inicio:inicio + ancho]) | set(fila_b[inicio:inicio + ancho]))
        inicio += ancho
    S.append(set(fila_a))
    S.append(set(fila_b))
    return InstanciaCobertura(S, 2 * mitad)


def peor_caso_voraz(m: int) -> InstanciaCobertura:
    """Familia de P2 en la que el voraz de la sección 19.1 trabaja Θ(N·r²) (sección 19.3).

    r = 2m y N = 4m = 2r. Primero van los m conjuntos unitarios {1}, …, {m} y después
    3m copias de {m+1, …, 2m}. El voraz elige una copia y luego los m unitarios, así que
    k = m + 1. Es el peor caso en tiempo, no en razón: m + 1 es también el óptimo.
    No tiene semilla porque no hay nada al azar.
    """
    if m < 1:
        raise ValueError("m debe ser al menos 1")
    unitarios = [{e} for e in range(1, m + 1)]
    copias = [set(range(m + 1, 2 * m + 1)) for _ in range(3 * m)]
    return InstanciaCobertura(unitarios + copias, 2 * m)


def adversaria_razon(M: int) -> InstanciaCadena:
    """Instancia de P1 donde el voraz por razón obtiene 2 y el óptimo M (sección 22.4).

    c = (1, M), d = (2, M), B = M y t_i = d_i + 1. La heurística con la mejor etapa sola da M.
    """
    if M < 3:
        raise ValueError("M debe ser al menos 3")
    d = [2, M]
    return InstanciaCadena([x + 1 for x in d], [1, M], d, M)


def adversaria_mitad(M: int) -> InstanciaCadena:
    """Instancia de P1 donde la heurística obtiene M + 2 y el óptimo 2M (sección 22.3).

    c = (1, M, M), d = (2, M, M), B = 2M y t_i = d_i + 1. La razón (M + 2)/(2M) tiende a 1/2.
    En duración, la heurística da M + 3 y el óptimo 5 (sección 22.5).
    """
    if M < 3:
        raise ValueError("M debe ser al menos 3")
    d = [2, M, M]
    return InstanciaCadena([x + 1 for x in d], [1, M, M], d, 2 * M)


def anchos_de_capas(n: int, m: int) -> list[int]:
    """Etapas por capa de un DAG por capas con n etapas en el que caben m aristas.

    La primera y la última capa tienen una etapa. Las demás se reparten lo más parejo posible
    con a lo sumo w por capa, con el menor w >= 3 para el que caben m aristas entre capas
    consecutivas. Con n = 20 y m = 40 da ANCHOS_DAG_BASE.
    """
    if n < 3:
        raise ValueError("un DAG por capas necesita n >= 3")
    interior = n - 2
    for w in range(3, max(3, interior) + 1):
        k = math.ceil(interior / w)
        base, sobran = divmod(interior, k)
        anchos = [1] + [base + 1] * sobran + [base] * (k - sobran) + [1]
        if sum(a * b for a, b in zip(anchos, anchos[1:])) >= m:
            return anchos
    raise ValueError(f"con n = {n} no caben {m} aristas en un DAG por capas")


def partir_en_capas(etapas: list[int], anchos: list[int] | tuple[int, ...]) -> list[list[int]]:
    """Corta la lista de etapas, en su orden, en capas de los anchos dados."""
    capas = []
    inicio = 0
    for ancho in anchos:
        capas.append(etapas[inicio:inicio + ancho])
        inicio += ancho
    return capas


def aristas_por_capas(capas: list[list[int]], m: int, semilla: int | random.Random) -> list[tuple[int, int]]:
    """m aristas al azar, todas entre capas consecutivas.

    Primero cada etapa que no está en la primera capa recibe una predecesora, y cada etapa que
    no está en la última y sigue sin sucesora recibe una. Después se completan las m aristas
    al azar entre las que faltan.
    """
    azar = _azar(semilla)
    E = set()
    for anterior, capa in zip(capas, capas[1:]):
        nuevas = {(azar.choice(anterior), v) for v in capa}
        E |= nuevas
        con_sucesora = {u for u, _ in nuevas}  # las de anterior solo pueden tener sucesoras en capa
        for u in anterior:
            if u not in con_sucesora:
                E.add((u, azar.choice(capa)))
    libres = [(u, v) for anterior, capa in zip(capas, capas[1:]) for u in anterior for v in capa
              if (u, v) not in E]
    if not len(E) <= m <= len(E) + len(libres):
        raise ValueError(f"m debe estar entre {len(E)} y {len(E) + len(libres)} para estas capas")
    E.update(azar.sample(libres, m - len(E)))
    return sorted(E)


def generar_dag(n: int, m: int, semilla: int | random.Random, **parametros) -> InstanciaDAG:
    """Instancia aleatoria de V3 con n etapas y m aristas.

    t, c, d y B salen de generar_cadena. Las capas tienen los anchos de anchos_de_capas y las
    etapas se reparten en ellas en orden barajado, así que el índice no es un orden topológico.
    """
    azar = _azar(semilla)
    cadena = generar_cadena(n, azar, **parametros)
    capas = partir_en_capas(azar.sample(range(1, n + 1), n), anchos_de_capas(n, m))
    return InstanciaDAG(cadena.t, cadena.c, cadena.d, aristas_por_capas(capas, m, azar), cadena.B)


def construir_dag_base() -> tuple[list[list[int]], list[tuple[int, int]]]:
    """Capas y aristas del DAG base [D14]: etapas 1..20 en orden y semilla SEMILLA_DAG_BASE."""
    capas = partir_en_capas(list(range(1, sum(ANCHOS_DAG_BASE) + 1)), ANCHOS_DAG_BASE)
    return capas, aristas_por_capas(capas, M_DAG_BASE, SEMILLA_DAG_BASE)


def guardar_dag_base() -> None:
    """Escribe dag_v3_base.json, con el formato «flujo» del JSON del proyecto."""
    datos = json.loads(ARCHIVO_JSON.read_text(encoding="utf-8"))
    nombre = {i: e["id"] for i, e in enumerate(datos["etapas"], 1)}
    capas, E = construir_dag_base()
    salida = {
        "descripcion": "DAG base de V3 [D14]: aristas sobre las 20 etapas del JSON del proyecto",
        "semilla": SEMILLA_DAG_BASE,
        "capas": [[nombre[v] for v in capa] for capa in capas],
        "flujo": [{"origen": nombre[u], "destino": nombre[v]} for u, v in E],
    }
    ARCHIVO_DAG_BASE.write_text(json.dumps(salida, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def dag_base_v3() -> InstanciaDAG:
    """El DAG base [D14]: t, c, d y B del JSON del proyecto y las aristas de dag_v3_base.json."""
    datos = json.loads(ARCHIVO_JSON.read_text(encoding="utf-8"))
    etapas = datos["etapas"]
    numero = {e["id"]: i for i, e in enumerate(etapas, 1)}
    flujo = json.loads(ARCHIVO_DAG_BASE.read_text(encoding="utf-8"))["flujo"]
    return InstanciaDAG([e["duracion_normal"] for e in etapas], [e["costo_aceleracion"] for e in etapas],
                        [e["reduccion_tiempo_si_acelera"] for e in etapas],
                        [(numero[a["origen"]], numero[a["destino"]]) for a in flujo],
                        datos["parametros"]["presupuesto_aceleracion_B"])


def adversaria_dag() -> InstanciaDAG:
    """Instancia de V3 donde la heurística no es óptima, hallada por buscar_contraejemplo.py (sección 29.4).

    La etapa 1 precede a las etapas 2 y 3, que corren en paralelo. La heurística acelera la 3,
    que no reduce L, y obtiene 8. El óptimo acelera la 1 y obtiene 4.
    """
    return InstanciaDAG([5, 3, 3], [3, 3, 1], [4, 1, 2], [(1, 2), (1, 3)], 3)


if __name__ == "__main__":
    guardar_dag_base()
    print(f"Guardado en {ARCHIVO_DAG_BASE.name}")
