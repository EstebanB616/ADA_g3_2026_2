"""Proyecto Ruta: algoritmos exactos y aproximados para P1 (aceleración), P2 (auditoría), V2 (presupuesto conjunto) y V3 (DAG).

Las etapas, los candidatos y las categorías se numeran desde 1, como en el documento.
Las listas de Python empiezan en 0, por eso la etapa i usa c[i - 1] y d[i - 1].
"""

import math
from collections import deque
from functools import cmp_to_key


def dp_cadena(c: list[int], d: list[int], B: int) -> list[list[int]]:
    """Tabla de P1: DP[i][b] es la mayor reducción con las etapas 1..i y presupuesto b.

    El óptimo es DP[n][B]. Tiempo y memoria: Θ(n·B).
    """
    n = len(c)
    DP = [[0] * (B + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for b in range(B + 1):
            DP[i][b] = DP[i - 1][b]
            if c[i - 1] <= b:
                v = DP[i - 1][b - c[i - 1]] + d[i - 1]
                if v > DP[i][b]:
                    DP[i][b] = v
    return DP


def recuperar_etapas(DP: list[list[int]], c: list[int], B: int) -> list[int]:
    """Etapas de una solución óptima de P1, a partir de la tabla de dp_cadena. Tiempo: Θ(n)."""
    etapas = []
    b = B
    for i in range(len(c), 0, -1):
        if DP[i][b] != DP[i - 1][b]:
            etapas.append(i)
            b -= c[i - 1]
    etapas.reverse()
    return etapas


def dp_cadena_1d(c: list[int], d: list[int], B: int) -> list[int]:
    """Última fila de la tabla de P1: F[b] es la mayor reducción con presupuesto b.

    Tiempo: O(n·B). Memoria: O(B). No permite recuperar las etapas elegidas.
    """
    F = [0] * (B + 1)
    for i in range(1, len(c) + 1):
        # b baja para que F[b - c] todavía sea de la fila anterior.
        for b in range(B, c[i - 1] - 1, -1):
            F[b] = max(F[b], F[b - c[i - 1]] + d[i - 1])
    return F


def fuerza_bruta_cadena(c: list[int], d: list[int], B: int) -> tuple[int, list[int]]:
    """P1 probando los 2^n subconjuntos: devuelve (reducción óptima, etapas). Tiempo: Θ(n·2^n)."""
    n = len(c)
    mejor = 0
    sol = 0
    for m in range(2**n):
        costo = 0
        reduccion = 0
        for i in range(1, n + 1):
            if (m >> (i - 1)) & 1:
                costo += c[i - 1]
                reduccion += d[i - 1]
        if costo <= B and reduccion > mejor:
            mejor = reduccion
            sol = m
    return mejor, [i for i in range(1, n + 1) if (sol >> (i - 1)) & 1]


def siguiente_combinacion(C: list[int], N: int) -> bool:
    """Cambia C por la siguiente combinación de {1..N} en orden lexicográfico.

    Devuelve False, sin cambiar C, si C ya era la última. Tiempo: O(k), con k = len(C).
    """
    k = len(C)
    i = k
    while i >= 1 and C[i - 1] == N - k + i:
        i -= 1
    if i == 0:
        return False
    C[i - 1] += 1
    for l in range(i + 1, k + 1):
        C[l - 1] = C[l - 2] + 1
    return True


def fuerza_bruta_cobertura(S: list[set[int]], r: int) -> list[int] | None:
    """P2 por tamaño creciente: menor grupo de candidatos que cubre las categorías 1..r (r >= 1).

    S[j - 1] son las categorías del candidato j. Devuelve None si ni todos juntos cubren.
    Tiempo: O(N·r + N^k) si el óptimo tiene tamaño k; Θ(N·2^N) en el peor caso.
    """
    N = len(S)
    P = [sum(1 << (categoria - 1) for categoria in conjunto) for conjunto in S]
    R = 2**r - 1

    union = 0
    for mascara in P:
        union |= mascara
    if union != R:
        return None

    for k in range(1, N + 1):
        C = list(range(1, k + 1))
        hay_mas = True
        while hay_mas:
            u = 0
            for j in C:
                u |= P[j - 1]
            if u == R:
                return C
            hay_mas = siguiente_combinacion(C, N)
    return None


def fuerza_bruta_cobertura_ponderada(S: list[set[int]], a: list[int], r: int) -> list[int] | None:
    """V1 recorriendo los 2^N subconjuntos de candidatos: una cobertura de costo mínimo (sección 26.5).

    Entre las de costo mínimo devuelve la de menos candidatos y, entre esas, la primera en orden
    lexicográfico; así, con a_j = 1 coincide con fuerza_bruta_cobertura. Devuelve None si es infactible.
    La unión y el costo de cada subconjunto salen de los del subconjunto sin su menor candidato.
    Tiempo: Θ(σ + 2^N). Memoria: Θ(2^N).
    """
    N = len(S)
    P = [sum(1 << (categoria - 1) for categoria in conjunto) for conjunto in S]
    R = 2**r - 1
    union = [0] * (1 << N)
    costo = [0] * (1 << N)
    mejor = None  # máscara de candidatos
    mejor_costo = mejor_tamano = 0
    for m in range(1, 1 << N):
        resto = m & (m - 1)
        j = (m ^ resto).bit_length() - 1
        union[m] = union[resto] | P[j]
        costo[m] = costo[resto] + a[j]
        if union[m] != R or (mejor is not None and costo[m] > mejor_costo):
            continue
        tamano = m.bit_count()
        if mejor is None or costo[m] < mejor_costo or tamano < mejor_tamano:
            es_mejor = True
        else:
            # A igual tamaño, va antes en orden lexicográfico la que tiene el menor candidato distinto.
            distintos = m ^ mejor
            es_mejor = tamano == mejor_tamano and m & (distintos & -distintos) != 0
        if es_mejor:
            mejor, mejor_costo, mejor_tamano = m, costo[m], tamano
    if mejor is None:
        return None
    return [j for j in range(1, N + 1) if mejor >> (j - 1) & 1]


def voraz_cobertura(S: list[set[int]], r: int) -> list[int] | None:
    """Voraz de P2 (sección 19.1, línea por línea): elige el candidato con más categorías nuevas.

    En un empate elige el menor índice [D11]. Devuelve None si la instancia es infactible.
    Las categorías deben estar entre 1 y r. Usa a lo sumo H(Δ)·OPT candidatos (sección 20).
    Tiempo: Θ(r + k·(N + σ)), con σ = Σ|S_j| y k = |C|.
    """
    N = len(S)
    cubierto = [False] * (r + 1)
    for j in range(1, N + 1):
        for e in S[j - 1]:
            cubierto[e] = True
    for e in range(1, r + 1):
        if not cubierto[e]:
            return None

    cubierto = [False] * (r + 1)
    faltan = r
    C = []
    while faltan > 0:
        mejor = 0
        elegido = 0
        for j in range(1, N + 1):
            g = 0
            for e in S[j - 1]:
                if not cubierto[e]:
                    g += 1
            if g > mejor:
                mejor = g
                elegido = j
        C.append(elegido)
        for e in S[elegido - 1]:
            if not cubierto[e]:
                cubierto[e] = True
                faltan -= 1
    return C


def voraz_cobertura_conteos(S: list[set[int]], r: int) -> list[int] | None:
    """El mismo voraz con conteos incrementales (sección 19.5, línea por línea).

    g[j] = |S_j sin cubrir| se actualiza solo cuando se cubre una categoría, con las listas
    inversas L[e]. Devuelve exactamente lo mismo que voraz_cobertura, o None si es infactible.
    Tiempo: Θ(r + σ + k·N), con σ = Σ|S_j| y k = |C|.
    """
    N = len(S)
    L = [[] for _ in range(r + 1)]
    cubierto = [False] * (r + 1)
    g = [0] * (N + 1)
    for j in range(1, N + 1):
        g[j] = len(S[j - 1])
        for e in S[j - 1]:
            L[e].append(j)
    for e in range(1, r + 1):
        if not L[e]:
            return None

    faltan = r
    C = []
    while faltan > 0:
        elegido = 1
        for j in range(2, N + 1):
            if g[j] > g[elegido]:
                elegido = j
        C.append(elegido)
        for e in S[elegido - 1]:
            if not cubierto[e]:
                cubierto[e] = True
                faltan -= 1
                for i in L[e]:
                    g[i] -= 1
    return C


def voraz_por_razon(c: list[int], d: list[int], B: int) -> tuple[list[int], int]:
    """Líneas 1–6 de la sección 22: toma las etapas por d_i/c_i decreciente mientras quepan.

    Las etapas con c_i = 0 van primero y los empates van al menor índice. Sin garantía
    constante (sección 22.4). Tiempo: Θ(n + m log m), con m = etapas con c_i <= B.
    """

    def antes(i: int, j: int) -> int:
        ci, cj = c[i - 1], c[j - 1]
        if (ci == 0) != (cj == 0):
            return -1 if ci == 0 else 1
        if ci > 0 and d[i - 1] * cj != d[j - 1] * ci:
            return -1 if d[i - 1] * cj > d[j - 1] * ci else 1
        return -1 if i < j else 1

    elegibles = sorted((i for i in range(1, len(c) + 1) if c[i - 1] <= B), key=cmp_to_key(antes))
    etapas = []
    costo = 0
    reduccion = 0
    for i in elegibles:
        if costo + c[i - 1] <= B:
            etapas.append(i)
            costo += c[i - 1]
            reduccion += d[i - 1]
    return sorted(etapas), reduccion


def razon_cadena(c: list[int], d: list[int], B: int) -> tuple[list[int], int]:
    """Heurística de la sección 22: lo mejor entre voraz_por_razon y la mejor etapa sola.

    Garantiza al menos la mitad de la reducción óptima. Tiempo: Θ(n + m log m).
    """
    etapas, reduccion = voraz_por_razon(c, d, B)
    elegibles = [i for i in range(1, len(c) + 1) if c[i - 1] <= B]
    if elegibles:
        u = max(elegibles, key=lambda i: (d[i - 1], -i))
        if d[u - 1] > reduccion:
            return [u], d[u - 1]
    return etapas, reduccion


def voraz_cobertura_ponderada(S: list[set[int]], a: list[int], r: int,
                              traza: list | None = None) -> list[int] | None:
    """Voraz de V1 (sección 26.2): elige el menor costo por categoría nueva, a_j / g_j.

    Compara con productos y en un empate elige el menor índice [D11]. Devuelve None si la
    instancia es infactible. Cumple a(C) <= H(Δ)·a* (sección 26.4).
    Tiempo: Θ(r + k·(N + σ)), con σ = Σ|S_j| y k = |C|.
    Si se pasa una lista en traza, cada elección le agrega (j, g_j, a_j, categorías nuevas ordenadas);
    la traza no cambia lo que se elige ni el tiempo asintótico.
    """
    N = len(S)
    cubierto = [False] * (r + 1)
    for j in range(1, N + 1):
        for e in S[j - 1]:
            cubierto[e] = True
    for e in range(1, r + 1):
        if not cubierto[e]:
            return None

    cubierto = [False] * (r + 1)
    faltan = r
    C = []
    while faltan > 0:
        elegido = 0
        g_mejor = 0
        for j in range(1, N + 1):
            g = 0
            for e in S[j - 1]:
                if not cubierto[e]:
                    g += 1
            if g > 0 and (elegido == 0 or a[j - 1] * g_mejor < a[elegido - 1] * g):
                g_mejor = g
                elegido = j
        C.append(elegido)
        nuevas = []
        for e in S[elegido - 1]:
            if not cubierto[e]:
                cubierto[e] = True
                faltan -= 1
                nuevas.append(e)
        if traza is not None:
            traza.append((elegido, g_mejor, a[elegido - 1], sorted(nuevas)))
    return C


def cobertura_min_costo(S: list[set[int]], a: list[int], r: int) -> tuple[list, list]:
    """DP sobre máscaras de categorías (sección 27.4, líneas 1–9): devuelve (f, padre).

    f[X] es el menor costo de candidatos cuya unión es la máscara X (math.inf si no hay), así que
    a* = f[-1]. La cobertura se recupera con recuperar_cobertura.
    Tiempo: Θ(2^r + σ + α·N), con α = máscaras alcanzables. Memoria: Θ(2^r).
    """
    N = len(S)
    P = [0] * (N + 1)
    for j in range(1, N + 1):
        for e in S[j - 1]:
            P[j] |= 1 << (e - 1)
    Rm = (1 << r) - 1
    f = [math.inf] * (Rm + 1)
    padre = [None] * (Rm + 1)
    f[0] = 0
    for X in range(Rm + 1):
        if f[X] < math.inf:
            for j in range(1, N + 1):
                Y = X | P[j]
                if f[X] + a[j - 1] < f[Y]:
                    f[Y] = f[X] + a[j - 1]
                    padre[Y] = (X, j)
    return f, padre


def recuperar_cobertura(padre: list) -> list[int]:
    """Candidatos de una cobertura de costo a*, solo si es factible (sección 27.4, líneas 12–13)."""
    C = []
    Y = len(padre) - 1
    while Y != 0:
        Y, j = padre[Y]
        C.append(j)
    return sorted(C)


def v2_exacto(c: list[int], d: list[int], S: list[set[int]], a: list[int], r: int,
              Bc: int) -> tuple[list[int], list[int]] | None:
    """V2 exacto (sección 27.4): devuelve (etapas, candidatos), o None si es infactible.

    Gasta a* en auditoría y acelera con la DP de P1 y Bc - a* (sección 27.3).
    Tiempo: Θ(2^r + σ + α·N + n·(Bc - a* + 1)).
    """
    f, padre = cobertura_min_costo(S, a, r)
    a_estrella = f[-1]
    if a_estrella > Bc:  # también si a* es infinito
        return None
    resto = Bc - a_estrella
    return recuperar_etapas(dp_cadena(c, d, resto), c, resto), recuperar_cobertura(padre)


def v2_heuristica_regla1(c: list[int], d: list[int], S: list[set[int]], a: list[int], r: int, Bc: int,
                  con_dp: bool = False) -> tuple[list[int], list[int]] | None:
    """V2 con la REGLA 1: armado el plan, cambiar una etapa o una interacción si la duración baja."""
    C = voraz_cobertura_ponderada(S, a, r)
    if C is None or sum(a[j - 1] for j in C) > Bc:
        return None
    todas = set(range(1, r + 1))

    def acelerar(resto):
        if con_dp:
            return recuperar_etapas(dp_cadena(c, d, resto), c, resto)
        return razon_cadena(c, d, resto)[0]

    etapas = acelerar(Bc - sum(a[j - 1] for j in C))
    mejoro = True
    while mejoro:
        mejoro = False
        reduccion = sum(d[i - 1] for i in etapas)
        libre = Bc - sum(a[j - 1] for j in C) - sum(c[i - 1] for i in etapas)
        # a) cambiar una etapa acelerada por otra
        for sale, entra in ((x, y) for x in etapas for y in range(1, len(c) + 1) if y not in etapas):
            if c[entra - 1] - c[sale - 1] <= libre and d[entra - 1] > d[sale - 1]:
                etapas = sorted([i for i in etapas if i != sale] + [entra])
                mejoro = True
                break
        if mejoro:
            continue
        # b) cambiar una interacción auditada por otra y volver a acelerar con lo que sobra
        for sale, entra in ((x, y) for x in C for y in range(1, len(S) + 1) if y not in C):
            nueva = [j for j in C if j != sale] + [entra]
            resto = Bc - sum(a[j - 1] for j in nueva)
            if resto >= 0 and todas <= set().union(*(S[j - 1] for j in nueva)):
                otras = acelerar(resto)
                if sum(d[i - 1] for i in otras) > reduccion:
                    C, etapas, mejoro = nueva, otras, True
                    break
    print("Regla 1: reducción final", sum(d[i - 1] for i in etapas), "con auditoría de costo", sum(a[j - 1] for j in C))
    return etapas, sorted(C)

def v2_heuristica_regla2(c: list[int], d: list[int], S: list[set[int]], a: list[int], r: int, Bc: int,
                  con_dp: bool = False) -> tuple[list[int], list[int]] | None:
    """V2 con la REGLA 2: dos costos de auditoría; se acelera con lo que sobra de cada uno; gana la menor duración."""
    primera = voraz_cobertura_ponderada(S, a, r)
    if primera is None:
        return None
    # Segunda cobertura: el voraz sin una de sus propias elecciones; se toma la más barata de esas.
    otras = []
    for x in primera:
        C = voraz_cobertura_ponderada([set() if j == x else s for j, s in enumerate(S, 1)], a, r)
        if C is not None and sorted(C) != sorted(primera):
            otras.append(C)
    coberturas = [primera]
    if otras:
        coberturas.append(min(otras, key=lambda C: sum(a[j - 1] for j in C)))
    mejor = None
    for C in coberturas:
        resto = Bc - sum(a[j - 1] for j in C)
        if resto < 0:
            continue
        if con_dp:
            etapas = recuperar_etapas(dp_cadena(c, d, resto), c, resto)
        else:
            etapas = razon_cadena(c, d, resto)[0]
        reduccion = sum(d[i - 1] for i in etapas)
        print("Regla 2: auditoría de costo", Bc - resto, "-> reducción", reduccion)
        if mejor is None or reduccion > mejor[0]:
            mejor = (reduccion, etapas, sorted(C))
    return None if mejor is None else (mejor[1], mejor[2])

def v2_heuristica(c: list[int], d: list[int], S: list[set[int]], a: list[int], r: int, Bc: int,
                  con_dp: bool = False) -> tuple[list[int], list[int]] | None:
    """V2 con la REGLA 3: etapas en dos mitades; cada una se acelera con lo que sobra de auditar."""
    C = voraz_cobertura_ponderada(S, a, r)
    if C is None or sum(a[j - 1] for j in C) > Bc:
        return None
    resto = Bc - sum(a[j - 1] for j in C)
    n = len(c)
    mejor = None
    for grupo in (range(1, n // 2 + 1), range(n // 2 + 1, n + 1)):
        cg = [c[i - 1] for i in grupo]
        dg = [d[i - 1] for i in grupo]
        if con_dp:
            elegidas = recuperar_etapas(dp_cadena(cg, dg, resto), cg, resto)
        else:
            elegidas = razon_cadena(cg, dg, resto)[0]
        etapas = [grupo[k - 1] for k in elegidas]  # volver a la numeración original
        reduccion = sum(d[i - 1] for i in etapas)
        print("Regla 3: etapas", grupo.start, "a", grupo.stop - 1, "-> reducción", reduccion)
        if mejor is None or reduccion > mejor[0]:
            mejor = (reduccion, etapas)
    return mejor[1], sorted(C)



def orden_topologico(n: int, E: list[tuple[int, int]]) -> tuple[list[list[int]], list[int]]:
    """Listas de adyacencia y orden topológico de Kahn (sección 28.2, líneas 1–2 y 4–11).

    Los vértices van de 1 a n y (u, v) en E significa que v empieza cuando termina u.
    Lanza ValueError si hay un ciclo. Tiempo: Θ(n + m).
    """
    grado = [0] * (n + 1)
    Adj = [[] for _ in range(n + 1)]
    for u, v in E:
        Adj[u].append(v)
        grado[v] += 1
    Q = deque(v for v in range(1, n + 1) if grado[v] == 0)
    orden = []
    while Q:
        u = Q.popleft()
        orden.append(u)
        for v in Adj[u]:
            grado[v] -= 1
            if grado[v] == 0:
                Q.append(v)
    if len(orden) < n:
        raise ValueError("G tiene un ciclo")
    return Adj, orden


def ruta_mas_larga(t: list[int], d: list[int], E: list[tuple[int, int]],
                   enA: list[bool]) -> tuple[int, list[int], list[int]]:
    """L(A), fin y pred (sección 28.2). enA[v] dice si la etapa v (desde 1) está acelerada.

    fin y pred se indexan desde 1; pred[v] = 0 si la ruta más larga que termina en v empieza en v.
    Tiempo: Θ(n + m).
    """
    n = len(t)
    Adj, orden = orden_topologico(n, E)
    theta = [0] + [t[v - 1] - d[v - 1] * enA[v] for v in range(1, n + 1)]
    fin = theta[:]
    pred = [0] * (n + 1)
    for u in orden:
        for v in Adj[u]:
            if fin[u] + theta[v] > fin[v]:
                fin[v] = fin[u] + theta[v]
                pred[v] = u
    return max(fin), fin, pred


def exacto_dag(t: list[int], c: list[int], d: list[int], E: list[tuple[int, int]], B: int) -> tuple[int, list[int]]:
    """V3 exacto probando los 2^n subconjuntos (sección 29.2): devuelve (L óptima, etapas).

    Llama a ruta_mas_larga en cada subconjunto de costo <= B. Entre empates se queda con el
    primer subconjunto en el orden de las máscaras.
    Tiempo: Θ(n·2^n + F·(n + m)), con F = subconjuntos factibles; O(2^n·(n + m)).
    """
    n = len(t)
    mejor_L = math.inf
    sol = 0
    enA = [False] * (n + 1)
    for mascara in range(2**n):
        costo = 0
        for i in range(1, n + 1):
            if (mascara >> (i - 1)) & 1:
                enA[i] = True
                costo += c[i - 1]
            else:
                enA[i] = False
        if costo <= B:
            L, _, _ = ruta_mas_larga(t, d, E, enA)
            if L < mejor_L:
                mejor_L = L
                sol = mascara
    return mejor_L, [i for i in range(1, n + 1) if (sol >> (i - 1)) & 1]


def etapas_criticas(t: list[int], d: list[int], E: list[tuple[int, int]],
                    enA: list[bool]) -> tuple[int, list[bool]]:
    """L(A) y, para cada etapa (desde 1), si está en alguna ruta crítica (sección 28.2).

    v es crítica si fin[v] + ini[v] - theta[v] = L, o sea, si su holgura es 0. Tiempo: Θ(n + m).
    """
    n = len(t)
    L, fin, _ = ruta_mas_larga(t, d, E, enA)
    Adj, orden = orden_topologico(n, E)
    theta = [0] + [t[v - 1] - d[v - 1] * enA[v] for v in range(1, n + 1)]
    ini = [0] * (n + 1)
    for u in reversed(orden):
        mejor = 0
        for v in Adj[u]:
            if ini[v] > mejor:
                mejor = ini[v]
        ini[u] = theta[u] + mejor
    return L, [False] + [fin[v] + ini[v] - theta[v] == L for v in range(1, n + 1)]


def heuristica_dag(t: list[int], c: list[int], d: list[int], E: list[tuple[int, int]],
                   B: int, traza: list | None = None) -> tuple[int, list[int]]:
    """Heurística de V3 del PDF 4.4 (sección 29.3): devuelve (L obtenida, etapas). Sin garantía constante.

    En cada paso calcula las etapas críticas y acelera, entre las que no están aceleradas y
    caben, la de mayor d_i / c_i (las de costo 0 primero; empates al menor índice).
    Tiempo: Θ((k + 1)·(n + m)), con k = etapas aceleradas <= n.
    Si se pasa una lista en traza, cada paso le agrega (L, etapas críticas, elegida o 0, resto).
    """
    n = len(t)
    enA = [False] * (n + 1)
    resto = B
    while True:
        L, critica = etapas_criticas(t, d, E, enA)
        elegido = 0
        for i in range(1, n + 1):
            if critica[i] and not enA[i] and c[i - 1] <= resto:
                if elegido == 0:
                    elegido = i
                else:
                    ci, cj = c[i - 1], c[elegido - 1]
                    if (ci == 0 and cj > 0) or (ci > 0 and cj > 0 and d[i - 1] * cj > d[elegido - 1] * ci):
                        elegido = i
        if traza is not None:
            traza.append((L, [i for i in range(1, n + 1) if critica[i]], elegido, resto))
        if elegido == 0:
            return L, [i for i in range(1, n + 1) if enA[i]]
        enA[elegido] = True
        resto -= c[elegido - 1]


def ruta_critica_lexicografica(t: list[int], d: list[int], E: list[tuple[int, int]],
                               enA: list[bool]) -> tuple[int, list[int]]:
    """L(A) y la menor, en orden lexicográfico, de las rutas críticas (desempate de la guía de la segunda entrega).

    Una ruta crítica va de una etapa sin predecesoras a una sin sucesoras y suma L(A). Se arma de a una
    etapa: se empieza por la menor fuente v con ini[v] = L y se sigue por el menor sucesor w con
    ini[v] = theta[v] + ini[w]. Tiempo: Θ(n + m).
    """
    n = len(t)
    Adj, orden = orden_topologico(n, E)
    theta = [0] + [t[v - 1] - d[v - 1] * enA[v] for v in range(1, n + 1)]
    ini = [0] * (n + 1)
    for u in reversed(orden):
        ini[u] = theta[u] + max((ini[v] for v in Adj[u]), default=0)
    con_predecesora = [False] * (n + 1)
    for _, v in E:
        con_predecesora[v] = True
    L = max(ini[1:])
    v = min(u for u in range(1, n + 1) if not con_predecesora[u] and ini[u] == L)
    ruta = [v]
    while Adj[v]:
        v = min(w for w in Adj[v] if ini[v] == theta[v] + ini[w])
        ruta.append(v)
    return L, ruta


def heuristica_dag_guia(t: list[int], c: list[int], d: list[int], E: list[tuple[int, int]],
                        B: int, traza: list | None = None) -> tuple[int, list[int]]:
    """Heurística de V3 con el desempate de la guía de la segunda entrega: devuelve (L obtenida, etapas).

    En cada paso toma la ruta crítica lexicográficamente menor y acelera, entre sus etapas que no están
    aceleradas y caben, la de mayor d_i / c_i (costo 0 = razón infinita); si empatan, la de mayor d_i y
    luego la de menor índice. A diferencia de heuristica_dag, que mira la unión de todas las etapas
    críticas, aquí solo cuentan las de una ruta. Las razones se comparan con productos, sin flotantes.
    Tiempo: Θ((k + 1)·(n + m)). Si se pasa traza, cada paso agrega (L, ruta, elegida o 0, resto).
    """
    n = len(t)
    enA = [False] * (n + 1)
    resto = B
    while True:
        L, ruta = ruta_critica_lexicografica(t, d, E, enA)
        elegido = 0
        for i in ruta:  # la ruta no repite etapas; el primero que gana un empate total es el de menor índice
            if enA[i] or c[i - 1] > resto:
                continue
            if elegido == 0:
                elegido = i
                continue
            ci, cj = c[i - 1], c[elegido - 1]
            di, dj = d[i - 1], d[elegido - 1]
            if ci == 0 and cj == 0:
                mejor = (di, -i) > (dj, -elegido)
            elif ci == 0 or cj == 0:
                mejor = ci == 0
            else:
                mejor = (di * cj, di, -i) > (dj * ci, dj, -elegido)
            if mejor:
                elegido = i
        if traza is not None:
            traza.append((L, ruta, elegido, resto))
        if elegido == 0:
            return L, [i for i in range(1, n + 1) if enA[i]]
        enA[elegido] = True
        resto -= c[elegido - 1]


def holguras(t: list[int], d: list[int], E: list[tuple[int, int]],
             enA: list[bool]) -> tuple[int, list[int | None]]:
    """L(A) y la holgura de cada etapa, indexada desde 1 (sección 28.2); holgura[0] es None.

    holgura[v] = L - (fin[v] + ini[v] - theta[v]) >= 0, y v es crítica si y solo si vale 0, que es
    lo que devuelve etapas_criticas. Tiempo: Θ(n + m).
    """
    n = len(t)
    L, fin, _ = ruta_mas_larga(t, d, E, enA)
    Adj, orden = orden_topologico(n, E)
    theta = [0] + [t[v - 1] - d[v - 1] * enA[v] for v in range(1, n + 1)]
    ini = [0] * (n + 1)
    for u in reversed(orden):
        ini[u] = theta[u] + max((ini[v] for v in Adj[u]), default=0)
    return L, [None] + [L - (fin[v] + ini[v] - theta[v]) for v in range(1, n + 1)]


# Los nombres de V3 que pide la entrega. Son las mismas funciones de arriba, no copias.
v3_exacto = exacto_dag
v3_heuristica = heuristica_dag
