"""Pruebas de algoritmos_ruta.py y generadores_ruta.py. Se corren con: python pruebas_ruta.py"""

import csv
import json
import math
import random
import unittest
from fractions import Fraction
from functools import cmp_to_key
from itertools import combinations
from pathlib import Path

from algoritmos_ruta import (
    cobertura_min_costo,
    recuperar_cobertura,
    v2_exacto,
    v2_heuristica,
    voraz_cobertura_ponderada,
    dp_cadena,
    dp_cadena_1d,
    etapas_criticas,
    exacto_dag,
    fuerza_bruta_cadena,
    fuerza_bruta_cobertura,
    fuerza_bruta_cobertura_ponderada,
    heuristica_dag,
    heuristica_dag_guia,
    holguras,
    orden_topologico,
    razon_cadena,
    recuperar_etapas,
    ruta_critica_lexicografica,
    ruta_mas_larga,
    siguiente_combinacion,
    voraz_cobertura,
    voraz_cobertura_conteos,
    voraz_por_razon,
    v3_exacto,
    v3_heuristica,
)
from comprobar_desviaciones import voraz_conteo_exacto
from comparar_v2 import (
    DISTRIBUCIONES,
    barrer,
    constantes,
    correr_sinteticas,
    cota_perdida,
    instancias_sinteticas,
    resumir_grupo,
)
from generadores_ruta import (
    InstanciaV2,
    adversaria_ponderada,
    cobertura_con_unitarios,
    costos_correlacionados,
    costos_independientes,
    instancia_v2_json,
    adversaria_cobertura,
    adversaria_mitad,
    adversaria_razon,
    ANCHOS_DAG_BASE,
    ARCHIVO_DAG_BASE,
    adversaria_dag,
    anchos_de_capas,
    construir_dag_base,
    dag_base_v3,
    generar_cadena,
    generar_cobertura,
    generar_dag,
    peor_caso_voraz,
)

import verificar_cota
import verificar_cota_ponderada as cota
from medir_ruta import ARCHIVO_MEDIANAS_V2, V2_BC, V2_R, V2_R_FIJO, casos_ponderado, casos_v2, instancia_v2
import ejecutar_caso

SEMILLA = 2026
INSTANCIAS = 200
ARCHIVO_JSON = Path(__file__).parent.parent / "datos" / "entrada_G3_mochila_20_nodos .json"


class PruebasP1(unittest.TestCase):
    def comparar(self, c: list[int], d: list[int], B: int) -> int:
        """Exige que la DP y la fuerza bruta coincidan, y devuelve la reducción óptima."""
        DP = dp_cadena(c, d, B)
        optimo, etapas_fb = fuerza_bruta_cadena(c, d, B)
        self.assertEqual(DP[len(c)][B], optimo)
        self.assertEqual(dp_cadena_1d(c, d, B), DP[len(c)])
        # Puede haber varios óptimos: se revisa cada solución, no que sean iguales.
        for etapas in (recuperar_etapas(DP, c, B), etapas_fb):
            self.assertLessEqual(sum(c[i - 1] for i in etapas), B)
            self.assertEqual(sum(d[i - 1] for i in etapas), optimo)
        return optimo

    def test_200_instancias_aleatorias(self) -> None:
        azar = random.Random(SEMILLA)
        for numero in range(INSTANCIAS):
            n = azar.randint(1, 12)
            c = [azar.randint(0, 20) for _ in range(n)]
            d = [azar.randint(0, 20) for _ in range(n)]
            B = azar.randint(0, sum(c))
            with self.subTest(numero=numero, c=c, d=d, B=B):
                self.comparar(c, d, B)

    def test_presupuesto_cero(self) -> None:
        self.assertEqual(self.comparar([3, 5, 2], [4, 6, 1], 0), 0)

    def test_presupuesto_cero_con_etapa_gratis(self) -> None:
        self.assertEqual(self.comparar([3, 0, 2], [4, 6, 1], 0), 6)

    def test_todas_cuestan_mas_que_B(self) -> None:
        self.assertEqual(self.comparar([8, 9, 10], [4, 6, 1], 7), 0)

    def test_una_sola_etapa(self) -> None:
        self.assertEqual(self.comparar([5], [3], 4), 0)
        self.assertEqual(self.comparar([5], [3], 5), 3)
        self.assertEqual(self.comparar([5], [3], 6), 3)


class PruebasP2(unittest.TestCase):
    def test_siguiente_combinacion_recorre_todas(self) -> None:
        for N in range(1, 8):
            for k in range(1, N + 1):
                C = list(range(1, k + 1))
                vistas = [tuple(C)]
                while siguiente_combinacion(C, N):
                    vistas.append(tuple(C))
                self.assertEqual(vistas, list(combinations(range(1, N + 1), k)))

    def test_casos_pequenos(self) -> None:
        self.assertEqual(fuerza_bruta_cobertura([{1}, {2}, {1, 2}], 2), [3])
        self.assertEqual(fuerza_bruta_cobertura([{1}, {2}, {3}], 3), [1, 2, 3])

    def test_infactible(self) -> None:
        self.assertIsNone(fuerza_bruta_cobertura([{1}, {1, 2}], 3))
        self.assertIsNone(voraz_cobertura([{1}, {1, 2}], 3))

    def test_voraz_ejemplo_seccion_6(self) -> None:
        S = [{1, 2, 3, 4}, {1, 3, 5}, {2, 4, 6}]
        self.assertEqual(voraz_cobertura(S, 6), [1, 2, 3])
        self.assertEqual(fuerza_bruta_cobertura(S, 6), [2, 3])

    def test_voraz_cubre_y_no_mejora_el_optimo(self) -> None:
        azar = random.Random(SEMILLA)
        for numero in range(INSTANCIAS):
            r = azar.randint(1, 8)
            S = [{e for e in range(1, r + 1) if azar.random() < 0.4} for _ in range(azar.randint(1, 10))]
            optimo = fuerza_bruta_cobertura(S, r)
            C = voraz_cobertura(S, r)
            with self.subTest(numero=numero, S=S, r=r):
                if optimo is None:
                    self.assertIsNone(C)
                else:
                    self.assertEqual(set().union(*(S[j - 1] for j in C)), set(range(1, r + 1)))
                    self.assertGreaterEqual(len(C), len(optimo))


    def test_conteos_devuelve_lo_mismo_que_el_basico(self) -> None:
        azar = random.Random(SEMILLA)
        infactibles = 0
        for numero in range(2000):
            r = azar.randint(1, 10)
            p = azar.choice((0.15, 0.3, 0.6))
            S = [{e for e in range(1, r + 1) if azar.random() < p} for _ in range(azar.randint(1, 12))]
            C = voraz_cobertura(S, r)
            infactibles += C is None
            with self.subTest(numero=numero, S=S, r=r):
                self.assertEqual(voraz_cobertura_conteos(S, r), C)
        # Las dos ramas se prueban de verdad.
        self.assertTrue(0 < infactibles < 2000)


class PruebasHeuristicaRazon(unittest.TestCase):
    def test_al_menos_la_mitad_del_optimo(self) -> None:
        azar = random.Random(SEMILLA)
        for numero in range(INSTANCIAS):
            n = azar.randint(1, 12)
            c = [azar.randint(0, 20) for _ in range(n)]
            d = [azar.randint(0, 20) for _ in range(n)]
            B = azar.randint(0, sum(c))
            optimo = dp_cadena(c, d, B)[n][B]
            with self.subTest(numero=numero, c=c, d=d, B=B):
                for etapas, reduccion in (voraz_por_razon(c, d, B), razon_cadena(c, d, B)):
                    self.assertLessEqual(sum(c[i - 1] for i in etapas), B)
                    self.assertEqual(sum(d[i - 1] for i in etapas), reduccion)
                    self.assertLessEqual(reduccion, optimo)
                self.assertGreaterEqual(2 * razon_cadena(c, d, B)[1], optimo)

    def test_al_menos_la_mitad_en_los_dos_modos_del_generador(self) -> None:
        for modo in ("independiente", "correlada"):
            azar = random.Random(SEMILLA)
            for numero in range(INSTANCIAS):
                n = azar.randint(1, 12)
                inst = generar_cadena(n, azar, correlacion=modo)
                optimo = dp_cadena(inst.c, inst.d, inst.B)[n][inst.B]
                with self.subTest(modo=modo, numero=numero, inst=inst):
                    self.assertGreaterEqual(2 * razon_cadena(inst.c, inst.d, inst.B)[1], optimo)


class PruebasGeneradores(unittest.TestCase):
    def test_misma_semilla_misma_instancia(self) -> None:
        self.assertEqual(generar_cadena(15, 7), generar_cadena(15, 7))
        self.assertEqual(generar_cobertura(12, 8, 0.3, 7), generar_cobertura(12, 8, 0.3, 7))
        self.assertNotEqual(generar_cadena(15, 7), generar_cadena(15, 8))

    def test_cadena_respeta_rangos(self) -> None:
        for semilla in range(INSTANCIAS):
            inst = generar_cadena(20, semilla, rango_t=(1, 30), rango_c=(0, 10),
                                  rango_proporcion_d=(0.5, 1.0), fraccion_B=0.4)
            for t, c, d in zip(inst.t, inst.c, inst.d):
                self.assertTrue(1 <= t <= 30 and 0 <= c <= 10 and 0 <= d <= t)
            self.assertEqual(inst.B, int(0.4 * sum(inst.c)))

    def test_modo_independiente_es_el_defecto(self) -> None:
        for semilla in range(50):
            self.assertEqual(generar_cadena(15, semilla), generar_cadena(15, semilla, correlacion="independiente"))

    def test_modo_correlada(self) -> None:
        for semilla in range(INSTANCIAS):
            inst = generar_cadena(20, semilla, correlacion="correlada")
            for t, c, d in zip(inst.t, inst.c, inst.d):
                self.assertTrue(int(0.67 * c + 0.5) <= d <= int(0.80 * c + 0.5))
                self.assertLessEqual(d, t)
            # Con duraciones menores que los costos actúa el recorte d_i <= t_i.
            inst = generar_cadena(20, semilla, rango_t=(1, 5), rango_c=(20, 30), correlacion="correlada")
            self.assertEqual(inst.d, inst.t)

    def test_fraccion_B_en_los_extremos(self) -> None:
        self.assertEqual(generar_cadena(10, 1, fraccion_B=0).B, 0)
        inst = generar_cadena(10, 1, fraccion_B=1)
        self.assertEqual(inst.B, sum(inst.c))

    def test_cobertura_siempre_factible(self) -> None:
        for p in (0.0, 0.05, 0.3, 1.0):
            for semilla in range(50):
                inst = generar_cobertura(6, 10, p, semilla)
                self.assertEqual(set().union(*inst.S), set(range(1, 11)))
        self.assertEqual(generar_cobertura(4, 5, 1.0, 0).S, [set(range(1, 6))] * 4)

    def test_parametros_invalidos(self) -> None:
        with self.assertRaises(ValueError):
            generar_cadena(0, 1)
        with self.assertRaises(ValueError):
            generar_cadena(5, 1, rango_proporcion_d=(0.5, 1.2))
        with self.assertRaises(ValueError):
            generar_cadena(5, 1, correlacion="fuerte")
        with self.assertRaises(ValueError):
            generar_cobertura(5, 5, 1.5, 1)

    def test_adversaria_cobertura(self) -> None:
        for k in range(2, 7):
            inst = adversaria_cobertura(k)
            self.assertEqual(len(voraz_cobertura(inst.S, inst.r)), k)
            self.assertEqual(len(fuerza_bruta_cobertura(inst.S, inst.r)), 2)

    def test_peor_caso_voraz(self) -> None:
        for m in range(1, 41):
            inst = peor_caso_voraz(m)
            with self.subTest(m=m):
                self.assertEqual((len(inst.S), inst.r), (4 * m, 2 * m))
                self.assertEqual(sum(len(s) for s in inst.S), m + 3 * m * m)
                self.assertEqual(set().union(*inst.S), set(range(1, 2 * m + 1)))
                C = voraz_cobertura(inst.S, inst.r)
                self.assertEqual(len(C), m + 1)
                self.assertEqual(voraz_cobertura_conteos(inst.S, inst.r), C)
                if m >= 2:  # primero una copia y después los unitarios, uno por uno
                    self.assertEqual(C, [m + 1, *range(1, m + 1)])

    def test_peor_caso_voraz_es_optimo(self) -> None:
        for m in range(1, 5):
            inst = peor_caso_voraz(m)
            self.assertEqual(len(fuerza_bruta_cobertura(inst.S, inst.r)), m + 1)
        with self.assertRaises(ValueError):
            peor_caso_voraz(0)

    def test_adversarias_cadena(self) -> None:
        for M in (3, 10, 100):
            inst = adversaria_razon(M)
            self.assertEqual(voraz_por_razon(inst.c, inst.d, inst.B)[1], 2)
            self.assertEqual(razon_cadena(inst.c, inst.d, inst.B)[1], M)
            self.assertEqual(dp_cadena(inst.c, inst.d, inst.B)[2][inst.B], M)
            inst = adversaria_mitad(M)
            self.assertEqual(razon_cadena(inst.c, inst.d, inst.B)[1], M + 2)
            self.assertEqual(dp_cadena(inst.c, inst.d, inst.B)[3][inst.B], 2 * M)


def caminos(n: int, E: list[tuple[int, int]]) -> list[tuple[int, ...]]:
    """Todos los caminos dirigidos del DAG, enumerados uno por uno (solo para n pequeño)."""
    todos = [(v,) for v in range(1, n + 1)]
    for camino in todos:  # la lista crece mientras se recorre
        todos.extend(camino + (v,) for u, v in E if u == camino[-1])
    return todos


def dag_al_azar(azar: random.Random, n: int) -> tuple[list[int], list[int], list[int], list[tuple[int, int]], int]:
    """DAG con etiquetas desordenadas, costos y reducciones que pueden ser 0, y B al azar."""
    orden = azar.sample(range(1, n + 1), n)
    E = [(orden[i], orden[j]) for i in range(n) for j in range(i + 1, n) if azar.random() < 0.35]
    t = [azar.randint(1, 20) for _ in range(n)]
    d = [azar.randint(0, x) for x in t]
    c = [azar.randint(0, 10) for _ in range(n)]
    return t, c, d, E, azar.randint(0, sum(c))


def L_por_caminos(t: list[int], d: list[int], rutas: list[tuple[int, ...]], A: set[int]) -> int:
    return max(sum(t[i - 1] - (d[i - 1] if i in A else 0) for i in ruta) for ruta in rutas)


def subconjuntos_factibles(c: list[int], B: int) -> list[set[int]]:
    n = len(c)
    return [set(A) for k in range(n + 1) for A in combinations(range(1, n + 1), k)
            if sum(c[i - 1] for i in A) <= B]


class PruebasGeneradorDAG(unittest.TestCase):
    def comprobar_capas(self, n: int, E: list[tuple[int, int]], anchos: list[int]) -> None:
        """Acíclico, aristas sin repetir, y cada etapa con predecesora y sucesora salvo en los extremos."""
        Adj, orden = orden_topologico(n, E)  # lanza ValueError si hay un ciclo
        self.assertEqual(len(set(E)), len(E))
        capa = {v: 0 for v in range(1, n + 1)}
        for u in orden:
            for v in Adj[u]:
                capa[v] = max(capa[v], capa[u] + 1)
        self.assertEqual([list(capa.values()).count(k) for k in range(len(anchos))], list(anchos))
        self.assertTrue(all(capa[v] == capa[u] + 1 for u, v in E))
        entran = {v for _, v in E}
        salen = {u for u, _ in E}
        for v in range(1, n + 1):
            self.assertEqual(v in entran, capa[v] > 0)
            self.assertEqual(v in salen, capa[v] < len(anchos) - 1)

    def test_dag_base(self) -> None:
        inst = dag_base_v3()
        datos = json.loads(ARCHIVO_JSON.read_text(encoding="utf-8"))
        self.assertEqual(inst.t, [e["duracion_normal"] for e in datos["etapas"]])
        self.assertEqual(inst.c, [e["costo_aceleracion"] for e in datos["etapas"]])
        self.assertEqual(inst.d, [e["reduccion_tiempo_si_acelera"] for e in datos["etapas"]])
        self.assertEqual((len(inst.t), len(inst.E)), (20, 40))
        self.comprobar_capas(20, inst.E, ANCHOS_DAG_BASE)
        capas, E = construir_dag_base()
        self.assertEqual(inst.E, E)  # el archivo coincide con lo que da la semilla
        self.assertEqual(len(json.loads(ARCHIVO_DAG_BASE.read_text(encoding="utf-8"))["capas"]), len(capas))

    def test_dag_base_rutas_casi_criticas(self) -> None:
        inst = dag_base_v3()
        rutas = [p for p in caminos(20, inst.E) if p[0] == 1 and p[-1] == 20]
        duraciones = sorted((sum(inst.t[v - 1] for v in p) for p in rutas), reverse=True)
        self.assertEqual(duraciones[:3], [225, 223, 223])
        self.assertLessEqual(duraciones[0] - duraciones[1], 3)

    def test_dag_base_factibilidad_de_B(self) -> None:
        inst = dag_base_v3()
        self.assertEqual(inst.B, 72)
        self.assertLessEqual(min(inst.c), inst.B)  # alguna etapa cabe
        self.assertLess(inst.B, sum(inst.c))  # y no caben todas

    def test_generar_dag(self) -> None:
        for numero in range(200):
            azar = random.Random(numero)
            n = azar.randint(10, 60)
            inst = generar_dag(n, 2 * n, numero)
            with self.subTest(numero=numero, n=n):
                self.assertEqual(len(inst.E), 2 * n)
                self.comprobar_capas(n, inst.E, anchos_de_capas(n, 2 * n))
                self.assertTrue(0 <= inst.B <= sum(inst.c))
        self.assertEqual(generar_dag(30, 90, 5), generar_dag(30, 90, 5))
        self.assertTrue(any(u > v for u, v in generar_dag(30, 60, 1).E))  # el orden está barajado
        self.assertEqual(anchos_de_capas(20, 40), list(ANCHOS_DAG_BASE))

    def test_generar_dag_parametros_imposibles(self) -> None:
        for n, m in ((2, 1), (6, 12), (20, 5), (20, 500)):
            with self.subTest(n=n, m=m), self.assertRaises(ValueError):
                generar_dag(n, m, 1)


class PruebasDAG(unittest.TestCase):
    def test_ruta_mas_larga_contra_todos_los_caminos(self) -> None:
        azar = random.Random(SEMILLA)
        for numero in range(500):
            n = azar.randint(1, 8)
            t, c, d, E, _ = dag_al_azar(azar, n)
            A = {i for i in range(1, n + 1) if azar.random() < 0.5}
            L, _, _ = ruta_mas_larga(t, d, E, [i in A for i in range(n + 1)])
            with self.subTest(numero=numero):
                self.assertEqual(L, L_por_caminos(t, d, caminos(n, E), A))

    def test_etapas_criticas_contra_todos_los_caminos(self) -> None:
        azar = random.Random(SEMILLA)
        for numero in range(500):
            n = azar.randint(1, 8)
            t, c, d, E, _ = dag_al_azar(azar, n)
            A = {i for i in range(1, n + 1) if azar.random() < 0.5}
            rutas = caminos(n, E)
            L = L_por_caminos(t, d, rutas, A)
            en_criticas = {v for p in rutas if L_por_caminos(t, d, [p], A) == L for v in p}
            L2, critica = etapas_criticas(t, d, E, [i in A for i in range(n + 1)])
            with self.subTest(numero=numero):
                self.assertEqual((L2, {v for v in range(1, n + 1) if critica[v]}), (L, en_criticas))

    def test_ciclo(self) -> None:
        with self.assertRaises(ValueError):
            orden_topologico(3, [(1, 2), (2, 3), (3, 1)])

    def test_exacto_contra_todos_los_caminos_en_200_dag(self) -> None:
        azar = random.Random(SEMILLA)
        for numero in range(200):
            n = azar.randint(1, 8)
            t, c, d, E, B = dag_al_azar(azar, n)
            rutas = caminos(n, E)
            optimo = min(L_por_caminos(t, d, rutas, A) for A in subconjuntos_factibles(c, B))
            L, etapas = exacto_dag(t, c, d, E, B)
            with self.subTest(numero=numero, t=t, c=c, d=d, E=E, B=B):
                self.assertEqual(L, optimo)
                self.assertLessEqual(sum(c[i - 1] for i in etapas), B)
                self.assertEqual(L_por_caminos(t, d, rutas, set(etapas)), L)

    def test_garantias_de_la_heuristica(self) -> None:
        azar = random.Random(SEMILLA)
        for numero in range(300):
            n = azar.randint(1, 7)
            t, c, d, E, B = dag_al_azar(azar, n)
            rutas = caminos(n, E)
            factibles = subconjuntos_factibles(c, B)
            L, etapas = heuristica_dag(t, c, d, E, B)
            with self.subTest(numero=numero, t=t, c=c, d=d, E=E, B=B):
                self.assertLessEqual(sum(c[i - 1] for i in etapas), B)
                self.assertEqual(L_por_caminos(t, d, rutas, set(etapas)), L)
                self.assertGreaterEqual(L, exacto_dag(t, c, d, E, B)[0])
                self.assertLessEqual(L, L_por_caminos(t, d, rutas, set()))
                # Al parar, ninguna ampliación factible de la salida reduce L.
                for A in factibles:
                    if A >= set(etapas):
                        self.assertEqual(L_por_caminos(t, d, rutas, A), L)

    def test_en_una_cadena_es_el_voraz_por_razon(self) -> None:
        azar = random.Random(SEMILLA)
        for numero in range(2000):
            n = azar.randint(1, 10)
            t = [azar.randint(0, 20) for _ in range(n)]
            d = [azar.randint(0, x) for x in t]
            c = [azar.randint(0, 10) for _ in range(n)]
            B = azar.randint(0, sum(c))
            etapas, reduccion = voraz_por_razon(c, d, B)
            with self.subTest(numero=numero, t=t, c=c, d=d, B=B):
                self.assertEqual(heuristica_dag(t, c, d, [(i, i + 1) for i in range(1, n)], B),
                                 (sum(t) - reduccion, etapas))

    def test_sin_garantia_constante(self) -> None:
        for M in (3, 10, 100, 1000):
            inst = adversaria_razon(M)
            self.assertEqual(heuristica_dag(inst.t, inst.c, inst.d, [(1, 2)], inst.B), (M + 2, [1]))
            self.assertEqual(exacto_dag(inst.t, inst.c, inst.d, [(1, 2)], inst.B), (4, [2]))

    def test_adversaria_dag(self) -> None:
        inst = adversaria_dag()
        argumentos = (inst.t, inst.c, inst.d, inst.E, inst.B)
        traza = []
        self.assertEqual(heuristica_dag(*argumentos, traza), (8, [3]))
        self.assertEqual(traza, [(8, [1, 2, 3], 3, 3), (8, [1, 2], 0, 2)])
        self.assertEqual(exacto_dag(*argumentos), (4, [1]))

    def test_mas_presupuesto_puede_empeorar_la_heuristica(self) -> None:
        t, c, d, E = [3, 6, 5], [1, 2, 3], [2, 5, 1], [(1, 2), (1, 3)]
        self.assertEqual(heuristica_dag(t, c, d, E, 1), (7, [1]))
        self.assertEqual(heuristica_dag(t, c, d, E, 2), (8, [2]))

    def test_dag_completo_acelera_las_n(self) -> None:
        for n in (2, 5, 12, 30):
            E = [(i, j) for i in range(1, n + 1) for j in range(i + 1, n + 1)]
            t, c, d = [5] * n, [2] * n, [3] * n
            self.assertEqual(heuristica_dag(t, c, d, E, 2 * n)[1], list(range(1, n + 1)))

    def test_cadena_es_P1(self) -> None:
        azar = random.Random(SEMILLA)
        for numero in range(100):
            n = azar.randint(1, 10)
            inst = generar_cadena(n, azar)
            E = [(i, i + 1) for i in range(1, n)]
            reduccion = dp_cadena(inst.c, inst.d, inst.B)[n][inst.B]
            with self.subTest(numero=numero, inst=inst):
                self.assertEqual(exacto_dag(inst.t, inst.c, inst.d, E, inst.B)[0], sum(inst.t) - reduccion)

    def test_rombo(self) -> None:
        t, c, d = [2, 10, 9, 2], [5, 3, 3, 5], [1, 4, 5, 1]
        E = [(1, 2), (1, 3), (2, 4), (3, 4)]
        for B, L, etapas in ((3, 13, [2]), (6, 10, [2, 3])):
            self.assertEqual(exacto_dag(t, c, d, E, B), (L, etapas))
            self.assertEqual(heuristica_dag(t, c, d, E, B), (L, etapas))


def v2_al_azar(azar: random.Random) -> InstanciaV2:
    """Instancia pequeña de V2 con cobertura factible, para comparar con la fuerza bruta."""
    while True:
        r, N, n = azar.randint(1, 5), azar.randint(1, 6), azar.randint(1, 5)
        S = [set(azar.sample(range(1, r + 1), azar.randint(1, r))) for _ in range(N)]
        if set().union(*S) == set(range(1, r + 1)):
            break
    a = [azar.randint(1, 6) for _ in range(N)]
    c = [azar.randint(0, 6) for _ in range(n)]
    d = [azar.randint(0, 9) for _ in range(n)]
    return InstanciaV2(c, d, S, a, r, azar.randint(0, 30))


def todos(N: int):
    """Todos los subconjuntos de {1, ..., N}."""
    for k in range(N + 1):
        yield from combinations(range(1, N + 1), k)


class PruebasV2(unittest.TestCase):
    def comprobar_par(self, inst: InstanciaV2, A: list[int], C: list[int]) -> None:
        self.assertEqual(set().union(*(inst.S[j - 1] for j in C)), set(range(1, inst.r + 1)))
        gasto = sum(inst.c[i - 1] for i in A) + sum(inst.a[j - 1] for j in C)
        self.assertLessEqual(gasto, inst.Bc)

    def test_voraz_ponderado_con_costos_unitarios_es_el_de_P2(self) -> None:
        azar = random.Random(SEMILLA)
        for _ in range(500):
            inst = v2_al_azar(azar)
            self.assertEqual(voraz_cobertura_ponderada(inst.S, [1] * len(inst.S), inst.r),
                             voraz_cobertura(inst.S, inst.r))
        self.assertIsNone(voraz_cobertura_ponderada([{1}], [3], 2))

    def test_cobertura_y_exacto_contra_fuerza_bruta(self) -> None:
        azar = random.Random(SEMILLA)
        for numero in range(300):
            inst = v2_al_azar(azar)
            R = set(range(1, inst.r + 1))
            coberturas = [(sum(inst.a[j - 1] for j in C), C) for C in todos(len(inst.S))
                          if set().union(*(inst.S[j - 1] for j in C)) == R]
            f, padre = cobertura_min_costo(inst.S, inst.a, inst.r)
            optimos = [sum(inst.d[i - 1] for i in A) for A in todos(len(inst.c)) for costo_a, _ in coberturas
                       if sum(inst.c[i - 1] for i in A) + costo_a <= inst.Bc]
            salida = v2_exacto(inst.c, inst.d, inst.S, inst.a, inst.r, inst.Bc)
            with self.subTest(numero=numero, inst=inst):
                self.assertEqual(f[-1], min(costo for costo, _ in coberturas))
                C_min = recuperar_cobertura(padre)
                self.assertEqual(sum(inst.a[j - 1] for j in C_min), f[-1])
                self.assertEqual(salida is None, not optimos)
                if salida is None:
                    continue
                self.comprobar_par(inst, *salida)
                self.assertEqual(sum(inst.d[i - 1] for i in salida[0]), max(optimos))
                for con_dp in (False, True):
                    heuristica = v2_heuristica(inst.c, inst.d, inst.S, inst.a, inst.r, inst.Bc, con_dp)
                    if heuristica is not None:
                        self.comprobar_par(inst, *heuristica)
                        self.assertLessEqual(sum(inst.d[i - 1] for i in heuristica[0]), max(optimos))

    def test_barrido_y_cota_en_instancias_al_azar(self) -> None:
        azar = random.Random(SEMILLA)
        for numero in range(300):
            inst = v2_al_azar(azar)
            k = constantes(inst)
            filas = barrer(inst, k)
            con = [f for f in filas if f["h1"] is not None]
            g = k.W - k.a_estrella
            with self.subTest(numero=numero, inst=inst):
                self.assertEqual([f["Bc"] for f in filas if f["h1"] is None], list(range(k.a_estrella, k.W)))
                for f in con:
                    self.assertTrue(0 <= f["perdida_h1"] <= cota_perdida(k, f["Bc"]))
                    self.assertTrue(f["h1"] / 2 <= f["razon"] <= f["h1"])
                # Suma de la pérdida en el barrido (sección 31.4).
                self.assertEqual(sum(f["perdida_h1"] for f in con), sum(sum(inst.d) - k.F[u] for u in range(g)))

    def test_barrido_del_json(self) -> None:
        inst = instancia_v2_json()
        k = constantes(inst)
        self.assertEqual((k.a_estrella, k.W, k.Delta, k.W_cota), (24, 25, 4, 50))
        filas = {f["Bc"]: f for f in barrer(inst, k)}
        self.assertEqual((min(filas), max(filas)), (24, 249))
        self.assertEqual((filas[100]["exacto"], filas[100]["h1"], filas[100]["razon"]), (58, 57, 55))
        self.assertEqual(sum(f["perdida_h1"] for f in filas.values() if f["h1"] is not None), sum(inst.d))
        for Bc in (23, 24, 25, 29, 100, 248, 249):
            exacto = v2_exacto(inst.c, inst.d, inst.S, inst.a, inst.r, Bc)
            self.assertEqual(exacto is None, Bc < 24)
            for con_dp, columna in ((True, "h1"), (False, "razon")):
                salida = v2_heuristica(inst.c, inst.d, inst.S, inst.a, inst.r, Bc, con_dp)
                self.assertEqual(salida is None, Bc < 25)
                if salida is not None:
                    self.comprobar_par(InstanciaV2(inst.c, inst.d, inst.S, inst.a, inst.r, Bc), *salida)
                    self.assertEqual(sum(inst.d[i - 1] for i in salida[0]), filas[Bc][columna])
            if exacto is not None:
                self.comprobar_par(InstanciaV2(inst.c, inst.d, inst.S, inst.a, inst.r, Bc), *exacto)
                self.assertEqual(sum(inst.d[i - 1] for i in exacto[0]), filas[Bc]["exacto"])


class PruebasV2Sinteticas(unittest.TestCase):
    def test_familia_adversaria(self) -> None:
        # (voraz, a*) de la tabla de la sección 26.4.
        tabla = {3: (11, 7), 4: (25, 13), 5: (137, 61), 6: (147, 61), 7: (1089, 421), 8: (2283, 841)}
        for r, (voraz, optimo) in tabla.items():
            S, a = adversaria_ponderada(r)
            self.assertEqual(sum(a[j - 1] for j in voraz_cobertura_ponderada(S, a, r)), voraz)
            self.assertEqual(cobertura_min_costo(S, a, r)[0][-1], optimo)

    def test_generadores_de_costos(self) -> None:
        S = generar_cobertura(400, 12, 0.23, SEMILLA).S
        independientes = costos_independientes(400, SEMILLA, 10)
        self.assertEqual(independientes, costos_independientes(400, SEMILLA, 10))
        self.assertEqual((min(independientes), max(independientes)), (1, 10))
        correlacionados = costos_correlacionados(S, SEMILLA)
        self.assertEqual(correlacionados, costos_correlacionados(S, SEMILLA))
        for s, a in zip(S, correlacionados):
            self.assertTrue(max(1, len(s)) <= a <= max(1, len(s) + 2))

    def test_instancias_pareadas_y_reproducibles(self) -> None:
        cinco = instancias_sinteticas(5)
        self.assertEqual(cinco, {nombre: lista[:5] for nombre, lista in instancias_sinteticas(8).items()})
        for ind, cor, adv in zip(*(cinco[nombre] for nombre in DISTRIBUCIONES)):
            self.assertEqual((ind.c, ind.d), (cor.c, cor.d))
            self.assertEqual((ind.c, ind.d), (adv.c, adv.d))
            self.assertEqual(ind.S, cor.S)

    def test_filas_contra_los_algoritmos_completos(self) -> None:
        # La tabla usa la fila F; aquí cada B_c se resuelve de nuevo con v2_exacto y v2_heuristica.
        instancias = instancias_sinteticas(5)
        for fila in correr_sinteticas(5):
            base = instancias[fila["distribucion"]][fila["instancia"] - 1]
            inst = InstanciaV2(base.c, base.d, base.S, base.a, base.r, fila["Bc"])
            exacto = v2_exacto(inst.c, inst.d, inst.S, inst.a, inst.r, inst.Bc)
            h1 = v2_heuristica(inst.c, inst.d, inst.S, inst.a, inst.r, inst.Bc, con_dp=True)
            self.assertEqual(exacto is None, fila["estado"] == "infactible")
            self.assertEqual(h1 is None, fila["estado"] != "con_solucion")
            for salida, columna in ((exacto, "exacto"), (h1, "h1")):
                if salida is not None:
                    self.assertEqual(sum(inst.d[i - 1] for i in salida[0]), fila[columna])

    def test_resultados_de_la_corrida_completa(self) -> None:
        # Las cifras de la sección 32. correr_sinteticas ya exige W <= ⌊H(Δ)·a*⌋ y pérdida <= cota.
        filas = correr_sinteticas()
        esperado = {  # (infactibles, sin solución, con solución, pérdida máxima, suma de pérdidas)
            "independiente": (0, 1, 999, 4, 659),
            "correlacionada": (0, 0, 1000, 9, 1616),
            "adversaria": (100, 248, 652, 71, 30093),
        }
        for nombre, valores in esperado.items():
            propias = [f for f in filas if f["distribucion"] == nombre]
            g = resumir_grupo(propias)
            suma = sum(f["perdida_h1"] for f in propias if f["estado"] == "con_solucion")
            self.assertEqual((g["infactibles"], g["sin_solucion"], g["con_solucion"], g["maxima"], suma), valores)


class PruebasV2Medicion(unittest.TestCase):
    def test_con_unitarios_todas_las_mascaras_son_alcanzables(self) -> None:
        for r in (3, 8, 12):
            inst = cobertura_con_unitarios(40, r, 0.23, SEMILLA)
            self.assertEqual(len(inst.S), 40)
            self.assertEqual(inst.S[:r], [{e} for e in range(1, r + 1)])
            self.assertTrue(all(x < math.inf for x in cobertura_min_costo(inst.S, [1] * 40, r)[0]))

    def test_casos_de_la_medicion(self) -> None:
        casos = casos_v2()
        self.assertEqual(casos, casos_v2())
        self.assertEqual(len(casos), 2 * len(V2_R) + len(V2_BC))
        self.assertEqual({(tuple(inst.c), tuple(inst.d)) for _, inst in casos},
                         {(tuple(casos[0][1].c), tuple(casos[0][1].d))})
        # El barrido de B_c usa la cobertura aleatoria de r = V2_R_FIJO en todos sus puntos.
        base = instancia_v2("aleatoria", V2_R_FIJO, 200)
        for serie, inst in casos:
            if serie == "presupuesto":
                self.assertEqual((inst.S, inst.a, inst.r), (base.S, base.a, base.r))

    def test_columnas_guardadas_son_las_de_las_instancias(self) -> None:
        # a*, σ y α de medianas_v2.csv. No se comprueban los tiempos.
        with ARCHIVO_MEDIANAS_V2.open(encoding="utf-8") as archivo:
            filas = [f for f in csv.DictReader(archivo) if f["funcion"] == "v2_exacto"]
        casos = casos_v2()
        self.assertEqual([(f["serie"], int(f["r"]), int(f["Bc"])) for f in filas],
                         [(serie, inst.r, inst.Bc) for serie, inst in casos])
        for fila, (_, inst) in zip(filas, casos):
            if inst.r > 14:
                continue
            f = cobertura_min_costo(inst.S, inst.a, inst.r)[0]
            self.assertEqual((int(fila["a_estrella"]), int(fila["sigma"]), int(fila["alfa"])),
                             (f[-1], sum(len(s) for s in inst.S), sum(x < math.inf for x in f)))


class PruebasCotaPonderada(unittest.TestCase):
    """verificar_cota_ponderada.py (sección 34)."""

    def test_recorrido_de_subconjuntos_contra_combinaciones_y_DP(self) -> None:
        azar = random.Random(SEMILLA)
        for numero in range(300):
            inst = generar_cobertura(azar.randint(1, 10), azar.randint(1, 8), 0.3, azar)
            a = costos_independientes(len(inst.S), azar, 4)  # costos pequeños: hay muchos empates
            R = set(range(1, inst.r + 1))
            # La menor terna (costo, cantidad, lista) entre todas las coberturas.
            _, _, esperada = min(
                (sum(a[j - 1] for j in C), len(C), list(C))
                for k in range(1, len(inst.S) + 1)
                for C in combinations(range(1, len(inst.S) + 1), k)
                if set().union(*(inst.S[j - 1] for j in C)) == R)
            with self.subTest(numero=numero, inst=inst, a=a):
                obtenida = fuerza_bruta_cobertura_ponderada(inst.S, a, inst.r)
                self.assertEqual(obtenida, esperada)
                self.assertEqual(sum(a[j - 1] for j in obtenida), cobertura_min_costo(inst.S, a, inst.r)[0][-1])
        self.assertIsNone(fuerza_bruta_cobertura_ponderada([{1}], [3], 2))

    def test_con_costos_unitarios_son_las_coberturas_de_P2(self) -> None:
        azar = random.Random(SEMILLA)
        for numero in range(300):
            inst = generar_cobertura(azar.randint(1, 12), azar.randint(1, 8), 0.3, azar)
            with self.subTest(numero=numero, inst=inst):
                self.assertEqual(fuerza_bruta_cobertura_ponderada(inst.S, [1] * len(inst.S), inst.r),
                                 fuerza_bruta_cobertura(inst.S, inst.r))

    def test_cota_en_la_primera_instancia_de_cada_par(self) -> None:
        for distribucion in cota.DISTRIBUCIONES:
            for N, r, repeticion, S, a in cota.instancias(distribucion):
                if repeticion == 0:
                    fila = cota.medir(S, a, r, distribucion)  # medir exige los dos OPT_a y la cota
                    with self.subTest(distribucion=distribucion, N=N, r=r):
                        self.assertLessEqual(fila["razon"], fila["H_delta"])

    def test_control_es_la_seccion_21(self) -> None:
        columnas = ("N", "r", "voraz", "OPT", "razon", "H_delta", "H_r", "C_voraz", "C_opt")
        azar = random.Random(verificar_cota.SEMILLA)
        for N, r, repeticion, S, a in cota.instancias("unitaria"):
            de_la_21 = generar_cobertura(N, r, verificar_cota.PROBABILIDAD, azar).S
            self.assertEqual((S, a), (de_la_21, [1] * N))
            if repeticion == 0:
                nueva = cota.como_seccion_21(cota.medir(S, a, r, "unitaria"))
                anterior = verificar_cota.medir(S, r)
                self.assertEqual([nueva[c] for c in columnas], [anterior[c] for c in columnas])

    def test_las_ponderadas_comparten_conjuntos_con_el_control(self) -> None:
        conjuntos = {d: [(N, r, S) for N, r, _, S, _ in cota.instancias(d)] for d in cota.DISTRIBUCIONES}
        for distribucion in ("independiente", "correlacionada"):
            self.assertEqual(len(conjuntos[distribucion]), 2000)
            self.assertEqual(conjuntos[distribucion][:1500], conjuntos["unitaria"][:1500])
            self.assertEqual({N for N, _, _ in conjuntos[distribucion][1500:]}, {18})

    def test_familia_ajustada(self) -> None:
        tabla_26_4 = [(11, 7), (25, 13), (137, 61), (147, 61), (1089, 421), (2283, 841)]  # r = 3..8
        filas = {f["r"]: f for f in cota.familia()}
        self.assertEqual([(filas[r]["a_C"], filas[r]["OPT_a"]) for r in range(3, 9)], tabla_26_4)
        for r, f in filas.items():
            L = math.lcm(*range(1, r + 1))
            with self.subTest(r=r):
                self.assertEqual((f["k"], f["tam_C_opt"], f["Delta"]), (r, 1, r))
                self.assertEqual(f["razon"] / f["H_delta"], Fraction(L, L + 1))

    def test_json(self) -> None:
        inst = instancia_v2_json()  # 35 candidatos: recorrer los 2^35 subconjuntos no es viable aquí
        C = voraz_cobertura_ponderada(inst.S, inst.a, inst.r)
        self.assertEqual(sum(inst.a[j - 1] for j in C), 25)
        self.assertEqual(cobertura_min_costo(inst.S, inst.a, inst.r)[0][-1], 24)


# ---------------------------------------------------------------------------------------------
# Comprobaciones que antes eran scripts en una carpeta temporal. Cada una usa la misma semilla
# y el mismo orden de sorteos que su script, así que reproduce las cifras del documento.
# ---------------------------------------------------------------------------------------------


def orden_por_razon(c: list[int], d: list[int], B: int) -> list[int]:
    """Etapas que caben, en el orden de la heurística de la sección 22 (para comprobar su lema)."""
    def comparar(i: int, j: int) -> int:
        ci, cj = c[i - 1], c[j - 1]
        if (ci == 0) != (cj == 0):
            return -1 if ci == 0 else 1
        if ci and cj and d[i - 1] * cj != d[j - 1] * ci:
            return -1 if d[i - 1] * cj > d[j - 1] * ci else 1
        return -1 if i < j else 1

    return sorted((i for i in range(1, len(c) + 1) if c[i - 1] <= B), key=cmp_to_key(comparar))


def voraz_instrumentado(S: list[set[int]], r: int) -> tuple[list[int] | None, dict]:
    """El voraz de 19.1 contando operaciones línea por línea con el modelo [S6] (sección 19.3)."""
    N = len(S)
    cubierto = [False] * (r + 1)
    T = 3 * r + 2 + 2 * r + 3 * N + 2
    for s in S:
        T += 3 * len(s) + 2
        for e in s:
            cubierto[e] = True
            T += 2
    T += 3 * r + 2
    for e in range(1, r + 1):
        T += 2
        if not cubierto[e]:
            return None, {}
    cubierto = [False] * (r + 1)
    T += 5 * r + 2 + 2
    faltan, C = r, []
    k = G = W = suma_elegidos = 0
    while True:
        T += 1
        if faltan == 0:
            break
        k += 1
        mejor = elegido = 0
        T += 1 + 3 * N + 2
        for j, s in enumerate(S, 1):
            g = 0
            T += 1 + 3 * len(s) + 2
            for e in s:
                T += 2
                if not cubierto[e]:
                    g += 1
                    T += 2
                    G += 1
            T += 1
            if g > mejor:
                mejor, elegido = g, j
                T += 2
                W += 1
        C.append(elegido)
        s = S[elegido - 1]
        suma_elegidos += len(s)
        T += 1 + 3 * len(s) + 3
        for e in s:
            T += 2
            if not cubierto[e]:
                cubierto[e] = True
                faltan -= 1
                T += 4
    T += 1
    return C, {"T": T, "k": k, "sigma": sum(map(len, S)), "G": G, "W": W, "E": suma_elegidos}


def ruta_instrumentada(t: list[int], d: list[int], E: list[tuple[int, int]], enA: list[bool]) -> tuple:
    """(T, L, fin, orden, Adj, theta) de RUTA-MÁS-LARGA, con T = 40n + 21m + 2U + X + 21 (sección 28.2)."""
    n, m = len(t), len(E)
    Adj, orden = orden_topologico(n, E)
    theta = [0] + [t[v - 1] - d[v - 1] * enA[v] for v in range(1, n + 1)]
    fin = theta[:]
    U = 0
    for u in orden:
        for v in Adj[u]:
            if fin[u] + theta[v] > fin[v]:
                fin[v] = fin[u] + theta[v]
                U += 1
    L = X = 0
    for v in range(1, n + 1):
        if fin[v] > L:
            L = fin[v]
            X += 1
    return 40 * n + 21 * m + 2 * U + X + 21, L, fin, orden, Adj, theta


def exacto_instrumentado(t, c, d, E, B) -> tuple[int, int, int]:
    """(T contado, T de la forma cerrada sin c_14, F) del exacto de V3 (sección 29.2)."""
    n, m = len(t), len(E)
    T = 2 + 3 + 3 * 2**n + 2
    mejor = math.inf
    F = mejoras = suma = 0
    for mascara in range(2**n):
        T += 1 + 3 * n + 2
        costo = 0
        enA = [False] * (n + 1)
        for i in range(1, n + 1):
            T += 4
            if mascara >> (i - 1) & 1:
                enA[i] = True
                costo += c[i - 1]
                T += 4
            else:
                T += 1
        T += 1
        if costo <= B:
            F += 1
            T_ruta, L, *_ = ruta_instrumentada(t, d, E, enA)
            suma += T_ruta - (40 * n + 21 * m + 21)  # 2U + X
            T += T_ruta + 1 + 1
            if L < mejor:
                mejor = L
                mejoras += 1
                T += 2
    formula = (19 * n + 14) * 2**(n - 1) + F * (40 * n + 21 * m + 23) + suma + 2 * mejoras + 7
    return T, formula, F


def criticas_instrumentadas(t, d, E, enA) -> tuple[int, int, list[bool]]:
    """(T, L, crítica) de ETAPAS-CRÍTICAS (sección 29.3)."""
    n = len(t)
    T, L, fin, orden, Adj, theta = ruta_instrumentada(t, d, E, enA)
    ini = [0] * (n + 1)
    T += 3 * n + 2
    for u in reversed(orden):
        mejor = 0
        T += 3
        for v in Adj[u]:
            T += 5
            if ini[v] > mejor:
                mejor = ini[v]
                T += 1
        ini[u] = theta[u] + mejor
        T += 3
    T += 3 * n + 2 + 7 * n + 1
    return T, L, [False] + [fin[v] + ini[v] - theta[v] == L for v in range(1, n + 1)]


def heuristica_instrumentada(t, c, d, E, B) -> tuple[int, int, int, list[int]]:
    """(T, k, L, etapas) de la heurística de V3 (sección 29.3)."""
    n = len(t)
    T = 4 * n + 3
    enA = [False] * (n + 1)
    resto, vueltas = B, 0
    while True:
        vueltas += 1
        T_criticas, L, critica = criticas_instrumentadas(t, d, E, enA)
        T += T_criticas + 1 + 1 + 3 * n + 2
        elegido = 0
        for i in range(1, n + 1):
            T += 2
            if not critica[i]:
                continue
            T += 3
            if enA[i]:
                continue
            T += 2
            if c[i - 1] > resto:
                continue
            T += 1
            if elegido == 0:
                elegido = i
                T += 1
                continue
            ci, cj = c[i - 1], c[elegido - 1]
            T += 3
            if ci == 0:
                T += 3
            gana = ci == 0 and cj > 0
            if not gana:
                T += 3
                if ci > 0:
                    T += 3
                    if cj > 0:
                        T += 8
                        gana = d[i - 1] * cj > d[elegido - 1] * ci
            if gana:
                elegido = i
                T += 1
        T += 1
        if elegido:
            enA[elegido] = True
            resto -= c[elegido - 1]
            T += 4
        T += 1
        if not elegido:
            break
    k = vueltas - 1
    T += 3 * n + 2 + n + k + 1
    return T, k, L, [i for i in range(1, n + 1) if enA[i]]


class PruebasSeccion19(unittest.TestCase):
    """19.3 y 19.4: conteo de operaciones, peor razón, caso promedio y JSON."""

    def test_conteo_peor_razon_promedio_y_json(self) -> None:
        azar = random.Random(SEMILLA)  # un solo generador para todo el método, en este orden
        infactibles, peor = 0, Fraction(1)
        for _ in range(2000):
            r, N = azar.randint(1, 8), azar.randint(1, 8)
            S = [{e for e in range(1, r + 1) if azar.random() < 0.35} for _ in range(N)]
            C, datos = voraz_instrumentado(S, r)
            self.assertEqual(C, voraz_cobertura(S, r))
            self.assertEqual(C, voraz_cobertura_conteos(S, r))
            if C is None:
                self.assertIsNone(fuerza_bruta_cobertura(S, r))
                infactibles += 1
                continue
            # La fórmula exacta de 19.3 es la que usa comprobar_desviaciones.py.
            self.assertEqual((datos["k"], datos["T"]), voraz_conteo_exacto(S, r))
            self.assertLessEqual(datos["k"], min(N, r))
            razon = Fraction(len(C), len(fuerza_bruta_cobertura(S, r)))
            self.assertLessEqual(razon, verificar_cota.armonico(max(len(s) for s in S)))
            peor = max(peor, razon)
        self.assertEqual((infactibles, peor), (1008, Fraction(3, 2)))

        tabla = []
        for r in (12, 24, 48, 96):  # 200 instancias factibles por r, con p = 0,3 y N = 2r
            ks, Ts = [], []
            while len(ks) < 200:
                S = [{e for e in range(1, r + 1) if azar.random() < 0.3} for _ in range(2 * r)]
                C, datos = voraz_instrumentado(S, r)
                if C is not None:
                    ks.append(datos["k"])
                    Ts.append(datos["T"])
            tabla.append((r, f"{sum(ks) / 200:.2f}", max(ks), f"{sum(Ts) / 200 / (2 * r**3):.2f}"))
        self.assertEqual(tabla, [(12, "3.24", 5, "0.91"), (24, "3.85", 5, "0.43"),
                                 (48, "4.69", 6, "0.22"), (96, "5.66", 6, "0.12")])

        inst = instancia_v2_json()
        C, datos = voraz_instrumentado(inst.S, inst.r)
        self.assertEqual((C, datos["T"]), ([2, 28, 11, 5], 4264))


class PruebasSeccion20(unittest.TestCase):
    def test_lemas_de_precios_y_cota(self) -> None:
        azar = random.Random(SEMILLA)
        factibles = 0
        for _ in range(3000):
            r, N = azar.randint(1, 9), azar.randint(1, 9)
            S = [{e for e in range(1, r + 1) if azar.random() < 0.35} for _ in range(N)]
            R = set(range(1, r + 1))
            if set().union(*S) != R:
                continue
            factibles += 1
            C = voraz_cobertura(S, r)
            U, precio = set(R), {}
            for j in C:
                nuevas = S[j - 1] & U
                precio.update({e: Fraction(1, len(nuevas)) for e in nuevas})
                U -= nuevas
            self.assertEqual(sum(precio.values()), len(C))  # Lema 1
            for s in S:  # Lema 2
                self.assertLessEqual(sum(precio[e] for e in s), verificar_cota.armonico(len(s)))
            Delta = max(len(s) for s in S)
            optimo = len(fuerza_bruta_cobertura(S, r))
            self.assertLessEqual(len(C), verificar_cota.armonico(Delta) * optimo)
            self.assertLessEqual(verificar_cota.armonico(r), 1 + math.log(r) + 1e-12)
        self.assertEqual(factibles, 1541)


class PruebasSeccion22(unittest.TestCase):
    def test_peores_razones_y_lema(self) -> None:
        azar = random.Random(SEMILLA)
        peor = peor_solo = Fraction(1)
        for _ in range(5000):
            n = azar.randint(1, 12)
            c = [azar.randint(0, 20) for _ in range(n)]
            d = [azar.randint(0, 20) for _ in range(n)]
            B = azar.randint(0, sum(c))
            optimo = dp_cadena(c, d, B)[n][B]
            A, reduccion = razon_cadena(c, d, B)
            solo = voraz_por_razon(c, d, B)[1]
            self.assertLessEqual(sum(c[i - 1] for i in A), B)
            self.assertTrue(2 * reduccion >= optimo and reduccion <= optimo)
            costo = prefijo = 0
            for i in orden_por_razon(c, d, B):  # D* <= D(P) + d_s, con s la primera que no cabe
                if costo + c[i - 1] > B:
                    self.assertLessEqual(optimo, prefijo + d[i - 1])
                    break
                costo += c[i - 1]
                prefijo += d[i - 1]
            else:
                self.assertEqual(solo, optimo)
            if optimo:
                peor = min(peor, Fraction(reduccion, optimo))
                peor_solo = min(peor_solo, Fraction(solo, optimo))
        self.assertEqual((peor, peor_solo), (Fraction(19, 30), Fraction(1, 8)))

    def test_json(self) -> None:
        inst = instancia_v2_json()
        c, d = inst.c, inst.d
        self.assertEqual(orden_por_razon(c, d, 72)[:6], [3, 12, 6, 8, 2, 4])
        self.assertEqual(razon_cadena(c, d, 72), ([2, 3, 4, 6, 8, 12], 55))
        self.assertEqual((sum(c[i - 1] for i in (2, 3, 4, 6, 8, 12)), max(d)), (72, 13))


class PruebasSeccion23(unittest.TestCase):
    def test_frecuencia_de_reparacion(self) -> None:
        # Categorías que ningún candidato cubre antes de reparar, con N = 10, r = 12 y p = 0,23.
        azar = random.Random(1)
        sin_cubrir = 0
        for _ in range(2000):
            S = [{e for e in range(1, 13) if azar.random() < 0.23} for _ in range(10)]
            sin_cubrir += sum(1 for e in range(1, 13) if not any(e in s for s in S))
        self.assertEqual(f"{sin_cubrir / 24000:.3f}", "0.071")

    def test_rangos_del_modo_correlado(self) -> None:
        azar = random.Random(SEMILLA)
        instancias = [generar_cadena(20, azar, correlacion="correlada") for _ in range(2000)]
        por_costo = [Fraction(d, c) for inst in instancias for c, d in zip(inst.c, inst.d) if c]
        por_duracion = [d / t for inst in instancias for t, d in zip(inst.t, inst.d)]
        self.assertEqual((min(por_costo), max(por_costo)), (Fraction(3, 5), Fraction(6, 7)))
        self.assertEqual((f"{min(por_duracion):.2f}", max(por_duracion)), ("0.09", 0.875))


class PruebasSeccion26(unittest.TestCase):
    """26.5, la prueba previa: 3000 instancias con r <= 8, N <= 10, p = 0,4 y tres distribuciones."""

    def test_prueba_previa(self) -> None:
        azar = random.Random(SEMILLA)
        peor = [Fraction(0)] * 3
        for numero in range(3000):
            r, N = azar.randint(1, 8), azar.randint(1, 10)
            S = [{e for e in range(1, r + 1) if azar.random() < 0.4} for _ in range(N)]
            distribucion = numero % 3
            if distribucion == 0:
                a = [1] * N
            elif distribucion == 1:
                a = [azar.randint(0, 20) for _ in range(N)]  # admite a_j = 0, fuera de [D1]
            else:
                a = [len(s) + azar.randint(0, 2) for s in S]
            C = voraz_cobertura_ponderada(S, a, r)
            C_opt = fuerza_bruta_cobertura_ponderada(S, a, r)
            f = cobertura_min_costo(S, a, r)[0]
            if C is None:
                self.assertTrue(C_opt is None and f[-1] == math.inf)
                continue
            optimo = sum(a[j - 1] for j in C_opt)
            self.assertEqual(f[-1], optimo)
            if distribucion == 0:
                self.assertEqual(C, voraz_cobertura(S, r))
            costo = sum(a[j - 1] for j in C)
            self.assertLessEqual(costo, verificar_cota.armonico(max(len(s) for s in S)) * optimo)
            if optimo > 0:
                peor[distribucion] = max(peor[distribucion], Fraction(costo, optimo))
        self.assertEqual(peor, [Fraction(3, 2), Fraction(9, 5), Fraction(2)])

    def test_familia_con_r_2_y_json(self) -> None:
        S, a = [{1}, {2}, {1, 2}], [2, 1, 3]
        self.assertEqual(sum(a[j - 1] for j in voraz_cobertura_ponderada(S, a, 2)), 3)
        self.assertEqual(cobertura_min_costo(S, a, 2)[0][-1], 3)
        inst = instancia_v2_json()
        self.assertEqual((len(inst.S), inst.r, max(len(s) for s in inst.S)), (35, 12, 4))
        self.assertEqual(voraz_cobertura_ponderada(inst.S, inst.a, inst.r), [1, 21, 23, 20, 31])


class PruebasSeccion27(unittest.TestCase):
    """27.5 y 27.6."""

    @staticmethod
    def reduccion(d: list[int], salida: tuple | None) -> int | None:
        return None if salida is None else sum(d[i - 1] for i in salida[0])

    def test_exacto_contra_fuerza_bruta_conjunta(self) -> None:
        azar = random.Random(SEMILLA)
        factibles = sin_solucion = reduccion_cero = 0
        for numero in range(2000):
            n, N, r = azar.randint(1, 6), azar.randint(1, 6), azar.randint(1, 4)
            c = [azar.randint(0, 8) for _ in range(n)]
            d = [azar.randint(0, 8) for _ in range(n)]
            S = [{e for e in range(1, r + 1) if azar.random() < 0.5} for _ in range(N)]
            a = [azar.randint(1, 6) for _ in range(N)]
            Bc = azar.randint(0, 30)
            R = set(range(1, r + 1))
            auditorias = [sum(a[j - 1] for j in C) for C in todos(N) if set().union(*(S[j - 1] for j in C)) == R]
            mejor = max((sum(d[i - 1] for i in A) for A in todos(n) for gasto in auditorias
                         if sum(c[i - 1] for i in A) + gasto <= Bc), default=None)
            exacto = self.reduccion(d, v2_exacto(c, d, S, a, r, Bc))
            with self.subTest(numero=numero):
                self.assertEqual(exacto, mejor)
                if exacto is None:
                    continue
                factibles += 1
                h1 = self.reduccion(d, v2_heuristica(c, d, S, a, r, Bc, True))
                con_razon = self.reduccion(d, v2_heuristica(c, d, S, a, r, Bc, False))
                if h1 is None:
                    sin_solucion += 1
                else:
                    self.assertTrue(con_razon <= h1 <= exacto)
                    reduccion_cero += h1 == 0 and exacto > 0
        self.assertEqual((factibles, sin_solucion, reduccion_cero), (1234, 10, 3))

    def test_ejemplo_de_la_seccion_27_5(self) -> None:
        c, d, S, a = [1], [10], [{1}, {2}, {3}, {1, 2, 3}], [6, 3, 2, 7]
        self.assertEqual(cobertura_min_costo(S, a, 3)[0][-1], 7)
        self.assertEqual(sum(a[j - 1] for j in voraz_cobertura_ponderada(S, a, 3)), 11)
        esperado = {6: (None, None), 7: (0, None), 8: (10, None), 9: (10, None), 10: (10, None),
                    11: (10, 0), 12: (10, 10), 13: (10, 10)}
        for Bc, (exacto, heuristica) in esperado.items():
            with self.subTest(Bc=Bc):
                self.assertEqual(self.reduccion(d, v2_exacto(c, d, S, a, 3, Bc)), exacto)
                for con_dp in (False, True):
                    self.assertEqual(self.reduccion(d, v2_heuristica(c, d, S, a, 3, Bc, con_dp)), heuristica)

    def test_json(self) -> None:
        inst = instancia_v2_json()
        datos = json.loads(ARCHIVO_JSON.read_text(encoding="utf-8"))
        f, padre = cobertura_min_costo(inst.S, inst.a, inst.r)
        self.assertEqual((f[-1], recuperar_cobertura(padre)), (24, [13, 30, 32, 33]))
        self.assertEqual((sum(x < math.inf for x in f), len(f)), (1544, 4096))
        argumentos = (inst.c, inst.d, inst.S, inst.a, inst.r, 100)
        exacto = self.reduccion(inst.d, v2_exacto(*argumentos))
        self.assertEqual(exacto, 58)
        self.assertEqual(sum(e["duracion_normal"] for e in datos["etapas"]) - exacto, 443)
        self.assertEqual(self.reduccion(inst.d, v2_heuristica(*argumentos, con_dp=True)), 57)
        self.assertEqual(self.reduccion(inst.d, v2_heuristica(*argumentos, con_dp=False)), 55)


class PruebasSeccion28(unittest.TestCase):
    def test_ruta_holguras_y_etapas_criticas(self) -> None:
        azar = random.Random(SEMILLA)
        no_criticas = 0
        for numero in range(3000):
            n = azar.randint(1, 8)
            orden = list(range(1, n + 1))
            azar.shuffle(orden)
            E = [(orden[i], orden[j]) for i in range(n) for j in range(i + 1, n) if azar.random() < 0.35]
            t = [azar.randint(0, 10) for _ in range(n)]
            d = [azar.randint(0, x) for x in t]
            A = {v for v in range(1, n + 1) if azar.random() < 0.3}
            rutas = caminos(n, E)

            def L_de(acelerar: set[int]) -> int:
                return ruta_mas_larga(t, d, E, [v in acelerar for v in range(n + 1)])[0]

            enA = [v in A for v in range(n + 1)]
            L, holgura = holguras(t, d, E, enA)
            maximo = L_por_caminos(t, d, rutas, A)
            en_ruta_critica = {v for ruta in rutas if L_por_caminos(t, d, [ruta], A) == maximo for v in ruta}
            with self.subTest(numero=numero):
                self.assertEqual((L, L_de(A)), (maximo, maximo))
                self.assertTrue(all(h >= 0 for h in holgura[1:]))
                self.assertEqual({v for v in range(1, n + 1) if holgura[v] == 0}, en_ruta_critica)
                self.assertEqual(etapas_criticas(t, d, E, enA), (L, [False] + [h == 0 for h in holgura[1:]]))
                for v in range(1, n + 1):
                    if v in en_ruta_critica:
                        self.assertTrue(L - d[v - 1] <= L_de(A | {v}) <= L)
                    else:
                        self.assertEqual(L_de(A | {v}), L)
                        no_criticas += 1
                self.assertEqual(L_de(A | (set(range(1, n + 1)) - en_ruta_critica)), L)
        self.assertEqual(no_criticas, 5972)

    def test_ciclo_y_rombo(self) -> None:
        with self.assertRaisesRegex(ValueError, "ciclo"):
            ruta_mas_larga([1, 1, 1], [0, 0, 0], [(1, 2), (2, 3), (3, 1)], [False] * 4)
        t, d, E = [2, 10, 9, 2], [1, 4, 5, 1], [(1, 2), (1, 3), (2, 4), (3, 4)]
        L, fin, pred = ruta_mas_larga(t, d, E, [False] * 5)
        self.assertEqual((L, fin[1:], pred[1:]), (14, [2, 12, 11, 14], [0, 1, 1, 2]))
        self.assertEqual(holguras(t, d, E, [False] * 5), (14, [None, 0, 0, 1, 0]))

    def test_nombres_de_V3(self) -> None:
        self.assertIs(v3_exacto, exacto_dag)
        self.assertIs(v3_heuristica, heuristica_dag)


class PruebasSeccion29(unittest.TestCase):
    def test_forma_cerrada_del_exacto(self) -> None:
        azar = random.Random(1)
        for numero in range(300):
            n = azar.randint(1, 8)
            t, c, d, E, B = dag_al_azar(azar, n)
            m = len(E)
            T, formula, F = exacto_instrumentado(t, c, d, E, B)
            with self.subTest(numero=numero):
                self.assertEqual(T, formula)
                self.assertLessEqual((9.5 * n + 7) * 2**n + F * (40 * n + 21 * m + 23), T + 7)
                self.assertLessEqual(T + 8 * n + 2, (9.5 * n + 7) * 2**n + F * (41 * n + 23 * m + 25) + 8 * n + 9)

    def test_cotas_de_la_heuristica(self) -> None:
        azar = random.Random(3)
        for numero in range(3000):
            n = azar.randint(1, 9)
            t, c, d, E, B = dag_al_azar(azar, n)
            m = len(E)
            T, k, L, A = heuristica_instrumentada(t, c, d, E, B)
            with self.subTest(numero=numero):
                self.assertEqual((L, A), heuristica_dag(t, c, d, E, B))
                self.assertTrue((k + 1) * (64 * n + 26 * m + 32) <= T
                                <= (k + 1) * (89 * n + 29 * m + 36) + 9 * n + 6)
        for n in (2, 5, 12, 30):  # DAG completo con presupuesto de sobra: acelera las n etapas
            E = [(i, j) for i in range(1, n + 1) for j in range(i + 1, n + 1)]
            t = [azar.randint(5, 20) for _ in range(n)]
            d = [azar.randint(0, x - 1) for x in t]
            c = [azar.randint(0, 9) for _ in range(n)]
            self.assertEqual(len(heuristica_dag(t, c, d, E, sum(c))[1]), n)


class PruebasSeccion30(unittest.TestCase):
    """30.8: la pérdida de H1 y su cota en todos los presupuestos B_c >= W."""

    @staticmethod
    def datos(S: list[set[int]], a: list[int], r: int) -> tuple:
        a_estrella = cobertura_min_costo(S, a, r)[0][-1]
        W = sum(a[j - 1] for j in voraz_cobertura_ponderada(S, a, r))
        H = verificar_cota.armonico(max(len(s) for s in S))
        return a_estrella, W, H, math.floor(H * a_estrella)

    def test_perdida_y_cota(self) -> None:
        azar = random.Random(SEMILLA)
        factibles = presupuestos = con_hueco = igualdad = 0
        for numero in range(20000):
            r, N, n = azar.randint(1, 6), azar.randint(1, 8), azar.randint(1, 6)
            S = [set(azar.sample(range(1, r + 1), azar.randint(1, r))) for _ in range(N)]
            if set().union(*S) != set(range(1, r + 1)):
                continue
            a = [azar.randint(1, 9) for _ in range(N)]
            c = [azar.randint(0, 8) for _ in range(n)]
            d = [azar.randint(0, 9) for _ in range(n)]
            a_estrella, W, H, W_cota = self.datos(S, a, r)
            factibles += 1
            tope = sum(c) + W_cota + 3
            F = dp_cadena_1d(c, d, tope)
            correcto = a_estrella <= W <= W_cota and W_cota - a_estrella == math.floor(H * a_estrella - a_estrella)
            cota_inferior_a = math.ceil(Fraction(W) / H)  # la cota que no usa a*
            correcto = correcto and cota_inferior_a <= a_estrella
            for Bc in range(W, tope + 1):
                presupuestos += 1
                perdida = F[Bc - a_estrella] - F[Bc - W]
                cota = F[Bc - a_estrella] - F[max(0, Bc - W_cota)]
                correcto = (correcto and 0 <= perdida <= cota
                            and perdida == sum(F[b] - F[b - 1] for b in range(Bc - W + 1, Bc - a_estrella + 1))
                            and perdida <= F[Bc - cota_inferior_a] - F[Bc - W]
                            and (Bc < sum(c) + W or perdida == 0))
                if W > a_estrella and cota > 0:
                    con_hueco += 1
                    igualdad += perdida == cota
            self.assertTrue(correcto, f"instancia {numero}: S = {S}, a = {a}, c = {c}, d = {d}")
        self.assertEqual((factibles, presupuestos, con_hueco, igualdad), (17020, 353707, 42641, 10075))

    def test_ejemplos_y_json(self) -> None:
        # Ejemplo de 30.5: con B_c = 3 se pierde todo el óptimo, y la pérdida iguala la cota.
        S, a = [{1}, {2}, {1, 2}], [1, 2, 2]
        self.assertEqual(self.datos(S, a, 2), (2, 3, Fraction(3, 2), 3))
        F = dp_cadena_1d([1], [10], 4)
        self.assertEqual([(F[Bc - 2], F[Bc - 3]) for Bc in (3, 4)], [(10, 0), (10, 10)])
        # El ejemplo de 27.5: con B_c = 12 la pérdida es 0 y la cota 10.
        a_estrella, W, _, W_cota = self.datos([{1}, {2}, {3}, {1, 2, 3}], [6, 3, 2, 7], 3)
        self.assertEqual((a_estrella, W, W_cota), (7, 11, 12))
        F = dp_cadena_1d([1], [10], 12)
        self.assertEqual((F[12 - a_estrella] - F[12 - W], F[12 - a_estrella] - F[12 - W_cota]), (0, 10))
        inst = instancia_v2_json()
        a_estrella, W, H, W_cota = self.datos(inst.S, inst.a, inst.r)
        self.assertEqual((a_estrella, W, W_cota, sum(inst.c), sum(inst.d)), (24, 25, 50, 224, 165))
        F = dp_cadena_1d(inst.c, inst.d, sum(inst.c) + W)
        self.assertEqual([F[b] for b in (50, 51, 75, 76)], [38, 39, 57, 58])
        self.assertEqual((F[sum(inst.c)] - F[sum(inst.c) + a_estrella - W], F[sum(inst.c) + W - a_estrella]
                          - F[sum(inst.c)]), (4, 0))


class PruebasJSON(unittest.TestCase):
    def setUp(self) -> None:
        self.datos = json.loads(ARCHIVO_JSON.read_text(encoding="utf-8"))

    def test_p1(self) -> None:
        etapas = self.datos["etapas"]
        c = [e["costo_aceleracion"] for e in etapas]
        d = [e["reduccion_tiempo_si_acelera"] for e in etapas]
        B = self.datos["parametros"]["presupuesto_aceleracion_B"]
        self.assertEqual(dp_cadena(c, d, B)[len(c)][B], 55)
        self.assertEqual(recuperar_etapas(dp_cadena(c, d, B), c, B), [2, 3, 4, 6, 8, 12])

    def test_p2(self) -> None:
        S = [
            {int(riesgo[1:]) for riesgo in variacion["riesgos_cubiertos"]}
            for etapa in self.datos["etapas"]
            for variacion in etapa["variaciones_auditoria"]
        ]
        r = self.datos["parametros"]["numero_categorias_riesgo"]
        self.assertEqual(fuerza_bruta_cobertura(S, r), [1, 11, 14, 28])


class PruebasEntregaFinal(unittest.TestCase):
    """Lo agregado para la entrega final: traza del voraz ponderado, desempate de la guía y casos de control."""

    def test_traza_no_cambia_el_voraz_ponderado_y_describe_cada_eleccion(self) -> None:
        azar = random.Random(SEMILLA)
        for _ in range(INSTANCIAS):
            r = azar.randint(1, 8)
            inst = generar_cobertura(azar.randint(1, 12), r, 0.4, azar)
            a = [azar.randint(1, 9) for _ in inst.S]
            traza: list = []
            C = voraz_cobertura_ponderada(inst.S, a, inst.r, traza)
            self.assertEqual(C, voraz_cobertura_ponderada(inst.S, a, inst.r))
            if C is None:
                self.assertEqual(traza, [])
                continue
            self.assertEqual([paso[0] for paso in traza], C)
            cubiertas: set[int] = set()
            razon_anterior = Fraction(0)
            for j, g, costo, nuevas in traza:
                self.assertEqual((costo, g, nuevas), (a[j - 1], len(nuevas), sorted(inst.S[j - 1] - cubiertas)))
                self.assertGreater(g, 0)
                self.assertGreaterEqual(Fraction(costo, g), razon_anterior)  # el precio por categoría no baja
                razon_anterior = Fraction(costo, g)
                cubiertas |= set(nuevas)
            self.assertEqual(cubiertas, set(range(1, inst.r + 1)))

    def test_ruta_critica_lexicografica_contra_enumeracion_de_caminos(self) -> None:
        azar = random.Random(SEMILLA)
        for _ in range(INSTANCIAS):
            n = azar.randint(1, 7)
            t, c, d, E, _ = dag_al_azar(azar, n)
            enA = [False] + [azar.random() < 0.5 for _ in range(n)]
            con_pred = {v for _, v in E}
            con_suc = {u for u, _ in E}
            completos = [ruta for ruta in caminos(n, E) if ruta[0] not in con_pred and ruta[-1] not in con_suc]
            largo = lambda ruta: sum(t[i - 1] - (d[i - 1] if enA[i] else 0) for i in ruta)  # noqa: E731
            L = max(largo(ruta) for ruta in completos)
            esperada = min(ruta for ruta in completos if largo(ruta) == L)
            self.assertEqual(ruta_critica_lexicografica(t, d, E, enA), (L, list(esperada)))
            self.assertEqual(L, ruta_mas_larga(t, d, E, enA)[0])

    def test_desempate_de_la_guia_razon_luego_d_luego_indice(self) -> None:
        # Cadena de tres etapas; B = 4 alcanza para una de las etapas 1 y 3 juntas o para la 2 sola.
        t = [10, 10, 10]
        E = [(1, 2), (2, 3)]
        traza: list = []
        # Misma razón d/c = 1/2 en las tres: gana la de mayor d, la etapa 2.
        L, A = heuristica_dag_guia(t, [2, 4, 2], [1, 2, 1], E, 4, traza)
        self.assertEqual((traza[0][2], L, A), (2, 28, [2]))
        # Mismas razón y d: gana el menor índice (la entregada hace lo mismo).
        self.assertEqual(heuristica_dag_guia(t, [2, 2, 2], [1, 1, 1], E, 2), (29, [1]))
        # Razón distinta: manda la razón aunque d sea menor (3/2 > 6/5).
        traza = []
        heuristica_dag_guia(t, [2, 5, 5], [3, 6, 6], E, 5, traza)
        self.assertEqual(traza[0][2], 1)
        # Sin garantía: acelera la 1 (razón 1 > 2/3) y la 2 ya no cabe; el óptimo acelera la 2 y llega a 1.
        t, c, d, E, B = [1, 2, 1], [1, 3, 1], [1, 2, 0], [(1, 2)], 3
        self.assertEqual(heuristica_dag_guia(t, c, d, E, B), (2, [1]))
        self.assertEqual(exacto_dag(t, c, d, E, B), (1, [2]))
        # Costo 0 es razón infinita y se acelera primero.
        t, c, d, E = [10, 10, 10], [2, 4, 2], [1, 2, 1], [(1, 2), (2, 3)]
        traza = []
        heuristica_dag_guia(t, [3, 0, 3], [9, 1, 9], E, 3, traza)
        self.assertEqual(traza[0][2], 2)

    def test_la_guia_difiere_de_la_entregada_por_el_desempate_y_la_ruta_unica(self) -> None:
        # Misma razón y mayor d en la etapa 2: la entregada elige la 1 (menor índice) y la guía la 2;
        # aquí las dos reducen 2, pero no siempre empatan (ver comparar_heuristica).
        t, c, d, E, B = [10, 10, 10], [2, 4, 2], [1, 2, 1], [(1, 2), (2, 3)], 4
        self.assertEqual(heuristica_dag(t, c, d, E, B), (28, [1, 3]))
        self.assertEqual(heuristica_dag_guia(t, c, d, E, B), (28, [2]))
        # En el DAG de la sección 29.4 las dos rutas empatan en L = 8: la guía toma la menor (1 → 2) y
        # acelera la 1 (óptimo, 4); la entregada mira la unión {1, 2, 3} y acelera la 3 (8).
        inst = adversaria_dag()
        self.assertEqual(heuristica_dag_guia(inst.t, inst.c, inst.d, inst.E, inst.B), (4, [1]))
        self.assertEqual(heuristica_dag(inst.t, inst.c, inst.d, inst.E, inst.B), (8, [3]))

    def test_guia_es_factible_nunca_mejor_que_el_exacto_y_corre_en_cadena(self) -> None:
        azar = random.Random(SEMILLA)
        for _ in range(INSTANCIAS):
            n = azar.randint(1, 7)
            t, c, d, E, B = dag_al_azar(azar, n)
            traza: list = []
            L, A = heuristica_dag_guia(t, c, d, E, B, traza)
            self.assertLessEqual(sum(c[i - 1] for i in A), B)
            enA = [False] + [i in A for i in range(1, n + 1)]
            self.assertEqual(L, ruta_mas_larga(t, d, E, enA)[0])
            self.assertGreaterEqual(L, exacto_dag(t, c, d, E, B)[0])
            self.assertEqual(traza[-1][2], 0)
            self.assertEqual(len(traza), len(A) + 1)
        # Sobre una cadena el exacto coincide con la mochila de la primera entrega.
        for _ in range(INSTANCIAS):
            n = azar.randint(1, 8)
            t = [azar.randint(1, 20) for _ in range(n)]
            d = [azar.randint(0, x) for x in t]
            c = [azar.randint(0, 10) for _ in range(n)]
            B = azar.randint(0, sum(c))
            E = [(i, i + 1) for i in range(1, n)]
            self.assertEqual(exacto_dag(t, c, d, E, B)[0], sum(t) - dp_cadena(c, d, B)[n][B])

    def test_medicion_ponderado_tiene_al_menos_cinco_tamanos_por_serie(self) -> None:
        lista = casos_ponderado()
        n_por_r = [n for algoritmo, n, r, _, _ in lista if algoritmo == "voraz_ponderado" and r == 12 and n != 200]
        r_por_n = [r for algoritmo, n, r, _, _ in lista if algoritmo == "voraz_ponderado" and n == 200]
        guia = [n for algoritmo, n, _, _, _ in lista if algoritmo == "heuristica_guia"]
        for tamanos in (n_por_r, r_por_n, guia):
            self.assertGreaterEqual(len(set(tamanos)), 5)

    def test_casos_de_control_valores_de_regresion(self) -> None:
        """Valores que salen del código sobre los archivos entregados (no son resultados de la guía)."""
        muestra = ejecutar_caso.MUESTRAS
        caso = ejecutar_caso.cargar(muestra / "g3_variante_1.json")
        C = voraz_cobertura_ponderada(caso.S, caso.a, caso.r)
        self.assertEqual([caso.candidatos[j - 1] for j in C], [f"E0{k}:completa" for k in (3, 1, 5, 9)])
        self.assertEqual((sum(caso.a[j - 1] for j in C), cobertura_min_costo(caso.S, caso.a, caso.r)[0][-1]), (14, 13))
        caso = ejecutar_caso.cargar(muestra / "g3_variante_2.json")
        Bc = caso.parametros["presupuesto_conjunto_aceleracion_y_auditoria"]
        a_estrella = cobertura_min_costo(caso.S, caso.a, caso.r)[0][-1]
        costo_voraz = sum(caso.a[j - 1] for j in voraz_cobertura_ponderada(caso.S, caso.a, caso.r))
        fila = dp_cadena(caso.c, caso.d, Bc)[-1]
        self.assertEqual((Bc, a_estrella, costo_voraz, fila[Bc - a_estrella] - fila[Bc - costo_voraz]), (30, 7, 10, 4))
        caso = ejecutar_caso.cargar(muestra / "g3_variante_3.json")
        B = caso.parametros["presupuesto_aceleracion_B"]
        self.assertEqual(exacto_dag(caso.t, caso.c, caso.d, caso.E, B)[0], 48)
        self.assertEqual(heuristica_dag(caso.t, caso.c, caso.d, caso.E, B)[0], 57)
        self.assertEqual(heuristica_dag_guia(caso.t, caso.c, caso.d, caso.E, B)[0], 57)
        caso = ejecutar_caso.cargar(ejecutar_caso.ARCHIVO_JSON)
        self.assertEqual(ejecutar_caso.es_cadena(len(caso.t), caso.E), True)
        caso = ejecutar_caso.cargar(ejecutar_caso.ARCHIVO_JSON, dag_base=True)
        B = caso.parametros["presupuesto_aceleracion_B"]
        self.assertEqual(ejecutar_caso.cargar(ejecutar_caso.ARCHIVO_JSON, True).E, dag_base_v3().E)
        self.assertEqual((heuristica_dag(caso.t, caso.c, caso.d, caso.E, B)[0],
                          heuristica_dag_guia(caso.t, caso.c, caso.d, caso.E, B)[0]), (192, 192))

    def test_ejecutar_caso_corre_los_casos_de_muestra_y_el_json_v1_v2(self) -> None:
        for nombre, variante, ruta, dag_base in ejecutar_caso.CASOS:
            if variante == "v3" and ruta == ejecutar_caso.ARCHIVO_JSON:
                continue  # el exacto de 20 etapas tarda unos segundos; lo corre ejecutar_caso.py todos
            lineas = ejecutar_caso.ejecutar(variante, ruta, dag_base)
            self.assertTrue(any("Tiempo" in linea or "tiempo" in linea for linea in lineas), nombre)


if __name__ == "__main__":
    unittest.main(verbosity=2)
