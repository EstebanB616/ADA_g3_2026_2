"""Proyecto Ruta: gráficas y cocientes a partir de los CSV de medir_ruta.py.

Se corre con: python graficar_ruta.py
Lee medianas_ruta.csv y mediciones_ruta.csv, guarda doce PNG en la carpeta graficas/ (dentro de csv_informe/)
y escribe cocientes_ruta.csv con el cociente tiempo medido / T teórica de cada tamaño.
La gráfica (f) sale de medianas_peor_caso.csv y mediciones_peor_caso.csv, con cocientes_peor_caso.csv aparte.
Las gráficas (g) y (h), de V3, salen de medianas_dag.csv y mediciones_dag.csv, con cocientes_dag.csv aparte;
la (i), de razones_dag.csv. La (j), de V2 (sección 31), sale de barrido_v2_json.csv, que escribe comparar_v2.py.
La (k), de V2 (sección 33), sale de medianas_v2.csv (python medir_ruta.py v2), con cocientes_v2.csv aparte.
La (l), del voraz ponderado de V1 (sección 26) y de la heurística de V3 con el desempate de la guía, sale de
medianas_ponderado.csv (python medir_ruta.py ponderado), con cocientes_ponderado.csv aparte.

T teórica es el término dominante de cada deducción, sin constantes:
DP n·B (sección 16.5), voraz r + k·(N + σ) (19.3), fuerza bruta n·2^n (17.1), y en V3
(sección 29) el exacto n·2^n + F·(n + m), la heurística (k + 1)·(n + m) y RUTA-MÁS-LARGA n + m.
"""

import csv
from dataclasses import dataclass
from fractions import Fraction

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

from comparar_dag import ARCHIVO_RAZONES, INTERVALOS, contar_por_intervalo
from comparar_v2 import ARCHIVO_BARRIDO
from comprobar_desviaciones import voraz_conteo_exacto
from generadores_ruta import peor_caso_voraz
from rutas import SALIDA as CARPETA_RESULTADOS
from medir_ruta import (
    DP_B_CON_N_FIJO,
    DP_B_FIJO,
    DP_N_CON_B_FIJO,
    DP_N_FIJO,
    FB_N,
    PONDERADO_N,
    VORAZ_N_CON_R_FIJO,
    VORAZ_N_FIJO,
    VORAZ_R_CON_N_FIJO,
    VORAZ_R_FIJO,
)

CARPETA = CARPETA_RESULTADOS  # de aquí lee los CSV y aquí escribe los cocientes
SALIDA = CARPETA / "graficas"
AZUL = "#257de0"  # medido (serie 1 de la paleta de referencia)
AZUL_CLARO = "#cce3fd"  # banda de ± una desviación
NARANJA = "#f47230"  # serie 2 de la paleta, con marcador cuadrado
GRIS = "#666666"  # referencia teórica
TEXTO = "#191919"


@dataclass
class Serie:
    """Un barrido: la variable que cambia, las medianas, todas las repeticiones y T teórica."""

    nombre: str
    variable: str
    x: np.ndarray
    mediana: np.ndarray
    repeticiones: list[np.ndarray]
    teorica: np.ndarray

    @property
    def cociente_ns(self) -> np.ndarray:
        return self.mediana / self.teorica * 1e9


def leer_csv(nombre: str) -> list[dict]:
    with (CARPETA / nombre).open(encoding="utf-8") as archivo:
        return list(csv.DictReader(archivo))


def armar_series() -> dict[str, Serie]:
    medianas = leer_csv("medianas_ruta.csv")
    mediciones = leer_csv("mediciones_ruta.csv")

    def filas(algoritmo: str, n_validos, p_validos) -> list[dict]:
        elegidas = [f for f in medianas if f["algoritmo"] == algoritmo
                    and int(f["n"]) in n_validos and int(f["B o r"]) in p_validos]
        return sorted(elegidas, key=lambda f: (int(f["n"]), int(f["B o r"])))

    def tiempos(f: dict) -> np.ndarray:
        return np.array([float(m["segundos"]) for m in mediciones if m["algoritmo"] == f["algoritmo"]
                         and m["n"] == f["n"] and m["B o r"] == f["B o r"]])

    def serie(nombre, variable, elegidas, x, teorica) -> Serie:
        return Serie(nombre, variable, np.array(x, dtype=float),
                     np.array([float(f["mediana_segundos"]) for f in elegidas]),
                     [tiempos(f) for f in elegidas], np.array(teorica, dtype=float))

    dp_n = filas("dp_cadena", DP_N_CON_B_FIJO, [DP_B_FIJO])
    dp_b = filas("dp_cadena", [DP_N_FIJO], DP_B_CON_N_FIJO)
    vo_n = filas("voraz_cobertura", VORAZ_N_CON_R_FIJO, [VORAZ_R_FIJO])
    vo_r = filas("voraz_cobertura", [VORAZ_N_FIJO], VORAZ_R_CON_N_FIJO)
    fb = filas("fuerza_bruta_cadena", FB_N, range(10**9))

    def t_voraz(f: dict) -> int:
        return int(f["B o r"]) + int(f["k"]) * (int(f["n"]) + int(f["sigma"]))

    return {
        "dp_n": serie(f"DP, B = {DP_B_FIJO}", "n", dp_n,
                      [int(f["n"]) for f in dp_n], [int(f["n"]) * DP_B_FIJO for f in dp_n]),
        "dp_b": serie(f"DP, n = {DP_N_FIJO}", "B", dp_b,
                      [int(f["B o r"]) for f in dp_b], [DP_N_FIJO * int(f["B o r"]) for f in dp_b]),
        "voraz_n": serie(f"Voraz, r = {VORAZ_R_FIJO}", "N", vo_n,
                         [int(f["n"]) for f in vo_n], [t_voraz(f) for f in vo_n]),
        "voraz_r": serie(f"Voraz, N = {VORAZ_N_FIJO}", "r", vo_r,
                         [int(f["B o r"]) for f in vo_r], [t_voraz(f) for f in vo_r]),
        "fb": serie("Fuerza bruta", "n", fb,
                    [int(f["n"]) for f in fb], [int(f["n"]) * 2 ** int(f["n"]) for f in fb]),
    }


def ajuste(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Recta por mínimos cuadrados: (pendiente, error estándar de la pendiente, R²)."""
    pendiente, intercepto = np.polyfit(x, y, 1)
    residuos = y - (pendiente * x + intercepto)
    error = np.sqrt(np.sum(residuos**2) / (len(x) - 2) / np.sum((x - x.mean()) ** 2))
    r2 = 1 - np.sum(residuos**2) / np.sum((y - y.mean()) ** 2)
    return float(pendiente), float(error), float(r2)


def marcas_en_datos(ax, x: np.ndarray) -> None:
    """Marcas del eje x solo en los valores medidos, sin las marcas menores de la escala log."""
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(v)}" for v in x], fontsize=8)


def estilo(ax, titulo: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(titulo, color=TEXTO, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=TEXTO)
    ax.set_ylabel(ylabel, color=TEXTO)
    ax.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)


def dibujar_medido_y_teorica(ax, s: Serie) -> None:
    """Repeticiones en puntos pequeños, mediana unida por línea y c·T con c = media del cociente."""
    for x, reps in zip(s.x, s.repeticiones):
        ax.scatter(np.full(len(reps), x), reps, s=10, color=AZUL, alpha=0.35, linewidths=0)
    ax.plot(s.x, s.mediana, color=AZUL, linewidth=2, marker="o", markersize=6, label="mediana medida")
    c = s.cociente_ns.mean() * 1e-9
    ax.plot(s.x, c * s.teorica, color=GRIS, linewidth=1.5, linestyle="--", label="c · T teórica")
    ax.legend(frameon=False, fontsize=9)


def grafica_a(series: dict[str, Serie]) -> None:
    fig, ejes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, clave, nombre_t in zip(ejes, ("dp_n", "voraz_n", "fb"), ("n·B", "r + k(N + σ)", "n·2ⁿ")):
        s = series[clave]
        dibujar_medido_y_teorica(ax, s)
        estilo(ax, f"{s.nombre}  (T = {nombre_t})", s.variable, "segundos")
    fig.suptitle("(a) Tiempo frente a n", x=0.01, ha="left", color=TEXTO)
    fig.tight_layout()
    fig.savefig(SALIDA / "a_tiempo_vs_n.png", dpi=150)
    plt.close(fig)


def grafica_b(series: dict[str, Serie]) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    s = series["dp_b"]
    dibujar_medido_y_teorica(ax, s)
    estilo(ax, f"(b) {s.nombre}: tiempo frente a B  (T = n·B)", "B", "segundos")
    fig.tight_layout()
    fig.savefig(SALIDA / "b_dp_tiempo_vs_B.png", dpi=150)
    plt.close(fig)


def grafica_c(series: dict[str, Serie]) -> list[list]:
    claves = ("dp_n", "dp_b", "voraz_n", "voraz_r", "fb")
    fig, ejes = plt.subplots(1, 5, figsize=(18, 3.8))
    resumen = []
    for ax, clave in zip(ejes, claves):
        s = series[clave]
        q = s.cociente_ns
        media, desviacion = q.mean(), q.std(ddof=1)
        ax.axhspan(media - desviacion, media + desviacion, color=AZUL_CLARO, linewidth=0, label="media ± desviación")
        ax.axhline(media, color=GRIS, linewidth=1.2, linestyle="--", label=f"media = {media:.1f} ns")
        ax.plot(s.x, q, color=AZUL, linewidth=2, marker="o", markersize=6)
        if clave in ("dp_n", "dp_b", "voraz_n"):
            ax.set_xscale("log", base=2)
        marcas_en_datos(ax, s.x)
        ax.set_ylim(0, max(q) * 1.25)
        estilo(ax, s.nombre, s.variable, "ns por unidad de T")
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        resumen.append([s.nombre, len(q), f"{media:.1f}", f"{desviacion:.1f}", f"{desviacion / media:.2f}",
                        f"{q.min():.1f}", f"{q.max():.1f}"])
    fig.suptitle("(c) Cociente tiempo medido / T teórica", x=0.01, ha="left", color=TEXTO)
    fig.tight_layout()
    fig.savefig(SALIDA / "c_cociente.png", dpi=150)
    plt.close(fig)
    return resumen


def grafica_d(series: dict[str, Serie]) -> list[list]:
    claves = ("dp_n", "dp_b", "voraz_n", "voraz_r")
    fig, ejes = plt.subplots(1, 4, figsize=(16, 4))
    resumen = []
    for ax, clave in zip(ejes, claves):
        s = series[clave]
        lx, ly, lt = np.log10(s.x), np.log10(s.mediana), np.log10(s.teorica)
        pendiente, error, r2 = ajuste(lx, ly)
        esperada, _, _ = ajuste(lx, lt)
        ax.scatter(s.x, s.mediana, color=AZUL, s=36, zorder=3, label="mediana medida")
        b = np.polyfit(lx, ly, 1)[1]
        ax.plot(s.x, 10 ** (pendiente * lx + b), color=AZUL, linewidth=2,
                label=f"ajuste: pendiente {pendiente:.2f} ± {error:.2f}")
        c = np.mean(s.mediana / s.teorica)
        ax.plot(s.x, c * s.teorica, color=GRIS, linewidth=1.5, linestyle="--",
                label=f"c · T teórica: pendiente {esperada:.2f}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        marcas_en_datos(ax, s.x)
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        estilo(ax, s.nombre, f"{s.variable} (escala log)", "segundos (escala log)")
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        resumen.append([s.nombre, f"{pendiente:.3f}", f"{error:.3f}", f"{r2:.4f}", f"{esperada:.3f}"])
    fig.suptitle("(d) Log-log con ajuste de pendiente", x=0.01, ha="left", color=TEXTO)
    fig.tight_layout()
    fig.savefig(SALIDA / "d_loglog.png", dpi=150)
    plt.close(fig)
    return resumen


def grafica_e(series: dict[str, Serie]) -> list:
    s = series["fb"]
    log2_t = np.log2(s.mediana)
    pendiente, error, r2 = ajuste(s.x, log2_t)
    esperada, _, _ = ajuste(s.x, np.log2(s.teorica))
    sin_n, error_sin_n, _ = ajuste(s.x, np.log2(s.mediana / s.x))
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.scatter(s.x, s.mediana, color=AZUL, s=36, zorder=3, label="mediana medida")
    b = np.polyfit(s.x, log2_t, 1)[1]
    ax.plot(s.x, 2 ** (pendiente * s.x + b), color=AZUL, linewidth=2,
            label=f"ajuste: log₂ t crece {pendiente:.2f} ± {error:.2f} por etapa")
    c = np.mean(s.mediana / s.teorica)
    ax.plot(s.x, c * s.teorica, color=GRIS, linewidth=1.5, linestyle="--",
            label=f"c · n·2ⁿ: crece {esperada:.2f} por etapa")
    ax.set_yscale("log", base=2)
    marcas_en_datos(ax, s.x)
    estilo(ax, "(e) Fuerza bruta en escala semilogarítmica", "n", "segundos (escala log₂)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(SALIDA / "e_semilog_fuerza_bruta.png", dpi=150)
    plt.close(fig)
    return [f"{pendiente:.3f}", f"{error:.3f}", f"{r2:.4f}", f"{esperada:.3f}", f"{sin_n:.3f}", f"{error_sin_n:.3f}"]


def series_peor_caso() -> list[dict]:
    """Los dos voraces sobre la familia de peor caso, con las T contra las que se comparan.

    La primera T de cada algoritmo es la que se grafica; las otras dos del básico son de apoyo.
    """
    medianas = leer_csv("medianas_peor_caso.csv")
    salida = []
    for algoritmo, nombre in (("voraz_cobertura", "Básico (19.1)"), ("voraz_conteos", "Con conteos (19.5)")):
        filas = sorted((f for f in medianas if f["algoritmo"] == algoritmo), key=lambda f: int(f["B o r"]))
        r, N, k, sigma = (np.array([int(f[col]) for f in filas]) for col in ("B o r", "n", "k", "sigma"))
        if algoritmo == "voraz_cobertura":
            exacto = [voraz_conteo_exacto(peor_caso_voraz(int(x) // 2).S, int(x))[1] for x in r]
            teoricas = {"N·r²": N * r**2, "r + k(N + σ)": r + k * (N + sigma), "conteo exacto": np.array(exacto)}
        else:
            teoricas = {"r + σ + kN": r + sigma + k * N}
        salida.append({"nombre": nombre, "r": r, "N": N, "teoricas": teoricas,
                       "mediana": np.array([float(f["mediana_segundos"]) for f in filas])})
    return salida


def grafica_f() -> list[list]:
    """(f) Peor caso del voraz: log-log de los dos tiempos y un cociente tiempo / T por algoritmo."""
    mediciones = leer_csv("mediciones_peor_caso.csv")
    basico, conteos = series = series_peor_caso()
    fig, ejes = plt.subplots(1, 3, figsize=(15, 4.4))
    resumen = []

    ax = ejes[0]
    lx = np.log10(basico["r"])
    for s, algoritmo, color, marca, teorica_x in ((basico, "voraz_cobertura", AZUL, "o", "N·r²"),
                                                  (conteos, "voraz_conteos", NARANJA, "s", "r + σ + kN")):
        for r in s["r"]:
            reps = [float(m["segundos"]) for m in mediciones
                    if m["algoritmo"] == algoritmo and int(m["B o r"]) == r]
            ax.scatter(np.full(len(reps), r), reps, s=10, color=color, alpha=0.35, linewidths=0)
        pendiente, error, r2 = ajuste(lx, np.log10(s["mediana"]))
        b = np.polyfit(lx, np.log10(s["mediana"]), 1)[1]
        ax.scatter(s["r"], s["mediana"], color=color, marker=marca, s=36, zorder=3)
        ax.plot(s["r"], 10 ** (pendiente * lx + b), color=color, linewidth=2, marker=marca, markersize=0,
                label=f"{s['nombre']}: pendiente {pendiente:.2f} ± {error:.2f}")
        t = s["teoricas"][teorica_x]
        c = np.mean(s["mediana"] / t)
        esperada, _, _ = ajuste(lx, np.log10(t))
        ax.plot(s["r"], c * t, color=GRIS, linewidth=1.3, linestyle="--" if marca == "o" else ":",
                label=f"c · ({teorica_x}): pendiente {esperada:.2f}")
        ax.annotate(s["nombre"].split(" (")[0], (s["r"][-1], s["mediana"][-1]), xytext=(-6, 6),
                    textcoords="offset points", ha="right", fontsize=8, color=TEXTO)
        for nombre_t, valores in s["teoricas"].items():
            q = s["mediana"] / valores * 1e9
            resumen.append([s["nombre"], nombre_t, f"{pendiente:.3f}", f"{error:.3f}", f"{r2:.4f}",
                            f"{ajuste(lx, np.log10(valores))[0]:.3f}", " ".join(f"{v:.2f}" for v in q)])
    ax.set_xscale("log")
    ax.set_yscale("log")
    marcas_en_datos(ax, basico["r"])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    estilo(ax, "Tiempo (N = 2r)", "r (escala log)", "segundos (escala log)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    for ax, s, teorica_x, color, marca in ((ejes[1], basico, "N·r²", AZUL, "o"),
                                           (ejes[2], conteos, "r + σ + kN", NARANJA, "s")):
        q = s["mediana"] / s["teoricas"][teorica_x] * 1e9
        ax.plot(s["r"], q, color=color, linewidth=2, marker=marca, markersize=6)
        for x, y in zip(s["r"], q):
            ax.annotate(f"{y:.1f}", (x, y), xytext=(0, 8), textcoords="offset points", ha="center",
                        fontsize=8, color=TEXTO)
        ax.set_xscale("log", base=2)
        marcas_en_datos(ax, s["r"])
        ax.set_ylim(0, max(q) * 1.2)
        estilo(ax, f"{s['nombre']}: tiempo / ({teorica_x})", "r", "ns por unidad de T")

    fig.suptitle("(f) Voraz en su familia de peor caso", x=0.01, ha="left", color=TEXTO)
    fig.tight_layout()
    fig.savefig(SALIDA / "f_peor_caso_voraz.png", dpi=150)
    plt.close(fig)

    with (CARPETA / "cocientes_peor_caso.csv").open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(["algoritmo", "r", "N", "mediana_segundos", "T_usada", "valor_T", "cociente_ns"])
        for s in series:
            for nombre_t, valores in s["teoricas"].items():
                for r, N, t, v in zip(s["r"], s["N"], s["mediana"], valores):
                    escritor.writerow([s["nombre"], int(r), int(N), f"{t:.6f}", nombre_t, int(v),
                                       f"{t / v * 1e9:.2f}"])
    return resumen


def series_dag() -> dict[str, dict]:
    """Por algoritmo de V3: columnas de medianas_dag.csv, las repeticiones y las T teóricas."""
    medianas = leer_csv("medianas_dag.csv")
    mediciones = leer_csv("mediciones_dag.csv")
    salida = {}
    for algoritmo in ("exacto_dag", "heuristica_dag", "ruta_mas_larga"):
        filas = [f for f in medianas if f["algoritmo"] == algoritmo]
        n, m, t = (np.array([float(f[col]) for f in filas]) for col in ("n", "m", "mediana_segundos"))
        reps = [[float(x["segundos"]) for x in mediciones if x["algoritmo"] == algoritmo and x["n"] == f["n"]]
                for f in filas]
        if algoritmo == "exacto_dag":
            F = np.array([float(f["F"]) for f in filas])
            teoricas = {"n·2ⁿ + F(n + m)": n * 2**n + F * (n + m), "2ⁿ(n + m)": 2**n * (n + m)}
        elif algoritmo == "heuristica_dag":
            k = np.array([float(f["k"]) for f in filas])
            teoricas = {"(k + 1)(n + m)": (k + 1) * (n + m), "n(n + m)": n * (n + m)}
        else:
            teoricas = {"n + m": n + m}
        salida[algoritmo] = {"n": n, "m": m, "mediana": t, "reps": reps, "teoricas": teoricas}
    return salida


def grafica_g(series: dict[str, dict]) -> list[list]:
    """(g) V3: tiempo de los tres algoritmos, con el ajuste de pendiente y c·T."""
    fig, ejes = plt.subplots(1, 3, figsize=(15, 4.4))
    resumen = []
    paneles = (("exacto_dag", "Exacto, m = 2n", "n", "n·2ⁿ + F(n + m)"),
               ("heuristica_dag", "Heurística, m = 2n", "n", "(k + 1)(n + m)"),
               ("ruta_mas_larga", "RUTA-MÁS-LARGA, m = 3n", "n + m", "n + m"))
    for ax, (algoritmo, titulo, variable, nombre_t) in zip(ejes, paneles):
        s = series[algoritmo]
        t, T = s["mediana"], s["teoricas"][nombre_t]
        x = s["n"] + s["m"] if variable == "n + m" else s["n"]
        semilog = algoritmo == "exacto_dag"
        lx = x if semilog else np.log10(x)
        logaritmo = np.log2 if semilog else np.log10
        pendiente, error, r2 = ajuste(lx, logaritmo(t))
        b = np.polyfit(lx, logaritmo(t), 1)[1]
        recta = pendiente * lx + b
        esperada = ajuste(lx, logaritmo(T))[0]
        for valor, reps in zip(x, s["reps"]):
            ax.scatter(np.full(len(reps), valor), reps, s=10, color=AZUL, alpha=0.35, linewidths=0)
        ax.scatter(x, t, color=AZUL, s=36, zorder=3, label="mediana medida")
        unidad = " por etapa" if semilog else ""
        decimales = 3 if semilog else 2
        ax.plot(x, 2**recta if semilog else 10**recta, color=AZUL, linewidth=2,
                label=f"ajuste: pendiente {pendiente:.{decimales}f} ± {error:.{decimales}f}{unidad}")
        ax.plot(x, np.mean(t / T) * T, color=GRIS, linewidth=1.5, linestyle="--",
                label=f"c · ({nombre_t}): {esperada:.{decimales}f}{unidad}")
        if semilog:
            ax.set_yscale("log", base=2)
        else:
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        marcas_en_datos(ax, x)
        estilo(ax, titulo, variable if semilog else f"{variable} (escala log)",
               "segundos (escala log₂)" if semilog else "segundos (escala log)")
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        resumen.append([titulo, variable, f"{pendiente:.3f}", f"{error:.3f}", f"{r2:.5f}", f"{esperada:.3f}"])
    fig.suptitle("(g) V3: tiempos en DAG por capas", x=0.01, ha="left", color=TEXTO)
    fig.tight_layout()
    fig.savefig(SALIDA / "g_dag.png", dpi=150)
    plt.close(fig)
    return resumen


def grafica_h(series: dict[str, dict]) -> list[list]:
    """(h) V3: cociente tiempo / T. En azul la T fina y en naranja la cota más holgada."""
    fig, ejes = plt.subplots(1, 3, figsize=(15, 4.4))
    resumen = []
    filas_csv = []
    paneles = (("exacto_dag", "Exacto", "n"), ("heuristica_dag", "Heurística", "n"),
               ("ruta_mas_larga", "RUTA-MÁS-LARGA", "n + m"))
    for ax, (algoritmo, titulo, variable) in zip(ejes, paneles):
        s = series[algoritmo]
        x = s["n"] + s["m"] if variable == "n + m" else s["n"]
        tope = 0.0
        for (nombre_t, T), color, marca in zip(s["teoricas"].items(), (AZUL, NARANJA), ("o", "s")):
            q = s["mediana"] / T * 1e9
            tope = max(tope, q.max())
            ax.plot(x, q, color=color, linewidth=2, marker=marca, markersize=6, label=f"tiempo / ({nombre_t})")
            for punta in (0, len(q) - 1):
                ax.annotate(f"{q[punta]:.1f}", (x[punta], q[punta]), xytext=(0, 7), textcoords="offset points",
                            ha="center", fontsize=8, color=TEXTO)
            resumen.append([titulo, nombre_t, " ".join(f"{v:.2f}" for v in q), f"{q.mean():.2f}",
                            f"{q.std(ddof=1) / q.mean():.3f}", f"{q.max() / q.min():.2f}"])
            for n, m, t, valor, cociente in zip(s["n"], s["m"], s["mediana"], T, q):
                filas_csv.append([algoritmo, int(n), int(m), f"{t:.6f}", nombre_t, int(valor), f"{cociente:.2f}"])
        if algoritmo != "exacto_dag":
            ax.set_xscale("log")
        marcas_en_datos(ax, x)
        ax.set_ylim(0, tope * 1.35)
        estilo(ax, titulo, variable if algoritmo == "exacto_dag" else f"{variable} (escala log)",
               "ns por unidad de T")
        ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("(h) V3: cociente tiempo medido / T teórica", x=0.01, ha="left", color=TEXTO)
    fig.tight_layout()
    fig.savefig(SALIDA / "h_dag_cocientes.png", dpi=150)
    plt.close(fig)

    with (CARPETA / "cocientes_dag.csv").open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(["algoritmo", "n", "m", "mediana_segundos", "T_usada", "valor_T", "cociente_ns"])
        escritor.writerows(filas_csv)
    return resumen


def grafica_i() -> list[int]:
    """(i) V3: distribución de L heurística / L óptima en las instancias de comparar_dag.py."""
    filas = leer_csv(ARCHIVO_RAZONES.name)
    conteos = contar_por_intervalo([Fraction(int(f["L_heuristica"]), int(f["L_optima"])) for f in filas])
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    barras = ax.bar([etiqueta for etiqueta, _ in INTERVALOS], conteos, color=AZUL, width=0.7)
    ax.bar_label(barras, labels=[str(x) for x in conteos], padding=3, fontsize=9, color=TEXTO)
    ax.set_ylim(0, max(conteos) * 1.15)
    estilo(ax, f"(i) L heurística / L óptima en {len(filas)} instancias (n de 10 a 14)",
           "razón", "instancias")
    ax.grid(False, axis="x")
    ax.tick_params(axis="x", labelsize=9)
    fig.tight_layout()
    fig.savefig(SALIDA / "i_dag_razones.png", dpi=150)
    plt.close(fig)
    return conteos


def grafica_j() -> None:
    """(j) V2 en el JSON: pérdida de reducción frente a B_c, con las zonas infactible y sin solución."""
    filas = leer_csv(ARCHIVO_BARRIDO.name)
    con = [fila for fila in filas if fila["h1"] != ""]
    sin = [int(fila["Bc"]) for fila in filas if fila["h1"] == ""]
    a_estrella, ultimo = int(filas[0]["Bc"]), int(filas[-1]["Bc"])
    x = np.array([int(fila["Bc"]) for fila in con])
    h1, razon, cota = (np.array([int(fila[col]) for fila in con])
                       for col in ("perdida_h1", "perdida_razon", "cota"))

    fig, ejes = plt.subplots(3, 1, figsize=(12, 8.6), sharex=True, height_ratios=[1.5, 1, 1])
    for ax in ejes:
        ax.axvspan(0, a_estrella - 0.5, color="#ececec", linewidth=0, zorder=0)
        ax.axvspan(sin[0] - 0.5, sin[-1] + 0.5, facecolor="white", edgecolor=TEXTO, hatch="////",
                   linewidth=0.8, zorder=2)

    ax = ejes[0]
    ax.step(x, cota, where="mid", color=GRIS, linewidth=1.5, linestyle="--", label="cota teórica")
    ax.step(x, h1, where="mid", color=AZUL, linewidth=1.5, label="pérdida real de H1")
    ax.set_ylim(0, cota.max() * 1.25)
    estilo(ax, "Cota teórica y pérdida real de H1", "", "reducción perdida")
    ax.text(a_estrella / 2, cota.max() * 0.62, "infactible\nB_c < a*", ha="center", fontsize=8, color=TEXTO)
    ax.annotate(f"sin solución:\nB_c = {', '.join(map(str, sin))}", (sin[-1] + 0.5, cota.max() * 0.9),
                xytext=(14, 0), textcoords="offset points", va="center", fontsize=8, color=TEXTO,
                arrowprops={"arrowstyle": "->", "color": TEXTO, "linewidth": 0.8})
    for valor, texto in ((50, "desde 50 vale el teorema"), (100, "B_c del JSON")):
        ax.axvline(valor, color=GRIS, linewidth=0.8, linestyle=":")
        ax.text(valor + 1.5, cota.max() * 1.13, texto, fontsize=8, color=TEXTO)
    ax.legend(frameon=False, fontsize=8, loc="center right")

    tope = max(h1.max(), razon.max())
    for ax, y, color, titulo in ((ejes[1], h1, AZUL, "Pérdida de H1 (voraz de cobertura + DP)"),
                                 (ejes[2], razon, NARANJA, "Pérdida con la heurística de la razón")):
        ax.bar(x, y, width=0.9, color=color, linewidth=0, zorder=3)
        ax.set_ylim(0, tope * 1.2)
        ax.set_yticks(range(tope + 1))
        estilo(ax, titulo, "", "reducción perdida")
        for punto, lado, alineado in ((29, 5, "left"), (ultimo - 1, -5, "right")):  # los extremos del eje
            valor = int(y[list(x).index(punto)])
            ax.annotate(f"B_c = {punto}", (punto, valor), xytext=(lado, 0), textcoords="offset points",
                        ha=alineado, va="center", fontsize=8, color=TEXTO)
    ejes[2].set_xlabel("presupuesto conjunto B_c", color=TEXTO)
    ejes[2].set_xlim(0, ultimo + 1)
    fig.suptitle("(j) V2 en el JSON: reducción que se pierde frente al exacto", x=0.01, ha="left", color=TEXTO)
    fig.tight_layout()
    fig.savefig(SALIDA / "j_v2_perdida.png", dpi=150)
    plt.close(fig)


def series_v2() -> dict[str, dict]:
    """Por barrido de V2: r, B_c, tiempos medianos (exacto y solo máscaras) y los términos de T.

    K = 2^r + σ + α·N (primera fase) y D = n·(B_c - a* + 1) (la DP de P1), sin constantes.
    """
    filas = leer_csv("medianas_v2.csv")
    salida = {}
    for serie in ("aleatoria", "con_unitarios", "presupuesto"):
        exacto = [f for f in filas if f["serie"] == serie and f["funcion"] == "v2_exacto"]
        mascaras = [f for f in filas if f["serie"] == serie and f["funcion"] == "cobertura_min_costo"]
        n, N, r, Bc, a, sigma, alfa, t = (np.array([float(f[col]) for f in exacto]) for col in
                                          ("n", "N", "r", "Bc", "a_estrella", "sigma", "alfa",
                                           "mediana_segundos"))
        salida[serie] = {"r": r, "Bc": Bc, "alfa": alfa, "T": t,
                         "T_mascaras": np.array([float(f["mediana_segundos"]) for f in mascaras]),
                         "K": 2**r + sigma + alfa * N, "D": n * (Bc - a + 1)}
    return salida


def grafica_k() -> list[list]:
    """(k) V2: tiempo del exacto frente a r y a B_c, y los cocientes tiempo / T."""
    series = series_v2()
    resumen = []
    filas_csv = []
    for nombre, s in series.items():
        cocientes = {"T/K": s["T"] / s["K"], "T/(K+D)": s["T"] / (s["K"] + s["D"]),
                     "T_mascaras/K": s["T_mascaras"] / s["K"]}
        for etiqueta, q in cocientes.items():
            q = q * 1e9
            resumen.append([nombre, f"cociente {etiqueta} (ns)", f"media {q.mean():.1f}",
                            f"desv/media {q.std(ddof=1) / q.mean():.2f}", f"{q.min():.1f} a {q.max():.1f}",
                            " ".join(f"{v:.1f}" for v in q)])
        for i in range(len(s["T"])):
            filas_csv.append([nombre, int(s["r"][i]), int(s["Bc"][i]), int(s["alfa"][i]), f"{s['T'][i]:.6f}",
                              f"{s['T_mascaras'][i]:.6f}", int(s["K"][i]), int(s["D"][i])]
                             + [f"{cocientes[e][i] * 1e9:.2f}" for e in cocientes])

    pendientes = {}
    for nombre in ("aleatoria", "con_unitarios"):
        s = series[nombre]
        for etiqueta, y in (("T", s["T"]), ("T_mascaras", s["T_mascaras"]), ("K", s["K"]), ("K+D", s["K"] + s["D"])):
            pendiente, error, r2 = ajuste(s["r"], np.log2(y))
            pendientes[nombre, etiqueta] = pendiente, error
            resumen.append([nombre, f"pendiente de log2 {etiqueta} por unidad de r", f"{pendiente:.3f}",
                            f"error {error:.3f}", f"R² {r2:.4f}"])
        grandes = s["r"] >= 12
        pendiente, error, _ = ajuste(s["r"][grandes], np.log2(s["T"][grandes]))
        resumen.append([nombre, "pendiente de log2 T solo con r >= 12", f"{pendiente:.3f}", f"error {error:.3f}"])

    s = series["presupuesto"]
    por_celda, corte = np.polyfit(s["D"], s["T"], 1)
    _, error, r2 = ajuste(s["D"], s["T"])
    resumen.append(["presupuesto", "recta T = corte + c·D", f"c = {por_celda * 1e9:.1f} ns",
                    f"error {error * 1e9:.1f}", f"corte {corte * 1e3:.2f} ms",
                    f"máscaras {s['T_mascaras'].mean() * 1e3:.2f} ms", f"R² {r2:.4f}"])
    for etiqueta, x, y in (("log-log T frente a B_c", s["Bc"], s["T"]),
                           ("log-log (T - T_mascaras) frente a D", s["D"], s["T"] - s["T_mascaras"])):
        pendiente, error, _ = ajuste(np.log10(x), np.log10(y))
        resumen.append(["presupuesto", etiqueta, f"{pendiente:.3f}", f"error {error:.3f}"])

    # Ajuste de las dos constantes en todos los puntos, minimizando el error relativo.
    t, K, D = (np.concatenate([x[col] for x in series.values()]) for col in ("T", "K", "D"))
    X = np.column_stack([K / t, D / t])
    constantes = np.linalg.lstsq(X, np.ones_like(t), rcond=None)[0]
    relativo = np.abs(X @ constantes - 1)
    resumen.append(["todos", "T = c_K·K + c_D·D", f"c_K {constantes[0] * 1e9:.1f} ns", f"c_D {constantes[1] * 1e9:.1f} ns",
                    f"error relativo medio {relativo.mean():.3f}, máximo {relativo.max():.3f}", f"{len(t)} puntos"])

    fig, ejes = plt.subplots(2, 2, figsize=(12, 8.4))
    estilos = (("aleatoria", AZUL, "o", "coberturas aleatorias"), ("con_unitarios", NARANJA, "s", "con los r unitarios"))

    ax = ejes[0][0]
    for nombre, color, marca, texto in estilos:
        s = series[nombre]
        p, e = pendientes[nombre, "T"]
        ax.plot(s["r"], s["T"], color=color, marker=marca, linewidth=2, label=f"{texto}: exacto, {p:.2f} ± {e:.2f}")
        p, e = pendientes[nombre, "T_mascaras"]
        ax.plot(s["r"], s["T_mascaras"], color=color, linewidth=1.2, linestyle="--",
                label=f"{texto}: solo máscaras, {p:.2f} ± {e:.2f}")
    s = series["con_unitarios"]
    ax.plot(s["r"], s["T"][-1] * 2.0 ** (s["r"] - s["r"][-1]), color=GRIS, linewidth=1, linestyle=":",
            label="referencia de pendiente 1")
    ax.set_yscale("log", base=2)
    marcas_en_datos(ax, s["r"])
    estilo(ax, f"Tiempo frente a r (B_c = {int(s['Bc'][0])})", "r", "segundos (escala log₂)")
    ax.legend(frameon=False, fontsize=7, loc="upper left", title="pendiente de log₂ t por unidad de r",
              title_fontsize=7)

    ax = ejes[0][1]
    for nombre, color, marca, texto in estilos:
        s = series[nombre]
        ax.plot(s["r"], s["T"] / s["K"] * 1e9, color=color, marker=marca, linewidth=1.5, linestyle="--",
                label=f"{texto}: t / K")
        ax.plot(s["r"], s["T"] / (s["K"] + s["D"]) * 1e9, color=color, marker=marca, linewidth=2,
                label=f"{texto}: t / (K + D)")
    marcas_en_datos(ax, s["r"])
    ax.set_ylim(0, 175)
    estilo(ax, "Cocientes frente a r", "r", "ns por unidad de T")
    ax.legend(frameon=False, fontsize=7, loc="upper right")

    s = series["presupuesto"]
    ax = ejes[1][0]
    ax.plot(s["Bc"], s["T"] * 1e3, color=AZUL, marker="o", linewidth=0, label="exacto (mediana)")
    ax.plot(s["Bc"], (corte + por_celda * s["D"]) * 1e3, color=AZUL, linewidth=1.5,
            label=f"recta en D: {por_celda * 1e9:.0f} ns por celda")
    ax.plot(s["Bc"], s["T_mascaras"] * 1e3, color=GRIS, linewidth=1.5, linestyle="--", label="solo máscaras")
    ax.set_ylim(0, s["T"].max() * 1e3 * 1.15)
    estilo(ax, f"Tiempo frente a B_c (r = {int(s['r'][0])})", "B_c", "milisegundos")
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    ax = ejes[1][1]
    ax.plot(s["Bc"], s["T"] / s["K"] * 1e9, color=AZUL, marker="o", linewidth=1.5, linestyle="--", label="t / K")
    ax.plot(s["Bc"], s["T"] / (s["K"] + s["D"]) * 1e9, color=AZUL, marker="o", linewidth=2, label="t / (K + D)")
    ax.plot(s["Bc"], s["T_mascaras"] / s["K"] * 1e9, color=GRIS, linewidth=1.5, linestyle=":",
            label="solo máscaras / K")
    ax.set_ylim(0, (s["T"] / s["K"]).max() * 1e9 * 1.1)
    estilo(ax, "Cocientes frente a B_c", "B_c", "ns por unidad de T")
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    fig.suptitle("(k) V2: tiempo del exacto.  K = 2^r + σ + α·N,  D = n·(B_c − a* + 1)", x=0.01, ha="left",
                 color=TEXTO)
    fig.tight_layout()
    fig.savefig(SALIDA / "k_v2_tiempos.png", dpi=150)
    plt.close(fig)

    with (CARPETA / "cocientes_v2.csv").open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(["serie", "r", "Bc", "alfa", "segundos_exacto", "segundos_mascaras", "K", "D",
                           "T_sobre_K_ns", "T_sobre_K_mas_D_ns", "mascaras_sobre_K_ns"])
        escritor.writerows(filas_csv)
    return resumen


def grafica_l() -> list[list]:
    """(l) Voraz ponderado (V1) y heurística con el desempate de la guía (V3): tiempo contra c·T."""
    medianas = leer_csv("medianas_ponderado.csv")
    mediciones = leer_csv("mediciones_ponderado.csv")
    paneles = (("voraz_ponderado", "N", "Voraz ponderado, r = %d" % VORAZ_R_FIJO, "N", "r + k(N + σ)",
                lambda f: int(f["r o m"]) == VORAZ_R_FIJO and int(f["n"]) in PONDERADO_N),
               ("voraz_ponderado", "r", "Voraz ponderado, N = %d" % VORAZ_N_FIJO, "r", "r + k(N + σ)",
                lambda f: int(f["n"]) == VORAZ_N_FIJO),
               ("heuristica_guia", "n", "Heurística con desempate de la guía, m = 2n", "n", "(k + 1)(n + m)",
                lambda f: True))
    fig, ejes = plt.subplots(1, 3, figsize=(15, 4.4))
    resumen = []
    filas_csv = []
    for ax, (algoritmo, variable, titulo, xlabel, nombre_t, filtro) in zip(ejes, paneles):
        filas = [f for f in medianas if f["algoritmo"] == algoritmo and filtro(f)]
        columna = "r o m" if variable == "r" else "n"
        filas.sort(key=lambda f: int(f[columna]))
        x = np.array([int(f[columna]) for f in filas], dtype=float)
        t = np.array([float(f["mediana_segundos"]) for f in filas])
        T = np.array([int(f["T"]) for f in filas], dtype=float)
        for valor, f in zip(x, filas):
            reps = [float(m["segundos"]) for m in mediciones if m["algoritmo"] == algoritmo
                    and m["n"] == f["n"] and m["r o m"] == f["r o m"]]
            ax.scatter(np.full(len(reps), valor), reps, s=10, color=AZUL, alpha=0.35, linewidths=0)
        lx = np.log10(x)
        pendiente, error, r2 = ajuste(lx, np.log10(t))
        b = np.polyfit(lx, np.log10(t), 1)[1]
        esperada = ajuste(lx, np.log10(T))[0]
        ax.scatter(x, t, color=AZUL, s=36, zorder=3, label="mediana medida")
        ax.plot(x, 10 ** (pendiente * lx + b), color=AZUL, linewidth=2,
                label=f"ajuste: pendiente {pendiente:.2f} ± {error:.2f}")
        ax.plot(x, np.mean(t / T) * T, color=GRIS, linewidth=1.5, linestyle="--",
                label=f"c · ({nombre_t}): {esperada:.2f}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        marcas_en_datos(ax, x)
        estilo(ax, titulo, f"{xlabel} (escala log)", "segundos (escala log)")
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        cocientes = t / T * 1e9
        resumen.append([titulo, f"{pendiente:.3f}", f"{error:.3f}", f"{r2:.4f}", f"{esperada:.3f}",
                        " ".join(f"{q:.1f}" for q in cocientes)])
        for f, q in zip(filas, cocientes):
            filas_csv.append([algoritmo, variable, int(f[columna]), f["mediana_segundos"], int(f["T"]), f"{q:.2f}"])
    fig.suptitle("(l) Voraz ponderado (V1) y heurística con el desempate de la guía (V3)", x=0.01, ha="left",
                 color=TEXTO)
    fig.tight_layout()
    fig.savefig(SALIDA / "l_ponderado.png", dpi=150)
    plt.close(fig)
    with (CARPETA / "cocientes_ponderado.csv").open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(["algoritmo", "variable", "valor", "mediana_segundos", "T", "cociente_ns"])
        escritor.writerows(filas_csv)
    return resumen


def main() -> None:
    SALIDA.mkdir(exist_ok=True)
    series = armar_series()
    grafica_a(series)
    grafica_b(series)
    cocientes = grafica_c(series)
    pendientes = grafica_d(series)
    semilog = grafica_e(series)
    peor = grafica_f()
    dag = series_dag()
    tiempos_dag = grafica_g(dag)
    cocientes_dag = grafica_h(dag)
    razones_dag = grafica_i()
    grafica_j()
    tiempos_v2 = grafica_k()
    ponderado = grafica_l()

    with (CARPETA / "cocientes_ruta.csv").open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(["serie", "variable", "valor", "mediana_segundos", "T_teorica", "cociente_ns"])
        for s in series.values():
            for x, t, teo, q in zip(s.x, s.mediana, s.teorica, s.cociente_ns):
                escritor.writerow([s.nombre, s.variable, int(x), f"{t:.6f}", int(teo), f"{q:.2f}"])

    print("(c) cociente en ns: serie, puntos, media, desviación, desviación/media, mínimo, máximo")
    for fila in cocientes:
        print("   ", fila)
    print("(d) log-log: serie, pendiente, error estándar, R², pendiente de T teórica")
    for fila in pendientes:
        print("   ", fila)
    print("(e) semilog: pendiente de log2 t, error, R², pendiente de log2(n·2^n), pendiente de log2(t/n), error")
    print("   ", semilog)
    print("(f) peor caso: algoritmo, T, pendiente medida, error estándar, R², pendiente de T, cocientes en ns")
    for fila in peor:
        print("   ", fila)
    print("(g) V3: serie, variable, pendiente medida, error estándar, R², pendiente de T")
    for fila in tiempos_dag:
        print("   ", fila)
    print("(h) V3: serie, T, cocientes en ns, media, desviación/media, máximo/mínimo")
    for fila in cocientes_dag:
        print("   ", fila)
    print("(i) V3: instancias por intervalo de la razón:", razones_dag)
    print("(k) V2: serie y medida")
    for fila in tiempos_v2:
        print("   ", fila)
    print("(l) ponderado: panel, pendiente medida, error estándar, R², pendiente de T, cocientes en ns")
    for fila in ponderado:
        print("   ", fila)
    print(f"Gráficas en {SALIDA.name}/ y cocientes en cocientes_ruta.csv, cocientes_peor_caso.csv, "
          f"cocientes_dag.csv, cocientes_v2.csv y cocientes_ponderado.csv")


if __name__ == "__main__":
    main()
