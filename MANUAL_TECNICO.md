# Manual técnico — Proyecto Ruta

Análisis y Diseño de Algoritmos, Universidad de Caldas, 2026-B. Grupo 3 (Ruta), dos integrantes: Juan Jose
Gamboa y Juan Esteban Bustos. Este manual describe el código del repositorio. La teoría (formalización,
NP-dureza, deducción de T(n), garantías y mediciones) está en `informe/informe.pdf`; aquí se cita la sección
del informe donde se demuestra cada cosa (numeración del PDF). Los comentarios del código y algunos textos
citan «sección N» con la numeración del documento de trabajo previo: la tabla del apartado 8 las convierte. Los comandos de cada caso de control están en `README.md`.

## 1. Qué resuelve el código

Un flujo de n etapas (cada una con duración t_i, costo de aceleración c_i y reducción d_i) y un conjunto de
N candidatos de auditoría (cada uno con costo a_j y las categorías de riesgo que cubre, de un total de r).

| Pieza | Problema | Algoritmos del código |
| --- | --- | --- |
| P1 | Acelerar etapas de una cadena con presupuesto B, minimizando la duración (mochila 0/1) | `dp_cadena`, `recuperar_etapas`, `fuerza_bruta_cadena`, `voraz_por_razon`, `razon_cadena` |
| P2 | Cubrir las r categorías con el menor número de auditorías | `voraz_cobertura`, `voraz_cobertura_conteos`, `fuerza_bruta_cobertura` |
| V1 | Igual que P2, pero cada candidato tiene un costo a_j: minimizar el costo total | `voraz_cobertura_ponderada`, `cobertura_min_costo`, `recuperar_cobertura`, `fuerza_bruta_cobertura_ponderada` |
| V2 | Un solo presupuesto B_c para auditar y acelerar | `v2_exacto`, `v2_heuristica` (con `con_dp=True` es la variante H1) |
| V3 | Etapas en un DAG («paralelo sin cruce» y, en general, cualquier DAG): la duración es la ruta más larga | `ruta_mas_larga`, `etapas_criticas`, `exacto_dag`, `heuristica_dag`, `heuristica_dag_guia`, `ruta_critica_lexicografica` |

La entrega final cubre las tres variantes del grupo 3: V1, V2 y V3 (la variante de 3 integrantes, el grafo
con ramas cruzadas, no corresponde a un equipo de dos). La primera entrega (P1 y P2) no se había realizado y
queda incluida en el mismo repositorio.

## 2. Requisitos e instalación

- Python 3.10 o posterior (usa `int.bit_count` y anotaciones `X | None`). Probado en 3.14.8; las pruebas y
  `verificar_cota.py` también en 3.13.7.
- numpy y matplotlib **solo** para `graficar_ruta.py`. Todo lo demás usa la biblioteca estándar.

```powershell
pip install -r requirements.txt
```

**Los comandos se corren desde la carpeta `codigo/`** (`cd codigo`); también funcionan desde otra carpeta con la
ruta delante (`python codigo/ejecutar_caso.py ...`). Para redirigir la salida de un script a un archivo en
Windows, define antes `$env:PYTHONUTF8 = "1"`.

## 3. Estructura del repositorio y del código

```text
codigo/        los .py
datos/         entrada_G3_mochila_20_nodos .json, dag_v3_base.json y muestras/ (g3_variante_1 a 3)
evidencias/    salida de ejecutar_caso.py todos (resultado, tiempo y traza de cada caso)
csv_informe/   CSV de tiempos y de experimentos que cita el informe
informe/       informe.tex, secciones/, figuras/, informe.pdf
resultados/    salida de ejecutar_todo.py (no se sube)
```

Todos los módulos de la tabla siguiente están en `codigo/`. `rutas.py` define las carpetas (`DATOS`,
`CSV_INFORME`) y la carpeta de salida de los CSV, que `RUTA_RESULTADOS` puede cambiar.

| Módulo | Responsabilidad |
| --- | --- |
| `algoritmos_ruta.py` | Todos los algoritmos de la tabla anterior. Etapas, candidatos y categorías se numeran desde 1; las listas de Python empiezan en 0, así que la etapa i usa `c[i - 1]` |
| `generadores_ruta.py` | Instancias sintéticas con semilla (cadena, cobertura, DAG por capas), costos de auditoría, familias adversarias, lectura del JSON del proyecto (`instancia_v2_json`, `dag_base_v3`) |
| `ejecutar_caso.py` | **Evidencia de cada caso de control**: lee un JSON, corre V1, V2 o V3, y escribe resultado, tiempo y traza. `python ejecutar_caso.py todos` guarda `evidencias/*.txt` |
| `medir_ruta.py` | Mediciones de tiempo (modos: ninguno, `peor`, `dag`, `v2`, `ponderado`), con semilla fija por tamaño |
| `graficar_ruta.py` | Gráficas (a)–(l) y CSV de cocientes tiempo medido / T teórica |
| `pruebas_ruta.py` | 88 pruebas (`unittest`) |
| `ejecutar_todo.py` | Corre pruebas, verificaciones, experimentos, mediciones y gráficas; deja todo en `resultados/` |
| `verificar_cota.py`, `verificar_cota_ponderada.py`, `verificar_mitad.py` | Verificación empírica de las cotas H(Δ) (P2 y V1) y de la garantía de ½ (P1) |
| `comparar_v2.py`, `comparar_dag.py`, `comparar_guia.py`, `buscar_contraejemplo.py`, `comprobar_desviaciones.py` | Experimentos de V2 y V3 (`comparar_guia.py` compara las dos heurísticas de V3) |
| `rutas.py` | Carpeta de salida de los CSV y PNG (variable de entorno `RUTA_RESULTADOS`) |

Flujo típico: `generadores_ruta.py` o un JSON producen la instancia → `algoritmos_ruta.py` la resuelve →
`ejecutar_caso.py` imprime la evidencia, o `medir_ruta.py` la cronometra → `graficar_ruta.py` compara con T(n).

## 4. Algoritmos: qué hacen, T(n) y garantía

Notación: N candidatos, r categorías, σ = Σ|S_j|, k = tamaño de la solución, F = subconjuntos factibles,
m = aristas, α = máscaras alcanzables. «§» es la sección del informe (numeración del PDF).

### P1 — cadena (§5.2, §5.3, §6.5)

- `dp_cadena(c, d, B)`: tabla DP[i][b] = mayor reducción con las etapas 1..i y presupuesto b. Θ(n·B), memoria
  Θ(n·B). Es pseudo-polinomial: B se escribe con log B bits (§5.2.7). `recuperar_etapas` reconstruye las etapas en Θ(n).
- `fuerza_bruta_cadena`: prueba los 2^n subconjuntos. Θ(n·2^n).
- `razon_cadena`: lo mejor entre el voraz por d_i/c_i y la mejor etapa sola. Garantiza **al menos la mitad** de
  la reducción óptima (§22).

### P2 — cobertura sin costos (§6.1, §6.3, §6.4, §5.4)

- `voraz_cobertura`: elige el candidato que cubre más categorías nuevas. Θ(r + k·(N + σ)). Garantía
  H(Δ) con Δ = max|S_j| (§6.3); la familia adversaria alcanza k/2 (§6.4).
- `voraz_cobertura_conteos`: misma elección con conteos incrementales. Θ(r + σ + k·N).
- `fuerza_bruta_cobertura`: prueba grupos por tamaño creciente; O(N·r + N^k) si el óptimo tiene tamaño k y
  Θ(N·2^N) en el peor caso (§5.4).

### V1 — cobertura ponderada (§6.6, §5.5, §7.5)

- `voraz_cobertura_ponderada(S, a, r, traza=None)`: en cada paso elige el candidato de menor a_j / g_j, con g_j
  las categorías nuevas que aporta. Compara con productos (sin flotantes); en un empate, el menor índice
  [D11]. Devuelve `None` si alguna categoría no la cubre nadie. **Garantía: a(C) ≤ H(Δ)·a\*** (§6.6).
  Tiempo Θ(r + k·(N + σ)). Si se pasa una lista en `traza`, agrega por elección
  `(j, g_j, a_j, categorías nuevas)`: el resultado y el tiempo asintótico no cambian.
- `cobertura_min_costo(S, a, r)`: DP sobre máscaras de categorías. f[X] = menor costo cuya unión es X, así que
  a\* = f[-1]. Θ(2^r + σ + α·N), memoria Θ(2^r). `recuperar_cobertura(padre)` devuelve una cobertura óptima (§5.5).

### V2 — presupuesto conjunto (§5.6, §6.7, §6.8, §7.7, §7.8)

- `v2_exacto(c, d, S, a, r, Bc)`: gasta a\* en la cobertura de costo mínimo y resuelve la mochila de P1 con
  B_c − a\*. Devuelve `None` si a\* > B_c (infactible). Θ(2^r + σ + α·N + n·(B_c − a\* + 1)). Es exacto por la
  separación demostrada en §5.6.1.
- `v2_heuristica`: cobertura del voraz y después `razon_cadena` (o la DP con `con_dp=True`, variante H1).
  Devuelve `None` si el voraz gasta más que B_c, aunque exista solución.
- **Reducción que se pierde si la cobertura la hace el voraz**: con la última fila F de `dp_cadena(c, d, Bc)`,
  `F[Bc − a*] − F[Bc − a(C_voraz)]`. Lo calcula `ejecutar_caso.py v2`.

### V3 — DAG (§5.7, §5.8, §5.9, §6.9, §7.6)

- `ruta_mas_larga(t, d, E, enA)`: duración L(A) con un orden topológico (Kahn). **O(n + m)**. Lanza
  `ValueError` si el grafo tiene un ciclo.
- `etapas_criticas`: etapas con holgura 0, O(n + m).
- `exacto_dag`: prueba los 2^n subconjuntos de costo ≤ B y llama a `ruta_mas_larga` en cada uno.
  Θ(n·2^n + F·(n + m)). Sobre una cadena coincide con la mochila: duración = Σt − DP[n][B].
- `heuristica_dag` (la entregada): en cada paso acelera, entre las etapas críticas (la **unión** de todas las
  rutas críticas) que no están aceleradas y caben, la de mayor d_i/c_i (c_i = 0 primero; empates al menor
  índice). Θ((k + 1)·(n + m)). **Sin garantía constante**: §6.9 muestra un contraejemplo.
- `heuristica_dag_guia`: la heurística con el desempate de la guía de la segunda entrega: mayor razón d_i/c_i;
  si empatan, mayor d_i y luego menor índice; si hay varias rutas críticas, **la lexicográficamente menor** y
  los candidatos son solo las etapas de esa ruta. Θ((k + 1)·(n + m)). `ruta_critica_lexicografica` arma esa
  ruta en Θ(n + m). Es una función aparte: `heuristica_dag` no se modificó. Las dos pueden dar resultados
  distintos: `python comparar_guia.py` (3000 DAG al azar de 4 a 7 etapas, semilla 2026) da 277 resultados
  distintos, 20 instancias donde la de la guía obtiene menor duración y 3 donde gana la entregada; alcanzan el
  óptimo en 2861 y 2845 instancias. Ninguna domina a la otra y no se afirma que una sea mejor.

Definición usada de ruta crítica en la guía: ruta de una etapa sin predecesoras a una sin sucesoras cuya
duración es L(A). El orden lexicográfico compara las secuencias de índices de etapa.

## 5. Formatos de entrada y salida

### JSON del proyecto (y de los casos de prueba)

```json
{
  "parametros": {"numero_etapas": 20, "presupuesto_aceleracion_B": 72,
                 "presupuesto_conjunto_aceleracion_y_auditoria": 100, "numero_categorias_riesgo": 12},
  "flujo": [{"origen": "E01", "destino": "E02"}, ...],
  "categorias_riesgo": [{"id": "R01", "categoria": "sesgo", "importancia": 4}, ...],
  "etapas": [{"id": "E01", "duracion_normal": 18, "costo_aceleracion": 7,
              "reduccion_tiempo_si_acelera": 5,
              "variaciones_auditoria": [{"id": "parcial", "costo": 3, "riesgos_cubiertos": ["R01", "R02"]},
                                        {"id": "completa", "costo": 6, "riesgos_cubiertos": ["R01", "R02", "R03", "R10"]}]}, ...]
}
```

- Cada **variación de auditoría** de cada etapa es un candidato (35 en el JSON del proyecto: 20 completas y
  15 parciales). En los casos de prueba hay una sola, la completa, y repite `costo_auditoria` y
  `riesgos_cubiertos_auditoria_completa`: no es otra interacción.
- Las categorías son `R<k>` (con o sin cero a la izquierda); el código usa el entero k, de 1 a r.
- `flujo` son las aristas origen → destino. El JSON del proyecto trae una cadena; el DAG base de V3 [D14] está en
  `datos/dag_v3_base.json` (opción `--dag-base`).
- `ejecutar_caso.cargar` no valida el archivo: supone ids únicos, enteros y 0 ≤ d_i ≤ t_i. Un ciclo en `flujo`
  lanza `ValueError`; un id que no existe, `KeyError`.

### Representación interna (parámetros de `algoritmos_ruta.py`)

| Dato | Tipo | Convención |
| --- | --- | --- |
| `t`, `c`, `d`, `a` | `list[int]` | índice i − 1 para la etapa (o candidato) i |
| `S` | `list[set[int]]` | `S[j - 1]` = categorías (de 1 a r) del candidato j |
| `E` | `list[tuple[int, int]]` | (u, v): v empieza cuando termina u |
| `enA` | `list[bool]` | índice i (con `enA[0]` sin uso): la etapa i está acelerada |
| Soluciones | `list[int]` | etapas o candidatos numerados desde 1, ordenados |

### Salida

- `ejecutar_caso.py`: texto con el caso, la entrada, el resultado de cada algoritmo, la traza y el tiempo.
  Se guarda en `evidencias/<caso>.txt`.
- `medir_ruta.py`: CSV `mediciones_*.csv` (una fila por repetición) y `medianas_*.csv` (una por tamaño).
- `graficar_ruta.py`: `graficas/*.png` y `cocientes_*.csv`.

Traza del voraz ponderado, una línea por elección: candidato, g_j, a_j, a_j/g_j y categorías nuevas. Traza de
las heurísticas de V3, una línea por paso: L, etapas críticas (o ruta crítica lexicográfica), etapa elegida
(— si ya no cabe ninguna) y presupuesto restante.

## 6. Cómo ejecutar

1. Pruebas: `python -m unittest pruebas_ruta` (88 pruebas, unos 8 s).
2. Un caso: `python ejecutar_caso.py v1|v2|v3 ARCHIVO.json [--dag-base] [--sin-exacto]`. El archivo se busca por
   nombre en `datos/` y en `datos/muestras/` (el JSON del proyecto lleva un espacio antes de `.json`: va entre
   comillas).
3. Los siete casos de control a la vez: `python ejecutar_caso.py todos` (unos 4 s; escribe `evidencias/` en la raíz del repositorio).
4. Un archivo nuevo, con la variante que él mismo declara en `parametros.variante` (o las tres si no la declara):
   `python ejecutar_caso.py auto ARCHIVO.json`. Muestra el resultado y guarda un log por variante en `logs/`
   (carpeta que no se sube al repositorio). Si falta un campo que una variante necesita, el log lo dice.
4. Mediciones: `python medir_ruta.py` (todo) o por modo: `peor`, `dag`, `v2`, `ponderado`.
5. Gráficas: `python graficar_ruta.py` (lee los CSV de tiempos).
6. Todo junto, sin tocar los archivos que cita el informe: `python ejecutar_todo.py` (deja `resultados/` en la raíz).

La semilla es 2026 (`SEMILLA` en `ejecutar_caso.py`). Los algoritmos de la entrega son deterministas, así que
el resultado de un caso no depende de ella: la semilla gobierna solo lo que se genera (el DAG base, las
instancias de las mediciones). Los tiempos sí cambian de una corrida a otra.

## 7. Limitaciones

- **Tamaños.** El exacto de V3 prueba 2^n subconjuntos: con 20 etapas tarda unos 2 s y con 22, unos 8 s; no es
  práctico mucho más allá. La DP sobre máscaras (V1 y V2) usa memoria Θ(2^r): sirve con r pequeño (12 en el
  JSON). `fuerza_bruta_cadena` es Θ(n·2^n).
- **Pseudo-polinomial.** La DP de P1 y la fase de mochila de V2 dependen del valor de B, no de su tamaño en bits.
- **Sin garantía en V3.** Las dos heurísticas de V3 pueden quedar lejos del óptimo; no hay cota constante
  (§6.9). El desempate de la guía cambia qué etapa se elige, no esa propiedad.
- **V2 heurística.** Devuelve `None` si el voraz gasta más que B_c aunque exista solución.
- **Datos de prueba.** Los casos de la carpeta `datos/muestras/` traen sus entradas pero **no sus resultados
  esperados**. Los valores que muestra la evidencia (por ejemplo, voraz de costo 14 contra a\* = 13 en
  `g3_variante_1`) son los que calcula el código y las pruebas los fijan como regresión; no se comparan con
  ninguna cifra oficial.
- **Casos de control numéricos de la guía** (por ejemplo, «35 frente a 28» con B = 4): dependen de los datos del
  documento principal de la segunda entrega, que el equipo no recibió. No se verificaron.
- **Medición.** Un solo equipo (§ «Máquina donde se midió» del README), un solo hilo, Python 3.14.8, cinco
  repeticiones por tamaño. Los tiempos menores de 1 ms (voraz ponderado con r pequeño) son ruidosos.
- **Validación de entrada.** El lector de JSON no valida; `ruta_mas_larga` solo detecta ciclos.
- **Plataforma.** Probado en Windows 11; las rutas usan `pathlib`, pero no se probó en otro sistema.

## 8. Correspondencia entre las «secciones» citadas en el código y el informe

Los comentarios de `algoritmos_ruta.py` y de otros módulos, y algunos textos de `README.md`, dicen «sección N»
con la numeración del documento de trabajo anterior al informe. En el informe PDF esas partes son:

| Cita en el código | Tema | Sección del informe |
| --- | --- | --- |
| 16 | P1: programación dinámica | 5.2 |
| 17 | P1 y P2: fuerza bruta | 5.3 y 5.4 |
| 19 | P2: voraz, T(N, r) y conteos | 6.1 |
| 20 | P2: cota H(Δ) | 6.3 |
| 21 | Verificación de cotas H(Δ) | 7.5 |
| 22 | P1: heurística por razón | 6.5 |
| 23, 24, 25 | Generadores, medición y tiempos de P1 y P2 | 7.1 y 7.3 |
| 24.5 | Peor caso del voraz | 7.4 |
| 26 | V1: voraz ponderado y cota | 6.6 |
| 27.1–27.3 | V2: formalización y separación | 2.5 y 5.6 |
| 27.4 | V2 y V1: DP sobre máscaras | 5.5 y 5.6.2 |
| 27.5 | V2: heurística y H1 | 6.7 |
| 28 | V3: ruta más larga y críticas | 5.7 y 5.8 |
| 29.2 | V3: enumeración de subconjuntos | 5.9 |
| 29.3 y 29.4 | V3: heurística y contraejemplo | 6.9 |
| 29.5 | V3: tiempos y calidad | 7.6 |
| 30 | V2: pérdida teórica | 6.8 |
| 31 y 32 | V2: pérdida en el JSON y sintéticas | 7.7 |
| 33 | V2: tiempo del exacto | 7.8 |
| 34 | V1: verificación de la cota ponderada | 7.5 |

Fuente de la tabla: `informe/indice_y_verificar.md` (apartado 1) y `informe/cambios.md`.
