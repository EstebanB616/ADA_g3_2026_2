# Proyecto Ruta — código

Análisis y Diseño de Algoritmos, 2026-B, grupo 3 (Ruta): aceleración de etapas (P1), cobertura de auditorías
(P2 y V1), presupuesto conjunto (V2) y etapas en un DAG (V3). Integrantes: Juan Jose Gamboa y Juan Esteban Bustos.

La descripción del código, de los formatos de entrada y salida y de sus límites está en
[`MANUAL_TECNICO.md`](MANUAL_TECNICO.md). La teoría y las mediciones, en `informe/informe.pdf`. Los comentarios del
código y algunas celdas de este README citan «sección N» con la numeración del documento de trabajo anterior al
informe; el apartado 8 del manual la convierte a la del PDF.

## Estructura del repositorio

```text
codigo/        los .py: algoritmos, generadores, pruebas, mediciones, gráficas y ejecutar_caso.py
datos/         entrada_G3_mochila_20_nodos .json, dag_v3_base.json y muestras/ (casos de prueba del grupo 3)
evidencias/    resultado, tiempo y traza de cada caso de control (salida de ejecutar_caso.py todos)
csv_informe/   los CSV de tiempos y de experimentos que cita el informe
informe/       informe.tex, secciones/, figuras/ e informe.pdf
resultados/    lo que escribe ejecutar_todo.py (no se sube al repositorio)
README.md, MANUAL_TECNICO.md, requirements.txt
```

## Requisitos

- **Python 3.10 o posterior.** El mínimo sale de lo que usa el código (`int.bit_count` y las anotaciones
  `X | None`). Probado en 3.14.8 (todo) y en 3.13.7 (las pruebas y `verificar_cota.py`). No se probó en
  3.10, 3.11 ni 3.12.
- **numpy y matplotlib, solo para las gráficas** (`graficar_ruta.py`). Todo lo demás usa la biblioteca
  estándar.

```powershell
pip install -r requirements.txt
```

**Los comandos se corren desde la carpeta `codigo/`** (`cd codigo`). También funcionan desde otra carpeta si se
antepone la ruta (`python codigo/ejecutar_caso.py ...`).

## Casos de control (evidencia: resultado, tiempo y traza)

`ejecutar_caso.py` corre un caso y muestra el resultado, el tiempo (mediana de 5 corridas) y la traza. La
semilla es 2026; los algoritmos son deterministas, así que el resultado no depende de ella. Se corre desde
`codigo/`. Los archivos se buscan por nombre en `datos/` y en `datos/muestras/`. El JSON del proyecto lleva un
espacio antes de `.json`, por eso va entre comillas.

| Caso | Comando | Evidencia guardada |
| --- | --- | --- |
| JSON del proyecto, V1 (auditoría ponderada) | `python ejecutar_caso.py v1 "entrada_G3_mochila_20_nodos .json"` | `evidencias/json_v1.txt` (en la raíz del repositorio) |
| JSON del proyecto, V2 (presupuesto conjunto) | `python ejecutar_caso.py v2 "entrada_G3_mochila_20_nodos .json"` | `evidencias/json_v2.txt` |
| JSON del proyecto, V3 sobre su cadena | `python ejecutar_caso.py v3 "entrada_G3_mochila_20_nodos .json"` | `evidencias/json_v3_cadena.txt` |
| JSON del proyecto, V3 sobre el DAG base [D14] | `python ejecutar_caso.py v3 "entrada_G3_mochila_20_nodos .json" --dag-base` | `evidencias/json_v3_dag_base.txt` |
| Muestra `g3/variante_1` (V1) | `python ejecutar_caso.py v1 g3_variante_1.json` | `evidencias/muestra_v1.txt` |
| Muestra `g3/variante_2` (V2) | `python ejecutar_caso.py v2 g3_variante_2.json` | `evidencias/muestra_v2.txt` |
| Muestra `g3/variante_3` (V3) | `python ejecutar_caso.py v3 g3_variante_3.json` | `evidencias/muestra_v3.txt` |
| Los siete a la vez | `python ejecutar_caso.py todos` | los siete `.txt` (unos 4 s en total) |

Para un archivo nuevo (por ejemplo, los datos que entrega el curso) basta `python ejecutar_caso.py auto ARCHIVO.json`:
corre la variante que el archivo declara en `parametros.variante` (las tres si no la declara), muestra el
resultado y guarda el log de cada una en `logs/<archivo>_<variante>.txt` (carpeta que no se sube al repositorio).

Con `--sin-exacto`, V3 omite el exacto (con 20 etapas tarda unos 2 s). Los tres archivos de `datos/muestras/` son
los casos de prueba del grupo 3 (variantes 1 a 3; la 4, del grafo con ramas cruzadas, es solo para equipos de
tres). Traen la entrada pero no el resultado esperado: las cifras de la evidencia son las que calcula el código.
Los números de control de la guía de la segunda entrega (por ejemplo, 35 contra 28 con B = 4) dependen de datos
que el equipo no recibió y no se verificaron.

## Correr todo

```powershell
python ejecutar_todo.py
```

Corre, en este orden: las pruebas, `verificar_cota.py`, `verificar_cota_ponderada.py`, `comparar_v2.py`,
`medir_ruta.py` (que incluye la comparación de V3 y el modo `ponderado`) y `graficar_ruta.py`. Tarda unos
**5 min** (298 s) en la máquina de abajo. Todo queda en `resultados/`, en la raíz del repositorio. Si un paso falla, se detiene.

No incluye `ejecutar_caso.py`, `verificar_mitad.py`, `buscar_contraejemplo.py` ni `comprobar_desviaciones.py`,
que se corren aparte.

## Cada script

Los tiempos son aproximados, de la máquina de abajo.

| Comando | Qué hace | Semilla | Tiempo | Escribe |
| --- | --- | --- | --- | --- |
| `python -m unittest pruebas_ruta` | 88 pruebas | 2026; las de las secciones 23 y 29 usan también 1 y 3 | 8 s | nada |
| `python verificar_cota.py` | Cota H(Δ) de P2 (sección 21) | 2026 | < 1 s | nada |
| `python verificar_cota_ponderada.py` | Cota H(Δ) de V1 (sección 34) | S_j: 2026; costos: `cota-<distribución>-2026` | 1 min 45 s | `cota_ponderada.csv` |
| `python verificar_mitad.py` | Garantía de ½ en los dos modos del generador (22.6) | 2026 | 1 s | nada |
| `python comparar_v2.py` | Pérdida de V2 en el JSON y en sintéticas (31 y 32) | `v2-<qué se sortea>-2026` | 2 s | `barrido_v2_json.csv`, `sinteticas_v2.csv` |
| `python comparar_dag.py` | Razón heurística/óptimo de V3 (29.5) | 2026 | 4 s | `razones_dag.csv` |
| `python comparar_guia.py` | Las dos heurísticas de V3 (entregada y desempate de la guía) y el exacto en 3000 DAG al azar | 2026 | 1 s | nada |
| `python buscar_contraejemplo.py` | DAG donde la heurística falla (29.4) | no usa: recorre todo el espacio | 4 s | nada |
| `python medir_ruta.py` | Todas las mediciones de tiempo | `<algoritmo>-<n>-<parámetro>`; V2: `v2_...-<tamaño>-<parámetro>` | 2 min 55 s | los 10 CSV de tiempos y `razones_dag.csv` |
| `python medir_ruta.py peor` | Solo el peor caso del voraz | no usa: la familia es fija | 1 s | `mediciones_peor_caso.csv`, `medianas_peor_caso.csv` |
| `python medir_ruta.py dag` | Solo V3, con la comparación | como arriba | 1 min 35 s | `mediciones_dag.csv`, `medianas_dag.csv`, `razones_dag.csv` |
| `python medir_ruta.py v2` | Solo V2 | como arriba | 13 s | `mediciones_v2.csv`, `medianas_v2.csv` |
| `python medir_ruta.py ponderado` | Solo el voraz ponderado de V1 (11 tamaños) y la heurística de V3 con el desempate de la guía (6 tamaños) | como arriba; `ponderado_costos-<N>-<r>` para los costos | 30 s | `mediciones_ponderado.csv`, `medianas_ponderado.csv` |
| `python ejecutar_caso.py todos` | Los siete casos de control con resultado, tiempo y traza | 2026 (sin azar en los algoritmos) | 4 s | `evidencias/*.txt` |
| `python comprobar_desviaciones.py` | Desviaciones de 25.4; lee `medianas_ruta.csv` | las de `medir_ruta.py` | 11 s | nada |
| `python graficar_ruta.py` | Gráficas y cocientes; lee los CSV anteriores | no usa | 5 s | `graficas/*.png` y 5 CSV de cocientes |
| `python generadores_ruta.py` | Reescribe las aristas del DAG base [D14] | 2026 | < 1 s | `datos/dag_v3_base.json` |

**Cuidado:** un script suelto escribe en `csv_informe/`. Los CSV de tiempos y las gráficas que
están ahí son los que cita el documento, y `python medir_ruta.py` los sobrescribe con tiempos nuevos.
`ejecutar_todo.py` no los toca.

Para redirigir la salida de un script a un archivo en Windows, define antes la codificación:

```powershell
$env:PYTHONUTF8 = "1"
```

## Archivos

Los `.py` están en `codigo/`; los CSV que cita el informe, en `csv_informe/`.

| Archivo | Contenido |
| --- | --- |
| `MANUAL_TECNICO.md` | Manual técnico: algoritmos, estructura del código, formatos, ejecución y limitaciones |
| `algoritmos_ruta.py` | Algoritmos exactos, voraces y heurísticas de P1, P2, V1, V2 y V3 (`v3_exacto` y `v3_heuristica` son `exacto_dag` y `heuristica_dag`; `heuristica_dag_guia` es la heurística con el desempate de la guía) |
| `ejecutar_caso.py` | Corre un caso de control y escribe resultado, tiempo y traza |
| `datos/muestras/` | Los casos de prueba del grupo 3 (variantes 1 a 3), sin resultados esperados |
| `evidencias/` | Salida de `python ejecutar_caso.py todos` |
| `generadores_ruta.py` | Instancias sintéticas, costos de auditoría, correlación [D15], DAG, familias adversarias y lectura del JSON |
| `pruebas_ruta.py` | Las 88 pruebas, incluidas las comprobaciones que reproducen cifras del documento |
| `ejecutar_todo.py` | Corre todo y deja los resultados en `resultados/` |
| `rutas.py` | Carpeta de salida (variable de entorno `RUTA_RESULTADOS`) |
| `verificar_cota.py` | Verificación empírica de la cota de P2 |
| `verificar_cota_ponderada.py` | Verificación empírica de la cota de V1 |
| `verificar_mitad.py` | Verificación de la garantía de ½ de la heurística de P1 |
| `comparar_v2.py` | Experimento de pérdida de V2 |
| `comparar_dag.py` | Experimento de calidad de V3 |
| `comparar_guia.py` | Comparación de las dos heurísticas de V3 |
| `buscar_contraejemplo.py` | Búsqueda exhaustiva del contraejemplo de V3 |
| `medir_ruta.py` | Mediciones de tiempo |
| `comprobar_desviaciones.py` | Comprobación de las dos desviaciones de las mediciones |
| `graficar_ruta.py` | Gráficas y cocientes |
| `datos/entrada_G3_mochila_20_nodos .json` | Instancia del proyecto (el nombre lleva un espacio antes de `.json`) |
| `datos/dag_v3_base.json` | Aristas del DAG base de V3 |
| `requirements.txt` | numpy y matplotlib, para las gráficas |

Para las pruebas deben estar los dos JSON de `datos/`, `datos/muestras/` y `csv_informe/medianas_v2.csv`.

## Salidas de `ejecutar_todo.py` (en `resultados/`)

| Archivo | Contenido |
| --- | --- |
| `resumen.txt` | Resultado y tiempo de cada paso |
| `pruebas.txt`, `verificar_cota.txt`, `verificar_cota_ponderada.txt`, `comparar_v2.txt`, `medir_ruta.txt`, `graficar_ruta.txt` | Salida completa de cada paso |
| `cota_ponderada.csv` | Una fila por instancia de la cota de V1 |
| `barrido_v2_json.csv` | Pérdida de V2 en el JSON para cada B_c |
| `sinteticas_v2.csv` | Pérdida de V2 en instancias sintéticas |
| `razones_dag.csv` | Razón heurística/óptimo de V3 por instancia |
| `mediciones_ruta.csv`, `medianas_ruta.csv` | Tiempos de P1 y P2: cada repetición y la mediana |
| `mediciones_peor_caso.csv`, `medianas_peor_caso.csv` | Tiempos del peor caso del voraz |
| `mediciones_dag.csv`, `medianas_dag.csv` | Tiempos de V3 |
| `mediciones_v2.csv`, `medianas_v2.csv` | Tiempos del exacto de V2 |
| `mediciones_ponderado.csv`, `medianas_ponderado.csv` | Tiempos del voraz ponderado (V1) y de la heurística con el desempate de la guía (V3) |
| `cocientes_ruta.csv`, `cocientes_peor_caso.csv`, `cocientes_dag.csv`, `cocientes_v2.csv`, `cocientes_ponderado.csv` | Tiempo medido entre la T teórica |
| `graficas/a_tiempo_vs_n.png` | Tiempo frente a n |
| `graficas/b_dp_tiempo_vs_B.png` | DP: tiempo frente a B |
| `graficas/c_cociente.png` | Cociente tiempo/T teórica |
| `graficas/d_loglog.png` | Escala log-log |
| `graficas/e_semilog_fuerza_bruta.png` | Fuerza bruta en escala semilogarítmica |
| `graficas/f_peor_caso_voraz.png` | Peor caso del voraz |
| `graficas/g_dag.png`, `graficas/h_dag_cocientes.png`, `graficas/i_dag_razones.png` | V3: tiempos, cocientes y razones |
| `graficas/j_v2_perdida.png`, `graficas/k_v2_tiempos.png` | V2: pérdida y tiempos |
| `graficas/l_ponderado.png` | V1 ponderado y heurística con el desempate de la guía: tiempos |

Los CSV que no son de tiempos salen iguales en cada corrida. Los de tiempos, los cocientes y las gráficas
de tiempos cambian.

## Máquina donde se midió

| | |
| --- | --- |
| Procesador | Intel Core i5-13420H (13.ª generación), 8 núcleos y 12 hilos |
| Memoria | 24 GB (23,6 GB utilizables) |
| Sistema | Windows 11 Home Single Language, 10.0.26300 |
| Python | 3.14.8 |
| numpy y matplotlib | 2.5.5 y 3.11.2 |
| Energía | conectado a la corriente, plan «Equilibrado» |

Los algoritmos corren en un solo hilo. En la corrida del 4 de diciembre de 2026, las medianas mayores que
1 ms quedaron entre 0,82 y 1,11 veces las que están guardadas en `csv_informe/`.
