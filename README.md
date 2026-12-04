# Pronóstico de demanda de ECOBICI (CDMX) con MLOps

[![CI](https://github.com/Mgb64/prediccion-demanda-ecobicis-cdmx/actions/workflows/ci.yml/badge.svg)](https://github.com/Mgb64/prediccion-demanda-ecobicis-cdmx/actions/workflows/ci.yml)

Pronóstico de **retiros por estación y hora para el día siguiente**, operado como en producción:
un reloj simulado avanza día a día; cada día se evalúa la predicción anterior, se mide drift,
se decide si reentrenar y se promueve un modelo nuevo solo si mejora.

- **Datos**: viajes mensuales de ECOBICI (70.4 M de viajes, 2022-09 a 2026-10) y clima horario de
  Open-Meteo.
- **Warehouse**: Parquet (capas raw → silver → gold), consultado con DuckDB.
- **Modelo**: LightGBM (objetivo Poisson) con rezagos semanales, totales diarios, calendario,
  festivos y clima.
- **MLOps**: MLflow (experimentos + registro con alias `champion`), reentrenamiento por
  calendario/degradación/drift, API de inferencia, Docker Compose.

> Decisión de alcance: se asume que el warehouse en Parquet "ya existe" y se simula el paso del
> tiempo encima. No se montó Postgres/Debezium/Kafka (CDC real): es ingeniería de datos y no
> aporta a lo que se evalúa (reproducibilidad, reentrenamiento, monitoreo y despliegue).

## Arquitectura

```
data/raw/*.csv ──► core.warehouse ──► silver/viajes (limpio, por periodo)
 (core.dataset)                       quarantine/   (filas rechazadas + motivo)
 Open-Meteo ─► core.weather           gold/demanda_hora.parquet (estacion, hora, retiros)
                                              │
                    core.simulation  (1 tick = 1 día; nunca lee hora >= D+1)
   ┌────────────────────────────────────────────────────────────────────────────┐
   │ 1. evalúa la predicción hecha para D contra la demanda real  (metrics)     │
   │ 2. drift de datos: PSI última semana vs muestra de entrenamiento (monitoring)│
   │ 3. ¿reentrenar? calendario (30 d) | degradación | drift                    │
   │ 4. retador vs campeón en la MISMA validación → promueve si mejora ≥ 1 %    │
   │ 5. predice D+1 con el campeón (predict)                                    │
   └──────────────────────────────┬─────────────────────────────────────────────┘
                                  ▼
          MLflow: runs, métricas, versiones; alias `champion`  ──►  core.serving (API)
```

## Cómo reproducirlo

Requisitos: Docker, o Python 3.12 + [uv](https://docs.astral.sh/uv/).

### Con Docker (recomendado)

```bash
docker compose build
make docker-pipeline            # descarga → clima → warehouse → simulación → reporte (~4.4 GB de descarga)
docker compose up -d mlflow api # MLflow en :5001, API en :8000
docker compose --profile dashboard up -d dashboard  # tablero en :8765
```

- MLflow UI: <http://localhost:5001> · API (Swagger): <http://localhost:8000/docs>
- Los datos se montan desde `./data` (no van en la imagen). El estado de la simulación en Docker
  vive en `data/simulation_docker/`; si borras el volumen de MLflow, reinicia con `--reiniciar`.
- Si ya tienes `data/raw` y el warehouse, basta `docker compose run --rm app python -m core.simulation`.

### Sin Docker

```bash
uv sync
make data        # CSV mensuales -> data/raw + data/raw/_reporte_descarga.csv
make weather     # clima horario -> data/external/clima_cdmx_hora.parquet
make warehouse   # silver + gold -> data/warehouse/
make simulate    # simulación (INICIO=2025-11-01 FIN=2026-10-31 por defecto)
make report      # figuras + reports/resumen_simulacion.md
make serve       # API en http://localhost:8000
make test
```

Ejemplo de consulta a la API (demanda esperada de las 3 estaciones más activas el 31/10/2026):

```bash
curl -X POST localhost:8000/predecir -H 'content-type: application/json' \
     -d '{"fecha": "2026-10-31", "top": 3}'
```

## Tablero interactivo: ver al modelo en acción

```bash
make dashboard      # genera dashboard/data/ y abre http://localhost:8765
```

Mapa oscuro de la CDMX con las 677 estaciones ECOBICI. Un reproductor recorre la simulación
hora por hora (1 h/s hasta 4 días/s) y se puede saltar a cualquier instante con la línea de tiempo.

- **Mapa**: demanda *predicha*, *real* o el *error* (rosa = el modelo sobreestima, azul = subestima).
  Al pasar el cursor se ve la estación; al hacer clic, su día completo real vs modelo.
- **Panel del modelo**: versión en producción (cambia sola al promoverse un reentreno), error del día
  frente al baseline, y PSI de drift contra el umbral de alerta.
- **Momentos clave** (menú izquierdo y marcadores en la línea de tiempo): reentrenos promovidos y
  rechazados, episodios de drift y los días más difíciles (Navidad, Año Nuevo, Viernes Santo…).
  Al llegar a uno aparece un aviso con la decisión y sus números.
- La franja de colores bajo la línea de tiempo marca qué versión del modelo estuvo en servicio.

Atajos: espacio = play/pausa, ← → = ±1 hora, Shift+← → = ±1 día.
Las ubicaciones salen del feed GBFS oficial de ECOBICI (`core/stations.py`): es una foto actual,
así que 5 de las 682 estaciones de los datos (≈0 % de la demanda) no se dibujan. El mapa base
(CARTO / OpenStreetMap) requiere conexión a internet.

![Tablero](reports/figures/dashboard_error.png)

## Artículo y evidencias

- **Artículo en Medium:** <ENLACE-AL-ARTICULO> (borrador completo en `docs/articulo/articulo_medium.md`).
- **Evidencias** de cada etapa de MLOps, del modelo desplegado y de la prueba de reproducibilidad
  desde cero: [`docs/evidencias.md`](docs/evidencias.md).
- **CI:** `.github/workflows/ci.yml` corre lint, pruebas y el build de la imagen en cada push.

## Etapas de MLOps y dónde está la evidencia

| Etapa | Qué se hizo | Evidencia |
|---|---|---|
| Datos | Descarga idempotente con verificación (sha256, encabezados, duplicados) | `core/dataset.py`, `data/raw/_reporte_descarga.csv` |
| Calidad | Limpieza explícita; lo inválido va a cuarentena con motivo, no se corrige en silencio | `core/warehouse.py`, `data/warehouse/reportes/silver_build.csv` |
| Features | Solo información previa al día objetivo; prueba automática anti-fuga | `core/features.py`, `tests/test_data.py::test_features_no_usan_el_futuro` |
| Entrenamiento y evaluación | LightGBM; validación en los 7 días más recientes; 2 baselines | `core/modeling/train.py`, `metrics.py` |
| Experimentos y registro | Cada entrenamiento es un run; versiones del modelo con alias `champion` | `core/modeling/registry.py`, MLflow UI |
| Reentrenamiento automático | Calendario, degradación (habilidad vs baseline) y drift (PSI) | `core/simulation.py` |
| Promoción controlada | Retador vs campeón en la misma validación; promueve si mejora ≥ 1 % | `reports/resumen_simulacion.md` (tabla de decisiones) |
| Monitoreo | WAPE diario vs baselines, PSI de variables | `data/simulation/metricas_diarias.csv`, `reports/figures/` |
| Despliegue | API FastAPI que sirve el alias `champion` y se recarga al cambiar | `core/serving.py`, `compose.yaml` |
| Reproducibilidad | `uv.lock`, Dockerfile, Compose, semillas fijas | `Dockerfile`, `compose.yaml`, `uv.lock` |

## Métricas

Métrica principal: **WAPE** = Σ|y − ŷ| / Σy por estación-hora. No explota con demanda 0 (a
diferencia de MAPE), se lee como "% de la demanda mal pronosticada" y se agrega entre días.
Complementarias: MAE, RMSE, sesgo, desviancia de Poisson, WAPE de la ciudad por hora, de horas
pico (7–9 y 17–20 h) y de las 50 estaciones más grandes, y cobertura de demanda. Los baselines son
la **media de las 4 semanas previas a la misma hora** y la **semana anterior**.

### Resultados de la simulación (2025-11-02 a 2026-10-31, 364 días)

| Métrica (promedio diario) | Modelo | Baseline media 4 sem | Baseline semana ant. |
|---|---|---|---|
| WAPE estación-hora | **0.484** | 0.536 | 0.633 |
| WAPE ciudad por hora | 0.134 | | |
| WAPE horas pico | 0.492 | | |
| Sesgo | +1.2 % | | |

El modelo mejora 9.6 % al mejor baseline y 23.4 % al de la semana anterior, y le gana al
baseline de 4 semanas en 347 de 364 días. Tras el entrenamiento inicial hubo 13 reentrenamientos
(5 promovidos, 8 rechazados); detalle en `reports/resumen_simulacion.md`.

![WAPE en el tiempo](reports/figures/wape_en_el_tiempo.png)

Lectura: el error de **todos** los métodos se dispara en feriados (fin de año, Semana Santa,
15–16 de septiembre). El modelo sufre menos que los baselines, pero ninguno los anticipa bien.

## Limitaciones conocidas

- **El clima usado es el observado**, no un pronóstico: equivale a un pronóstico perfecto, así que
  el beneficio real del clima será algo menor en producción. Open-Meteo ofrece pronósticos
  históricos que corregirían esto.
- **El error por estación-hora es alto** (~48 %) porque la demanda es escasa y ruidosa (mediana
  de 1–2 retiros por estación-hora). A nivel ciudad-hora baja a ~13 %.
- El retador se entrena sin los 7 días de validación y no se reajusta con ellos tras promoverse.
- Una sola corrida de simulación (sin repetir con otras ventanas o semillas).
- Datos de origen: **2024-05 está incompleto** (termina el 15/05), **2022-09** trae ~130 mil filas
  con hora corrupta (a cuarentena) y año de 2 dígitos, y **2026-10** incluye unas pocas fechas
  fuera de mes. La demanda crece mucho entre 2022-10 y 2024-04; la simulación usa 2025-11 en adelante.
- El gold es un solo Parquet recalculado completo; en un sistema real sería incremental.

## Descarga de datos

Los viajes mensuales se descargan con `core/dataset.py` a partir de `data/raw_manifest.csv`
(`periodo,ruta_relativa`; prefijo `https://ecobici.cdmx.gob.mx/wp-content/uploads`). Solo descarga y
reporta: no limpia ni transforma. `data/raw/` está en `.gitignore`.

```bash
uv run python -m core.dataset                         # todo el manifiesto (~4.4 GB de CSV)
uv run python -m core.dataset --desde 2024-01 --hasta 2024-06
uv run python -m core.dataset --forzar                # volver a descargar
```

- Idempotente: se omite un `AAAA-MM.csv` si su tamaño coincide con el `Content-Length` remoto.
- Descarga a `.part` y renombra al terminar; reintentos con espera exponencial; máximo 3 en paralelo.
- Aborta si no hay espacio libre suficiente.
- Al inicio compara los `.csv` de <https://ecobici.cdmx.gob.mx/en/open-data/> contra el manifiesto
  y avisa de enlaces nuevos, cambiados o faltantes (no modifica el manifiesto).

### Interpretar `data/raw/_reporte_descarga.csv`

Una fila por periodo (se conserva entre corridas parciales):
`periodo, url, http_status, bytes, sha256, encabezado, num_columnas, num_filas,
primera_fila_de_datos, ultima_fila_de_datos, codificacion_probable, notas, estado`.

| `estado` | Significado |
|---|---|
| `DESCARGADO` / `OMITIDO` | Archivo guardado (nuevo / ya existía completo). |
| `FALLIDO` | Status ≠ 200, HTML en vez de CSV, tamaño sospechoso o error de red; el motivo está en `notas`. No se guarda el archivo. |
| `DUPLICADO_SOSPECHOSO` | El sha256 coincide con otro periodo (p. ej. 2025-02 vs 2025-01). No se guarda; se busca un enlace alterno en <https://ecobici.cdmx.gob.mx/datos-abiertos> y, si no hay, queda reportado. |

> El enlace de 2025-02 del manifiesto apunta al archivo de 2025-01; el script encontró el correcto
> (`/2025/03/2025-02.csv`) en la página en español. Conviene corregir esa fila del manifiesto.

## Estructura del proyecto

```
core/
  dataset.py      descarga y validación de los CSV
  weather.py      clima horario (Open-Meteo)
  warehouse.py    raw → silver/gold en Parquet
  features.py     features sin fuga de información
  modeling/       train.py · metrics.py · registry.py (MLflow) · predict.py
  monitoring.py   PSI
  simulation.py   reloj simulado: evaluar → drift → reentrenar → predecir
  serving.py      API FastAPI
  stations.py     coordenadas de estaciones (GBFS)
  dashboard.py    datos del tablero interactivo (+ servidor)
  plots.py        figuras y resumen
data/             raw · external · warehouse · simulation · mlflow   (ignorado por git)
tests/            métricas, PSI, anti-fuga, utilidades
dashboard/       index.html (MapLibre) + data/ generada
Dockerfile · compose.yaml · Makefile · pyproject.toml / uv.lock
```
