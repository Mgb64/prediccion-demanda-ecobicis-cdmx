# Evidencias de MLOps y del modelo desplegado

Todo lo de esta página se generó ejecutando el proyecto **desde una carpeta limpia dentro de Docker**
(`make docker-pipeline`). Los archivos de texto están en `docs/evidencias/` y las capturas en
`docs/articulo/figuras/`.

## 1. Reproducibilidad (criterio principal)

| Qué se probó | Resultado | Evidencia |
|---|---|---|
| Pipeline completo desde cero (sin datos ni entorno) | Código de salida 0, ~33 min | `evidencias/prueba_desde_cero.txt` |
| Descarga | 50/50 archivos, 0 fallidos, 0 duplicados | `evidencias/prueba_desde_cero.txt` |
| Mismos datos que la corrida local | 50/50 `sha256` idénticos | `evidencias/reproducibilidad.txt` |
| Mismos resultados | 14/14 eventos de entrenamiento con las mismas decisiones; métricas con diferencia ≤ 4.4e-16 | `evidencias/reproducibilidad.txt` |
| Imagen de Docker sin caché | Construye en 71 s e importa `lightgbm`/`mlflow` | `evidencias/prueba_desde_cero.txt` |
| Pruebas y lint | 6 pruebas pasan; `ruff check` y `ruff format --check` limpios | `evidencias/pruebas_y_lint.txt` |
| CI | Workflow definido (lint, pruebas, build de imagen); se ejecuta al subir el repo a GitHub | `.github/workflows/ci.yml` |

## 2. Etapas de MLOps

| Etapa | Qué se hizo | Evidencia |
|---|---|---|
| Ingesta de datos | Descarga idempotente, validada con sha256, encabezados y detección de duplicados | `core/dataset.py`, `data/raw/_reporte_descarga.csv` |
| Calidad de datos | Limpieza explícita; lo inválido va a cuarentena con su motivo | `core/warehouse.py`, `data/warehouse/reportes/silver_build.csv` |
| Features sin fuga | Rezagos ≥ 24 h; prueba automática de que el futuro no cambia las features | `core/features.py`, `tests/test_data.py` |
| Entrenamiento y evaluación | LightGBM, validación en los 7 días más recientes, 2 baselines, 9 métricas | `core/modeling/` |
| Experimentos y registro | 14 versiones del modelo, cada una con su razón, periodos y decisión; alias `champion` | ![runs](articulo/figuras/mlflow_runs.png) ![modelos](articulo/figuras/mlflow_modelos.png) |
| Evaluación continua | WAPE diario del modelo y de los baselines durante 364 días | ![metricas](articulo/figuras/mlflow_simulacion.png) ![wape](articulo/figuras/wape_en_el_tiempo.png) |
| Monitoreo de drift | PSI semanal contra el entrenamiento, con umbral de alerta | ![drift](articulo/figuras/drift_psi.png) |
| Reentrenamiento y promoción | Por calendario, degradación o drift; el retador se promueve solo si mejora ≥ 1 % | `reports/resumen_simulacion.md` |
| Despliegue | API FastAPI que sirve el alias `champion` y se recarga al cambiar | ver sección 3 |
| Observabilidad | Tablero con mapa, reproductor y momentos clave | ![tablero](articulo/figuras/dashboard_error.png) |

## 3. Modelo desplegado funcionando

Servicios en Docker Compose (`evidencias/docker_compose_ps.txt`): MLflow (`:5001`), API (`:8000`) y tablero (`:8765`), todos activos.

`GET /modelo` — la API reporta qué versión sirve y cómo se entrenó (`evidencias/api_modelo.json`):

```json
{"nombre":"ecobici_demanda","version":"9","etiquetas":{"fin_dia":"2026-05-18","razon":"calendario","train":"2026-01-19..2026-05-11","valid":"2026-05-12..2026-05-18","decision":"promovido"}}
```

`POST /predecir` con `{"fecha": "2026-10-31", "top": 3}` — demanda esperada por estación y hora
(`evidencias/api_predecir_ejemplo.json`):

![API](articulo/figuras/api_respuesta.png)

La documentación interactiva (Swagger) está en `/docs`:

![Swagger](articulo/figuras/api_docs.png)
