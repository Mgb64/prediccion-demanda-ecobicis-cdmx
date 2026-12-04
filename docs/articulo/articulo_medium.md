# Pronóstico de demanda de ECOBICI (CDMX) con MLOps: descripción técnica del proyecto

Proyecto final de *Ciencia de Datos y sus Metodologías* (MCD). Autor: Manuel Eduardo Gortarez Blanco.
Código: https://github.com/Mgb64/prediccion-demanda-ecobicis-cdmx

## Resumen

El proyecto pronostica los retiros de bicicletas por estación y por hora para el día siguiente, usando los datos abiertos de ECOBICI de la Ciudad de México. El sistema se opera sobre un periodo simulado de un año: cada día se evalúa la predicción anterior, se calcula drift de datos, se decide si reentrenar y se promueve un modelo nuevo solo si mejora al vigente. El entorno se ejecuta con Docker Compose.

Este documento describe los datos, las decisiones de diseño, cada etapa de MLOps con su evidencia, los resultados y las limitaciones.

![Arquitectura](figuras/arquitectura.png)
*Arquitectura del sistema.*

## 1. Problema

En un sistema de bicicletas compartidas, la disponibilidad por estación depende de la demanda esperada. Un pronóstico de retiros por estación y hora puede usarse para planear la reubicación de bicicletas.

El objetivo técnico es predecir, a las 00:00 de cada día, los retiros de cada estación en cada una de las 24 horas siguientes. El objetivo de MLOps es mantener ese pronóstico en operación: evaluarlo contra la realidad, detectar cambios en los datos, reentrenar con criterios definidos y desplegar el modelo vigente.

## 2. Datos

- **Viajes:** 50 archivos CSV mensuales de ECOBICI (2022-09 a 2026-10), 70,366,883 filas, 4.4 GB. Cada fila incluye género, edad, bicicleta, estación y fecha y hora de retiro y de arribo.
- **Clima:** temperatura, humedad, lluvia y viento por hora para la CDMX, obtenidos de la API de datos históricos de Open-Meteo (37,176 horas).
- **Ubicación de estaciones:** feed GBFS público de ECOBICI, usado solo para el tablero.

### Descarga y validación

El script `core/dataset.py` descarga los archivos a partir de un manifiesto (`data/raw_manifest.csv`). Es idempotente: si el tamaño del archivo local coincide con el `Content-Length` remoto, no lo descarga de nuevo. Descarga a un archivo `.part` y lo renombra al terminar, reintenta con espera exponencial y limita a tres descargas en paralelo. Para cada archivo registra `sha256`, tamaño, encabezado, número de filas y primera y última fila en `data/raw/_reporte_descarga.csv`.

La validación detectó los siguientes problemas en los datos de origen:

- El enlace de 2025-02 del manifiesto original apuntaba al mismo archivo que 2025-01. El `sha256` coincidía, por lo que el script no lo guardó como 2025-02 y buscó el enlace correcto en la versión en español de la página. El manifiesto fue corregido.
- El archivo de 2024-05 termina el día 15. Los 16 días restantes no están disponibles.
- El archivo de 2022-09 usa año de dos dígitos (`31/08/22`) y contiene alrededor de 130 mil filas con hora ilegible (por ejemplo `31:08.7`).
- Los encabezados y formatos varían entre meses: nombre de la columna de fecha de arribo, uso de comillas y presencia de fracciones de segundo.
- Algunas estaciones tienen código doble (por ejemplo `107-108`). Se conservan como una sola estación.

## 3. Alcance: simulación del tiempo

Se consideró implementar captura de cambios (CDC) con Postgres, Debezium y Kafka. Se descartó porque corresponde a ingeniería de datos y no a las etapas de MLOps que se evalúan en este proyecto. En su lugar se asume que el warehouse en Parquet ya existe y se simula el paso del tiempo sobre él: el reloj avanza un día por iteración y en cada iteración el sistema solo puede leer datos anteriores a ese momento.

## 4. Warehouse en Parquet

Los CSV se procesan con DuckDB en tres capas, todas en Parquet:

- **Silver:** viajes limpios y tipados, particionados por periodo. 70,236,779 filas.
- **Cuarentena:** filas rechazadas con su motivo. Son 130,104 filas (0.18 %): 129,550 por fecha de retiro inválida (casi todas de 2022-09) y 554 por estar fuera del periodo del archivo.
- **Gold:** demanda agregada por estación y hora. 13,745,260 filas y 719 estaciones. Es la tabla que consume el modelo.

Cada ejecución escribe `silver_build.csv` con las filas de entrada, las rechazadas y el motivo.

## 5. Features

El origen del pronóstico es la hora 00:00 del día objetivo: se conoce todo lo anterior a ese día y nada de él. Por esa razón todos los rezagos son múltiplos de 24 horas (24 h o más) y los totales diarios corresponden a días previos.

Variables utilizadas:

- Calendario: hora, día de la semana, mes y festivo.
- Clima: temperatura, humedad, lluvia y viento.
- Demanda previa de la estación: misma hora 1, 2, 7 y 14 días antes; media de la misma hora en los 7 días y en las 4 semanas previas; total del día anterior y media diaria de los 7 días previos.

La ausencia de fuga de información se verifica con una prueba automática: al modificar la demanda del día objetivo, ninguna feature de ese día debe cambiar.

```python
def test_features_no_usan_el_futuro():
    d, clima = _demanda_sintetica()
    dia = pd.Timestamp("2026-02-05")
    base = construir_features(d, clima, dia, dia)

    futuro = d.copy()
    futuro.loc[futuro["hora"] >= dia, "retiros"] += 1000
    alterado = construir_features(futuro, clima, dia, dia)

    pd.testing.assert_frame_equal(base[COLS], alterado[COLS])
```

El clima del día objetivo es el observado, no un pronóstico. Equivale a un pronóstico perfecto y se documenta como limitación.

## 6. Modelo y métricas

El modelo es un LightGBM con objetivo Poisson. Se entrena con una ventana móvil de 120 días y se valida con los 7 días más recientes, que no se usan para entrenar.

La métrica principal es WAPE: la suma de los errores absolutos dividida entre la demanda total. Se eligió porque no se indefine cuando la demanda es cero, a diferencia de MAPE, y se interpreta como la proporción de la demanda pronosticada incorrectamente. También se reportan MAE, RMSE, sesgo, desviancia de Poisson, WAPE de la ciudad por hora, WAPE de las horas pico (7–9 y 17–20 h) y WAPE de las 50 estaciones con más demanda.

Se comparan dos baselines:

- la media de la misma hora en las 4 semanas previas;
- el valor de la misma hora 7 días antes.

En el primer entrenamiento (validación del 24 al 30 de septiembre de 2026) el WAPE por estación-hora fue 0.469 contra 0.490 del mejor baseline. A nivel de ciudad por hora fue 0.114.

## 7. Experimentos y registro con MLflow

Cada entrenamiento se registra como un run de MLflow con sus parámetros y métricas, y el modelo se guarda como una nueva versión en el Model Registry. La versión en producción es la que tiene el alias `champion`. Cada versión lleva etiquetas con la razón del entrenamiento, los periodos de entrenamiento y validación y la decisión tomada (promovido o rechazado).

![Runs en MLflow](figuras/mlflow_runs.png)
*Run de la simulación y 14 entrenamientos anidados, cada uno enlazado a su versión (v1 a v14).*

![Registro de modelos](figuras/mlflow_modelos.png)
*Versiones del modelo con sus etiquetas. El alias `champion` está en la v9.*

## 8. Operación simulada: evaluación, drift y reentrenamiento

Al cierre de cada día simulado el sistema ejecuta estos pasos:

1. Compara la predicción hecha para ese día con la demanda real y con los baselines.
2. Calcula el PSI (Population Stability Index) de la última semana contra la muestra de entrenamiento del modelo vigente.
3. Decide si reentrenar. Las causas posibles son: calendario (cada 30 días), degradación y drift. Después de un reentrenamiento deben pasar al menos 7 días antes de que degradación o drift disparen otro.
4. Si reentrena, compara el retador con el campeón sobre los mismos 7 días de validación y lo promueve solo si el WAPE mejora al menos 1 %.
5. Predice las 24 horas del día siguiente con el campeón vigente.

### Criterios de disparo

- **Degradación:** la habilidad de los últimos 7 días, definida como 1 − WAPE(modelo) / WAPE(baseline de 4 semanas), es menor que cero.
- **Drift:** el PSI máximo de las variables de demanda (rezagos y totales) supera 0.25.

La primera versión del criterio de degradación comparaba el error absoluto de la última semana contra el de validación. En una prueba disparó un reentrenamiento el 16 de septiembre, día feriado en el que el error aumentó tanto en el modelo como en los baselines; el retador fue rechazado. Se sustituyó por el criterio relativo al baseline descrito arriba.

El PSI de las variables de clima se registra pero no dispara reentrenamientos, porque aumenta de forma sistemática con el cambio de estación.

### Resultados del periodo simulado

Hubo un entrenamiento inicial y 13 reentrenamientos posteriores: 5 promovidos y 8 rechazados.

- Reentrenos por calendario: 10 (2 promovidos, 8 rechazados).
- Reentrenos por drift: 2, el 29 de diciembre (PSI 0.34) y el 5 de enero (PSI 0.97). Ambos promovidos.
- Reentreno por degradación: 1, el 17 de febrero. Promovido.

![WAPE en el tiempo](figuras/wape_en_el_tiempo.png)
*WAPE diario (media móvil de 7 días). Líneas verdes: reentrenos promovidos. Líneas grises: rechazados.*

![Drift](figuras/drift_psi.png)
*PSI de la última semana contra el entrenamiento. La línea punteada es el umbral de 0.25.*

![Métricas de la simulación en MLflow](figuras/mlflow_simulacion.png)
*Métricas diarias registradas en MLflow en el run de la simulación.*

## 9. Despliegue

El modelo se sirve con una API de FastAPI. La API carga el modelo desde el registro de MLflow mediante el alias `champion` y lo recarga cuando el alias cambia, de modo que promover una versión basta para desplegarla sin reconstruir la imagen.

Endpoints:

- `GET /salud`: estado del servicio.
- `GET /modelo`: versión vigente y sus etiquetas de entrenamiento.
- `POST /predecir`: retiros esperados por estación y hora para una fecha. La fecha no puede ser posterior al día siguiente al último dato disponible.

```bash
curl -X POST localhost:8000/predecir -H 'content-type: application/json' \
     -d '{"fecha": "2026-10-31", "top": 3}'
```

![Documentación de la API](figuras/api_docs.png)
*Documentación interactiva (Swagger) en `/docs`.*

![Respuesta de la API](figuras/api_respuesta.png)
*Respuesta de `/predecir`, que incluye la versión del modelo.*

## 10. Reproducibilidad, pruebas e integración continua

- **Docker:** un `Dockerfile` y un `compose.yaml` definen MLflow, la API, el tablero y los trabajos del pipeline. Los datos se montan como volumen y no forman parte de la imagen.
- **Dependencias:** `uv.lock` fija las versiones. El entrenamiento usa semilla fija.
- **Pruebas (pytest):** métricas, PSI, extracción del periodo desde nombres de archivo, ausencia de fuga en las features y comportamiento del target en producción.
- **Integración continua (GitHub Actions):** en cada push se ejecutan `ruff check`, `ruff format --check`, las pruebas y la construcción de la imagen.

### Prueba desde una carpeta limpia

El proyecto se copió sin datos ni entorno a una carpeta nueva y se ejecutó:

```bash
make docker-pipeline   # descarga, clima, warehouse, simulación y reporte
docker compose up -d mlflow api
```

Resultados:

- La ejecución terminó con código de salida 0 en unos 33 minutos.
- Se descargaron los 50 archivos sin fallos.
- Los 50 archivos tienen el mismo `sha256` que los de la ejecución local.
- Los 14 entrenamientos ocurrieron en las mismas fechas, con las mismas razones y las mismas decisiones.
- Las métricas diarias difieren en 4.4 × 10⁻¹⁶ como máximo.
- La imagen de Docker se construyó sin caché en 71 segundos.

## 11. Tablero

El tablero es una página estática que muestra las 677 estaciones con coordenadas sobre un mapa. Permite recorrer el periodo simulado hora por hora, elegir qué se muestra (demanda predicha, real o error del modelo) y saltar a eventos relevantes: reentrenamientos, episodios de drift y los días de mayor error. Un panel lateral muestra la versión del modelo en servicio, el error del día frente al baseline y el PSI frente al umbral.

![Tablero en modo Error](figuras/dashboard_error.png)
*Modo Error: rosa donde el modelo sobreestima y azul donde subestima.*

Con los datos del tablero se calculó el WAPE por cuartil de demanda de la estación (promedio de todo el periodo):

- Cuartil de menor demanda (1.3 retiros por hora en promedio): 0.665.
- Segundo cuartil: 0.542.
- Tercer cuartil: 0.465.
- Cuartil de mayor demanda (5.8 retiros por hora en promedio): 0.387.

El 25 de diciembre de 2025 hubo 11,586 retiros en total. El baseline de 4 semanas pronosticó 61,438 y el modelo 24,527.

## 12. Resultados globales

Promedio diario sobre 364 días (2025-11-02 a 2026-10-31):

- WAPE por estación-hora: modelo 0.484, baseline de 4 semanas 0.536, baseline de la semana anterior 0.633.
- Reducción del WAPE respecto del baseline de 4 semanas: 9.6 %. Respecto del baseline de la semana anterior: 23.4 %.
- El modelo tuvo menor WAPE que el baseline de 4 semanas en 347 de 364 días.
- MAE: 1.448 retiros por estación-hora. RMSE: 2.478.
- Sesgo: +1.2 %.
- WAPE de la ciudad por hora: 0.134. WAPE de horas pico: 0.492. WAPE de las 50 estaciones principales: 0.359.

## 13. Limitaciones

- El clima del día objetivo es el observado, no un pronóstico.
- El error por estación-hora es alto (0.484) debido a la baja demanda por estación y hora. Agregado por ciudad y hora es 0.134.
- Se hizo una sola ejecución de la simulación, sin repetir con otras ventanas ni semillas.
- El retador se entrena sin los 7 días de validación y no se reajusta con ellos tras ser promovido.
- Las coordenadas de las estaciones provienen de una foto actual del sistema. Estaciones retiradas o movidas desde 2022 pueden aparecer mal ubicadas, y 5 de las 682 estaciones de los datos no tienen coordenadas.
- No hay CDC real: la simulación opera sobre un warehouse que se asume existente.
- El gold se recalcula completo; en un sistema real sería incremental.
- Los datos de 2024-05 están incompletos y los de 2022-09 tienen horas ilegibles.

## 14. Reproducción

```bash
git clone https://github.com/Mgb64/prediccion-demanda-ecobicis-cdmx
cd prediccion-demanda-ecobicis-cdmx
docker compose build
make docker-pipeline             # descarga ~4.4 GB
docker compose up -d mlflow api  # MLflow :5001, API :8000
make dashboard                   # tablero en http://localhost:8765
```

## Fuentes y atribuciones

- Viajes: datos abiertos de ECOBICI, Gobierno de la Ciudad de México. https://ecobici.cdmx.gob.mx/en/open-data/
- Clima: Open-Meteo (reanálisis ERA5), licencia CC BY 4.0. https://open-meteo.com
- Ubicación de estaciones: feed GBFS público de ECOBICI.
- Mapa base: © CARTO, © colaboradores de OpenStreetMap; renderizado con MapLibre GL.
