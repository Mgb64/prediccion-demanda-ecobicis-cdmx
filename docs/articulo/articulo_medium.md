# MLOps de punta a punta con datos abiertos de ECOBICI: pronosticar la demanda y reentrenar el modelo mientras “pasa el tiempo”

*Cómo convertí un notebook de predicción en un sistema reproducible: 70 millones de viajes, un warehouse en Parquet, MLflow, reentrenamiento automático con detección de drift, una API en Docker y un tablero para ver al modelo trabajar.*

**Código:** https://github.com/Mgb64/prediccion-demanda-ecobicis-cdmx  ·  **Autor:** Manuel Eduardo Gortarez Blanco  ·  Proyecto final de *Ciencia de Datos y sus Metodologías* (MCD)

---

## En una frase

Construí un pipeline que pronostica cuántas bicicletas se retirarán en cada estación de ECOBICI (CDMX) **en cada hora del día siguiente**, y lo operé durante un año simulado: cada día evalúa su predicción contra la realidad, mide drift, decide si reentrenar y promueve un modelo nuevo **solo si demuestra ser mejor**. Todo corre con `docker compose`.

![Arquitectura](figuras/arquitectura.png)
*Arquitectura completa. Cada flecha es un paso reproducible.*

Resultado principal: durante 364 días simulados, el modelo redujo **9.6 %** el error del mejor baseline (la media de las últimas 4 semanas) y **23.4 %** el del baseline de la semana anterior, y le ganó al baseline de 4 semanas en **347 de 364 días**.

## 1. El problema y por qué un notebook no basta

Los sistemas de bicicletas compartidas viven de un equilibrio: una estación vacía no sirve a quien quiere salir y una llena no sirve a quien quiere llegar. Saber **cuánta demanda habrá por estación y hora** ayuda a decidir dónde reubicar bicicletas.

Entrenar un modelo con un CSV es la parte fácil. Lo difícil empieza después:

- ¿Cómo sé que el modelo sigue funcionando seis meses después?
- ¿Cuándo debo reentrenarlo, y cómo evito sustituir un buen modelo por uno peor?
- ¿Puede otra persona reproducir mis resultados sin pedirme “el notebook bueno”?

Eso es MLOps, y es lo que este proyecto intenta demostrar con evidencia, no solo mencionar.

## 2. Los datos (y sus sorpresas)

Usé los viajes mensuales que publica ECOBICI como datos abiertos: **50 archivos CSV (2022-09 a 2026-10), 70.4 millones de viajes, 4.4 GB**. Cada fila trae género, edad, bicicleta, estación y fecha/hora de retiro y de arribo. Agregué el **clima horario de la CDMX** con la API histórica de Open-Meteo (gratuita y sin llave).

Descargarlos de forma confiable ya fue un ejercicio de ingeniería. El script `core/dataset.py` es idempotente (si el tamaño local coincide con el `Content-Length` remoto, no vuelve a bajar nada), descarga a un archivo `.part` y lo renombra al terminar, reintenta con espera exponencial y registra para cada archivo su `sha256`, su encabezado y su primera y última fila. Gracias a esa validación aparecieron problemas reales:

- **Un enlace equivocado.** El enlace de febrero de 2025 apuntaba al mismo archivo que enero. El script calculó el `sha256`, vio que coincidía, **se negó a guardarlo como 2025-02** y encontró el enlace correcto en la versión en español de la página.
- **Un mes incompleto.** El archivo de mayo de 2024 termina el día 15: faltan dos semanas y no hay forma de recuperarlas.
- **Formatos que cambian.** Septiembre de 2022 usa año de dos dígitos (`31/08/22`) y trae unas 130 mil filas con la hora corrupta (`31:08.7`). Otros meses cambian el nombre de la columna de fecha de arribo, ponen comillas en todos los campos o agregan fracciones de segundo.
- **Estaciones “dobles”.** Códigos como `107-108` no son un error: son estaciones dobles, con dos números de ficha, y las conservé como una sola estación.

La lección: **el reporte de descarga es un entregable**, no un subproducto. Cada decisión posterior se apoya en él.

## 3. Una decisión de alcance: simular el tiempo, no la infraestructura

Mi primera idea fue montar un CDC (captura de cambios) “de verdad”: Postgres, Debezium, Kafka, MinIO. Lo descarté. Esa pila es ingeniería de datos y habría consumido el tiempo que necesitaba para lo que realmente se evalúa en MLOps: reproducibilidad, evaluación continua, reentrenamiento, monitoreo y despliegue.

En su lugar asumo que **el warehouse en Parquet ya existe** y simulo el paso del tiempo encima: un reloj avanza **un día por tick**, y en cada tick el sistema solo puede ver datos anteriores a ese momento. Es más honesto decir “esto es una simulación” que fingir una infraestructura que no aporta a la pregunta.

## 4. Warehouse en Parquet y calidad de datos

Los CSV pasan por tres capas, todas en Parquet y consultadas con DuckDB:

- **Silver:** viajes limpios y tipados, partidos por periodo (70.2 millones de filas).
- **Cuarentena:** lo que no se puede usar, **con su motivo**. De 70.4 millones de filas, solo 130 mil (0.18 %) fueron rechazadas, casi todas las de hora corrupta de 2022-09. No se corrige en silencio: se aparta y se cuenta.
- **Gold:** la demanda agregada por estación y hora (13.7 millones de filas), que es la tabla que consume el modelo.

Cada ejecución deja un reporte (`silver_build.csv`) con cuántas filas entraron, cuántas se rechazaron y por qué. Si mañana cambia el formato de un archivo, el reporte lo delata.

## 5. Features sin fuga de información

El error más común en series de tiempo es **usar el futuro sin darse cuenta**. Defino el origen del pronóstico a las 00:00 del día objetivo: se conoce todo hasta el día anterior y nada de ese día. Por eso todos los rezagos son múltiplos de 24 horas (≥ 24 h) y los totales diarios son de días previos.

Las variables son: hora, día de la semana, mes, festivo, clima (temperatura, humedad, lluvia, viento), la demanda de la misma hora en los días y semanas previos, y los totales recientes de la estación.

No me conformé con “creo que no hay fuga”. Escribí una prueba automática: **si altero la demanda del día objetivo, ninguna feature de ese día debe cambiar.**

```python
def test_features_no_usan_el_futuro():
    d, clima = _demanda_sintetica()
    dia = pd.Timestamp("2026-02-05")
    base = construir_features(d, clima, dia, dia)

    futuro = d.copy()
    futuro.loc[futuro["hora"] >= dia, "retiros"] += 1000   # "cambio" el futuro
    alterado = construir_features(futuro, clima, dia, dia)

    pd.testing.assert_frame_equal(base[COLS], alterado[COLS])  # las features no se mueven
```

Un detalle de honestidad: para el clima del día objetivo usé el **observado**, que equivale a un pronóstico perfecto. En producción se usaría el pronóstico, así que el beneficio real del clima sería algo menor. Lo documenté como limitación.

## 6. El modelo y cómo medirlo

El modelo es un **LightGBM con objetivo Poisson**, adecuado para conteos con muchos ceros. Se entrena con una ventana móvil de 120 días y se valida en los 7 días más recientes, que el modelo nunca ve.

**La métrica principal es WAPE** (error absoluto total dividido entre la demanda total). A diferencia de MAPE no explota cuando la demanda es cero, y se lee fácil: “qué porcentaje de la demanda pronostiqué mal”. Reporto también MAE, RMSE, sesgo, desviancia de Poisson, el WAPE de la ciudad completa por hora, de las horas pico y de las 50 estaciones más grandes.

Un modelo sin referencia no significa nada, así que lo comparo siempre con dos **baselines**:

- la **media de la misma hora en las 4 semanas previas**, y
- la **semana anterior** (la misma hora, 7 días atrás).

El primer entrenamiento dio un WAPE de 46.9 % por estación-hora frente a 49.0 % del mejor baseline. A nivel ciudad por hora el error baja a 11 %: pronosticar una estación en una hora concreta (a veces 1 o 2 viajes) es inherentemente ruidoso.

## 7. Experimentos y registro de modelos con MLflow

Cada entrenamiento es un *run* de MLflow con sus parámetros, métricas y el modelo como artefacto, y se registra como una **nueva versión** en el *Model Registry*. El modelo en producción es el que tiene el alias `champion`. Esa separación importa: entrenar un modelo no lo pone en producción; **promoverlo es una decisión explícita y auditable**.

![Runs en MLflow](figuras/mlflow_runs.png)
*El run de la simulación y sus 14 entrenamientos anidados, cada uno enlazado a su versión (v1 a v14) en el registro.*

![Registro de modelos](figuras/mlflow_modelos.png)
*Cada versión guarda su razón de entrenamiento, los periodos de entrenamiento y validación y la decisión (promovido o rechazado). El alias `champion` está en la v9.*

## 8. Producción simulada: evaluar, vigilar, reentrenar

Aquí está el corazón del proyecto. Al cierre de cada día simulado, el sistema ejecuta cinco pasos:

1. **Evalúa** la predicción que hizo para hoy contra la demanda real, y la compara con los baselines.
2. **Mide drift** con el PSI (*Population Stability Index*) de la última semana contra la muestra con la que se entrenó el modelo.
3. **Decide si reentrenar**: por calendario (cada 30 días), por degradación o por drift.
4. **Compara retador y campeón** en los mismos días de validación y promueve solo si mejora al menos 1 %.
5. **Predice** las 24 horas de mañana con el campeón vigente.

La regla de promoción es deliberadamente conservadora:

```python
promueve = (booster is None and w_cand < baseline) or (booster is not None and mejora >= MIN_MEJORA)
```

### El disparador de degradación: una lección de feriados

Mi primera regla de “degradación” era “el error de la última semana superó en 15 % al de validación”. En la primera prueba disparó un reentrenamiento el 16 de septiembre… porque es feriado y **todos** los métodos fallan ese día. Reentrenar no iba a arreglar eso, y el retador fue (correctamente) rechazado.

Cambié el criterio a uno **relativo**: reentrenar si el modelo deja de superar al baseline ingenuo en la última semana. Si un feriado sube el error de ambos, la comparación sigue siendo sana.

Algo parecido pasó con el drift: el PSI del clima es casi siempre alto simplemente porque cambian las estaciones del año. Lo **monitoreo** pero **no lo uso como disparador**; solo la demanda (rezagos y totales) puede activar un reentrenamiento por drift.

### Qué pasó durante el año simulado

Tras el entrenamiento inicial hubo **13 reentrenamientos: 5 promovidos y 8 rechazados**. La mayoría de los reentrenos de calendario fueron rechazados porque el modelo vigente seguía siendo tan bueno como el retador: no vale la pena cambiar por cambiar. Los cambios reales llegaron cuando algo cambió de verdad:

- **29 de diciembre y 5 de enero:** drift detectado (PSI de los totales recientes hasta 0.97) durante las fiestas de fin de año. Dos reentrenos disparados por drift, ambos promovidos.
- **17 de febrero:** el modelo dejó de superar al baseline en la última semana; reentreno por degradación, promovido.

![WAPE en el tiempo](figuras/wape_en_el_tiempo.png)
*Error a lo largo del año (media móvil de 7 días). Líneas verdes: reentrenos promovidos; grises: rechazados. El error de todos los métodos se dispara en feriados (fin de año, Semana Santa) pero el modelo sufre menos que los baselines.*

![Drift](figuras/drift_psi.png)
*PSI de la última semana contra el entrenamiento. La línea roja punteada es el umbral de alerta (0.25).*

![Métricas de la simulación en MLflow](figuras/mlflow_simulacion.png)
*Las mismas métricas diarias, registradas en MLflow como un solo run de simulación.*

## 9. Despliegue: una API que sirve al campeón

El modelo se sirve con **FastAPI**. La API no tiene el modelo “pegado”: lo carga del registro de MLflow por su alias `champion` y se recarga sola cuando el alias cambia. Así, **promover un modelo es suficiente para desplegarlo**, sin reconstruir imágenes.

```bash
curl -X POST localhost:8000/predecir -H 'content-type: application/json' \
     -d '{"fecha": "2026-10-31", "top": 3}'
```

Devuelve, para cada estación y hora, los retiros esperados y la versión del modelo que respondió. También valida las entradas: no acepta pronosticar más allá del día siguiente al último dato disponible.

![API](figuras/api_docs.png)
*Documentación interactiva de la API (Swagger) en `/docs`.*

![Respuesta](figuras/api_respuesta.png)
*Respuesta de `/predecir` con la versión del modelo vigente.*

## 10. Reproducibilidad: Docker, CI y pruebas

La reproducibilidad era el criterio principal, así que la probé como la probaría un tercero: copié el proyecto **sin datos ni entorno** a una carpeta limpia y ejecuté un solo comando.

```bash
make docker-pipeline   # descarga → clima → warehouse → simulación → reporte
docker compose up -d mlflow api
```

- **Docker:** un `Dockerfile` y un `compose.yaml` con MLflow, la API y los trabajos del pipeline. Los datos viven en un volumen, no en la imagen.
- **Dependencias bloqueadas:** `uv.lock` fija las versiones exactas.
- **Semillas fijas** en el entrenamiento.
- **Pruebas (pytest):** métricas, PSI, parseo de nombres de archivo y la prueba anti-fuga de la sección 5.
- **CI (GitHub Actions):** en cada push corre el linter (`ruff`), las pruebas y construye la imagen de Docker.

La corrida terminó sin intervención con código de salida 0 en unos **33 minutos** (descarga de los 50 archivos, clima, warehouse y la simulación de un año completo). Y lo más importante: **reprodujo exactamente la corrida local**.

- Los **50 archivos descargados tienen el mismo `sha256`** que los de mi máquina.
- Los **14 entrenamientos** (el inicial y 13 reentrenamientos) ocurrieron en las mismas fechas, por las mismas razones y con las mismas decisiones de promoción.
- Las métricas diarias difieren en ~10⁻¹⁶: ruido de punto flotante.

La imagen de Docker también se construye desde cero (sin caché) en poco más de un minuto.

## 11. Ver al modelo en acción

Los números dicen cuánto se equivoca el modelo, pero no *dónde* ni *cuándo*. Construí un tablero con un mapa oscuro de la CDMX y las 677 estaciones: un reproductor recorre el año hora por hora, se puede saltar a cualquier instante y hay un menú de **momentos clave** (reentrenos, episodios de drift y los días más difíciles).

![Tablero](figuras/dashboard_error.png)
*Modo “Error”: rosa donde el modelo sobreestima, azul donde subestima. A la derecha, el panel del modelo en producción con su versión, el error del día frente al baseline y el PSI frente al umbral.*

El tablero cambia la conversación: en vez de “el WAPE fue 0.48”, se ve **dónde** falla el modelo. El error depende del volumen de la estación: el WAPE es de 0.67 en el cuartil de estaciones con menos demanda (1.3 viajes por hora en promedio) y de 0.39 en el cuartil con más (5.8 viajes por hora). Y se ve **cuándo**: el 25 de diciembre hubo 11,586 viajes en toda la ciudad; el baseline de 4 semanas esperaba 61,438 y el modelo 24,527. Ambos se equivocan —ese día no se parece a ningún otro—, pero el modelo mucho menos.

## 12. Limitaciones y lecciones

**Limitaciones honestas**

- El clima usado es el observado, no un pronóstico.
- El error por estación-hora sigue siendo alto (~48 %): la demanda es escasa y ruidosa. Por ciudad y hora es ~13 %.
- Es una sola corrida de simulación; no repetí con otras ventanas ni semillas.
- El retador se entrena sin los 7 días de validación y no se reajusta con ellos tras promoverse.
- Las ubicaciones de las estaciones vienen de una foto actual del sistema; algunas pudieron moverse desde 2022.
- No hay CDC real: es una simulación sobre un warehouse que se asume existente.

**Lo que me llevo**

1. **Mide siempre contra un baseline.** Sin él, un WAPE de 0.48 no significa nada.
2. **Reentrenar no es gratis ni siempre bueno.** De 13 reentrenamientos, 8 fueron rechazados, y eso es una buena noticia: el sistema se negó a cambiar un modelo que funcionaba.
3. **Los disparadores deben ser robustos al calendario.** Mi primera regla de degradación se equivocó con un feriado; una regla relativa al baseline lo resolvió.
4. **Prueba lo que das por supuesto.** La prueba anti-fuga costó diez líneas y me da confianza en todo lo demás.
5. **Reproducir desde cero es la única prueba de reproducibilidad.**

## Reproduce el proyecto

```bash
git clone https://github.com/Mgb64/prediccion-demanda-ecobicis-cdmx && cd prediccion_demanda_ecobicis_cdmx
docker compose build
make docker-pipeline            # ~4.4 GB de descarga
docker compose up -d mlflow api # MLflow :5001, API :8000
make dashboard                  # tablero en http://localhost:8765
```

## Datos y atribuciones

- Viajes: datos abiertos de **ECOBICI** (Gobierno de la Ciudad de México), <https://ecobici.cdmx.gob.mx/en/open-data/>.
- Clima: **Open-Meteo** (reanálisis ERA5), datos bajo licencia CC BY 4.0, <https://open-meteo.com>.
- Ubicación de estaciones: feed GBFS público de ECOBICI.
- Mapa base: © CARTO, © colaboradores de OpenStreetMap; renderizado con MapLibre GL.

*Si quieres revisar el código, el tablero o las decisiones de diseño, está todo en el repositorio. Los comentarios son bienvenidos.*
