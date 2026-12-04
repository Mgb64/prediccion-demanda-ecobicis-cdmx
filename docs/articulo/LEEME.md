# Cómo publicar el artículo en Medium

El texto está en `articulo_medium.md`; las imágenes, en `figuras/`.

## Antes de publicar
1. El enlace del repositorio ya está en el texto. **El repo es privado: hazlo público antes de publicar** (`gh repo edit --visibility public --accept-visibility-change-consequences`), o los lectores no podrán abrirlo.
2. El resultado de la prueba desde cero ya está incluido (sección 10); las cifras salen de `docs/evidencias/`.
3. Medium **no soporta tablas ni Mermaid**: por eso el artículo usa listas e imágenes.

## Publicar
1. En Medium: *Write* → pega el texto de `articulo_medium.md`. Medium convierte los títulos `#`, `##`, las listas, los enlaces y la *cursiva*/**negrita**. Para los bloques de código escribe ``` y Enter.
2. Donde veas `![...](figuras/xxx.png)`, borra esa línea y sube la imagen indicada (botón **+** → imagen). Pie de foto = la línea en cursiva que sigue.
3. Imágenes en orden de aparición:
   `arquitectura.png`, `mlflow_runs.png`, `mlflow_modelos.png`, `wape_en_el_tiempo.png`, `drift_psi.png`, `mlflow_simulacion.png`, `api_docs.png`, `api_respuesta.png`, `dashboard_error.png`.
4. Etiquetas sugeridas: `MLOps`, `Machine Learning`, `Data Science`, `Docker`, `MLflow`.
5. Publica y pega el enlace final en el `README.md` del repositorio (sección "Artículo") y en la entrega.

## Atribuciones obligatorias (ya incluidas al final del artículo)
Open-Meteo (CC BY 4.0), CARTO / OpenStreetMap y los datos abiertos de ECOBICI.
