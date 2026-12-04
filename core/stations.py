"""Ubicacion de las estaciones ECOBICI (feed GBFS oficial) para el mapa.

Los CSV de viajes solo traen el numero de estacion ("CE-###"). Ese numero aparece en el
*nombre* de la estacion del feed GBFS (no en station_id ni short_name), p. ej.
"CE-107-108 Tolsa-Balderas" -> "107-108", igual que la normalizacion de core.warehouse.

Es una foto actual del sistema: estaciones retiradas o movidas desde 2022 pueden faltar.
Salida: data/external/estaciones_ecobici.json
"""

from __future__ import annotations

import json
import re
from urllib.request import Request, urlopen

from loguru import logger
import typer

from core.config import EXTERNAL_DATA_DIR

URL = "https://gbfs.mex.lyftbikes.com/gbfs/en/station_information.json"
SALIDA = EXTERNAL_DATA_DIR / "estaciones_ecobici.json"
USER_AGENT = "ecobici-mlops-dashboard/0.1 (proyecto academico MCD)"

app = typer.Typer(add_completion=False)


def normalizar_id(ce: str) -> str:
    """'001' -> '1'; '107-108' -> '107-108' (mismo criterio que el warehouse)."""
    return "-".join(p.lstrip("0") or "0" for p in ce.split("-"))


def descargar() -> dict[str, dict]:
    with urlopen(Request(URL, headers={"User-Agent": USER_AGENT}), timeout=60) as r:
        estaciones = json.load(r)["data"]["stations"]
    out: dict[str, dict] = {}
    for s in estaciones:
        m = re.match(r"\s*CE-(\d+(?:-\d+)?)\b", s["name"])
        if m:
            out[normalizar_id(m.group(1))] = {
                "nombre": re.sub(r"^\s*CE-[\d-]+\s*", "", s["name"]).strip(),
                "lat": s["lat"],
                "lon": s["lon"],
                "capacidad": s.get("capacity"),
            }
    return out


def cargar() -> dict[str, dict]:
    """Lee el cache local; lo descarga si no existe."""
    if not SALIDA.exists():
        main()
    return json.loads(SALIDA.read_text())


@app.command()
def main() -> None:
    """Descarga las coordenadas de las estaciones (feed GBFS publico, sin llave)."""
    est = descargar()
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    SALIDA.write_text(json.dumps(est, ensure_ascii=False))
    logger.info(f"{len(est)} estaciones -> {SALIDA}")


if __name__ == "__main__":
    app()
