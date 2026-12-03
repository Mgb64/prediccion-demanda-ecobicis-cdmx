"""Descarga el clima horario de la CDMX (Open-Meteo, archivo historico ERA5) a Parquet.

Fuente gratuita y sin llave: https://open-meteo.com/en/docs/historical-weather-api
Salida: data/external/clima_cdmx_hora.parquet  (hora local America/Mexico_City, sin zona).

Nota: en produccion el modelo usaria el *pronostico* del clima; aqui se usa el observado como
aproximacion (ver README, seccion de limitaciones).
"""

from __future__ import annotations

from datetime import date, timedelta
import json
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from loguru import logger
import pandas as pd
import typer

from core.config import EXTERNAL_DATA_DIR

API = "https://archive-api.open-meteo.com/v1/archive"
LAT, LON = 19.4326, -99.1332  # centro de la CDMX
VARIABLES = ["temperature_2m", "relative_humidity_2m", "precipitation", "wind_speed_10m"]
SALIDA = EXTERNAL_DATA_DIR / "clima_cdmx_hora.parquet"
USER_AGENT = "ecobici-mlops-clima/0.1 (proyecto academico MCD)"

app = typer.Typer(add_completion=False)


def _pedir(inicio: date, fin: date, reintentos: int = 4) -> pd.DataFrame:
    params = {
        "latitude": LAT,
        "longitude": LON,
        "start_date": inicio.isoformat(),
        "end_date": fin.isoformat(),
        "hourly": ",".join(VARIABLES),
        "timezone": "America/Mexico_City",
    }
    url = f"{API}?{urlencode(params)}"
    for i in range(reintentos):
        try:
            with urlopen(Request(url, headers={"User-Agent": USER_AGENT}), timeout=60) as r:
                h = json.load(r)["hourly"]
            df = pd.DataFrame(h).rename(columns={"time": "hora"})
            df["hora"] = pd.to_datetime(df["hora"])
            return df
        except OSError as e:
            logger.warning(f"{inicio}..{fin}: {e} (intento {i + 1}/{reintentos})")
            time.sleep(2 ** (i + 1))
    raise RuntimeError(f"No se pudo descargar el clima {inicio}..{fin}")


@app.command()
def main(
    desde: str = "2022-08-31",
    hasta: str | None = typer.Option(None, help="Por defecto, hoy - 6 dias (retraso de ERA5)"),
) -> None:
    """Descarga el clima horario por tramos anuales y lo guarda en Parquet."""
    ini = date.fromisoformat(desde)
    fin = date.fromisoformat(hasta) if hasta else date.today() - timedelta(days=6)
    tramos, cur = [], ini
    while cur <= fin:
        tramo_fin = min(date(cur.year, 12, 31), fin)
        tramos.append(_pedir(cur, tramo_fin))
        cur = tramo_fin + timedelta(days=1)
    df = pd.concat(tramos).drop_duplicates("hora").sort_values("hora").reset_index(drop=True)
    df = df.rename(
        columns={
            "temperature_2m": "temp_c",
            "relative_humidity_2m": "humedad_pct",
            "precipitation": "lluvia_mm",
            "wind_speed_10m": "viento_kmh",
        }
    )
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(SALIDA, index=False)
    nulos = int(df.drop(columns="hora").isna().sum().sum())
    logger.info(f"{len(df)} horas ({df.hora.min()} .. {df.hora.max()}), nulos={nulos} -> {SALIDA}")


if __name__ == "__main__":
    app()
