"""Features para predecir retiros por estacion y hora del dia siguiente.

Origen del pronostico = 00:00 del dia objetivo: se conoce todo lo ocurrido hasta el dia anterior.
Por eso solo se usan rezagos multiplos de 24 h (>= 24 h) y totales diarios de dias previos;
ningun feature de una hora mira dentro del propio dia objetivo (sin fuga de informacion).
El clima del dia objetivo es el observado (aproxima un pronostico perfecto; ver README).
"""

from __future__ import annotations

import warnings

import duckdb
import holidays
import numpy as np
import pandas as pd

from core.config import DATA_DIR, EXTERNAL_DATA_DIR

GOLD = DATA_DIR / "warehouse" / "gold" / "demanda_hora.parquet"
CLIMA = EXTERNAL_DATA_DIR / "clima_cdmx_hora.parquet"

FEATURES_NUM = [
    "hora_dia", "dia_semana", "mes", "es_festivo",
    "temp_c", "humedad_pct", "lluvia_mm", "viento_kmh",
    "lag_24", "lag_48", "lag_168", "lag_336",
    "media_7d_misma_hora", "media_4sem_misma_hora",
    "tot_dia_1", "tot_7d_media",
]  # fmt: skip
FEATURES = ["estacion", *FEATURES_NUM]
TARGET = "retiros"
DIAS_HISTORIA = 28  # rezago maximo (672 h)


def cargar_demanda(desde: pd.Timestamp, hasta: pd.Timestamp) -> pd.DataFrame:
    """Demanda por estacion-hora en [desde, hasta). `hasta` es estricto: nada del futuro."""
    return duckdb.execute(
        f"select estacion, hora, retiros from '{GOLD}' where hora >= ? and hora < ?",
        [desde.to_pydatetime(), hasta.to_pydatetime()],
    ).df()


def cargar_clima() -> pd.DataFrame:
    return pd.read_parquet(CLIMA)


def _shift(a: np.ndarray, k: int) -> np.ndarray:
    out = np.full(a.shape, np.nan, dtype=np.float32)
    out[:, k:] = a[:, :-k]
    return out


def construir_features(
    demanda: pd.DataFrame,
    clima: pd.DataFrame,
    dia_ini: pd.Timestamp,
    dia_fin: pd.Timestamp,
    conocido_hasta: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Filas (estacion, hora) para los dias objetivo [dia_ini, dia_fin] (inclusive).

    `demanda` debe cubrir desde dia_ini - 28 dias; puede incluir o no los dias objetivo
    `conocido_hasta`: desde esa hora `retiros` se deja en NaN (produccion: el dia objetivo
    aun no ocurre). Con None se asume que todo lo recibido es la realidad (entrenamiento).
    Solo se incluyen estaciones activas (algun retiro en los 7 dias previos).
    """
    dia_ini, dia_fin = dia_ini.normalize(), dia_fin.normalize()
    t0 = dia_ini - pd.Timedelta(days=DIAS_HISTORIA)
    horas = pd.date_range(t0, dia_fin + pd.Timedelta(hours=23), freq="h")
    est = np.sort(demanda["estacion"].unique())
    nd = len(horas) // 24

    d = demanda[(demanda.hora >= t0) & (demanda.hora <= horas[-1])]
    e_idx = pd.Index(est).get_indexer(d["estacion"])
    h_idx = horas.get_indexer(pd.DatetimeIndex(d["hora"]))
    y = np.zeros((len(est), len(horas)), dtype=np.float32)
    y[e_idx, h_idx] = d["retiros"].to_numpy(dtype=np.float32)

    diario = y.reshape(len(est), nd, 24).sum(axis=2)
    lags = {k: _shift(y, k) for k in (24, 48, 72, 96, 120, 144, 168, 336, 504, 672)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # filas sin historia -> NaN
        media_7d = np.nanmean(np.stack([lags[k] for k in (24, 48, 72, 96, 120, 144, 168)]), axis=0)
        media_4s = np.nanmean(np.stack([lags[k] for k in (168, 336, 504, 672)]), axis=0)

    # totales diarios de dias previos, repetidos por hora
    tot1 = np.full((len(est), nd), np.nan, dtype=np.float32)
    tot1[:, 1:] = diario[:, :-1]
    tot7 = np.full((len(est), nd), np.nan, dtype=np.float32)
    for j in range(7, nd):
        tot7[:, j] = diario[:, j - 7 : j].mean(axis=1)

    i0 = DIAS_HISTORIA * 24  # primera hora objetivo
    sl = slice(i0, len(horas))
    ts = horas[sl]
    n_e, n_h = len(est), len(ts)
    df = pd.DataFrame(
        {
            "estacion": np.repeat(est, n_h),
            "hora": np.tile(ts, n_e),
            "lag_24": lags[24][:, sl].ravel(),
            "lag_48": lags[48][:, sl].ravel(),
            "lag_168": lags[168][:, sl].ravel(),
            "lag_336": lags[336][:, sl].ravel(),
            "media_7d_misma_hora": media_7d[:, sl].ravel(),
            "media_4sem_misma_hora": media_4s[:, sl].ravel(),
            "tot_dia_1": np.repeat(tot1[:, DIAS_HISTORIA:], 24, axis=1).ravel(),
            "tot_7d_media": np.repeat(tot7[:, DIAS_HISTORIA:], 24, axis=1).ravel(),
            TARGET: y[:, sl].ravel(),
        }
    )
    if conocido_hasta is not None:  # lo aun no ocurrido es desconocido (NaN), no 0
        df.loc[df["hora"] >= conocido_hasta, TARGET] = np.nan

    df = df[df["tot_7d_media"] > 0].copy()  # estaciones activas
    h = df["hora"].dt
    df["hora_dia"] = h.hour.astype("int8")
    df["dia_semana"] = h.day_of_week.astype("int8")
    df["mes"] = h.month.astype("int8")
    fest = holidays.Mexico(years=range(dia_ini.year - 1, dia_fin.year + 1))
    df["es_festivo"] = h.date.astype("object").map(lambda x: x in fest).astype("int8")
    df = df.merge(clima, on="hora", how="left")
    return df.sort_values(["hora", "estacion"]).reset_index(drop=True)
