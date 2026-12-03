"""Metricas de pronostico de demanda (conteos por estacion-hora, muchos ceros).

Metrica principal: WAPE = sum|y - yhat| / sum(y). A diferencia de MAPE/sMAPE no explota con
demanda 0, es interpretable ("% de la demanda mal pronosticada") y es agregable entre dias.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HORAS_PICO = {7, 8, 9, 17, 18, 19, 20}


def wape(y: np.ndarray, p: np.ndarray) -> float:
    s = float(np.sum(y))
    return float(np.sum(np.abs(y - p)) / s) if s > 0 else float("nan")


def deviancia_poisson(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-6, None)
    t = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / p), 0.0)
    return float(np.mean(2 * (t - (y - p))))


def evaluar(df: pd.DataFrame, pred: str, y: str = "retiros") -> dict[str, float]:
    """Metricas de `df[pred]` contra `df[y]`. Requiere columnas estacion, hora."""
    d = df.dropna(subset=[y, pred])
    yy, pp = d[y].to_numpy(float), d[pred].to_numpy(float)
    ciudad = d.groupby("hora")[[y, pred]].sum()
    pico = d[d["hora"].dt.hour.isin(HORAS_PICO)]
    top = d.groupby("estacion")[y].sum().nlargest(50).index
    dt = d[d["estacion"].isin(top)]
    return {
        "wape": wape(yy, pp),  # principal
        "mae": float(np.mean(np.abs(yy - pp))),
        "rmse": float(np.sqrt(np.mean((yy - pp) ** 2))),
        "sesgo_pct": float(pp.sum() / yy.sum() - 1) if yy.sum() > 0 else float("nan"),
        "deviancia_poisson": deviancia_poisson(yy, pp),
        "wape_ciudad_hora": wape(ciudad[y].to_numpy(float), ciudad[pred].to_numpy(float)),
        "wape_hora_pico": wape(pico[y].to_numpy(float), pico[pred].to_numpy(float)),
        "wape_top50_estaciones": wape(dt[y].to_numpy(float), dt[pred].to_numpy(float)),
        "n_filas": float(len(d)),
    }
