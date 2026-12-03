"""Monitoreo de drift de datos: PSI (Population Stability Index) contra la muestra de entrenamiento.

Regla practica: PSI < 0.1 estable; 0.1-0.25 cambio moderado; > 0.25 cambio importante.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

COLUMNAS_DRIFT = [
    "temp_c",
    "lluvia_mm",
    "lag_168",
    "media_4sem_misma_hora",
    "tot_7d_media",
    "retiros",
]
# El clima se monitorea pero NO dispara reentrenos: su PSI sube por estacionalidad normal.
COLUMNAS_TRIGGER = ["lag_168", "media_4sem_misma_hora", "tot_7d_media", "retiros"]
UMBRAL_PSI = 0.25


def psi(referencia: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    ref = referencia.dropna().to_numpy(float)
    act = actual.dropna().to_numpy(float)
    if len(ref) == 0 or len(act) == 0:
        return float("nan")
    bordes = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(bordes) < 3:  # variable casi constante (p. ej. lluvia casi siempre 0)
        bordes = np.unique(np.concatenate([bordes, [ref.max() + 1e-9]]))
    bordes[0], bordes[-1] = -np.inf, np.inf
    p = np.histogram(ref, bordes)[0] / len(ref)
    q = np.histogram(act, bordes)[0] / len(act)
    p, q = np.clip(p, 1e-4, None), np.clip(q, 1e-4, None)
    return float(np.sum((q - p) * np.log(q / p)))


def drift(referencia: pd.DataFrame, actual: pd.DataFrame) -> dict[str, float]:
    """PSI por columna (referencia = muestra de entrenamiento, actual = ultimos dias)."""
    return {f"psi_{c}": psi(referencia[c], actual[c]) for c in COLUMNAS_DRIFT}
