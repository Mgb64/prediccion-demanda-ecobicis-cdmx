"""Inferencia: demanda esperada por estacion-hora para un dia, usando solo datos anteriores a el."""

from __future__ import annotations

import lightgbm as lgb
import pandas as pd

from core.features import cargar_clima, cargar_demanda, construir_features
from core.modeling.train import BASELINES, predecir


def predecir_dia(booster: lgb.Booster, dia: pd.Timestamp) -> pd.DataFrame:
    """Prediccion para las 24 h de `dia`, con la informacion disponible al inicio de ese dia."""
    dia = dia.normalize()
    dem = cargar_demanda(dia - pd.Timedelta(days=28), dia)
    X = construir_features(dem, cargar_clima(), dia, dia, conocido_hasta=dia)
    out = X[["estacion", "hora", *BASELINES.values()]].rename(
        columns={v: k for k, v in BASELINES.items()}
    )
    out["pred"] = predecir(booster, X).to_numpy()
    return out
