"""Entrenamiento y evaluacion de un modelo de demanda (LightGBM, objetivo Poisson).

Entrenar "a la fecha D" usa SOLO datos con hora < D+1 (hasta el cierre del dia D):
  - entrenamiento: los `dias_ventana - dias_valid` dias anteriores a la validacion
  - validacion:    los ultimos `dias_valid` dias hasta D (nunca vistos por el modelo)
"""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import pandas as pd

from core.features import (
    FEATURES,
    FEATURES_NUM,
    TARGET,
    cargar_clima,
    cargar_demanda,
    construir_features,
)
from core.modeling.metrics import evaluar

PARAMS = {
    "objective": "poisson",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "num_threads": 4,
    "verbose": -1,
    "seed": 42,
}
N_ARBOLES = 300
BASELINES = {"base_semana_ant": "lag_168", "base_media_4sem": "media_4sem_misma_hora"}


@dataclass
class Entrenado:
    booster: lgb.Booster
    metricas_valid: dict[str, float]
    valid: pd.DataFrame  # filas de validacion con prediccion y baselines
    train_ini: pd.Timestamp
    train_fin: pd.Timestamp
    valid_ini: pd.Timestamp
    valid_fin: pd.Timestamp
    n_train: int
    referencia: pd.DataFrame  # muestra del entrenamiento: base para medir drift


def _preparar(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    X["estacion"] = X["estacion"].astype("category")
    return X


def predecir(booster: lgb.Booster, X: pd.DataFrame) -> pd.Series:
    return pd.Series(booster.predict(_preparar(X)[FEATURES]), index=X.index)


def evaluar_valid(booster: lgb.Booster, valid: pd.DataFrame) -> dict[str, float]:
    v = valid.copy()
    v["pred"] = predecir(booster, v)
    out = {f"valid_{k}": x for k, x in evaluar(v, "pred").items()}
    for nombre, col in BASELINES.items():
        out.update({f"{nombre}_{k}": x for k, x in evaluar(v, col).items() if k == "wape"})
    return out


def entrenar(fin_dia: pd.Timestamp, dias_ventana: int = 120, dias_valid: int = 7) -> Entrenado:
    """Entrena con datos hasta el cierre de `fin_dia` (inclusive)."""
    fin_dia = fin_dia.normalize()
    ini = fin_dia - pd.Timedelta(days=dias_ventana - 1)
    valid_ini = fin_dia - pd.Timedelta(days=dias_valid - 1)
    dem = cargar_demanda(ini - pd.Timedelta(days=28), fin_dia + pd.Timedelta(days=1))
    X = construir_features(dem, cargar_clima(), ini, fin_dia)
    X = X.dropna(subset=[TARGET, "lag_168"])
    tr = X[X["hora"] < valid_ini]
    va = X[X["hora"] >= valid_ini].copy()
    dtrain = lgb.Dataset(_preparar(tr)[FEATURES], tr[TARGET], categorical_feature=["estacion"])
    booster = lgb.train(PARAMS, dtrain, num_boost_round=N_ARBOLES)
    va["pred"] = predecir(booster, va)
    return Entrenado(
        booster=booster,
        metricas_valid=evaluar_valid(booster, va),
        valid=va,
        train_ini=ini,
        train_fin=valid_ini - pd.Timedelta(hours=1),
        valid_ini=valid_ini,
        valid_fin=fin_dia + pd.Timedelta(hours=23),
        n_train=len(tr),
        referencia=tr.sample(min(60_000, len(tr)), random_state=0)[[*FEATURES_NUM, TARGET]],
    )
