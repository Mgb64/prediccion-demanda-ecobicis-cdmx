"""Seguimiento de experimentos y registro de modelos con MLflow.

Backend por defecto: SQLite local (data/mlflow/). En Docker se usa MLFLOW_TRACKING_URI=http://mlflow:5000.
El modelo "campeon" es el que tiene el alias `champion`; los retadores quedan registrados
(con alias `challenger_rechazado` o sin alias) para auditar cada decision.
"""

from __future__ import annotations

import math
import os

import lightgbm as lgb
import mlflow
from mlflow import MlflowClient

from core.config import DATA_DIR

NOMBRE_MODELO = "ecobici_demanda"
EXPERIMENTO = "ecobici-demanda"
ALIAS_CAMPEON = "champion"


def iniciar() -> MlflowClient:
    base = DATA_DIR / "mlflow"
    base.mkdir(parents=True, exist_ok=True)
    uri = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{base / 'mlflow.db'}")
    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(EXPERIMENTO) is None:
        kwargs = (
            {} if uri.startswith("http") else {"artifact_location": (base / "artifacts").as_uri()}
        )
        mlflow.create_experiment(EXPERIMENTO, **kwargs)
    mlflow.set_experiment(EXPERIMENTO)
    return MlflowClient()


def registrar(
    booster: lgb.Booster,
    params: dict,
    metricas: dict[str, float],
    tags: dict[str, str],
) -> str:
    """Registra un modelo entrenado como nueva version; devuelve el numero de version."""
    with mlflow.start_run(run_name=f"entrenamiento_{tags.get('fin_dia', '')}", nested=True):
        mlflow.log_params({k: str(v) for k, v in params.items()})
        mlflow.log_metrics({k: v for k, v in metricas.items() if not math.isnan(v)})
        mlflow.set_tags(tags)
        info = mlflow.lightgbm.log_model(
            booster, name="modelo", registered_model_name=NOMBRE_MODELO
        )
    version = str(info.registered_model_version)
    for k, v in tags.items():  # trazabilidad: la version del modelo recuerda como se entreno
        MlflowClient().set_model_version_tag(NOMBRE_MODELO, version, k, v)
    return version


def promover(version: str) -> None:
    MlflowClient().set_registered_model_alias(NOMBRE_MODELO, ALIAS_CAMPEON, version)


def version_campeona() -> str | None:
    try:
        return str(MlflowClient().get_model_version_by_alias(NOMBRE_MODELO, ALIAS_CAMPEON).version)
    except mlflow.exceptions.MlflowException:
        return None


def cargar(version: str) -> lgb.Booster:
    return mlflow.lightgbm.load_model(f"models:/{NOMBRE_MODELO}/{version}")
