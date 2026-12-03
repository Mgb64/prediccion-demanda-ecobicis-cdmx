"""API de inferencia (FastAPI): sirve el modelo `champion` del registro de MLflow.

  GET  /salud    -> estado del servicio
  GET  /modelo   -> version campeona y su etiqueta de entrenamiento
  POST /predecir -> {"fecha": "2026-10-15", "top": 10} demanda esperada por estacion-hora

La API recarga el modelo si el alias `champion` cambia (p. ej. tras un reentrenamiento promovido).
"""

from __future__ import annotations

from datetime import date

from fastapi import FastAPI, HTTPException
from mlflow import MlflowClient
import pandas as pd
from pydantic import BaseModel, Field

from core.features import GOLD
from core.modeling import registry
from core.modeling.predict import predecir_dia

app = FastAPI(title="ECOBICI - pronostico de demanda", version="0.1.0")
_cache: dict[str, object] = {}


class Peticion(BaseModel):
    fecha: date = Field(description="Dia a pronosticar (AAAA-MM-DD)")
    estaciones: list[str] | None = Field(None, description="Filtra por estaciones")
    top: int | None = Field(
        None, ge=1, le=700, description="Solo las N estaciones con mas demanda"
    )


def _modelo():
    registry.iniciar()
    version = registry.version_campeona()
    if version is None:
        raise HTTPException(503, "No hay modelo campeon en el registro; ejecuta la simulacion.")
    if _cache.get("version") != version:
        _cache.update(version=version, booster=registry.cargar(version))
    return _cache["booster"], version


def _ultimo_dato() -> pd.Timestamp:
    import duckdb

    return pd.Timestamp(duckdb.execute(f"select max(hora) from '{GOLD}'").fetchone()[0])


@app.get("/salud")
def salud() -> dict[str, str]:
    return {"estado": "ok"}


@app.get("/modelo")
def modelo() -> dict[str, object]:
    _, version = _modelo()
    mv = MlflowClient().get_model_version(registry.NOMBRE_MODELO, version)
    return {"nombre": registry.NOMBRE_MODELO, "version": version, "etiquetas": mv.tags}


@app.post("/predecir")
def predecir(p: Peticion) -> dict[str, object]:
    booster, version = _modelo()
    dia = pd.Timestamp(p.fecha)
    ultimo = _ultimo_dato()
    if dia > ultimo.normalize() + pd.Timedelta(days=1):
        raise HTTPException(
            422, f"Solo se pronostica hasta el dia siguiente al ultimo dato ({ultimo.date()})."
        )
    df = predecir_dia(booster, dia)
    if p.estaciones:
        df = df[df["estacion"].isin(p.estaciones)]
    if p.top:
        top = df.groupby("estacion")["pred"].sum().nlargest(p.top).index
        df = df[df["estacion"].isin(top)]
    return {
        "fecha": str(p.fecha),
        "version_modelo": version,
        "n_filas": len(df),
        "demanda_total_esperada": round(float(df["pred"].sum()), 1),
        "predicciones": [
            {
                "estacion": r.estacion,
                "hora": r.hora.isoformat(),
                "retiros_esperados": round(r.pred, 3),
            }
            for r in df.itertuples()
        ],
    }
