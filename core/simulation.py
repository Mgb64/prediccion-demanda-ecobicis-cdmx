"""Simulacion de produccion a traves del tiempo (un tick = un dia).

Al cierre de cada dia D el sistema:
  1. evalua la prediccion que habia hecho para D contra la demanda real (ya disponible);
  2. mide drift de datos (PSI) de la ultima semana contra la muestra de entrenamiento;
  3. decide si reentrena: por calendario, por degradacion del error o por drift;
  4. si reentrena, compara retador vs campeon en los mismos dias de validacion y promueve
     solo si mejora (>= MIN_MEJORA en WAPE); todo queda registrado en MLflow;
  5. con el campeon vigente predice la demanda por estacion-hora de D+1 y la guarda.

El reloj nunca lee datos con hora >= D+1 (ver core.features.cargar_demanda).

Salidas en data/simulation/: predicciones/dia=*.parquet, metricas_diarias.csv, eventos.jsonl,
estado.json, referencia.parquet.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil

from loguru import logger
import mlflow
import pandas as pd
import typer

from core.config import DATA_DIR
from core.features import (
    TARGET,
    cargar_clima,
    cargar_demanda,
    construir_features,
)
from core.modeling import registry
from core.modeling.metrics import evaluar
from core.modeling.predict import predecir_dia
from core.modeling.train import BASELINES, PARAMS, entrenar, evaluar_valid
from core.monitoring import COLUMNAS_TRIGGER, UMBRAL_PSI, drift

SIM = Path(os.getenv("SIM_DIR", str(DATA_DIR / "simulation")))  # en Docker: volumen propio
PRED = SIM / "predicciones"
METRICAS = SIM / "metricas_diarias.csv"
EVENTOS = SIM / "eventos.jsonl"
ESTADO = SIM / "estado.json"
REFERENCIA = SIM / "referencia.parquet"

REENTRENO_DIAS = 30  # calendario
DEGRADACION = 0.0  # habilidad (1 - WAPE modelo / WAPE baseline 4 sem) de 7 dias por debajo de esto
ENFRIAMIENTO_DIAS = 7  # minimo entre reentrenamientos disparados por degradacion/drift
MIN_MEJORA = 0.01  # el retador debe mejorar >= 1 % (relativo) el WAPE de validacion

app = typer.Typer(add_completion=False)


def _evento(fecha: pd.Timestamp, tipo: str, **datos: object) -> None:
    fila = {"fecha": str(fecha.date()), "tipo": tipo, **datos}
    with EVENTOS.open("a") as f:
        f.write(json.dumps(fila, default=str) + "\n")
    logger.info(f"[{fecha.date()}] {tipo}: {datos}")


def _leer_estado() -> dict:
    return json.loads(ESTADO.read_text()) if ESTADO.exists() else {}


def _guardar_estado(e: dict) -> None:
    ESTADO.write_text(json.dumps(e, indent=2, default=str))


def evaluar_dia(dia: pd.Timestamp) -> dict[str, float] | None:
    """Compara la prediccion hecha para `dia` con la demanda real. None si no hubo prediccion."""
    f = PRED / f"dia={dia.date()}.parquet"
    if not f.exists():
        return None
    p = pd.read_parquet(f)
    real = cargar_demanda(dia, dia + pd.Timedelta(days=1)).rename(columns={"retiros": TARGET})
    d = p.merge(real, on=["estacion", "hora"], how="left")
    cubierto = d[TARGET].sum()
    d[TARGET] = d[TARGET].fillna(0.0)  # sin retiros registrados = demanda 0
    m = evaluar(d, "pred")
    for nombre in BASELINES:
        m[f"{nombre}_wape"] = evaluar(d, nombre)["wape"]
    m["cobertura_demanda"] = float(cubierto / real["retiros"].sum()) if len(real) else float("nan")
    m["version_modelo"] = p["version"].iloc[0]
    return m


def _habilidad_reciente(filas: list[dict], dias: int = 7) -> float | None:
    """1 - WAPE(modelo)/WAPE(baseline 4 sem) en los ultimos `dias` dias evaluados.

    Es relativa al baseline: un feriado sube el error de ambos y no dispara reentrenos.
    """
    m = pd.DataFrame(filas)
    if "wape" not in m:  # aun no hay ninguna prediccion evaluada
        return None
    m = m.dropna(subset=["wape"]).tail(dias)
    if len(m) < dias:
        return None
    return float(1 - m["wape"].mean() / m["base_media_4sem_wape"].mean())


def _features_conocidos(dia: pd.Timestamp, dias: int) -> pd.DataFrame:
    ini = dia - pd.Timedelta(days=dias - 1)
    dem = cargar_demanda(ini - pd.Timedelta(days=28), dia + pd.Timedelta(days=1))
    return construir_features(dem, cargar_clima(), ini, dia)


def _reentrenar(dia: pd.Timestamp, razon: str, estado: dict, booster) -> tuple[object, dict]:
    """Entrena un retador, lo compara con el campeon y lo promueve solo si mejora."""
    cand = entrenar(dia)
    m_cand = cand.metricas_valid
    w_cand = m_cand["valid_wape"]
    if booster is not None:
        w_camp = evaluar_valid(booster, cand.valid)["valid_wape"]
    else:
        w_camp = float("inf")
    mejora = 1 - w_cand / w_camp if w_camp != float("inf") else float("nan")
    base = m_cand["base_media_4sem_wape"]
    promueve = (booster is None and w_cand < base) or (
        booster is not None and mejora >= MIN_MEJORA
    )
    tags = {
        "fin_dia": str(dia.date()),
        "razon": razon,
        "train": f"{cand.train_ini.date()}..{cand.train_fin.date()}",
        "valid": f"{cand.valid_ini.date()}..{cand.valid_fin.date()}",
        "decision": "promovido" if promueve else "rechazado",
    }
    metricas = {
        **m_cand,
        "wape_campeon_misma_valid": w_camp if w_camp != float("inf") else float("nan"),
    }
    version = registry.registrar(cand.booster, PARAMS, metricas, tags)
    _evento(
        dia,
        "reentrenamiento",
        razon=razon,
        version=version,
        wape_retador=round(w_cand, 4),
        wape_campeon=None if w_camp == float("inf") else round(w_camp, 4),
        baseline_4sem=round(base, 4),
        decision=tags["decision"],
    )
    if promueve:
        registry.promover(version)
        cand.referencia.to_parquet(REFERENCIA)
        estado.update(campeon=version, valid_wape=w_cand)
        booster = cand.booster
    estado["ultimo_entrenamiento"] = str(dia.date())
    return booster, estado


@app.command()
def main(
    inicio: str = typer.Option("2025-11-01", help="Primer dia simulado AAAA-MM-DD"),
    fin: str = typer.Option("2026-10-31", help="Ultimo dia simulado"),
    reiniciar: bool = typer.Option(False, "--reiniciar", help="Borra la simulacion previa"),
) -> None:
    """Simula la operacion diaria de inicio a fin (reanuda si ya hay avance)."""
    if reiniciar and SIM.exists():
        shutil.rmtree(SIM)
    PRED.mkdir(parents=True, exist_ok=True)
    registry.iniciar()
    t0, t1 = pd.Timestamp(inicio), pd.Timestamp(fin)
    estado = _leer_estado()
    if estado.get("ultimo_dia"):
        t0 = max(t0, pd.Timestamp(estado["ultimo_dia"]) + pd.Timedelta(days=1))

    filas = pd.read_csv(METRICAS).to_dict("records") if METRICAS.exists() else []
    booster = registry.cargar(estado["campeon"]) if estado.get("campeon") else None
    with mlflow.start_run(run_name=f"simulacion_{t0.date()}_{t1.date()}"):
        mlflow.log_params({"inicio": str(t0.date()), "fin": str(t1.date()), 
            "reentreno_dias": REENTRENO_DIAS, "degradacion": DEGRADACION,
            "umbral_psi": UMBRAL_PSI, "min_mejora": MIN_MEJORA})  # fmt: skip
        if booster is None:
            dia0 = t0 - pd.Timedelta(days=1)
            booster, estado = _reentrenar(dia0, "arranque", estado, None)
            if not estado.get("campeon"):
                raise RuntimeError("El modelo inicial no supera al baseline; revisa los datos.")
        for k, dia in enumerate(pd.date_range(t0, t1)):
            fila: dict[str, object] = {"fecha": str(dia.date())}
            m = evaluar_dia(dia)
            if m:
                fila.update(m)
            # drift de la ultima semana frente al entrenamiento del campeon
            psi = drift(pd.read_parquet(REFERENCIA), _features_conocidos(dia, 7))
            fila.update(psi)
            psi_max = max(
                v for k_, v in psi.items() if k_[4:] in COLUMNAS_TRIGGER and not pd.isna(v)
            )
            fila["psi_max"] = psi_max
            filas.append(fila)
            pd.DataFrame(filas).to_csv(METRICAS, index=False)
            mlflow.log_metrics(
                {k_: v for k_, v in fila.items() if isinstance(v, float) and not pd.isna(v)},
                step=k,
            )

            # decision de reentrenamiento
            ult = pd.Timestamp(estado["ultimo_entrenamiento"])
            dias_desde = (dia - ult).days
            hab7 = _habilidad_reciente(filas)
            razon = None
            if dias_desde >= REENTRENO_DIAS:
                razon = "calendario"
            elif dias_desde >= ENFRIAMIENTO_DIAS:
                if hab7 is not None and hab7 < DEGRADACION:
                    razon = f"degradacion (habilidad 7d {hab7:.3f} < {DEGRADACION})"
                elif psi_max > UMBRAL_PSI:
                    razon = f"drift (PSI max {psi_max:.2f})"
            if razon:
                booster, estado = _reentrenar(dia, razon, estado, booster)

            # prediccion de D+1 con el campeon vigente
            if dia < t1:
                manana = dia + pd.Timedelta(days=1)
                out = predecir_dia(booster, manana)
                out["version"] = estado["campeon"]
                out.to_parquet(PRED / f"dia={manana.date()}.parquet", index=False)
            estado["ultimo_dia"] = str(dia.date())
            _guardar_estado(estado)
            if dia.day == 1 or dia == t1:
                logger.info(
                    f"[{dia.date()}] ok | modelo v{estado['campeon']} | WAPE {fila.get('wape')}"
                )


if __name__ == "__main__":
    app()
