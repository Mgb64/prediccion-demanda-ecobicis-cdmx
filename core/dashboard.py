"""Genera los datos del tablero interactivo (dashboard/) a partir de la simulacion.

Salidas en dashboard/data/ (se regeneran; no se versionan):
  estaciones.json       estaciones con coordenadas, en el orden de los archivos binarios
  linea_tiempo.json     un registro por dia (metricas, version del modelo, drift, totales por hora)
  momentos.json         momentos clave: reentrenos, episodios de drift, feriados/peores dias
  dias/AAAA-MM-DD.bin   24 h x N estaciones: prediccion (uint16, x100) y demanda real (uint8)

Servir con:  python -m core.dashboard --servir   (http://localhost:8765)
"""

from __future__ import annotations

from datetime import date
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json

import holidays
from loguru import logger
import numpy as np
import pandas as pd
import typer

from core.config import PROJ_ROOT
from core.features import cargar_demanda
from core.monitoring import COLUMNAS_TRIGGER, UMBRAL_PSI
from core.simulation import EVENTOS, METRICAS, PRED
from core.stations import cargar as cargar_estaciones

DASH = PROJ_ROOT / "dashboard"
DATOS = DASH / "data"

# Dias que no son festivo oficial pero mueven la demanda
EXTRAS = {
    date(2025, 11, 2): "Día de Muertos",
    date(2025, 12, 24): "Nochebuena",
    date(2025, 12, 31): "Fin de año",
    date(2026, 4, 2): "Jueves Santo",
    date(2026, 4, 3): "Viernes Santo",
    date(2026, 9, 15): "Grito de Independencia",
}

app = typer.Typer(add_completion=False)


def _momentos(m: pd.DataFrame, ev: pd.DataFrame, fest: dict) -> list[dict]:
    out: list[dict] = []
    for r in ev.itertuples():
        if r.razon == "arranque":
            continue
        camp = "" if pd.isna(r.wape_campeon) else f"{r.wape_campeon:.3f}"
        prom = r.decision == "promovido"
        out.append({
            "tipo": "reentreno",
            "fecha": r.fecha,
            "hora": 20,
            "titulo": f"Reentrenamiento · {str(r.razon).split(' (')[0]}",
            "detalle": (
                f"Retador {r.wape_retador:.3f} vs campeón {camp} (WAPE en la misma validación). "
                + (f"Promovido a v{r.version}." if prom else "Rechazado: no mejora ≥ 1 %.")
            ),
            "ok": bool(prom),
        })  # fmt: skip

    # episodios de drift de demanda (PSI > umbral); dias separados <= 2 se unen
    psi_cols = [f"psi_{c}" for c in COLUMNAS_TRIGGER]
    pico = m[psi_cols].max(axis=1)
    alto = list(m.index[pico > UMBRAL_PSI])
    grupos: list[list[pd.Timestamp]] = []
    for d in alto:
        if grupos and (d - grupos[-1][-1]).days <= 2:
            grupos[-1].append(d)
        else:
            grupos.append([d])
    for g in grupos:
        sub = m.loc[g, psi_cols]
        var = sub.max().idxmax()[4:]
        out.append({
            "tipo": "drift",
            "fecha": str(g[0].date()),
            "hora": 12,
            "titulo": "Drift de datos de demanda",
            "detalle": (
                f"PSI de «{var}» llega a {sub.max().max():.2f} (umbral {UMBRAL_PSI}) "
                f"del {g[0].date()} al {g[-1].date()}: la demanda reciente dejó de parecerse "
                "a la del entrenamiento."
            ),
            "ok": False,
        })  # fmt: skip

    # peores dias del modelo (separados >= 4 dias), con el feriado si lo hay
    elegidos: list[pd.Timestamp] = []
    for d in m["wape"].sort_values(ascending=False).index:
        if all(abs((d - e).days) >= 4 for e in elegidos):
            elegidos.append(d)
        if len(elegidos) == 6:
            break
    for d in sorted(elegidos):
        f = fest.get(d.date())
        out.append({
            "tipo": "error",
            "fecha": str(d.date()),
            "hora": 12,
            "titulo": f"Día difícil{' · ' + f if f else ''}",
            "detalle": (
                f"WAPE {m.loc[d, 'wape']:.2f} del modelo vs {m.loc[d, 'base_media_4sem_wape']:.2f} "
                "del baseline de 4 semanas. Los patrones habituales no aplican."
            ),
            "ok": False,
        })  # fmt: skip
    return sorted(out, key=lambda x: (x["fecha"], x["hora"]))


@app.command()
def main(
    servir: bool = typer.Option(False, "--servir", help="Levanta el tablero tras generar datos"),
    puerto: int = 8765,
    host: str = typer.Option("127.0.0.1", help="0.0.0.0 para exponerlo (p. ej. en Docker)"),
) -> None:
    """Construye dashboard/data/ y, opcionalmente, sirve el tablero."""
    est_all = cargar_estaciones()
    m = pd.read_csv(METRICAS, parse_dates=["fecha"]).set_index("fecha")
    m = m.dropna(subset=["wape"])
    ev = pd.DataFrame([json.loads(ln) for ln in EVENTOS.read_text().splitlines() if ln.strip()])
    dias = list(m.index)

    pred = pd.concat(
        [pd.read_parquet(PRED / f"dia={d.date()}.parquet").assign(dia=d) for d in dias]
    )
    visibles = sorted(set(pred["estacion"]) & set(est_all), key=lambda x: (len(x), x))
    idx = {e: i for i, e in enumerate(visibles)}
    n_est = len(visibles)
    logger.info(
        f"{n_est} estaciones con coordenadas de {pred['estacion'].nunique()} en la simulacion"
    )

    (DATOS / "dias").mkdir(parents=True, exist_ok=True)
    real = cargar_demanda(dias[0], dias[-1] + pd.Timedelta(days=1))
    real["dia"] = real["hora"].dt.normalize()
    fest = dict(holidays.Mexico(years={d.year for d in dias}, language="es"))
    fest.update(EXTRAS)
    linea = []
    for d in dias:
        p = pred[pred["dia"] == d]
        r = real[real["dia"] == d]
        h_p = p["hora"].dt.hour.to_numpy()
        h_r = r["hora"].dt.hour.to_numpy()
        a_pred = np.zeros((24, n_est), dtype=np.float32)
        a_real = np.zeros((24, n_est), dtype=np.float32)
        a_base = np.zeros(24, dtype=np.float32)
        for e, h, v in zip(p["estacion"], h_p, p["pred"], strict=True):
            if e in idx:
                a_pred[h, idx[e]] = v
        for e, h, v in zip(r["estacion"], h_r, r["retiros"], strict=True):
            if e in idx:
                a_real[h, idx[e]] = v
        for h, v in p.groupby(h_p)["base_media_4sem"].sum().items():
            a_base[h] = v
        blob = (np.clip(a_pred * 100, 0, 65535).astype("<u2").tobytes()
                + np.clip(a_real, 0, 255).astype("u1").tobytes())  # fmt: skip
        (DATOS / "dias" / f"{d.date()}.bin").write_bytes(blob)

        tot_p = p.groupby(h_p)["pred"].sum().reindex(range(24), fill_value=0)
        tot_r = r.groupby(h_r)["retiros"].sum().reindex(range(24), fill_value=0)
        fila = m.loc[d]
        linea.append({
            "f": str(d.date()),
            "v": str(p["version"].iloc[0]),
            "wape": round(float(fila["wape"]), 4),
            "b4": round(float(fila["base_media_4sem_wape"]), 4),
            "bp": round(float(fila["base_semana_ant_wape"]), 4),
            "wape_ciudad": round(float(fila["wape_ciudad_hora"]), 4),
            "psi": {c: round(float(fila[f"psi_{c}"]), 3) for c in COLUMNAS_TRIGGER + ["temp_c", "lluvia_mm"]},
            "fest": fest.get(d.date()),
            "ciudad": {
                "p": [round(float(x), 1) for x in tot_p],
                "r": [int(x) for x in tot_r],
                "b": [round(float(x), 1) for x in a_base],
            },
        })  # fmt: skip

    (DATOS / "estaciones.json").write_text(
        json.dumps(
            [
                {
                    "id": e,
                    "n": est_all[e]["nombre"],
                    "lat": est_all[e]["lat"],
                    "lon": est_all[e]["lon"],
                }
                for e in visibles
            ],
            ensure_ascii=False,
        )
    )
    (DATOS / "linea_tiempo.json").write_text(
        json.dumps(
            {"umbral_psi": UMBRAL_PSI, "n_estaciones": n_est, "dias": linea}, ensure_ascii=False
        )
    )
    mom = _momentos(m, ev, fest)
    (DATOS / "momentos.json").write_text(json.dumps(mom, ensure_ascii=False))
    mb = sum(f.stat().st_size for f in DATOS.rglob("*") if f.is_file()) / 1e6
    logger.info(f"{len(linea)} dias, {len(mom)} momentos clave, {mb:.1f} MB en {DATOS}")

    if servir:
        handler = partial(SimpleHTTPRequestHandler, directory=str(DASH))
        logger.info(f"Tablero en http://localhost:{puerto}  (Ctrl+C para salir)")
        ThreadingHTTPServer((host, puerto), handler).serve_forever()


if __name__ == "__main__":
    app()
