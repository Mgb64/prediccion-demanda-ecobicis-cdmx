"""Figuras y resumen de la simulacion (data/simulation -> reports/)."""

from __future__ import annotations

import json

from loguru import logger
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import typer

from core.config import FIGURES_DIR, REPORTS_DIR
from core.monitoring import UMBRAL_PSI
from core.simulation import EVENTOS, METRICAS

app = typer.Typer(add_completion=False)


def _eventos() -> pd.DataFrame:
    filas = [json.loads(ln) for ln in EVENTOS.read_text().splitlines() if ln.strip()]
    e = pd.DataFrame(filas)
    e["fecha"] = pd.to_datetime(e["fecha"])
    return e


def _marcar(ax: plt.Axes, ev: pd.DataFrame) -> None:
    for _, r in ev[ev["razon"] != "arranque"].iterrows():
        ax.axvline(
            r["fecha"],
            color="tab:green" if r["decision"] == "promovido" else "tab:gray",
            ls="--",
            lw=1,
            alpha=0.8,
        )


@app.command()
def main() -> None:
    """Genera 3 figuras y reports/resumen_simulacion.md."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(METRICAS, parse_dates=["fecha"]).set_index("fecha")
    ev = _eventos()
    ev_t = ev[ev["tipo"] == "reentrenamiento"]
    ev_m = m.dropna(subset=["wape"])

    # 1) error a lo largo del tiempo (media movil de 7 dias)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for col, et in [
        ("wape", "Modelo (LightGBM)"),
        ("base_media_4sem_wape", "Baseline: media 4 semanas"),
        ("base_semana_ant_wape", "Baseline: semana anterior"),
    ]:
        ax.plot(ev_m[col].rolling(7).mean(), label=et, lw=2 if col == "wape" else 1.2)
    _marcar(ax, ev_t)
    ax.set(title="WAPE por estacion-hora (media movil 7 d). Lineas: reentrenos "
           "(verde = promovido, gris = rechazado)", ylabel="WAPE (menor es mejor)")  # fmt: skip
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "wape_en_el_tiempo.png", dpi=140)

    # 2) habilidad frente al baseline
    fig, ax = plt.subplots(figsize=(11, 3.8))
    hab = 1 - ev_m["wape"] / ev_m["base_media_4sem_wape"]
    ax.plot(hab, lw=0.8, alpha=0.5)
    ax.plot(hab.rolling(7).mean(), lw=2)
    ax.axhline(0, color="k", lw=0.8)
    _marcar(ax, ev_t)
    ax.set(title="Mejora relativa vs baseline de media 4 semanas (>0: el modelo aporta valor)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "habilidad_vs_baseline.png", dpi=140)

    # 3) drift
    fig, ax = plt.subplots(figsize=(11, 3.8))
    for c in [c for c in m.columns if c.startswith("psi_") and c != "psi_max"]:
        ax.plot(m[c], lw=1, label=c[4:])
    ax.axhline(UMBRAL_PSI, color="r", ls=":", label=f"umbral {UMBRAL_PSI}")
    ax.set(title="Drift: PSI de la ultima semana vs muestra de entrenamiento", yscale="symlog")
    ax.legend(ncol=4, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "drift_psi.png", dpi=140)

    # resumen en markdown
    media = ev_m[
        ["wape", "base_media_4sem_wape", "base_semana_ant_wape", "mae", "rmse", "sesgo_pct",
         "wape_ciudad_hora", "wape_hora_pico", "wape_top50_estaciones", "cobertura_demanda"]
    ].mean()  # fmt: skip
    ev_r = ev_t[ev_t["razon"] != "arranque"]  # sin el entrenamiento inicial
    prom = ev_r[ev_r["decision"] == "promovido"]
    txt = [
        "# Resumen de la simulacion\n",
        (
            f"Periodo evaluado: {ev_m.index.min().date()} a {ev_m.index.max().date()} "
            f"({len(ev_m)} dias).\n"
        ),
        "| Metrica (promedio diario) | Valor |\n|---|---|",
        f"| WAPE modelo (estacion-hora) | {media['wape']:.3f} |",
        f"| WAPE baseline media 4 semanas | {media['base_media_4sem_wape']:.3f} |",
        f"| WAPE baseline semana anterior | {media['base_semana_ant_wape']:.3f} |",
        f"| Mejora vs media 4 sem | {1 - media['wape'] / media['base_media_4sem_wape']:.1%} |",
        f"| Mejora vs semana anterior | {1 - media['wape'] / media['base_semana_ant_wape']:.1%} |",
        f"| MAE (retiros/estacion-hora) | {media['mae']:.3f} |",
        f"| RMSE | {media['rmse']:.3f} |",
        f"| Sesgo (pronostico/real - 1) | {media['sesgo_pct']:+.1%} |",
        f"| WAPE total ciudad por hora | {media['wape_ciudad_hora']:.3f} |",
        f"| WAPE horas pico | {media['wape_hora_pico']:.3f} |",
        f"| WAPE top-50 estaciones | {media['wape_top50_estaciones']:.3f} |",
        f"| Cobertura de demanda (estaciones activas) | {media['cobertura_demanda']:.1%} |",
        (
            f"\nEntrenamiento inicial + {len(ev_r)} reentrenamientos "
            f"(promovidos {len(prom)}, rechazados {len(ev_r) - len(prom)}).\n"
        ),
        "| Fecha | Razon | Decision | WAPE retador | WAPE campeon | Baseline 4 sem |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in ev_t.iterrows():
        txt.append(
            f"| {r['fecha'].date()} | {r['razon']} | {r['decision']} | {r['wape_retador']} | "
            f"{r.get('wape_campeon')} | {r['baseline_4sem']} |"
        )
    out = REPORTS_DIR / "resumen_simulacion.md"
    out.write_text("\n".join(txt) + "\n")
    logger.info(f"Escrito {out} y figuras en {FIGURES_DIR}")


if __name__ == "__main__":
    app()
