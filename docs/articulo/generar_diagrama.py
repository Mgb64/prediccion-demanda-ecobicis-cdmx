"""Diagrama de arquitectura para el articulo (docs/articulo/figuras/arquitectura.png)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BG, PANEL, LINE, TXT, MUTED = "#0b0e14", "#141a26", "#2a3347", "#e8ebf4", "#8a93a8"
ACC = {"datos": "#5eead4", "ml": "#818cf8", "ops": "#f9a8d4", "app": "#fbbf24"}

fig, ax = plt.subplots(figsize=(13, 6.2), facecolor=BG)
ax.set_xlim(0, 13)
ax.set_ylim(0, 6.2)
ax.axis("off")


def caja(x, y, w, h, titulo, sub, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=PANEL, ec=color, lw=1.6))
    ax.text(x + w / 2, y + h * 0.64, titulo, color=TXT, ha="center", va="center",
            fontsize=11, fontweight="bold")
    ax.text(x + w / 2, y + h * 0.28, sub, color=MUTED, ha="center", va="center", fontsize=8.3)


def flecha(a, b, color=MUTED, rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, color=color,
                                 lw=1.4, connectionstyle=f"arc3,rad={rad}"))


ax.text(0.2, 5.9, "ECOBICI · MLOps con tiempo simulado", color=TXT, fontsize=15, fontweight="bold")
ax.text(0.2, 5.58, "Cada flecha es un paso reproducible dentro de Docker Compose", color=MUTED, fontsize=9.5)

# fila 1: datos
caja(0.2, 3.9, 2.3, 1.1, "CSV ECOBICI", "70 M viajes · 50 meses\ndescarga con sha256", ACC["datos"])
caja(3.0, 3.9, 2.3, 1.1, "Warehouse Parquet", "silver limpio · cuarentena\ngold: demanda por hora", ACC["datos"])
caja(0.2, 2.35, 2.3, 1.1, "Open-Meteo", "clima horario CDMX", ACC["datos"])
caja(5.8, 3.9, 2.4, 1.1, "Features", "rezagos ≥ 24 h · calendario\nclima · test anti-fuga", ACC["ml"])
caja(8.7, 3.9, 2.2, 1.1, "LightGBM", "objetivo Poisson\nbaselines de referencia", ACC["ml"])

# simulacion
ax.add_patch(FancyBboxPatch((3.0, 0.5), 7.9, 2.9, boxstyle="round,pad=0.02,rounding_size=0.15",
                            fc="none", ec=ACC["ops"], lw=1.4, ls=(0, (5, 4))))
ax.text(3.2, 3.15, "SIMULACIÓN · 1 tick = 1 día", color=ACC["ops"], fontsize=9.5, fontweight="bold")
caja(3.25, 1.65, 1.7, 1.1, "Evaluar", "ayer vs realidad\nWAPE · baselines", ACC["ops"])
caja(5.1, 1.65, 1.7, 1.1, "Drift", "PSI vs muestra\nde entrenamiento", ACC["ops"])
caja(6.95, 1.65, 1.8, 1.1, "¿Reentrenar?", "calendario,\ndegradación o drift", ACC["ops"])
caja(8.9, 1.65, 1.8, 1.1, "Promover", "retador vs campeón\n(mismo conjunto)", ACC["ops"])
caja(5.1, 0.7, 3.6, 0.7, "Predecir D+1", "con el campeón vigente", ACC["ops"])

# MLflow y despliegue
caja(11.3, 3.9, 1.6, 1.1, "MLflow", "runs · registro\nalias champion", ACC["app"])
caja(11.3, 1.65, 1.6, 1.1, "API + tablero", "FastAPI · mapa\nmodelo en acción", ACC["app"])

flecha((2.5, 4.45), (3.0, 4.45))
flecha((2.5, 2.9), (5.9, 3.9), rad=-0.15)
flecha((5.3, 4.45), (5.8, 4.45))
flecha((8.2, 4.45), (8.7, 4.45))
flecha((9.8, 3.9), (9.8, 2.75))
flecha((3.1, 3.9), (4.1, 2.75))
flecha((4.95, 2.2), (5.1, 2.2))
flecha((6.8, 2.2), (6.95, 2.2))
flecha((8.75, 2.2), (8.9, 2.2))
flecha((9.8, 1.65), (8.7, 1.1))
flecha((10.9, 4.45), (11.3, 4.45))
flecha((11.3, 4.2), (10.9, 4.2), color=ACC["app"])
flecha((12.1, 3.9), (12.1, 2.75))
flecha((10.7, 1.05), (12.1, 1.65), rad=0.2)

out = Path(__file__).parent / "figuras" / "arquitectura.png"
fig.savefig(out, dpi=170, facecolor=BG, bbox_inches="tight")
print(out)
