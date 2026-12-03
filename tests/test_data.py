"""Pruebas de las piezas criticas: metricas, drift, features sin fuga y utilidades de datos."""

import numpy as np
import pandas as pd

from core.dataset import inferir_periodo
from core.features import FEATURES_NUM, construir_features
from core.modeling.metrics import evaluar, wape
from core.monitoring import psi


def _demanda_sintetica(dias: int = 40) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(0)
    horas = pd.date_range("2026-01-01", periods=dias * 24, freq="h")
    d = pd.DataFrame(
        [(e, h, int(rng.poisson(3))) for e in ("1", "2") for h in horas],
        columns=["estacion", "hora", "retiros"],
    )
    clima = pd.DataFrame(
        {"hora": horas, "temp_c": 18.0, "humedad_pct": 50.0, "lluvia_mm": 0.0, "viento_kmh": 5.0}
    )
    return d, clima


def test_wape_perfecto_y_conocido():
    y = np.array([2.0, 4.0, 0.0, 4.0])
    assert wape(y, y) == 0
    assert wape(y, np.zeros(4)) == 1.0  # predecir 0 siempre = 100 % de error


def test_evaluar_devuelve_metricas_esperadas():
    df = pd.DataFrame(
        {
            "estacion": ["1", "1"],
            "hora": pd.to_datetime(["2026-01-01 08:00", "2026-01-01 09:00"]),
            "retiros": [3.0, 5.0],
            "pred": [3.0, 5.0],
        }
    )
    m = evaluar(df, "pred")
    assert m["wape"] == 0 and m["mae"] == 0 and m["sesgo_pct"] == 0


def test_psi_identica_cercana_a_cero_y_detecta_cambio():
    rng = np.random.default_rng(1)
    a = pd.Series(rng.normal(0, 1, 5000))
    assert psi(a, pd.Series(rng.normal(0, 1, 5000))) < 0.05
    assert psi(a, pd.Series(rng.normal(3, 1, 5000))) > 0.25


def test_features_no_usan_el_futuro():
    """Cambiar la demanda del dia objetivo NO debe cambiar ninguna feature de ese dia."""
    d, clima = _demanda_sintetica()
    dia = pd.Timestamp("2026-02-05")
    base = construir_features(d, clima, dia, dia)

    futuro = d.copy()
    futuro.loc[futuro["hora"] >= dia, "retiros"] += 1000
    alterado = construir_features(futuro, clima, dia, dia)

    pd.testing.assert_frame_equal(
        base[["estacion", "hora", *FEATURES_NUM]].reset_index(drop=True),
        alterado[["estacion", "hora", *FEATURES_NUM]].reset_index(drop=True),
    )


def test_features_en_produccion_dejan_target_desconocido():
    d, clima = _demanda_sintetica()
    dia = pd.Timestamp("2026-02-05")
    X = construir_features(d[d["hora"] < dia], clima, dia, dia, conocido_hasta=dia)
    assert X["retiros"].isna().all() and len(X) == 2 * 24


def test_inferir_periodo_de_nombres_de_archivo():
    base = "https://ecobici.cdmx.gob.mx/wp-content/uploads"
    assert inferir_periodo(f"{base}/2024/02/ecobici_2024_enero.csv") == "2024-01"
    assert inferir_periodo(f"{base}/2023/10/ecobici_2022_10.csv") == "2022-10"
    assert inferir_periodo(f"{base}/2026/09/public_data_web_2026-08_2.csv") == "2026-08"
    assert inferir_periodo(f"{base}/2025/11/2025-10-1.csv") == "2025-10"
