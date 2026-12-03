"""Warehouse en Parquet: raw (CSV) -> silver (viajes limpios) -> gold (demanda por estacion-hora).

Se asume que esta capa ya existe "en produccion"; el resto del proyecto (simulacion, modelo)
solo lee de data/warehouse/. Lo que no se puede usar se envia a cuarentena con su motivo,
nunca se corrige en silencio.

  data/warehouse/silver/viajes/periodo=AAAA-MM/viajes.parquet
  data/warehouse/quarantine/periodo=AAAA-MM/rechazados.parquet
  data/warehouse/gold/demanda_hora.parquet     (estacion, hora, retiros)
  data/warehouse/reportes/silver_build.csv     (conteos por periodo)
"""

from __future__ import annotations

import csv
from datetime import date
from pathlib import Path

import duckdb
from loguru import logger
import typer

from core.config import DATA_DIR, RAW_DATA_DIR

WAREHOUSE = DATA_DIR / "warehouse"
SILVER = WAREHOUSE / "silver" / "viajes"
QUARANTINE = WAREHOUSE / "quarantine"
GOLD = WAREHOUSE / "gold" / "demanda_hora.parquet"
REPORTE = WAREHOUSE / "reportes" / "silver_build.csv"

COLUMNAS_CSV = "{'g':'varchar','edad':'varchar','bici':'varchar','er':'varchar','fr':'varchar','hr':'varchar','ea':'varchar','fa':'varchar','ha':'varchar'}"
FORMATOS_TS = [
    "%d/%m/%y %H:%M:%S",  # 2022-09: anio de 2 digitos (va antes: %Y aceptaria '22' como anio 22)
    "%d/%m/%y %H:%M:%S.%f",
    "%d/%m/%Y %H:%M:%S",
    "%d/%m/%Y %H:%M:%S.%f",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M:%S.%f",
]

app = typer.Typer(add_completion=False)


def _periodos() -> list[str]:
    return sorted(p.stem for p in RAW_DATA_DIR.glob("20??-??.csv"))


def _estacion(col: str) -> str:
    """'001' -> '1'; '271-272' -> '271-272' (estacion doble: se conserva la etiqueta)."""
    return (
        f"nullif(array_to_string(list_transform(string_split(trim({col}), '-'), "
        f"lambda x: coalesce(nullif(ltrim(trim(x), '0'), ''), '0')), '-'), '')"
    )


def construir_periodo(con: duckdb.DuckDBPyConnection, periodo: str) -> dict[str, object]:
    """Limpia un CSV mensual y escribe su particion silver y su cuarentena."""
    anio, mes = map(int, periodo.split("-"))
    ini = date(anio, mes, 1)
    sig = date(anio + (mes == 12), mes % 12 + 1, 1)
    fmts = str(FORMATOS_TS)
    csv_path = RAW_DATA_DIR / f"{periodo}.csv"

    con.execute(f"""
        create or replace temp table crudo as
        select * from read_csv('{csv_path}', header=true, skip=0, delim=',', quote='"', escape='"',
            all_varchar=true, strict_mode=false, null_padding=true, columns={COLUMNAS_CSV})
    """)
    con.execute(f"""
        create or replace temp table limpio as
        select
            case when upper(trim(g)) in ('M','F','O') then upper(trim(g)) else 'ND' end as genero,
            case when try_cast(edad as double) between 10 and 100
                 then try_cast(edad as double) end as edad,
            trim(bici) as bici,
            {_estacion("er")} as estacion_retiro,
            try_strptime(trim(fr) || ' ' || trim(hr), {fmts}) as ts_retiro,
            {_estacion("ea")} as estacion_arribo,
            try_strptime(trim(fa) || ' ' || trim(ha), {fmts}) as ts_arribo
        from crudo
    """)
    con.execute(f"""
        create or replace temp table etiquetado as
        select *,
            case
                when ts_retiro is null then 'fecha_retiro_invalida'
                when estacion_retiro is null then 'sin_estacion_retiro'
                when ts_retiro < timestamp '{ini}' - interval 1 day
                  or ts_retiro >= timestamp '{sig}' then 'fuera_de_periodo'
            end as motivo
        from limpio
    """)
    n_crudo = con.execute("select count(*) from crudo").fetchone()[0]
    rechazos = dict(
        con.execute(
            "select motivo, count(*) from etiquetado where motivo is not null group by 1"
        ).fetchall()
    )

    out_s = SILVER / f"periodo={periodo}"
    out_q = QUARANTINE / f"periodo={periodo}"
    out_s.mkdir(parents=True, exist_ok=True)
    out_q.mkdir(parents=True, exist_ok=True)
    con.execute(f"""
        copy (
            select distinct * exclude (motivo),
                date_diff('second', ts_retiro, ts_arribo) / 60.0 as duracion_min
            from etiquetado where motivo is null
            order by ts_retiro
        ) to '{out_s / "viajes.parquet"}' (format parquet, compression zstd)
    """)
    con.execute(f"""
        copy (select * from etiquetado where motivo is not null)
        to '{out_q / "rechazados.parquet"}' (format parquet, compression zstd)
    """)
    n_silver = con.execute(f"select count(*) from '{out_s / 'viajes.parquet'}'").fetchone()[0]
    n_ok = n_crudo - sum(rechazos.values())
    stats = con.execute(f"""
        select count(*) filter (where ts_arribo is null),
               count(*) filter (where duracion_min < 0 or duracion_min > 1440),
               count(*) filter (where edad is null)
        from '{out_s / "viajes.parquet"}'
    """).fetchone()
    return {
        "periodo": periodo,
        "filas_crudo": n_crudo,
        "filas_silver": n_silver,
        "duplicados_exactos": n_ok - n_silver,
        "rechazadas_total": sum(rechazos.values()),
        "rechazo_fecha_retiro_invalida": rechazos.get("fecha_retiro_invalida", 0),
        "rechazo_sin_estacion_retiro": rechazos.get("sin_estacion_retiro", 0),
        "rechazo_fuera_de_periodo": rechazos.get("fuera_de_periodo", 0),
        "sin_ts_arribo": stats[0],
        "duracion_anomala": stats[1],
        "edad_nula": stats[2],
    }


def construir_gold(con: duckdb.DuckDBPyConnection) -> None:
    """Demanda por estacion y hora (solo combinaciones con retiros; el modelo rellena ceros)."""
    GOLD.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"""
        copy (
            select estacion_retiro as estacion,
                   date_trunc('hour', ts_retiro) as hora,
                   count(*)::int as retiros
            from read_parquet('{SILVER}/*/viajes.parquet')
            group by 1, 2
            order by 2, 1
        ) to '{GOLD}' (format parquet, compression zstd)
    """)


@app.command()
def main(
    periodo: str | None = typer.Option(None, help="Solo este AAAA-MM (por defecto, todos)"),
    solo_gold: bool = typer.Option(False, "--solo-gold", help="Recalcula solo la capa gold"),
) -> None:
    """Construye silver y gold a partir de data/raw/*.csv (idempotente: sobrescribe)."""
    con = duckdb.connect()
    con.execute("pragma threads=4")
    if not solo_gold:
        filas = []
        for p in [periodo] if periodo else _periodos():
            r = construir_periodo(con, p)
            filas.append(r)
            logger.info(
                f"{p}: {r['filas_crudo']:,} -> {r['filas_silver']:,} "
                f"(rechazadas {r['rechazadas_total']:,}, duplicados {r['duplicados_exactos']:,})"
            )
        REPORTE.parent.mkdir(parents=True, exist_ok=True)
        previas: dict[str, dict] = {}
        if REPORTE.exists():
            with REPORTE.open(newline="") as f:
                previas = {r["periodo"]: r for r in csv.DictReader(f)}
        previas.update({str(r["periodo"]): r for r in filas})
        with REPORTE.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(filas[0]))
            w.writeheader()
            w.writerows(previas[p] for p in sorted(previas))
    construir_gold(con)
    n, h0, h1, ne = con.execute(
        f"select count(*), min(hora), max(hora), count(distinct estacion) from '{GOLD}'"
    ).fetchone()
    logger.info(f"gold: {n:,} filas, {ne} estaciones, {h0} .. {h1} -> {Path(GOLD)}")


if __name__ == "__main__":
    app()
