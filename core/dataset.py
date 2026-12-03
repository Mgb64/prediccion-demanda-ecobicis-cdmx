"""Descarga de los CSV mensuales de ECOBICI (CDMX) a data/raw/AAAA-MM.csv.

Solo descarga y reporta: no limpia, no transforma, no corrige. La fuente de verdad es
data/raw_manifest.csv; el resultado de la validacion queda en data/raw/_reporte_descarga.csv.

Uso: python -m core.dataset [--desde AAAA-MM] [--hasta AAAA-MM] [--forzar]
"""

from __future__ import annotations

import codecs
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import dataclass, field
from datetime import date
import hashlib
import http.client
import os
from pathlib import Path
import random
import re
import shutil
import time
from typing import Annotated
from urllib.parse import unquote, urljoin
from urllib.request import Request, urlopen

from loguru import logger
import typer

from core.config import DATA_DIR, RAW_DATA_DIR

BASE_URL = "https://ecobici.cdmx.gob.mx/wp-content/uploads"
PAGINA_EN = "https://ecobici.cdmx.gob.mx/en/open-data/"
PAGINA_ES = "https://ecobici.cdmx.gob.mx/datos-abiertos"
USER_AGENT = (
    "ecobici-mlops-dataset/0.1 (proyecto academico MCD; descarga de datos abiertos; "
    "max 3 conexiones)"
)

MANIFEST = DATA_DIR / "raw_manifest.csv"
REPORTE = RAW_DATA_DIR / "_reporte_descarga.csv"
CAMPOS = [
    "periodo",
    "url",
    "http_status",
    "bytes",
    "sha256",
    "encabezado",
    "num_columnas",
    "num_filas",
    "primera_fila_de_datos",
    "ultima_fila_de_datos",
    "codificacion_probable",
    "notas",
    "estado",
]

MAX_PARALELO = 3
REINTENTOS = 4  # intentos totales; espera 2, 4, 8 s (+ jitter) entre ellos
TIMEOUT = 60  # segundos, por operacion de socket
CHUNK = 1 << 20
MIN_BYTES = 1_000_000  # por debajo de esto un CSV mensual es sospechoso
ESPACIO_REQUERIDO_GB = 6  # para el manifiesto completo
PERIODOS_COBERTURA = {"2026-10"}  # se reporta rango de Fecha_Retiro y dias distintos

MESES = {
    "enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5, "junio": 6,
    "julio": 7, "agosto": 8, "septiembre": 9, "octubre": 10, "noviembre": 11,
    "diciembre": 12,
}  # fmt: skip
RE_PERIODO_NUM = re.compile(r"(20\d{2})[-_](0[1-9]|1[0-2])(?!\d)")
RE_PERIODO_MES = re.compile(r"(20\d{2})[-_]?(" + "|".join(MESES) + ")")
RE_ISO = re.compile(r"(\d{4})-(\d{2})-(\d{2})")
RE_DMY = re.compile(r"(\d{1,2})/(\d{1,2})/(\d{4})")
RE_FRACCION = re.compile(r"\d{1,2}:\d{2}:\d{2}\.\d+")

app = typer.Typer(add_completion=False)


# --------------------------------------------------------------------------- red


def _request(url: str, method: str = "GET") -> Request:
    return Request(url, method=method, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})


def _espera(intento: int) -> None:
    time.sleep(2 ** (intento + 1) + random.random())


def descargar_texto(url: str) -> str:
    """Descarga una pagina HTML (con reintentos). Lanza RuntimeError si falla."""
    ultimo: Exception | None = None
    for i in range(REINTENTOS):
        try:
            with urlopen(_request(url), timeout=TIMEOUT) as r:
                charset = r.headers.get_content_charset() or "utf-8"
                return r.read().decode(charset, errors="replace")
        except (OSError, http.client.HTTPException) as e:
            ultimo = e
            if i < REINTENTOS - 1:
                _espera(i)
    raise RuntimeError(f"{url}: {ultimo}")


def longitud_remota(url: str) -> int | None:
    """Content-Length segun un HEAD, o None si el servidor no lo da."""
    try:
        with urlopen(_request(url, "HEAD"), timeout=TIMEOUT) as r:
            v = r.headers.get("Content-Length")
            return int(v) if v and v.isdigit() else None
    except (OSError, http.client.HTTPException):
        return None


@dataclass
class Descarga:
    status: int | None = None
    bytes: int = 0
    content_type: str = ""
    error: str = ""


def descargar_archivo(url: str, part: Path) -> Descarga:
    """Descarga en streaming a `part`. Reintenta errores transitorios; limpia `part` si falla."""
    res = Descarga()
    for i in range(REINTENTOS):
        try:
            with urlopen(_request(url), timeout=TIMEOUT) as r:
                res.status = r.status
                res.content_type = r.headers.get("Content-Type", "")
                esperado = r.headers.get("Content-Length")
                total = 0
                with part.open("wb") as f:
                    while chunk := r.read(CHUNK):
                        f.write(chunk)
                        total += len(chunk)
            res.bytes = total
            if esperado and esperado.isdigit() and int(esperado) != total:
                raise OSError(f"descarga truncada: {total} de {esperado} bytes")
            res.error = ""
            return res
        except OSError as e:
            code = getattr(e, "code", None)  # HTTPError
            if code is not None:
                res.status = code
                res.error = f"HTTP {code}"
                if not (code in (408, 429) or code >= 500):
                    break  # error permanente: no tiene caso reintentar
            else:
                res.error = f"{type(e).__name__}: {e}"
        except http.client.HTTPException as e:
            res.error = f"{type(e).__name__}: {e}"
        if i < REINTENTOS - 1:
            _espera(i)
    part.unlink(missing_ok=True)
    return res


# ---------------------------------------------------------------- inspeccion (solo lectura)


@dataclass
class Info:
    bytes: int
    sha256: str
    encabezado: str
    num_columnas: int
    num_filas: int
    primera: str
    ultima: str
    codificacion: str
    notas: list[str]


def _codec(codificacion: str) -> str:
    if codificacion == "utf-8-sig":
        return "utf-8-sig"
    return "utf-8" if codificacion in ("utf-8", "ascii") else "cp1252"


def _lineas(
    datos: bytes, codec: str, parcial_al_final: bool, parcial_al_inicio: bool
) -> list[str]:
    lineas = [ln.rstrip("\r") for ln in datos.decode(codec, errors="replace").split("\n")]
    if parcial_al_final:
        lineas = lineas[:-1]
    if parcial_al_inicio:
        lineas = lineas[1:]
    return lineas


def inspeccionar(path: Path, periodo: str) -> Info:
    """Lee el archivo en streaming y lo describe. No lo modifica."""
    sha = hashlib.sha256()
    size = saltos = 0
    ascii_ok = utf8_ok = True
    dec = codecs.getincrementaldecoder("utf-8")()
    cabeza = ultimo_byte = b""
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            cabeza = cabeza or chunk
            sha.update(chunk)
            size += len(chunk)
            saltos += chunk.count(b"\n")
            ascii_ok = ascii_ok and chunk.isascii()
            if utf8_ok:
                try:
                    dec.decode(chunk)
                except UnicodeDecodeError:
                    utf8_ok = False
            ultimo_byte = chunk[-1:]
    if utf8_ok:
        try:
            dec.decode(b"", final=True)
        except UnicodeDecodeError:
            utf8_ok = False

    bom = cabeza.startswith(codecs.BOM_UTF8)
    if bom:
        codificacion = "utf-8-sig"
    elif utf8_ok:
        codificacion = "ascii" if ascii_ok else "utf-8"
    else:
        codificacion = "no UTF-8 (probable cp1252/latin-1)"
    codec = _codec(codificacion)

    with path.open("rb") as f:
        f.seek(max(0, size - 65536))
        cola = f.read()

    head = _lineas(cabeza, codec, size > len(cabeza), False)
    tail = [ln for ln in _lineas(cola, codec, False, size > len(cola)) if ln]
    encabezado = head[0] if head else ""
    primera = head[1] if len(head) > 1 else ""
    ultima = tail[-1] if tail else ""
    lineas_totales = saltos + (1 if size and ultimo_byte != b"\n" else 0)
    num_filas = max(lineas_totales - 1, 0)

    cols = next(csv.reader([encabezado]), [])
    notas: list[str] = []
    if bom:
        notas.append("BOM UTF-8 al inicio")
    if '"' in encabezado:
        notas.append("encabezado con comillas")
    arribo = [c for c in cols if "fecha" in c.lower() and "arribo" in c.lower()]
    notas.append("col_fecha_arribo=" + (" / ".join(repr(c) for c in arribo) or "NO ENCONTRADA"))

    muestra = [ln for ln in head[1:2001] + tail if ln]
    if any(RE_FRACCION.search(ln) for ln in muestra):
        notas.append("horas con fracciones de segundo (muestra)")
    idx_est = [i for i, c in enumerate(cols) if "estacion" in c.lower()]
    ceros = {
        fila[i]
        for fila in csv.reader(muestra)
        if len(fila) == len(cols)
        for i in idx_est
        if re.fullmatch(r"0\d+", fila[i])
    }
    if ceros:
        notas.append(
            f"codigos de estacion con cero a la izquierda (muestra), ej. {sorted(ceros)[:3]}"
        )
    for nombre, linea in (("primera", primera), ("ultima", ultima)):
        n = len(next(csv.reader([linea]), []))
        if linea and n != len(cols):
            notas.append(f"{nombre} fila con {n} campos vs {len(cols)} del encabezado")
    if periodo in PERIODOS_COBERTURA:
        notas.append(cobertura_fechas(path, codec, encabezado))

    return Info(size, sha.hexdigest(), encabezado, len(cols), num_filas, primera, ultima,
                codificacion, notas)  # fmt: skip


def cobertura_fechas(path: Path, codec: str, encabezado: str) -> str:
    """Rango de Fecha_Retiro y numero de dias distintos (para archivos posiblemente incompletos)."""
    cols = [c.strip().strip('"').lower() for c in next(csv.reader([encabezado]), [])]
    if "fecha_retiro" not in cols:
        return "Fecha_Retiro NO esta en el encabezado; cobertura no calculada"
    idx = cols.index("fecha_retiro")
    dias: set[date] = set()
    invalidas = 0
    ejemplo = ""
    dmy = False
    with path.open("r", encoding=codec, errors="replace", newline="") as f:
        lector = csv.reader(f)
        next(lector, None)
        for fila in lector:
            if len(fila) <= idx:
                invalidas += 1
                continue
            v = fila[idx]
            try:
                if m := RE_ISO.search(v):
                    dias.add(date(int(m[1]), int(m[2]), int(m[3])))
                elif m := RE_DMY.search(v):
                    dias.add(date(int(m[3]), int(m[2]), int(m[1])))
                    dmy = True
                else:
                    raise ValueError
            except ValueError:
                invalidas += 1
                ejemplo = ejemplo or v
    if not dias:
        return f"Fecha_Retiro sin fechas interpretables (ej. {ejemplo!r})"
    txt = f"Fecha_Retiro min={min(dias)} max={max(dias)} dias_distintos={len(dias)}" + (
        " (formato dd/mm/aaaa asumido)" if dmy else ""
    )
    if invalidas:
        txt += f"; {invalidas} filas sin fecha interpretable (ej. {ejemplo!r})"
    return txt


# -------------------------------------------------------------------- procesamiento


@dataclass
class Resultado:
    periodo: str
    url: str
    estado: str = "FALLIDO"  # DESCARGADO | OMITIDO | FALLIDO | DUPLICADO_SOSPECHOSO
    status: int | None = None
    bytes: int | None = None
    info: Info | None = None
    notas: list[str] = field(default_factory=list)

    def fila(self) -> dict[str, object]:
        i = self.info
        return {
            "periodo": self.periodo,
            "url": self.url,
            "http_status": self.status if self.status is not None else "",
            "bytes": i.bytes if i else (self.bytes if self.bytes is not None else ""),
            "sha256": i.sha256 if i else "",
            "encabezado": i.encabezado if i else "",
            "num_columnas": i.num_columnas if i else "",
            "num_filas": i.num_filas if i else "",
            "primera_fila_de_datos": i.primera if i else "",
            "ultima_fila_de_datos": i.ultima if i else "",
            "codificacion_probable": i.codificacion if i else "",
            "notas": " | ".join(self.notas + (i.notas if i else [])),
            "estado": self.estado,
        }


def _motivo_sospechoso(part: Path, d: Descarga) -> str:
    if d.bytes < MIN_BYTES:
        return f"tamano sospechosamente pequeno ({d.bytes} bytes)"
    if "html" in d.content_type.lower():
        return f"Content-Type {d.content_type!r}"
    with part.open("rb") as f:
        inicio = f.read(2048).lstrip(b"\xef\xbb\xbf").lstrip().lower()
    if inicio.startswith((b"<!doctype", b"<html")) or b"<html" in inicio:
        return "el contenido es HTML, no CSV"
    return ""


def procesar(
    periodo: str, url: str, forzar: bool, ref_sha: str | None = None, ref_periodo: str = ""
) -> Resultado:
    """Descarga (o omite) un periodo y lo inspecciona. Con `ref_sha`, detecta duplicados."""
    destino = RAW_DATA_DIR / f"{periodo}.csv"
    part = destino.with_name(destino.name + ".part")
    res = Resultado(periodo, url)

    remoto = longitud_remota(url)
    if not forzar and destino.exists() and remoto is not None and destino.stat().st_size == remoto:
        res.estado, res.status = "OMITIDO", 200
        res.info = inspeccionar(destino, periodo)
        return res

    d = descargar_archivo(url, part)
    res.status, res.bytes = d.status, d.bytes or None
    if d.error or d.status != 200:
        res.notas.append(f"FALLIDO: {d.error or f'status {d.status}'}")
        part.unlink(missing_ok=True)
        return res
    if motivo := _motivo_sospechoso(part, d):
        res.notas.append(f"FALLIDO: {motivo}")
        part.unlink(missing_ok=True)
        return res

    info = inspeccionar(part, periodo)
    if ref_sha and info.sha256 == ref_sha:
        part.unlink(missing_ok=True)
        res.estado, res.info = "DUPLICADO_SOSPECHOSO", info
        res.notas.append(f"sha256 identico al de {ref_periodo}; NO se guardo como {periodo}.csv")
        return res
    if not ref_sha and ref_periodo:
        res.notas.append(f"sin sha256 de {ref_periodo} para comparar duplicado")
    os.replace(part, destino)  # nunca queda un archivo a medias con el nombre final
    res.estado, res.info = "DESCARGADO", info
    return res


def _seguro(*args, **kwargs) -> Resultado:
    try:
        return procesar(*args, **kwargs)
    except Exception as e:  # noqa: BLE001 - un periodo no debe tumbar a los demas
        logger.exception(f"{args[0]}: error inesperado")
        r = Resultado(args[0], args[1])
        r.notas.append(f"FALLIDO: error inesperado {type(e).__name__}: {e}")
        return r


# ------------------------------------------------------- manifiesto y enlaces de la web


def leer_manifiesto() -> list[tuple[str, str]]:
    if not MANIFEST.exists():
        raise typer.BadParameter(f"No existe el manifiesto {MANIFEST}")
    with MANIFEST.open(newline="", encoding="utf-8") as f:
        return [(r["periodo"], BASE_URL + r["ruta_relativa"]) for r in csv.DictReader(f)]


def _norm(url: str) -> str:
    return unquote(url.strip()).replace("http://", "https://", 1)


def inferir_periodo(url: str) -> str | None:
    """AAAA-MM a partir del nombre del archivo (AAAA-MM, AAAA_MM o AAAA_nombre-de-mes)."""
    nombre = unquote(url.rsplit("/", 1)[-1]).lower()
    if m := RE_PERIODO_NUM.search(nombre):
        return f"{m[1]}-{m[2]}"
    if m := RE_PERIODO_MES.search(nombre):
        return f"{m[1]}-{MESES[m[2]]:02d}"
    return None


def enlaces_csv(html: str, base: str) -> set[str]:
    hrefs = re.findall(
        r"""href\s*=\s*["']([^"']+?\.csv)(?:[?#][^"']*)?["']""", html, re.IGNORECASE
    )
    absolutos = re.findall(r"""https?://[^\s"'<>\\]+?\.csv""", html, re.IGNORECASE)
    return {_norm(urljoin(base, h)) for h in hrefs + absolutos}


def validar_manifiesto_contra_web(manifiesto: list[tuple[str, str]]) -> None:
    """Compara los .csv de la pagina oficial con el manifiesto. Solo avisa; no lo modifica."""
    try:
        web = enlaces_csv(descargar_texto(PAGINA_EN), PAGINA_EN)
    except RuntimeError as e:
        logger.warning(f"No se pudo validar el manifiesto contra la web: {e}")
        return
    del_manifiesto = {_norm(u) for _, u in manifiesto}
    periodos = {p for p, _ in manifiesto}
    web_por_periodo: dict[str, set[str]] = {}
    for u in web:
        if p := inferir_periodo(u):
            web_por_periodo.setdefault(p, set()).add(u)

    cambiados = [
        (p, u, sorted(web_por_periodo[p]))
        for p, u in manifiesto
        if p in web_por_periodo and _norm(u) not in web_por_periodo[p]
    ]
    nuevos = sorted(u for u in web - del_manifiesto if inferir_periodo(u) not in periodos)
    faltantes = [(p, u) for p, u in manifiesto if _norm(u) not in web]

    logger.info(f"Validacion cruzada con {PAGINA_EN}: {len(web)} enlaces .csv en la web")
    for p, u, w in cambiados:
        logger.warning(f"CAMBIADO {p}: manifiesto={u} | web={w}")
    for u in nuevos:
        logger.warning(f"NUEVO en la web (periodo {inferir_periodo(u) or 'no inferido'}): {u}")
    for p, u in faltantes:
        logger.warning(f"FALTANTE en la web {p}: {u}")
    if not (cambiados or nuevos or faltantes):
        logger.info("El manifiesto coincide con la pagina oficial.")


def buscar_enlace_alterno(periodo: str, url_dudosa: str) -> str | None:
    """Busca en la pagina en espanol un enlace cuyo nombre indique `periodo`. No adivina URLs."""
    try:
        web = enlaces_csv(descargar_texto(PAGINA_ES), PAGINA_ES)
    except RuntimeError as e:
        logger.warning(f"No se pudo leer {PAGINA_ES}: {e}")
        return None
    candidatos = sorted(u for u in web if inferir_periodo(u) == periodo and u != _norm(url_dudosa))
    return candidatos[0] if candidatos else None


# ----------------------------------------------------------------------------- salida


def verificar_espacio(n: int, total: int) -> None:
    requerido = ESPACIO_REQUERIDO_GB * (1 << 30) * n / total
    libre = shutil.disk_usage(RAW_DATA_DIR).free
    if libre < requerido:
        logger.error(
            f"Espacio insuficiente: libre {libre / 2**30:.1f} GB, "
            f"se necesitan ~{requerido / 2**30:.1f} GB. Libera espacio y reintenta."
        )
        raise typer.Exit(1)
    logger.info(f"Espacio libre {libre / 2**30:.1f} GB (necesarios ~{requerido / 2**30:.1f} GB)")


def escribir_reporte(resultados: list[Resultado]) -> list[dict[str, str]]:
    """Actualiza el reporte conservando las filas de periodos no procesados en esta corrida."""
    filas: dict[str, dict] = {}
    if REPORTE.exists():
        with REPORTE.open(newline="", encoding="utf-8") as f:
            filas = {r["periodo"]: r for r in csv.DictReader(f)}
    for r in resultados:
        filas[r.periodo] = r.fila()
    ordenadas = [filas[p] for p in sorted(filas)]
    with REPORTE.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS, restval="")
        w.writeheader()
        w.writerows(ordenadas)
    return ordenadas


def imprimir_resumen(resultados: list[Resultado], filas: list[dict[str, str]]) -> None:
    cuenta = Counter(r.estado for r in resultados)
    print("\n=== RESUMEN ===")
    print(f"Descargados: {cuenta['DESCARGADO']}")
    print(f"Omitidos (ya existian completos): {cuenta['OMITIDO']}")
    print(f"Fallidos: {cuenta['FALLIDO']}")
    print(f"Duplicados sospechosos (no guardados): {cuenta['DUPLICADO_SOSPECHOSO']}")
    for r in resultados:
        if r.estado in ("FALLIDO", "DUPLICADO_SOSPECHOSO"):
            print(f"  - {r.periodo} [{r.estado}]: {' | '.join(r.notas)}")
    validas = [f for f in filas if f["encabezado"] and f["estado"] != "DUPLICADO_SOSPECHOSO"]
    if validas:
        modal, n = Counter(f["encabezado"] for f in validas).most_common(1)[0]
        print(f"\nEncabezado mas comun ({n}/{len(validas)} archivos):\n  {modal}")
        distintos = [f for f in validas if f["encabezado"] != modal]
        print(f"Periodos con encabezado distinto: {len(distintos)}")
        for f in distintos:
            print(f"  - {f['periodo']}: {f['encabezado']}")
    print(f"\nReporte: {REPORTE}")


def _validar_periodo(valor: str | None) -> str | None:
    if valor is not None and not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", valor):
        raise typer.BadParameter(f"'{valor}' no tiene formato AAAA-MM")
    return valor


@app.command()
def main(
    desde: Annotated[str | None, typer.Option(help="Primer periodo AAAA-MM")] = None,
    hasta: Annotated[str | None, typer.Option(help="Ultimo periodo AAAA-MM")] = None,
    forzar: Annotated[bool, typer.Option("--forzar", help="Volver a descargar")] = False,
) -> None:
    """Descarga los CSV mensuales de ECOBICI listados en data/raw_manifest.csv."""
    desde, hasta = _validar_periodo(desde), _validar_periodo(hasta)
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    manifiesto = leer_manifiesto()
    validar_manifiesto_contra_web(manifiesto)

    seleccion = [
        (p, u) for p, u in manifiesto if (not desde or p >= desde) and (not hasta or p <= hasta)
    ]
    if not seleccion:
        logger.error("Ningun periodo del manifiesto cae en el rango indicado.")
        raise typer.Exit(1)
    verificar_espacio(len(seleccion), len(manifiesto))

    primero: dict[str, str] = {}  # url -> primer periodo del manifiesto que la usa
    for p, u in manifiesto:
        primero.setdefault(u, p)
    normales = [(p, u) for p, u in seleccion if primero[u] == p]
    repetidas = [(p, u) for p, u in seleccion if primero[u] != p]

    resultados: dict[str, Resultado] = {}
    logger.info(f"Descargando {len(normales)} periodos (max {MAX_PARALELO} en paralelo)")
    with ThreadPoolExecutor(MAX_PARALELO) as ex:
        futuros = [ex.submit(_seguro, p, u, forzar) for p, u in normales]
        for fut in as_completed(futuros):
            r = fut.result()
            resultados[r.periodo] = r
            logger.info(f"{r.periodo}: {r.estado}")

    # Periodos cuya URL es la misma que la de otro periodo: se descargan y se compara sha256.
    for p, u in repetidas:
        ref = primero[u]
        previo = resultados.get(ref)
        ref_sha = previo.info.sha256 if previo and previo.info else None
        if ref_sha is None and (RAW_DATA_DIR / f"{ref}.csv").exists():
            ref_sha = inspeccionar(RAW_DATA_DIR / f"{ref}.csv", ref).sha256
        r = _seguro(p, u, forzar, ref_sha, ref)
        if r.estado == "DUPLICADO_SOSPECHOSO":
            alterno = buscar_enlace_alterno(p, u)
            if alterno:
                r2 = _seguro(p, alterno, forzar, ref_sha, ref)
                if r2.estado != "DUPLICADO_SOSPECHOSO":
                    r2.notas.insert(0, f"URL alterna en {PAGINA_ES}; el manifiesto apuntaba a {u}")
                    r = r2
                else:
                    r.notas.append(f"el enlace alterno {alterno} tambien es duplicado")
            else:
                r.notas.append(
                    f"no se encontro otro enlace para {p} en {PAGINA_ES}; revisar a mano"
                )
        resultados[p] = r
        logger.info(f"{p}: {r.estado}")

    lista = [resultados[p] for p, _ in seleccion]
    filas = escribir_reporte(lista)
    imprimir_resumen(lista, filas)


if __name__ == "__main__":
    app()
