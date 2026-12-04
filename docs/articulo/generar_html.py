"""Convierte articulo_medium.md en un HTML autocontenido para copiar y pegar en Medium.

Medium no interpreta Markdown al pegar, pero si conserva titulos, listas, enlaces, bloques de
codigo e imagenes con pie de foto cuando se pega texto ya renderizado.
Uso:  uv run --with markdown python docs/articulo/generar_html.py
"""

from pathlib import Path
import re

import markdown

AQUI = Path(__file__).parent
md = (AQUI / "articulo_medium.md").read_text()


def figura(m: re.Match) -> str:
    """Medium descarta las marcadores de imagen al pegar: se deja un marcador por imagen."""
    ruta, pie = m.group(2), m.group(3)
    return f"\n\n⟦IMAGEN: {Path(ruta).name}⟧\n\n*{pie}*\n\n"


# imagen + linea en cursiva inmediata (pie de foto) -> <figure>
md = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)\n\*([^\n]+)\*", figura, md)
partes = re.split(r"(```.*?```)", md, flags=re.S)  # los bloques de codigo no se tocan
md = "".join(
    p if p.startswith("```") else re.sub(r"(?<![(<\"])(https?://[^\s)>]+)", r"<\1>", p)
    for p in partes
)

cuerpo = markdown.markdown(md, extensions=["fenced_code"])
html = f"""<!doctype html>
<html lang="es"><head><meta charset="utf-8"><title>Articulo para Medium</title>
<style>
body{{font:19px/1.6 Georgia,serif;max-width:700px;margin:40px auto;padding:0 20px;color:#222}}
h1{{font-size:38px;line-height:1.2}} h2{{margin-top:2em}} img{{max-width:100%}}
figure{{margin:1.5em 0;text-align:center}} figcaption{{font-size:15px;color:#666;font-style:italic}}
pre{{background:#f4f4f4;padding:14px;overflow:auto;font-size:15px}} code{{background:#f4f4f4}}
.aviso{{background:#fff8d6;border:1px solid #e6d77a;padding:10px 14px;font:15px sans-serif}}
</style></head><body>
<p class="aviso">Selecciona todo (Cmd+A), copia (Cmd+C) y pega en Medium (Cmd+V). Borra este aviso.</p>
{cuerpo}
</body></html>"""
salida = AQUI / "articulo_medium.html"
salida.write_text(html)
print(salida, f"{salida.stat().st_size / 1e6:.1f} MB")
