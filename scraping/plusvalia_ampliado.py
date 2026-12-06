"""
Segunda pasada de Plusvalía (dic 2026): búsquedas DISTINTAS para encontrar anuncios que no estaban en la primera.

Reutiliza las funciones de `plusvalia_scraper.py` (mismas reglas: robots.txt, pausas de 4–7 s, sin evadir Cloudflare,
sin datos personales). Guarda en archivos APARTE (`plusvalia2_*`) para no tocar la extracción original.

Búsquedas:
  1. Las mismas zonas del sur (casas y departamentos): anuncios publicados después del 21-nov.
  2. Zonas vecinas del sur que el portal publica aparte: centro-de-quito (Chimbacalle, La Recoleta, San Diego…).
  3. Todo Quito ordenado por precio ascendente (URL permitida por robots.txt), sola y con filtros de habitaciones:
     los inmuebles baratos de Quito están sobre todo en el sur. Se filtran después por coordenadas.

Solo se descargan fichas de IDs que NO están en la primera extracción. El filtro geográfico (sur, con un margen
pequeño) se aplica en el notebook de limpieza, no aquí.

Uso:
  python scraping/plusvalia_ampliado.py --step index
  python scraping/plusvalia_ampliado.py --step detail
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import date, timedelta

import requests

import plusvalia_scraper as pv

RAW = pv.RAW_DIR
INDEX2 = RAW / "plusvalia2_index.csv"
DETAIL2 = RAW / "plusvalia2_detail.jsonl"
CSV2 = RAW / "plusvalia2_raw.csv"
pv.LOG_FILE = RAW / "plusvalia2_log.txt"

FILTROS = ["", "con-1-habitacion", "con-2-habitaciones", "con-3-habitaciones", "con-4-habitaciones", "mas-de-5-habitaciones",
           "con-patio", "con-terraza", "con-servicios-basicos-agua-luz"]


def busquedas() -> list[tuple[str, str, str]]:
    """(tipo, etiqueta, ruta) de cada búsqueda."""
    out = []
    for tipo in pv.TIPOS:
        for s in pv.SECTORES_SUR + ["centro-de-quito"]:
            out.append((tipo, s, f"/venta/{tipo}/pichincha/quito/{s}"))
        for s in ["sur-de-quito", "quitumbe", "chillogallo", "la-magdalena"]:
            out.append((tipo, f"{s}/asc", f"/venta/{tipo}/pichincha/quito/{s}/ordenado-por-precio-ascendente"))
        for f in FILTROS:
            ruta = f"/venta/{tipo}/pichincha/quito" + (f"/{f}" if f else "") + "/ordenado-por-precio-ascendente"
            out.append((tipo, f"quito-asc/{f or 'todos'}", ruta))
    return out


def step_index(session) -> None:
    done = set()
    if INDEX2.exists():
        with INDEX2.open(encoding="utf-8") as f:
            done = {(r["tipo_busqueda"], r["sector_busqueda"], r["pagina"]) for r in csv.DictReader(f)}
    nuevo = not INDEX2.exists()
    with INDEX2.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=pv.INDEX_FIELDS)
        if nuevo:
            w.writeheader()
        for tipo, etiqueta, ruta in busquedas():
            for page in range(1, pv.MAX_PAGE + 1):
                if (tipo, etiqueta, str(page)) in done:
                    continue
                url = pv.BASE + ruta + (f"?page={page}" if page > 1 else "")
                try:
                    html = pv.fetch(session, url)
                except requests.HTTPError as e:
                    pv.log(f"{etiqueta}: HTTP {e.response.status_code}, se omite")
                    break
                total, cards = pv.parse_search_page(html)
                hoy = date.today().isoformat()
                for c in cards:
                    w.writerow({**c, "tipo_busqueda": tipo, "sector_busqueda": etiqueta, "pagina": page, "fecha_extraccion": hoy})
                f.flush()
                pv.log(f"{tipo}/{etiqueta} p{page}: {len(cards)} anuncios (total portal: {total})")
                if not cards or page >= -(-(total or 0) // pv.RESULTS_PER_PAGE):
                    break


SUR_CARD = ("Sur de Quito", "Quitumbe", "Chillogallo", "Solanda", "La Magdalena", "Guamaní", "La Ecuatoriana", "La Argelia",
            "San Bartolo", "El Recreo", "El Pintado", "Centro de Quito")


def step_detail(session, limit=None, solo_sur=False) -> None:
    viejos = set()
    with pv.DETAIL_JSONL.open(encoding="utf-8") as f:
        viejos = {json.loads(l)["posting_id"] for l in f if l.strip()}
    index: dict[str, dict] = {}
    with INDEX2.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            e = index.setdefault(r["posting_id"], {"url": r["url"], "sectores": set(), "tipos": set(),
                                                   "loc": (r["ubicacion_card"] or "").split(",")[-2:-1]})
            e["sectores"].add(r["sector_busqueda"]); e["tipos"].add(r["tipo_busqueda"])
    hechos = set()
    if DETAIL2.exists():
        with DETAIL2.open(encoding="utf-8") as f:
            hechos = {json.loads(l)["posting_id"] for l in f if l.strip()}
    pend = [p for p in index if p not in viejos and p not in hechos]
    if solo_sur:  # primero las fichas cuya tarjeta dice una zona del sur o el centro (el resto sirve para transfer learning)
        pend = [p for p in pend if index[p]["loc"] and index[p]["loc"][0].strip() in SUR_CARD]
    if limit:
        pend = pend[:limit]
    pv.log(f"Índice 2: {len(index)} IDs, {len(set(index) & viejos)} ya estaban en la primera extracción, {len(pend)} fichas por bajar")
    pv.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with DETAIL2.open("a", encoding="utf-8") as out:
        for n, pid in enumerate(pend, 1):
            info = index[pid]
            cache = pv.CACHE_DIR / f"{pid}.html"
            if cache.exists():
                html = cache.read_text(encoding="utf-8")
            else:
                try:
                    html = pv.fetch(session, info["url"])
                except requests.HTTPError as e:
                    pv.log(f"{pid}: HTTP {e.response.status_code}, se omite"); continue
                cache.write_text(html, encoding="utf-8")
            hoy = date.today().isoformat()
            rec = pv.parse_detail(html, info["url"])
            rec.update(posting_id=pid, fuente="plusvalia.com", fecha_extraccion=hoy,
                       sectores_busqueda=";".join(sorted(info["sectores"])), tipos_busqueda=";".join(sorted(info["tipos"])))
            if rec.get("dias_publicado") is not None:
                rec["fecha_publicacion_aprox"] = (date.fromisoformat(hoy) - timedelta(days=rec["dias_publicado"])).isoformat()
            out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
            if n % 10 == 0 or n == len(pend):
                pv.log(f"Detalle 2: {n}/{len(pend)}")
    rows = [json.loads(l) for l in DETAIL2.open(encoding="utf-8") if l.strip()]
    with CSV2.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=pv.DETAIL_FIELDS, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    pv.log(f"CSV exportado: {CSV2} ({len(rows)} filas)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["index", "detail", "all"], default="all")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--solo-sur", action="store_true")
    a = ap.parse_args()
    s = requests.Session()
    try:
        if a.step in ("index", "all"): step_index(s)
        if a.step in ("detail", "all"): step_detail(s, a.limit, a.solo_sur)
    except pv.BlockedError as e:
        pv.log(f"DETENIDO: {e}. Progreso guardado; vuelva a ejecutar más tarde."); sys.exit(2)
