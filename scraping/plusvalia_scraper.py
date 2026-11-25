"""
Scraper de anuncios de venta de casas y departamentos en el Sur de Quito (Plusvalía).

Proyecto ML 202610 - Grupo 5 (Sur de Quito).

Flujo:
  1. INDEX : recorre las páginas de búsqueda (casas y departamentos) de cada
             sector del sur y guarda el ID y la URL de cada anuncio.
  2. DETAIL: visita cada anuncio y extrae precio, áreas, habitaciones, baños,
             estacionamientos, antigüedad, ubicación, coordenadas y características.

Extracción responsable (según las instrucciones del proyecto):
  * Respeta robots.txt de plusvalia.com: solo páginas de búsqueda 1-5 (?page=N)
    y fichas /propiedades/...; no usa las APIs internas (/avisos-api/, /rp-api/...).
  * Espera entre 4 y 7 s entre solicitudes.
  * Si aparece el desafío de Cloudflare ("Just a moment...") NO lo evade: espera
    y reintenta una vez; si persiste, se detiene guardando el progreso.
    Se puede reanudar ejecutando de nuevo el mismo comando.
  * No guarda nombre del anunciante, teléfonos, WhatsApp ni correos. En la
    descripción se reemplazan teléfonos y correos por [TEL] / [EMAIL].
  * El HTML descargado se guarda solo en data/cache/ (en .gitignore) para poder
    reanudar; no se sube al repositorio.

Uso:
  python scraping/plusvalia_scraper.py            # index + detail (reanudable)
  python scraping/plusvalia_scraper.py --step index
  python scraping/plusvalia_scraper.py --step detail --limit 20
"""

from __future__ import annotations

import argparse
import base64
import csv
import html as html_lib
import json
import random
import re
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import requests
from bs4 import BeautifulSoup

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------
BASE = "https://www.plusvalia.com"
TIPOS = ["casas", "departamentos"]

# Sectores del sur de Quito con página propia en Plusvalía (verificados el
# 2026-11-21: la URL no redirige a /quito). "sur-de-quito" es la zona general
# del portal; los demás son barrios/parroquias del sur que el portal publica
# como zona aparte. Definición geográfica completa: ver README.
SECTORES_SUR = [
    "sur-de-quito",
    "quitumbe",
    "chillogallo",
    "solanda",
    "la-magdalena",
    "guamani",
    "la-ecuatoriana",
    "la-argelia",
    "san-bartolo",
    "el-recreo",
    "el-pintado",
    "atahualpa",
]

MAX_PAGE = 5            # robots.txt solo permite ?page=2..5
RESULTS_PER_PAGE = 30
DELAY = (4.0, 7.0)      # segundos entre solicitudes
CHALLENGE_WAIT = 90     # espera si aparece Cloudflare antes de reintentar

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
CACHE_DIR = ROOT / "data" / "cache" / "plusvalia"
INDEX_CSV = RAW_DIR / "plusvalia_index.csv"
DETAIL_JSONL = RAW_DIR / "plusvalia_detail.jsonl"
DETAIL_CSV = RAW_DIR / "plusvalia_sur_quito_raw.csv"
LOG_FILE = RAW_DIR / "plusvalia_log.txt"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/130.0 Safari/537.36"
    ),
    "Accept-Language": "es-EC,es;q=0.9",
}


class BlockedError(RuntimeError):
    """El sitio respondió con un desafío anti-bot; nos detenemos."""


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def log(msg: str) -> None:
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def is_challenge(html: str) -> bool:
    head = html[:5000].lower()
    return "<title>just a moment" in head or "cf-chl" in head or "challenge-platform" in head


_last_request = 0.0


def fetch(session: requests.Session, url: str) -> str:
    """GET con pausa aleatoria; detecta Cloudflare y se detiene si persiste."""
    global _last_request
    for intento in range(2):
        wait = random.uniform(*DELAY) - (time.time() - _last_request)
        if wait > 0:
            time.sleep(wait)
        _last_request = time.time()
        r = session.get(url, headers=HEADERS, timeout=30)
        html = r.text
        if r.status_code in (403, 429, 503) or is_challenge(html):
            if intento == 0:
                log(f"Desafío/bloqueo ({r.status_code}) en {url}. Esperando {CHALLENGE_WAIT}s...")
                time.sleep(CHALLENGE_WAIT)
                continue
            raise BlockedError(f"Bloqueo persistente ({r.status_code}) en {url}")
        r.raise_for_status()
        return html
    raise BlockedError(url)


def to_number(text: str | None) -> float | None:
    if not text:
        return None
    m = re.search(r"\d[\d.,]*", text)
    if not m:
        return None
    s = m.group(0)
    # Formato ecuatoriano del portal: 154.000 (punto = miles), 98,5 (coma = decimal)
    s = s.replace(".", "").replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Paso 1: índice de anuncios
# ---------------------------------------------------------------------------
INDEX_FIELDS = [
    "posting_id", "url", "tipo_busqueda", "sector_busqueda", "posting_type",
    "precio_card", "ubicacion_card", "features_card", "pagina", "fecha_extraccion",
]


def parse_search_page(html: str) -> tuple[int | None, list[dict]]:
    soup = BeautifulSoup(html, "lxml")
    total = None
    if soup.title and soup.title.string:
        m = re.match(r"\s*([\d.]+)\s", soup.title.string)
        if m:
            total = int(m.group(1).replace(".", ""))
    cards = []
    for c in soup.select("[data-posting-type][data-id]"):
        def txt(qa: str) -> str | None:
            e = c.select_one(f'[data-qa="{qa}"]')
            return " | ".join(e.stripped_strings) if e else None

        cards.append({
            "posting_id": c["data-id"],
            "url": BASE + c.get("data-to-posting", "").split("?")[0],
            "posting_type": c["data-posting-type"],
            "precio_card": txt("POSTING_CARD_PRICE"),
            "ubicacion_card": txt("POSTING_CARD_LOCATION"),
            "features_card": txt("POSTING_CARD_FEATURES"),
        })
    return total, cards


def step_index(session: requests.Session) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    done = set()
    if INDEX_CSV.exists():
        with INDEX_CSV.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                done.add((row["tipo_busqueda"], row["sector_busqueda"], row["pagina"]))
    new_file = not INDEX_CSV.exists()
    with INDEX_CSV.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_FIELDS)
        if new_file:
            w.writeheader()
        for tipo in TIPOS:
            for sector in SECTORES_SUR:
                page = 1
                while page <= MAX_PAGE:
                    if (tipo, sector, str(page)) in done:
                        page += 1
                        continue
                    url = f"{BASE}/venta/{tipo}/pichincha/quito/{sector}"
                    if page > 1:
                        url += f"?page={page}"
                    html = fetch(session, url)
                    total, cards = parse_search_page(html)
                    # Si el sector no existe, el portal redirige a todo Quito.
                    soup_title = BeautifulSoup(html[:20000], "lxml").title
                    title = soup_title.string if soup_title else ""
                    if "Quito, Pichincha" in (title or ""):
                        log(f"{tipo}/{sector}: sector no reconocido por el portal, se omite")
                        break
                    hoy = date.today().isoformat()
                    for c in cards:
                        w.writerow({**c, "tipo_busqueda": tipo, "sector_busqueda": sector,
                                    "pagina": page, "fecha_extraccion": hoy})
                    f.flush()
                    log(f"{tipo}/{sector} p{page}: {len(cards)} anuncios (total portal: {total})")
                    n_pages = -(-(total or 0) // RESULTS_PER_PAGE)
                    if not cards or page >= n_pages:
                        break
                    page += 1
                if total and total > MAX_PAGE * RESULTS_PER_PAGE:
                    log(f"AVISO {tipo}/{sector}: {total} anuncios > {MAX_PAGE * RESULTS_PER_PAGE} "
                        f"alcanzables respetando robots.txt")


# ---------------------------------------------------------------------------
# Paso 2: detalle de cada anuncio
# ---------------------------------------------------------------------------
ICON_MAP = {
    "icon-stotal": "area_total_m2",
    "icon-scubierta": "area_construccion_m2",
    "icon-dormitorio": "habitaciones",
    "icon-bano": "banos",
    "icon-toilete": "medios_banos",
    "icon-cochera": "estacionamientos",
    "icon-antiguedad": "antiguedad_anios",
    "icon-ambiente": "ambientes",
}
PROPERTY_TYPES = {"1": "Casa", "2": "Departamento"}

PHONE_RE = re.compile(r"(\+?593[\s-]?)?\(?0?9\d\)?[\s.-]?\d{3}[\s.-]?\d{3,4}|\b0[2-7][\s-]?\d{3}[\s-]?\d{4}\b")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")


def _js_value(seg: str, key: str) -> str | None:
    m = re.search(r"['\"]%s['\"]\s*:\s*['\"]?([^,'\"\n]*)" % re.escape(key), seg)
    return m.group(1).strip() if m else None


def _js_json(seg: str, key: str):
    """Extrae un literal JSON ({...} o [...]) que sigue a 'key': en el JS."""
    m = re.search(r"['\"]%s['\"]\s*:\s*" % re.escape(key), seg)
    if not m:
        return None
    i = m.end()
    if i >= len(seg) or seg[i] not in "[{":
        return None
    open_c, close_c = seg[i], "]" if seg[i] == "[" else "}"
    depth, in_str, esc = 0, False, False
    for j in range(i, len(seg)):
        ch = seg[j]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == open_c:
            depth += 1
        elif ch == close_c:
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(seg[i:j + 1])
                except json.JSONDecodeError:
                    return None
    return None


def _b64_float(html: str, var: str) -> float | None:
    m = re.search(r"%s\s*=\s*\"([A-Za-z0-9+/=]+)\"" % var, html)
    if not m:
        return None
    try:
        return float(base64.b64decode(m.group(1)).decode())
    except Exception:
        return None


def clean_description(text: str) -> str:
    text = re.sub(r"<br\s*/?>", " ", text)
    text = BeautifulSoup(text, "lxml").get_text(" ")
    text = EMAIL_RE.sub("[EMAIL]", text)
    text = PHONE_RE.sub("[TEL]", text)
    return " ".join(text.split())


def parse_detail(html: str, url: str) -> dict:
    soup = BeautifulSoup(html, "lxml")
    rec: dict = {"url": url}

    i = html.find("avisoInfo = {")
    seg = html[i:i + 60000] if i >= 0 else ""

    rec["posting_id"] = _js_value(seg, "idAviso") or re.search(r"-(\d+)\.html", url).group(1)
    rec["posting_type"] = _js_value(seg, "postingType")
    rec["status"] = _js_value(seg, "status")
    rec["tipo_inmueble"] = PROPERTY_TYPES.get(_js_value(seg, "propertyTypeId") or "",
                                              _js_value(seg, "propertyTypeId"))
    dup = _js_value(seg, "duplicated")
    rec["marcado_duplicado_portal"] = dup.lower() == "true" if dup else None
    rec["titulo"] = soup.h1.get_text(" ", strip=True) if soup.h1 else None

    # Precio y operación
    prices = _js_json(seg, "pricesData") or []
    rec["operacion"], rec["moneda"], rec["precio"] = None, None, None
    for p in prices:
        op = p.get("operationType", {}).get("name")
        if op and op.lower() == "venta" and p.get("prices"):
            rec["operacion"] = op
            rec["moneda"] = p["prices"][0].get("isoCode")
            rec["precio"] = p["prices"][0].get("amount")
            break
    if rec["operacion"] is None and prices:
        rec["operacion"] = prices[0].get("operationType", {}).get("name")
    exp = _js_json(seg, "expenses")
    rec["alicuota"] = exp.get("amount") if isinstance(exp, dict) else None

    # Ubicación (jerarquía del portal) y coordenadas
    loc = _js_json(seg, "location")
    niveles = []
    while isinstance(loc, dict):
        niveles.append((loc.get("label"), loc.get("name")))
        loc = loc.get("parent")
    rec["ubicacion_jerarquia"] = " > ".join(n for _, n in reversed(niveles) if n)
    rec["zona_portal"] = niveles[0][1] if niveles else None
    addr = _js_json(seg, "address")
    rec["direccion_barrio"] = addr.get("name") if isinstance(addr, dict) else None
    loc_el = soup.select_one("[class*=location]")
    rec["ubicacion_texto"] = " ".join(loc_el.get_text(" ", strip=True).split()) if loc_el else None
    rec["latitud"] = _b64_float(html, "mapLatOf")
    rec["longitud"] = _b64_float(html, "mapLngOf")
    rec["visibilidad_ubicacion"] = _js_value(seg, "visibility")

    # Características principales (íconos)
    for v in ICON_MAP.values():
        rec[v] = None
    for li in soup.select("#section-icon-features-property li"):
        icon = li.select_one("i")
        cls = next((c for c in (icon.get("class") or []) if c in ICON_MAP), None) if icon else None
        if cls:
            rec[ICON_MAP[cls]] = to_number(li.get_text(" ", strip=True))
    ant_txt = soup.select_one("#section-icon-features-property .icon-antiguedad")
    if ant_txt and "estrenar" in ant_txt.parent.get_text(" ").lower():
        rec["antiguedad_anios"] = 0

    # Características generales / servicios / ambientes
    gf = _js_json(seg, "generalFeatures") or {}
    etiquetas, extras = [], {}
    for grupo in gf.values():
        for feat in grupo.values():
            label = html_lib.unescape(feat.get("label", ""))
            if "value" in feat:
                extras[label] = feat["value"]
            else:
                etiquetas.append(label)
    rec["caracteristicas"] = "; ".join(sorted(etiquetas))
    rec["num_pisos"] = to_number(extras.get("Número de pisos"))
    rec["caracteristicas_valor"] = json.dumps(extras, ensure_ascii=False)

    # Descripción (sin teléfonos ni correos)
    m = re.search(r"'description'\s*:\s*\"((?:[^\"\\]|\\.)*)\"", seg)
    desc = None
    if m:
        try:
            desc = json.loads('"' + m.group(1) + '"')
        except json.JSONDecodeError:
            desc = m.group(1)
    rec["descripcion"] = clean_description(desc) if desc else None

    # Antigüedad del anuncio
    m = re.search(r"Publicado hace (\d+) d[ií]as", html)
    if m:
        rec["dias_publicado"] = int(m.group(1))
    elif re.search(r"Publicado (hoy|ayer)", html):
        rec["dias_publicado"] = 0 if "Publicado hoy" in html else 1
    else:
        rec["dias_publicado"] = None
    return rec


DETAIL_FIELDS = [
    "posting_id", "fuente", "url", "fecha_extraccion", "fecha_publicacion_aprox",
    "dias_publicado", "status", "posting_type", "tipo_inmueble", "operacion", "moneda",
    "precio", "alicuota", "area_total_m2", "area_construccion_m2", "habitaciones",
    "banos", "medios_banos", "estacionamientos", "antiguedad_anios", "ambientes",
    "num_pisos", "zona_portal", "direccion_barrio", "ubicacion_texto",
    "ubicacion_jerarquia", "latitud", "longitud", "visibilidad_ubicacion",
    "marcado_duplicado_portal", "sectores_busqueda", "tipos_busqueda", "titulo",
    "caracteristicas", "caracteristicas_valor", "descripcion",
]


def step_detail(session: requests.Session, limit: int | None = None) -> None:
    if not INDEX_CSV.exists():
        sys.exit("Primero ejecute --step index")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # Un anuncio puede salir en varias búsquedas: agrupamos por ID.
    index: dict[str, dict] = {}
    with INDEX_CSV.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            e = index.setdefault(row["posting_id"], {"url": row["url"], "sectores": set(),
                                                     "tipos": set(), "fecha": row["fecha_extraccion"]})
            e["sectores"].add(row["sector_busqueda"])
            e["tipos"].add(row["tipo_busqueda"])
    log(f"Índice: {len(index)} anuncios únicos por ID")

    done = set()
    if DETAIL_JSONL.exists():
        with DETAIL_JSONL.open(encoding="utf-8") as f:
            done = {json.loads(l)["posting_id"] for l in f if l.strip()}
    pend = [pid for pid in index if pid not in done]
    if limit:
        pend = pend[:limit]
    log(f"Detalle: {len(done)} ya descargados, {len(pend)} pendientes")

    with DETAIL_JSONL.open("a", encoding="utf-8") as out:
        for n, pid in enumerate(pend, 1):
            info = index[pid]
            cache = CACHE_DIR / f"{pid}.html"
            if cache.exists():
                html = cache.read_text(encoding="utf-8")
                fecha = datetime.fromtimestamp(cache.stat().st_mtime).date().isoformat()
            else:
                try:
                    html = fetch(session, info["url"])
                except requests.HTTPError as e:
                    log(f"{pid}: HTTP {e.response.status_code}, se omite")
                    continue
                cache.write_text(html, encoding="utf-8")
                fecha = date.today().isoformat()
            rec = parse_detail(html, info["url"])
            rec["posting_id"] = pid
            rec["fuente"] = "plusvalia.com"
            rec["fecha_extraccion"] = fecha
            if rec.get("dias_publicado") is not None:
                rec["fecha_publicacion_aprox"] = (
                    date.fromisoformat(fecha) - timedelta(days=rec["dias_publicado"])).isoformat()
            rec["sectores_busqueda"] = ";".join(sorted(info["sectores"]))
            rec["tipos_busqueda"] = ";".join(sorted(info["tipos"]))
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            if n % 10 == 0 or n == len(pend):
                log(f"Detalle {n}/{len(pend)}")
    export_csv()


def export_csv() -> None:
    rows = []
    with DETAIL_JSONL.open(encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    with DETAIL_CSV.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=DETAIL_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    log(f"CSV exportado: {DETAIL_CSV} ({len(rows)} filas)")


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", choices=["index", "detail", "all", "export"], default="all")
    ap.add_argument("--limit", type=int, help="máximo de fichas a descargar (pruebas)")
    args = ap.parse_args()
    session = requests.Session()
    try:
        if args.step in ("index", "all"):
            step_index(session)
        if args.step in ("detail", "all"):
            step_detail(session, args.limit)
        if args.step == "export":
            export_csv()
    except BlockedError as e:
        log(f"DETENIDO: {e}. El progreso está guardado; vuelva a ejecutar más tarde para continuar.")
        sys.exit(2)


if __name__ == "__main__":
    main()
