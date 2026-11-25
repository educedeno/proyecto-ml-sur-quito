"""
Scraper de anuncios de venta de casas y departamentos en el Sur de Quito (icasas.ec).

Proyecto ML 202610 - Grupo 5 (Sur de Quito). Segunda fuente, complementa a Plusvalía.

Flujo:
  1. INDEX : recorre las páginas de resultados /venta/{casas|departamentos}/quito/sur-quito/p_N
             y guarda el ID y la URL de cada anuncio (/propiedad/...).
  2. DETAIL: visita cada anuncio y extrae precio, áreas, habitaciones, baños,
             características, ubicación, coordenadas del botón "Ver mapa" y descripción.

Extracción responsable:
  * robots.txt de icasas.ec (revisado el 2026-11-25) permite /venta/... y /propiedad/...;
    no se usan las rutas prohibidas (/getAdPhone*, /contactAgency, /*/f_*, /*/o_*, /mapper ...).
  * Espera entre 4 y 7 s entre solicitudes.
  * Si aparece un desafío anti-bot o un bloqueo (403/429/503) NO se evade: espera,
    reintenta una vez y, si persiste, se detiene guardando el progreso (reanudable).
  * No guarda nombre del anunciante/inmobiliaria, teléfonos ni correos; en la
    descripción se reemplazan por [TEL] / [EMAIL].
  * El HTML se guarda solo en data/cache/icasas/ (en .gitignore).

Fuentes descartadas (2026-11-25), ver notebook sección 1:
  * Facebook Marketplace: exige iniciar sesión y sus términos prohíben la recolección automatizada.
  * MercadoLibre: su robots.txt bloquea explícitamente a agentes de IA (Claude-User, ClaudeBot...).
  * Properati/Proppit, Remax, Mitula: responden 403/401 (bloqueo) a solicitudes automatizadas.
  * Century 21 (century21.com.ec / immobel): robots.txt declara ai-train=no y bloquea ClaudeBot.
  * Encuentra24: no opera en Ecuador. OLX Ecuador: ya no existe.
  * Plusvalía: ya extraída completa; al intentar ampliar mostró desafío de Cloudflare (no se evade).

Uso:
  python scraping/icasas_scraper.py            # index + detail (reanudable)
  python scraping/icasas_scraper.py --step index
  python scraping/icasas_scraper.py --step detail --limit 5
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import time
from datetime import date, datetime
from pathlib import Path

import requests
from bs4 import BeautifulSoup

BASE = "https://www.icasas.ec"
TIPOS = ["casas", "departamentos"]
ZONA = "sur-quito"
MAX_PAGES = 15
DELAY = (4.0, 7.0)
CHALLENGE_WAIT = 90

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
CACHE_DIR = ROOT / "data" / "cache" / "icasas"
INDEX_CSV = RAW_DIR / "icasas_index.csv"
DETAIL_JSONL = RAW_DIR / "icasas_detail.jsonl"
DETAIL_CSV = RAW_DIR / "icasas_sur_quito_raw.csv"
LOG_FILE = RAW_DIR / "icasas_log.txt"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/130.0 Safari/537.36"
    ),
    "Accept-Language": "es-EC,es;q=0.9",
}

PHONE_RE = re.compile(r"(\+?593[\s-]?)?\(?0?9\d\)?[\s.-]?\d{3}[\s.-]?\d{3,4}|\b0[2-7][\s-]?\d{3}[\s-]?\d{4}\b")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")


class BlockedError(RuntimeError):
    pass


def log(msg: str) -> None:
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def is_challenge(html: str) -> bool:
    head = html[:5000].lower()
    return "<title>just a moment" in head or "cf-chl" in head or "captcha" in head[:2000]


_last = 0.0


def fetch(session: requests.Session, url: str) -> tuple[int, str]:
    global _last
    for intento in range(2):
        wait = random.uniform(*DELAY) - (time.time() - _last)
        if wait > 0:
            time.sleep(wait)
        _last = time.time()
        r = session.get(url, headers=HEADERS, timeout=30)
        r.encoding = "utf-8"
        if r.status_code in (403, 429, 503) or is_challenge(r.text):
            if intento == 0:
                log(f"Bloqueo/desafío ({r.status_code}) en {url}. Esperando {CHALLENGE_WAIT}s...")
                time.sleep(CHALLENGE_WAIT)
                continue
            raise BlockedError(f"Bloqueo persistente ({r.status_code}) en {url}")
        return r.status_code, r.text
    raise BlockedError(url)


def to_number(text: str | None) -> float | None:
    if not text:
        return None
    m = re.search(r"\d[\d.,]*", text)
    if not m:
        return None
    s = m.group(0).rstrip(".,")
    # icasas usa punto para miles (270.000) y coma para decimales
    s = s.replace(".", "").replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def clean_text(text: str) -> str:
    text = EMAIL_RE.sub("[EMAIL]", text)
    text = PHONE_RE.sub("[TEL]", text)
    return " ".join(text.split())


# ---------------------------------------------------------------------------
# Paso 1: índice
# ---------------------------------------------------------------------------
INDEX_FIELDS = ["posting_id", "url", "tipo_busqueda", "pagina", "total_portal", "fecha_extraccion"]


def step_index(session: requests.Session) -> None:
    rows, vistos = [], set()
    for tipo in TIPOS:
        total = None
        for p in range(1, MAX_PAGES + 1):
            url = f"{BASE}/venta/{tipo}/quito/{ZONA}" + (f"/p_{p}" if p > 1 else "")
            code, html = fetch(session, url)
            if code == 404:
                break
            s = BeautifulSoup(html, "lxml")
            h1 = s.find("h1")
            if total is None and h1:
                total = to_number(h1.get_text())
            links = []
            for a in s.select('a[href^="/propiedad/"]'):
                href = a["href"].split("?")[0]
                if href not in links:
                    links.append(href)
            nuevos = 0
            for href in links:
                pid = href.rsplit("/", 1)[-1]
                if (tipo, pid) in vistos:
                    continue
                vistos.add((tipo, pid))
                nuevos += 1
                rows.append({"posting_id": pid, "url": BASE + href, "tipo_busqueda": tipo,
                             "pagina": p, "total_portal": total,
                             "fecha_extraccion": date.today().isoformat()})
            log(f"{tipo}/{ZONA} p{p}: {len(links)} enlaces, {nuevos} nuevos (total portal: {total})")
            if nuevos == 0 or (total and sum(r["tipo_busqueda"] == tipo for r in rows) >= total):
                break
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with INDEX_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_FIELDS)
        w.writeheader()
        w.writerows(rows)
    log(f"Índice: {len(rows)} filas, {len({r['posting_id'] for r in rows})} anuncios únicos -> {INDEX_CSV.name}")


# ---------------------------------------------------------------------------
# Paso 2: fichas
# ---------------------------------------------------------------------------
DETAIL_FIELDS = [
    "posting_id", "fuente", "url", "fecha_extraccion", "tipo_busqueda", "posting_type", "tipo_inmueble",
    "operacion", "moneda", "precio", "area_construccion_m2", "area_total_m2",
    "habitaciones", "banos", "medios_banos", "estacionamientos", "anio_construccion", "antiguedad_anios",
    "ubicacion_texto", "latitud", "longitud", "titulo", "subtitulo",
    "caracteristicas", "caracteristicas_valor", "descripcion", "ad_uuid",
]


def parse_detail(html: str, url: str, tipo_busqueda: str) -> dict:
    s = BeautifulSoup(html, "lxml")
    rec = {k: None for k in DETAIL_FIELDS}
    rec.update(posting_id=url.rsplit("/", 1)[-1], fuente="icasas", url=url,
               fecha_extraccion=date.today().isoformat(), tipo_busqueda=tipo_busqueda)
    # Identificador del anuncio en la red Proppit; Nuroa usa el mismo ID (sirve para deduplicar)
    m = re.search(r'data-adId="([0-9a-fA-F-]{36})"', html)
    rec["ad_uuid"] = m.group(1).lower() if m else None

    h1 = s.find("h1")
    titulo = h1.get_text(" ", strip=True) if h1 else ""
    rec["titulo"] = titulo
    sub = s.select_one(".detail-subtitle")
    rec["subtitulo"] = clean_text(sub.get_text(" ", strip=True)) if sub else None
    t = titulo.lower()
    es_desarrollo = bool(rec["subtitulo"] and rec["subtitulo"].lower().startswith("desarrollo"))
    rec["posting_type"] = "DEVELOPMENT" if es_desarrollo else "PROPERTY"
    rec["operacion"] = "venta" if "venta" in t else ("arriendo" if "alquiler" in t or "arriendo" in t else None)
    if t.startswith("casa"):
        rec["tipo_inmueble"] = "Casa"
    elif t.startswith("departamento") or t.startswith("piso") or t.startswith("apartamento"):
        rec["tipo_inmueble"] = "Departamento"
    elif es_desarrollo:
        # proyecto con varias unidades: el portal no da el tipo en el título
        rec["tipo_inmueble"] = {"casas": "Casa", "departamentos": "Departamento"}[tipo_busqueda]
        rec["operacion"] = "venta"
    else:
        rec["tipo_inmueble"] = titulo.split(" en ")[0] if titulo else None

    pc = s.select_one("div.priceChars")
    if pc:
        price = pc.select_one(".price")
        ptxt = price.get_text(" ", strip=True) if price else ""
        rec["precio"] = to_number(ptxt)
        rec["moneda"] = "USD" if "$" in ptxt or "USD" in ptxt.upper() else (ptxt or None)
        for li in pc.select("ul.details_list li"):
            cls, txt = " ".join(li.get("class", [])), li.get_text(" ", strip=True)
            if "dimensions" in cls:
                rec["area_construccion_m2"] = to_number(txt)
            elif "bedrooms" in cls:
                rec["habitaciones"] = to_number(txt)
            elif "bathrooms" in cls:
                rec["banos"] = to_number(txt)

    feats, valores = [], {}
    for li in s.select("div.dropdown-list ul.list li"):
        txt = " ".join(li.get_text(" ", strip=True).split())
        if ":" in txt:
            k, v = [x.strip() for x in txt.split(":", 1)]
            valores[k] = v
        elif txt and txt not in feats:
            feats.append(txt)
    rec["caracteristicas"] = json.dumps(feats, ensure_ascii=False)
    rec["caracteristicas_valor"] = json.dumps(valores, ensure_ascii=False)
    for k, v in valores.items():
        kl = k.lower()
        if "parcela" in kl or "terreno" in kl:
            rec["area_total_m2"] = to_number(v)
        elif "año de construcción" in kl:
            y = to_number(v)
            rec["anio_construccion"] = y
            if y and 1900 < y <= date.today().year:
                rec["antiguedad_anios"] = date.today().year - y
        elif kl == "aseos":
            rec["medios_banos"] = to_number(v)
        elif "estacionamiento" in kl or "garaje" in kl or "parqueadero" in kl:
            rec["estacionamientos"] = to_number(v)

    loc = s.select_one("div.map-section .location")
    if loc:
        rec["ubicacion_texto"] = loc.get_text(" ", strip=True).replace("Localización:", "").strip()
    btn = s.select_one("#see-map")
    if btn:
        try:
            rec["latitud"] = float(btn.get("data-x"))
            rec["longitud"] = float(btn.get("data-y"))
        except (TypeError, ValueError):
            pass

    info = s.select_one("div.priceChars ~ div.info") or s.select_one("div.info")
    if info:
        desc = info.get_text(" ", strip=True)
        if rec["ubicacion_texto"] and desc.startswith(rec["ubicacion_texto"]):
            desc = desc[len(rec["ubicacion_texto"]):]
        rec["descripcion"] = clean_text(desc)
    return rec


def step_detail(session: requests.Session, limit: int | None = None) -> None:
    if not INDEX_CSV.exists():
        sys.exit("Primero ejecute --step index")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with INDEX_CSV.open(encoding="utf-8") as f:
        idx = list(csv.DictReader(f))
    pendientes, vistos = [], set()
    for r in idx:
        if r["posting_id"] not in vistos:
            vistos.add(r["posting_id"])
            pendientes.append(r)
    hechos = set()
    if DETAIL_JSONL.exists():
        with DETAIL_JSONL.open(encoding="utf-8") as f:
            hechos = {json.loads(l)["posting_id"] for l in f if l.strip()}
    pendientes = [r for r in pendientes if r["posting_id"] not in hechos]
    if limit:
        pendientes = pendientes[:limit]
    log(f"Fichas pendientes: {len(pendientes)} (ya descargadas: {len(hechos)})")
    for i, r in enumerate(pendientes, 1):
        cache = CACHE_DIR / f"{r['posting_id']}.html"
        if cache.exists():
            html = cache.read_text(encoding="utf-8")
        else:
            try:
                code, html = fetch(session, r["url"])
            except BlockedError as e:
                log(f"DETENIDO: {e}. Progreso guardado; ejecute de nuevo para reanudar.")
                return
            if code != 200:
                log(f"  {r['posting_id']}: HTTP {code}, se omite")
                continue
            cache.write_text(html, encoding="utf-8")
        rec = parse_detail(html, r["url"], r["tipo_busqueda"])
        with DETAIL_JSONL.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if i % 10 == 0 or i == len(pendientes):
            log(f"  {i}/{len(pendientes)} fichas")


def export_csv() -> None:
    with DETAIL_JSONL.open(encoding="utf-8") as f:
        recs = [json.loads(l) for l in f if l.strip()]
    with DETAIL_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=DETAIL_FIELDS)
        w.writeheader()
        w.writerows(recs)
    log(f"Exportado {len(recs)} anuncios -> {DETAIL_CSV.name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["index", "detail", "export", "all"], default="all")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    session = requests.Session()
    try:
        if a.step in ("index", "all"):
            step_index(session)
        if a.step in ("detail", "all"):
            step_detail(session, a.limit)
        if a.step in ("detail", "export", "all"):
            export_csv()
    except BlockedError as e:
        log(f"DETENIDO: {e}")


if __name__ == "__main__":
    main()
