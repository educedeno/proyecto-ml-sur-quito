"""
Scraper de anuncios de venta de casas y departamentos en el Sur de Quito (nuroa.com.ec).

Proyecto ML 202610 - Grupo 5 (Sur de Quito). Tercera fuente.

Nuroa es un buscador que agrega anuncios de otros portales. Su robots.txt (revisado el
2026-11-25) PROHÍBE las fichas (/listing/, /detail/, /adform/), así que este scraper solo lee
las PÁGINAS DE RESULTADOS (/venta/{busqueda}?page=N), que sí están permitidas. De cada tarjeta
se obtiene: ID del anuncio, título, precio, habitaciones, baños, área, coordenadas, fragmento
de la descripción y "actualizado hace ...". No hay descripción completa ni características.

El ID de Nuroa es el mismo identificador del anuncio en la red Proppit (icasas/Properati), así
que la limpieza puede detectar con exactitud los anuncios que ya están en icasas.

Extracción responsable: pausas de 4-7 s, no se evaden bloqueos (se detiene), no se guardan
nombres de anunciantes, teléfonos ni correos. HTML solo en data/cache/nuroa/ (en .gitignore).

Uso:
  python scraping/nuroa_scraper.py
"""

from __future__ import annotations

import csv
import random
import re
import time
from datetime import date, datetime
from pathlib import Path

import requests
from bs4 import BeautifulSoup

BASE = "https://www.nuroa.com.ec"
# Búsquedas del sur de Quito (casas y departamentos). Nuroa publica páginas por barrio.
BUSQUEDAS = [f"{t}-{z}" for t in ("casa", "departamento") for z in (
    "quito-sur", "quitumbe-quito", "solanda-quito", "chillogallo-quito", "la-magdalena-quito",
    "guamani-quito", "la-ecuatoriana-quito", "villaflora-quito", "san-bartolo-quito",
    "el-recreo-quito", "la-argelia-quito", "chimbacalle-quito", "turubamba-quito")]
MAX_PAGES = 12
DELAY = (4.0, 7.0)

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
CACHE_DIR = ROOT / "data" / "cache" / "nuroa"
OUT_CSV = RAW_DIR / "nuroa_sur_quito_raw.csv"
LOG_FILE = RAW_DIR / "nuroa_log.txt"
HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/130.0 Safari/537.36"),
    "Accept-Language": "es-EC,es;q=0.9",
}
PHONE_RE = re.compile(r"(\+?593[\s-]?)?\(?0?9\d\)?[\s.-]?\d{3}[\s.-]?\d{3,4}|\b0[2-7][\s-]?\d{3}[\s-]?\d{4}\b")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
FIELDS = ["posting_id", "fuente", "url_busqueda", "busqueda", "pagina", "fecha_extraccion", "tipo_inmueble",
          "titulo", "precio", "moneda", "habitaciones", "banos", "area_m2", "latitud", "longitud",
          "actualizado", "descripcion_fragmento"]


class BlockedError(RuntimeError):
    pass


def log(msg: str) -> None:
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


_last = 0.0


def fetch(session, url):
    global _last
    for intento in range(2):
        wait = random.uniform(*DELAY) - (time.time() - _last)
        if wait > 0:
            time.sleep(wait)
        _last = time.time()
        r = session.get(url, headers=HEADERS, timeout=30, allow_redirects=True)
        r.encoding = "utf-8"
        if r.status_code in (401, 403, 429, 503) or "<title>just a moment" in r.text[:3000].lower():
            if intento == 0:
                log(f"Bloqueo ({r.status_code}) en {url}; esperando 90 s")
                time.sleep(90)
                continue
            raise BlockedError(url)
        return r
    raise BlockedError(url)


def num(t):
    m = re.search(r"\d[\d.,]*", t or "")
    if not m:
        return None
    s = m.group(0).rstrip(".,").replace(".", "").replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def parse(html, busqueda, pagina, url):
    s = BeautifulSoup(html, "lxml")
    out = []
    for r in s.select("div.nu_row[id^=nu_flat_]"):
        pid = r["id"][len("nu_flat_"):]
        tit = r.select_one("h3.nu_list_title:not(.nu_mobile)") or r.select_one("h3.nu_list_title")
        precio = r.select_one("span.nu_price")
        rec = {k: None for k in FIELDS}
        rec.update(posting_id=pid, fuente="nuroa", url_busqueda=url, busqueda=busqueda, pagina=pagina,
                   fecha_extraccion=date.today().isoformat(),
                   tipo_inmueble="Casa" if busqueda.startswith("casa") else "Departamento",
                   titulo=" ".join(tit.get_text(" ", strip=True).split()) if tit else None)
        if precio:
            pt = precio.get_text(" ", strip=True)
            rec["precio"], rec["moneda"] = num(pt), ("USD" if "$" in pt else pt)
        for li in r.select("ul.nu_features li"):
            t = li.get_text(" ", strip=True).lower()
            if "habitaci" in t or "dormitorio" in t:
                rec["habitaciones"] = num(t)
            elif "baño" in t:
                rec["banos"] = num(t)
            elif "m²" in t and "usd" not in t:
                rec["area_m2"] = num(t)
        mapa = r.select_one("[data-lat][data-lon]")
        if mapa:
            try:
                rec["latitud"], rec["longitud"] = float(mapa["data-lat"]), float(mapa["data-lon"])
            except (ValueError, KeyError):
                pass
        upd = r.select_one("span.nu_desc_updated")
        rec["actualizado"] = upd.get_text(" ", strip=True) if upd else None
        desc = r.select_one("div.description")
        if desc:
            t = " ".join(desc.get_text(" ", strip=True).split())
            rec["descripcion_fragmento"] = PHONE_RE.sub("[TEL]", EMAIL_RE.sub("[EMAIL]", t))
        out.append(rec)
    total = None
    t = s.find("title")
    if t:
        total = num(t.get_text().split(" - ")[-1])
    return out, total


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    filas, vistos = [], set()
    try:
        for b in BUSQUEDAS:
            total_b = None  # el total se lee solo en la página 1 (en las demás el título trae el n.º de página)
            for p in range(1, MAX_PAGES + 1):
                url = f"{BASE}/venta/{b}" + (f"?page={p}" if p > 1 else "")
                cache = CACHE_DIR / f"{b}_p{p}.html"
                if cache.exists():
                    html, final = cache.read_text(encoding="utf-8"), url
                else:
                    r = fetch(session, url)
                    if r.status_code != 200:
                        log(f"{b} p{p}: HTTP {r.status_code}")
                        break
                    html, final = r.text, r.url
                    cache.write_text(html, encoding="utf-8")
                recs, total = parse(html, b, p, url)
                if p == 1:
                    total_b = total
                total = total_b
                nuevos = [x for x in recs if x["posting_id"] not in vistos]
                for x in nuevos:
                    vistos.add(x["posting_id"])
                filas += nuevos
                log(f"{b} p{p}: {len(recs)} tarjetas, {len(nuevos)} nuevas (total búsqueda: {total}, url final: {final})")
                if not recs or len(nuevos) == 0 or (total and p * 25 >= total):
                    break
    except BlockedError as e:
        log(f"DETENIDO por bloqueo: {e}")
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(filas)
    log(f"Total: {len(filas)} anuncios únicos -> {OUT_CSV.name}")


if __name__ == "__main__":
    main()
