"""Descarga la foto de PORTADA de cada anuncio de Plusvalía del dataset limpio.

Extracción responsable:
* robots.txt de img10.naventcdn.com (CDN de imágenes de Plusvalía) prohíbe todo salvo `/*.jpg?isFirstImage=true`,
  es decir, solo la primera foto de cada aviso. Solo se descarga esa, en tamaño pequeño (360x266).
* icasas.ec prohíbe en su robots.txt las rutas de imágenes (/img/, /urlImages/), así que no se descargan sus fotos.
* Nuroa no tiene fichas (su robots.txt las prohíbe).
* Pausa aleatoria de 2–4 s entre descargas. Reanudable: no vuelve a bajar lo que ya existe.

Las URLs se leen del HTML ya guardado en data/cache/plusvalia/. Las fotos quedan en data/cache/fotos/ (no se versionan).
"""
import random
import re
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache"
FOTOS = CACHE / "fotos"
UA = "Mozilla/5.0 (proyecto academico ML USFQ)"


def url_portada(pid: str) -> str | None:
    f = CACHE / "plusvalia" / f"{pid}.html"
    if not f.exists():
        return None
    h = f.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r'"url360x266":"(https://img10\.naventcdn\.com/[^"]+\.jpg\?isFirstImage=true)"', h)
    return m.group(1) if m else None


def main() -> None:
    FOTOS.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / "data" / "processed" / "sur_quito_limpio.csv", dtype={"posting_id": str})
    ids = [p for p in df["posting_id"] if p.startswith("pv-")]
    s = requests.Session()
    s.headers["User-Agent"] = UA
    ok = 0
    for n, pid in enumerate(ids, 1):
        dst = FOTOS / f"{pid}.jpg"
        if dst.exists():
            ok += 1
            continue
        url = url_portada(pid.split("-", 1)[1])
        if not url:
            continue
        try:
            r = s.get(url, timeout=30)
            if r.status_code == 200 and r.headers.get("content-type", "").startswith("image"):
                dst.write_bytes(r.content)
                ok += 1
            else:
                print(f"{pid}: HTTP {r.status_code}")
                if r.status_code in (403, 429):
                    print("Bloqueo o límite de solicitudes: se detiene sin insistir.")
                    break
        except requests.RequestException as e:
            print(f"{pid}: {e}")
        if n % 25 == 0:
            print(f"{n}/{len(ids)} ({ok} fotos)", flush=True)
        time.sleep(random.uniform(2, 4))
    print(f"Listo: {ok} fotos en {FOTOS}")


if __name__ == "__main__":
    main()
