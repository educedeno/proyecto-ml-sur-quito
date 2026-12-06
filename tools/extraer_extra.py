"""Extrae información adicional de las fichas ya descargadas (data/cache/) que el scraper no guardaba.

No vuelve a descargar nada: lee el HTML local de Plusvalía e icasas (Nuroa no tiene fichas, su robots.txt las prohíbe).
No guarda nombres, teléfonos ni identificadores de anunciantes: solo el tipo de anunciante y cuántos anuncios
publica (un número), calculado con un hash del ID del anunciante.

Salida: data/processed/extra_anuncios.csv (una fila por posting_id de sur_quito_limpio.csv).
"""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache"
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "extra_anuncios.csv"


def _num(v):
    if v is None:
        return np.nan
    m = re.search(r"\d+(?:[.,]\d+)?", str(v))
    return float(m.group(0).replace(",", ".")) if m else np.nan


def _hash(s):
    return hashlib.sha1(s.encode()).hexdigest()[:10] if s else None


def plusvalia(pid: str) -> dict:
    f = CACHE / "plusvalia" / f"{pid}.html"
    if not f.exists():
        return {}
    h = f.read_text(encoding="utf-8", errors="ignore")
    i = h.find("avisoInfo = {")
    seg = h[i:i + 60000] if i >= 0 else ""
    r = {}
    m = re.search(r"'pictures'\s*:\s*(\[.*?\])\s*,\s*\n", seg, re.S)
    r["n_fotos"] = m.group(1).count("multimediaTypeId") if m else np.nan
    m = re.search(r'"publisherTypeId":"(\d+)"', h)
    r["anunciante_inmobiliaria"] = float(m.group(1) == "2") if m else np.nan
    m = re.search(r"'premier'\s*:\s*(\w+)", seg)
    r["aviso_destacado"] = float(m.group(1) == "true") if m else np.nan
    m = re.search(r"'publisherId'\s*:\s*'(\d+)'", seg)
    r["anunciante_hash"] = _hash(m.group(1)) if m else None
    return r


def icasas(pid: str) -> dict:
    f = CACHE / "icasas" / f"{pid}.html"
    if not f.exists():
        return {}
    h = f.read_text(encoding="utf-8", errors="ignore")
    r = {"n_fotos": float(len(re.findall(r'class="item mfp-gallery"', h))),
         "anunciante_inmobiliaria": float("schema.org/RealEstateAgent" in h),
         "aviso_destacado": np.nan}
    m = re.search(r'class="agency-listing-link"[^>]*href="([^"]+)"', h)
    r["anunciante_hash"] = _hash(m.group(1)) if m else None
    return r


def caracteristicas(raw: pd.DataFrame, prefijo: str) -> pd.DataFrame:
    filas = []
    for _, row in raw.iterrows():
        try:
            cv = json.loads(row["caracteristicas_valor"]) if isinstance(row["caracteristicas_valor"], str) else {}
        except json.JSONDecodeError:
            cv = {}
        g = lambda *ks: next((cv[k] for k in cv for kk in ks if kk.lower() in k.lower()), None)
        tp, cred, est, amu = g("Tipo de precio"), g("Tipo de crédito"), g("Estado de conservación"), g("Amueblado")
        filas.append({
            "posting_id": f"{prefijo}-{row['posting_id']}",
            "precio_negociable": np.nan if tp is None else float(str(tp).lower().startswith("negoc")),
            "credito_vis_vip": float(cred is not None),
            "piso_ubicacion": _num(g("Piso en el que se encuentra", "Piso")) if prefijo == "pv" else _num(cv.get("Piso")),
            "bodegas": _num(g("Bodega")),
            "balcones": _num(g("Balcón")),
            "ascensor": float(g("Ascensor") is not None),
            "frente_m": _num(g("de frente")),
            "fondo_m": _num(g("de fondo")),
            "estado_excelente": np.nan if est is None else float("excel" in str(est).lower()),
            "amueblado": np.nan if amu is None else float(str(amu).lower().startswith(("amueblado", "semi"))),
        })
    return pd.DataFrame(filas)


def main() -> None:
    limpio = pd.read_csv(ROOT / "data" / "processed" / "sur_quito_limpio.csv", dtype={"posting_id": str})
    filas = []
    for pid in limpio["posting_id"]:
        pre, _, raw_id = pid.partition("-")
        d = plusvalia(raw_id) if pre == "pv" else icasas(raw_id) if pre == "ic" else {}
        filas.append({"posting_id": pid, **d})
    ex = pd.DataFrame(filas)
    car = pd.concat([caracteristicas(pd.read_csv(RAW / "plusvalia_sur_quito_raw.csv", dtype={"posting_id": str}), "pv"),
                     caracteristicas(pd.read_csv(RAW / "icasas_sur_quito_raw.csv", dtype={"posting_id": str}), "ic")])
    ex = ex.merge(car, on="posting_id", how="left")
    # Tamaño del anunciante: nº de anuncios suyos en el dataset limpio (no depende del precio)
    ex["anuncios_del_anunciante"] = ex.groupby("anunciante_hash")["posting_id"].transform("size")
    ex = ex.drop(columns="anunciante_hash")
    ex.to_csv(OUT, index=False)
    print(f"{OUT.name}: {ex.shape}")
    print(ex.notna().mean().round(2).to_string())


if __name__ == "__main__":
    main()
