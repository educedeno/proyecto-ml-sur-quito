"""Variables de entorno urbano a partir de OpenStreetMap (© colaboradores de OpenStreetMap, licencia ODbL).

Entrada: data/external/osm_sur_quito.json, descargado UNA vez con la API Overpass para el rectángulo del sur de Quito
(lat −0.42 a −0.20, lng −78.62 a −78.47). La consulta solo envía ese rectángulo, nunca coordenadas de los anuncios.
Para volver a descargarlo: python tools/enriquecer_osm.py --descargar

Salida: data/processed/osm_features.csv (una fila por posting_id). Ninguna variable usa el precio.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "external" / "osm_sur_quito.json"
OUT = ROOT / "data" / "processed" / "osm_features.csv"
BBOX = "-0.42,-78.62,-0.20,-78.47"
QUERY = f"""[out:json][timeout:120];
(
  node["amenity"~"^(school|college|university|hospital|clinic|pharmacy|bank|marketplace|police|place_of_worship|restaurant|fast_food|cafe)$"]({BBOX});
  node["shop"]({BBOX});
  node["highway"="bus_stop"]({BBOX});
  node["railway"="station"]({BBOX});
  node["station"="subway"]({BBOX});
  way["leisure"="park"]({BBOX});
  way["shop"="mall"]({BBOX});
  way["highway"~"^(motorway|trunk|primary)$"]({BBOX});
);
out center tags;"""
CENTRO_HISTORICO = (-0.2202, -78.5126)  # Plaza de San Francisco


def descargar() -> None:
    import requests
    r = requests.post("https://overpass-api.de/api/interpreter", data={"data": QUERY},
                      headers={"User-Agent": "academic-ml-project/1.0"}, timeout=180)
    r.raise_for_status()
    SRC.parent.mkdir(exist_ok=True)
    SRC.write_bytes(r.content)


def categoria(t: dict) -> str | None:
    if t.get("shop") == "mall":
        return "centro_comercial"
    if "shop" in t:
        return "tienda"
    a = t.get("amenity")
    if a in ("restaurant", "fast_food", "cafe"):
        return "comida"
    if a in ("school", "college", "university"):
        return "educacion"
    if a in ("hospital", "clinic"):
        return "salud"
    if a in ("bank", "pharmacy", "marketplace", "police", "place_of_worship"):
        return a
    if t.get("highway") == "bus_stop":
        return "parada_bus"
    if t.get("highway") in ("motorway", "trunk", "primary"):
        return "via_principal"
    if t.get("leisure") == "park":
        return "parque"
    if t.get("station") == "subway" or (t.get("railway") == "station" and "metro" in t.get("name", "").lower()):
        return "metro"
    return None


def km(lat1, lng1, lat2, lng2):
    """Distancia aproximada en km (en el ecuador 1° ≈ 111.32 km en ambos ejes)."""
    return 111.32 * np.hypot(lat1[:, None] - lat2[None, :], lng1[:, None] - lng2[None, :])


def main() -> None:
    if "--descargar" in sys.argv or not SRC.exists():
        descargar()
    els = json.loads(SRC.read_text(encoding="utf-8"))["elements"]
    pts = []
    for e in els:
        c = categoria(e.get("tags", {}))
        lat, lng = (e.get("lat"), e.get("lon")) if "lat" in e else (e.get("center", {}).get("lat"), e.get("center", {}).get("lon"))
        if c and lat is not None:
            pts.append((c, lat, lng))
    poi = pd.DataFrame(pts, columns=["cat", "lat", "lng"])

    df = pd.read_csv(ROOT / "data" / "processed" / "sur_quito_limpio.csv", dtype={"posting_id": str})
    la, ln = df["latitud"].to_numpy(), df["longitud"].to_numpy()
    out = pd.DataFrame({"posting_id": df["posting_id"]})
    for cat in ["tienda", "comida", "parada_bus", "educacion", "salud", "bank", "pharmacy", "parque"]:
        p = poi[poi["cat"] == cat]
        out[f"osm_{cat}_500m"] = (km(la, ln, p["lat"].to_numpy(), p["lng"].to_numpy()) < 0.5).sum(1)
    for cat in ["metro", "centro_comercial", "salud", "via_principal", "parque", "marketplace"]:
        p = poi[poi["cat"] == cat]
        out[f"osm_dist_{cat}_km"] = km(la, ln, p["lat"].to_numpy(), p["lng"].to_numpy()).min(1)
    out["osm_dist_centro_historico_km"] = km(la, ln, np.array([CENTRO_HISTORICO[0]]), np.array([CENTRO_HISTORICO[1]]))[:, 0]
    out.to_csv(OUT, index=False)
    print(poi["cat"].value_counts().to_string())
    print(f"\n{OUT.name}: {out.shape}")
    print(out.describe().T.round(2).to_string())


if __name__ == "__main__":
    main()
