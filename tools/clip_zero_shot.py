"""Feature extraction con transfer learning (CLIP, zero-shot) sobre la FOTO PRINCIPAL de los anuncios de Plusvalía.

Entrada: data/cache/fotos/pv-<id>.jpg (foto de portada; se descarga con scraping/fotos_portada.py respetando el
robots.txt del CDN de Plusvalía, que solo permite `/*.jpg?isFirstImage=true`). Las fotos NO se suben al repositorio.
Modelo: openai/clip-vit-base-patch32 (preentrenado, no se reentrena).

Para cada atributo se compara la imagen con dos frases opuestas y se guarda la probabilidad (softmax) de la primera.
`clip_pisos_esperados` es el valor esperado entre 1 y 4 pisos. Ninguna variable usa el precio.

Salida: data/processed/clip_zero_shot.csv (posting_id + 6 variables). Uso: python tools/clip_zero_shot.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

ROOT = Path(__file__).resolve().parents[1]
ATRIBUTOS = {
    "clip_buen_estado": ["a photo of a well-maintained house in good condition",
                         "a photo of an old deteriorated house in poor condition"],
    "clip_obra_gris": ["a photo of an unfinished building with bare grey concrete and exposed bricks",
                       "a photo of a finished painted building"],
    "clip_local_comercial": ["a photo of a building with a shop or commercial storefront on the ground floor",
                             "a photo of a purely residential house with no shops"],
    "clip_lujo": ["a photo of a modern luxurious high-end home", "a photo of a simple modest low-cost home"],
    "clip_fachada": ["a photo of a building facade taken from the street", "a photo of the inside of a room"],
}
PISOS = ["a photo of a one-story house", "a photo of a two-story house",
         "a photo of a three-story building", "a photo of a four-story or taller building"]


def main():
    fotos = sorted((ROOT / "data" / "cache" / "fotos").glob("pv-*.jpg"))
    modelo = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    frases = [f for par in ATRIBUTOS.values() for f in par] + PISOS
    with torch.no_grad():
        t = proc(text=frases, return_tensors="pt", padding=True)
        txt = modelo.text_projection(modelo.text_model(**t).pooler_output)
        txt = txt / txt.norm(dim=-1, keepdim=True)
        filas = []
        for i in range(0, len(fotos), 16):
            lote = fotos[i:i + 16]
            px = proc(images=[Image.open(f).convert("RGB") for f in lote], return_tensors="pt")["pixel_values"]
            img = modelo.visual_projection(modelo.vision_model(pixel_values=px).pooler_output)
            img = img / img.norm(dim=-1, keepdim=True)
            logits = modelo.logit_scale.exp() * img @ txt.T
            for j, f in enumerate(lote):
                fila, k = {"posting_id": f.stem}, 0
                for nombre in ATRIBUTOS:
                    fila[nombre] = float(torch.softmax(logits[j, k:k + 2], 0)[0])
                    k += 2
                p = torch.softmax(logits[j, k:k + 4], 0).numpy()
                fila["clip_pisos_esperados"] = float((p * np.arange(1, 5)).sum())
                filas.append(fila)
    out = pd.DataFrame(filas)
    out.to_csv(ROOT / "data" / "processed" / "clip_zero_shot.csv", index=False)
    print(f"{len(out)} fotos -> data/processed/clip_zero_shot.csv")


if __name__ == "__main__":
    main()
