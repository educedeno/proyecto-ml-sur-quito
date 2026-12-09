"""Feature extraction con transfer learning: CLIP (ViT-B/32, preentrenado por OpenAI) sobre la foto de portada.

Para cada foto en data/cache/fotos/ se guardan:
* `clip_000`..`clip_511`: el embedding de la imagen (normalizado). En el modelo se reduce con PCA dentro del pipeline.
* `foto_<concepto>`: similitud "zero-shot" con descripciones de texto (interpretables: lujo, obra gris, deterioro...).
  Es la probabilidad softmax entre los conceptos de cada grupo, calculada solo con la imagen (no usa el precio).

Salida: data/processed/fotos_clip.csv (solo anuncios con foto; los demás quedan como faltantes al unir).
Referencia: A. Radford et al., "Learning transferable visual models from natural language supervision," ICML 2021.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

ROOT = Path(__file__).resolve().parents[1]
FOTOS = ROOT / "data" / "cache" / "fotos"
OUT = ROOT / "data" / "processed" / "fotos_clip.csv"
MODELO = "openai/clip-vit-base-patch32"

# Cada grupo compite entre sí (softmax): se guarda la probabilidad de cada opción
GRUPOS = {
    "calidad": {"foto_lujo": "a photo of a luxurious modern house with high-end finishes",
                "foto_estandar": "a photo of an ordinary simple house",
                "foto_deteriorada": "a photo of an old run-down house in poor condition",
                "foto_obra_gris": "a photo of an unfinished house with bare bricks and concrete"},
    "escena": {"foto_fachada": "a photo of the facade of a building from the street",
               "foto_interior": "a photo of the interior of a home",
               "foto_edificio": "a photo of a tall apartment building",
               "foto_render": "a computer-generated architectural render"},
}


def _tensor(out):
    """transformers >= 5 devuelve un objeto de salida; las versiones anteriores, el tensor."""
    return out if isinstance(out, torch.Tensor) else out.pooler_output


def main() -> None:
    fotos = sorted(FOTOS.glob("*.jpg"))
    model = CLIPModel.from_pretrained(MODELO).eval()
    proc = CLIPProcessor.from_pretrained(MODELO)
    textos = [t for g in GRUPOS.values() for t in g.values()]
    with torch.no_grad():
        ti = proc(text=textos, return_tensors="pt", padding=True)
        temb = _tensor(model.get_text_features(**ti))
        temb = temb / temb.norm(dim=-1, keepdim=True)
    filas = []
    for i in range(0, len(fotos), 32):
        lote = fotos[i:i + 32]
        imgs = [Image.open(f).convert("RGB") for f in lote]
        with torch.no_grad():
            emb = _tensor(model.get_image_features(**proc(images=imgs, return_tensors="pt")))
            emb = emb / emb.norm(dim=-1, keepdim=True)
            sim = 100 * emb @ temb.T
        for f, e, s in zip(lote, emb.numpy(), sim):
            fila = {"posting_id": f.stem}
            j = 0
            for g in GRUPOS.values():
                p = torch.softmax(s[j:j + len(g)], 0).numpy()
                fila.update(dict(zip(g.keys(), p)))
                j += len(g)
            fila.update({f"clip_{k:03d}": v for k, v in enumerate(e)})
            filas.append(fila)
        print(f"{min(i + 32, len(fotos))}/{len(fotos)}", flush=True)
    out = pd.DataFrame(filas)
    out.to_csv(OUT, index=False, float_format="%.5f")
    print(f"{OUT.name}: {out.shape}")
    print(out[[c for c in out.columns if c.startswith("foto_")]].describe().T.round(3))


if __name__ == "__main__":
    main()
