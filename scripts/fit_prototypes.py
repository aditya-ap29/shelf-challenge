"""Learn what each product looks like from the labelled photos and save it to shelf/prototypes.json.

    python scripts/fit_prototypes.py            # uses the first 250 photos (the train split)

For every product we keep: its colour (the share of red, green, blue in the lower part of the pack, which does not
change with the light), the spread of that colour, and its usual width and height in pixels.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shelf.features import BAND_BOTTOM, BAND_TOP, chromaticity  # noqa: E402
from shelf.layout import find_shelves  # noqa: E402

PRODUCTS = ["Biscuits", "Cereal", "Juice", "Soap", "Noodles", "Tea"]


def fit(data: Path, n_train: int = 250) -> dict:
    labels = json.loads((data / "labels.json").read_text())
    colours = {p: [] for p in PRODUCTS}
    sizes = {p: [] for p in PRODUCTS + ["gap"]}
    for name in list(labels)[:n_train]:
        image = np.asarray(Image.open(data / "images" / name)).astype(np.float32)
        shelves = find_shelves(image)
        for item in labels[name]:
            x1, y1, x2, y2 = item["box"]
            sizes[item["label"]].append((x2 - x1, y2 - y1))
            if item["label"] == "gap":
                continue
            shelf = min(shelves, key=lambda s: abs(s.y2 - y2))
            band = image[shelf.y2 - BAND_TOP:shelf.y2 - BAND_BOTTOM, x1 + 3:x2 - 3].reshape(-1, 3).mean(axis=0)
            colours[item["label"]].append(chromaticity(band))
    out = {}
    for p in PRODUCTS:
        c = np.array(colours[p])
        w, h = np.median(np.array(sizes[p]), axis=0)
        out[p] = {"chroma": c.mean(axis=0).round(4).tolist(), "chroma_std": np.maximum(c.std(axis=0), 0.006).round(4).tolist(),
                  "width": int(w), "height": int(h)}
    return out


if __name__ == "__main__":
    protos = fit(ROOT / "data" / "shelves")
    (ROOT / "shelf" / "prototypes.json").write_text(json.dumps(protos, indent=1))
    print(json.dumps(protos))
