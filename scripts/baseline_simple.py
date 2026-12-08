"""Option A for RESEARCH.md: the simplest classical method, to compare with the final one.

Every occupied stretch is ONE pack (named by its average colour), and a wider hole between stretches is split into
equal facings with a fixed 7 px spacing. No tiling search, no per-product widths for splitting.

    python scripts/baseline_simple.py [--from 250] [--to 300]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate  # noqa: E402
from shelf import prototypes  # noqa: E402
from shelf.features import chromaticity, mean_colour, measure, occupied_runs  # noqa: E402
from shelf.layout import find_shelves  # noqa: E402

SPACING = 7


def simple_detect(path) -> list[dict]:
    image = np.asarray(Image.open(path).convert("RGB"))
    protos, out = prototypes.load(), []
    for shelf in find_shelves(image):
        cols = measure(image, shelf.y1, shelf.y2)
        edge, last_w = 0, 56
        for a, b in occupied_runs(cols) + [(640, 640)]:
            hole = a - edge
            n = max(0, round((hole - SPACING) / (last_w + SPACING)))
            for i in range(n):
                w = (hole - (n + 1) * SPACING) / n
                x1 = edge + SPACING + i * (w + SPACING)
                out.append({"label": "gap", "box": [round(x1), shelf.y2 - 60, round(x1 + w), shelf.y2], "score": 0.9})
            if b > a:
                c = chromaticity(mean_colour(cols, a + 3, b - 3))
                label = min(protos, key=lambda p: float(np.linalg.norm((c - protos[p]["chroma"]) / protos[p]["std"])))
                out.append({"label": label, "box": [a, shelf.y2 - protos[label]["height"], b, shelf.y2], "score": 0.9})
                last_w, edge = b - a, b
    return out


if __name__ == "__main__":
    evaluate.detect = simple_detect
    evaluate.main()
