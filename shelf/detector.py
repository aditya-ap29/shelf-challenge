"""Part A: find the packs and the gaps in one shelf photo.

Classical computer vision (numpy and Pillow, no model to train or download):
  1. layout   - the shelf boards, from the known camera set-up;
  2. features - per column: how different from the back wall, and what colour;
  3. decompose- split the occupied stretches into packs and name the product (colour + width);
  4. gaps     - the empty facings between packs, from the spacing arithmetic.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from . import prototypes
from .decompose import Pack, _colour_cost, decompose, typical_spacing
from .features import NOISE_FLOOR, OCCUPIED_SHARE, ShelfColumns, measure, occupied_runs
from .gaps import DEFAULT_SPACING, find_gaps
from .layout import Shelf, find_shelves

CLASSES = ["Biscuits", "Cereal", "Juice", "Soap", "Noodles", "Tea", "gap"]
TOP_SEARCH = 100          # tallest pack is 84 px (+3)


def _pack_top(image: np.ndarray, cols: ShelfColumns, y2: int, x1: int, x2: int) -> int:
    """The first row of the pack: scan up from the board until the row looks like the back wall again."""
    lo, hi = x1 + 4, max(x1 + 5, x2 - 4)
    rows = image[max(0, y2 - TOP_SEARCH):y2 - 9, lo:hi].astype(np.float32)
    distance = np.linalg.norm(rows - cols.back[lo:hi], axis=2)           # (rows, columns), per pixel
    typical = np.median(distance, axis=1)                                # the middle column resists stripes and noise
    limit = max(OCCUPIED_SHARE * float(np.linalg.norm(cols.back[lo:hi], axis=1).mean()), NOISE_FLOOR)
    empty_rows = np.where(~(typical > limit)[::-1])[0]
    height_above = int(empty_rows[0]) if len(empty_rows) else len(typical)
    return y2 - 9 - height_above


def _pack_detections(image: np.ndarray, cols: ShelfColumns, shelf: Shelf, packs: list[Pack]) -> list[dict]:
    out = []
    for p in packs:
        top = _pack_top(image, cols, shelf.y2, p.x1, p.x2)
        colour_cost = _colour_cost(cols, p.x1, p.x2, p.label)
        out.append({"label": p.label, "box": [int(p.x1), int(top), int(p.x2), int(shelf.y2)],
                    "score": float(np.clip(0.98 - colour_cost / 40, 0.5, 0.98))})
    return out


def _detect_shelf(image: np.ndarray, shelf: Shelf) -> list[dict]:
    cols = measure(image, shelf.y1, shelf.y2)
    runs = occupied_runs(cols)
    tiled = decompose(cols, runs)
    spacing = typical_spacing(tiled)
    if spacing is not None:
        tiled = decompose(cols, runs, spacing)       # second look, now that the spacing is known
        spacing = typical_spacing(tiled) or spacing
    packs = sorted((p for run in tiled for p in run), key=lambda p: p.x1)
    gaps = find_gaps(packs, shelf.y2, spacing or DEFAULT_SPACING, image.shape[1])
    found = _pack_detections(image, cols, shelf, packs)
    found += [{"label": "gap", "box": [g.x1, g.y1, g.x2, g.y2], "score": float(g.score)} for g in gaps]
    return found


def detect(image_path: str | Path) -> list[dict]:
    """Every pack and every gap in one shelf photo (a 640x480 JPEG like those in data/shelves/images).

    Return one dict per object:
        {"label": str, "box": [x1, y1, x2, y2], "score": float}
    - label: one of CLASSES. "gap" means one empty facing: the space where one pack should stand.
      Two empty facings side by side are two gaps, each with its own box.
    - box: in pixels, x1 < x2 and y1 < y2, with (0, 0) the top-left corner of the photo.
    - score: your confidence from 0 to 1. Boxes with score >= 0.5 are the ones you "found": only they count for
      the gap counts and the restock list. Lower scores still count for mAP, so you may return them too.
    """
    prototypes.load()
    image = np.asarray(Image.open(image_path).convert("RGB"))
    detections: list[dict] = []
    for shelf in find_shelves(image):
        detections += _detect_shelf(image, shelf)
    return detections
