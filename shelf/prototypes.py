"""The learned look of each product (see scripts/fit_prototypes.py)."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

PRODUCTS = ["Biscuits", "Cereal", "Juice", "Soap", "Noodles", "Tea"]
WIDTH_SLACK = 3  # a pack is its product's width plus or minus 3 px


@lru_cache(maxsize=1)
def load() -> dict[str, dict]:
    raw = json.loads((Path(__file__).with_name("prototypes.json")).read_text())
    return {p: {"chroma": np.array(v["chroma"]), "std": np.array(v["chroma_std"]),
                "width": v["width"], "height": v["height"]} for p, v in raw.items()}
