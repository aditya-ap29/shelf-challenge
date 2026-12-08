"""Split a stretch of occupied columns into packs, and say which product each one is.

Packs stand side by side with a small, fairly even spacing, so a stretch of k packs has a width of about
sum(widths) + (k - 1) * spacing. We try every way to tile the stretch (dynamic programming) and keep the one whose
colours best match the products, with each pack's width inside its product's range.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import prototypes
from .features import ShelfColumns, chromaticity, mean_colour

EDGE_SLACK = 3        # the stretch's ends can be off by a few pixels (blur)
EDGE_PENALTY = 0.4
INSET = 3             # ignore the pack's blurry outer columns when reading its colour
MAX_COLOUR_COST = 40.0
VALLEY_WEIGHT = 4.0   # a separation should look emptier than the inside of a pack


@dataclass
class Pack:
    label: str
    x1: int
    x2: int
    cost: float


def _colour_cost(cols: ShelfColumns, x1: int, x2: int, product: str) -> float:
    proto = prototypes.load()[product]
    chroma = chromaticity(mean_colour(cols, x1 + INSET, x2 - INSET))
    z = (chroma - proto["chroma"]) / proto["std"]
    return min(float((z ** 2).sum()) * 0.5, MAX_COLOUR_COST)


def _tile(cols: ShelfColumns, a: int, b: int, spacings: range, spacing_prior: float | None) -> list[Pack] | None:
    """Best tiling of columns a..b with packs. Returns None when no tiling fits."""
    protos = prototypes.load()
    options = [(p, w) for p, v in protos.items()
               for w in range(v["width"] - prototypes.WIDTH_SLACK, v["width"] + prototypes.WIDTH_SLACK + 1)]
    best: dict[tuple[int, str], tuple[float, tuple | None]] = {}
    for start in range(a - EDGE_SLACK, a + EDGE_SLACK + 1):
        for product, w in options:
            cost = _colour_cost(cols, start, start + w, product) + EDGE_PENALTY * abs(start - a)
            key = (start + w, product)
            if key not in best or cost < best[key][0]:
                best[key] = (cost, None, start)
    # best[(end, product)] = (cost, previous key, start of this pack)
    for end in range(a, b + EDGE_SLACK + 1):
        for product in protos:
            if (end, product) not in best:
                continue
            base = best[(end, product)][0]
            for gap in spacings:
                valley = VALLEY_WEIGHT * float(cols.strength[end:end + gap].mean()) if end + gap <= len(cols.strength) else 0.0
                prior = 0.0 if spacing_prior is None else 0.2 * abs(gap - spacing_prior)
                for nxt, w in options:
                    new_end = end + gap + w
                    if new_end > b + EDGE_SLACK:
                        continue
                    cost = base + valley + prior + _colour_cost(cols, end + gap, new_end, nxt)
                    key = (new_end, nxt)
                    if key not in best or cost < best[key][0]:
                        best[key] = (cost, (end, product), end + gap)
    finals = [(c + EDGE_PENALTY * abs(e - b), key) for key, (c, _, _) in best.items()
              for e in [key[0]] if abs(e - b) <= EDGE_SLACK]
    if not finals:
        return None
    _, key = min(finals)
    packs: list[Pack] = []
    while key is not None:
        cost, prev, start = best[key]
        packs.append(Pack(label=key[1], x1=start, x2=key[0], cost=cost))
        key = prev
    return packs[::-1]


def decompose(cols: ShelfColumns, runs: list[tuple[int, int]], spacing: float | None = None) -> list[list[Pack]]:
    """Packs of each run. With a known typical spacing, only spacings close to it are tried."""
    spacings = range(4, 15) if spacing is None else range(max(3, round(spacing) - 1), round(spacing) + 2)
    result = []
    for a, b in runs:
        tiling = _tile(cols, a, b, spacings, spacing)
        result.append(tiling if tiling else [])
    return result


def typical_spacing(tiled: list[list[Pack]]) -> float | None:
    gaps = [p2.x1 - p1.x2 for packs in tiled for p1, p2 in zip(packs, packs[1:])]
    return float(np.median(gaps)) if gaps else None
