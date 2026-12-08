"""Find the empty facings: the stretches between packs that are wider than the spacing between two packs.

On a shelf the facings are laid out as   spacing, facing, spacing, facing, ..., spacing   across the full photo width, so
a stretch between two neighbours that holds m empty facings has the length   (m + 1) * spacing + the m facings' widths.
We pick the m (and the products those facings belong to) that explains the length best.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from . import prototypes

DEFAULT_SPACING = 7.0
WIDTH_NOISE = 3.0         # each facing is its product's width plus or minus 3 px
UNKNOWN_SECTION_COST = 2.5  # an empty section of a product we cannot see next to the gap is a less likely story
MAX_FACINGS = 14


@dataclass
class Gap:
    x1: int
    x2: int
    y1: int
    y2: int
    score: float


def _widths(product: str) -> float:
    return float(prototypes.load()[product]["width"])


def _explain(length: float, spacing: float, plan: list[tuple[str, int]]) -> float:
    """How badly a plan (product, number of empty facings) explains the stretch. Smaller is better."""
    m = sum(count for _, count in plan)
    expected = (m + 1) * spacing + sum(_widths(p) * c for p, c in plan)
    noise = WIDTH_NOISE * math.sqrt(max(m, 1)) + 2.0
    return abs(length - expected) / noise


def _candidate_plans(left: str | None, right: str | None, length: float, spacing: float) -> list[list[tuple[str, int]]]:
    """Which products, how many empty facings each, from left to right."""
    most = max(1, min(MAX_FACINGS, int(length // (spacing + 31))))
    products = list(prototypes.load())
    sides = [p for p in dict.fromkeys([left, right]) if p]
    plans: list[list[tuple[str, int]]] = [[]]
    if len(sides) == 2:
        plans += [[(sides[0], a), (sides[1], b)] for a in range(most + 1) for b in range(most + 1) if 0 < a + b <= most]
        others = [p for p in products if p not in sides]
        plans += [[(sides[0], a), (z, c), (sides[1], b)] for z in others for a in range(2) for b in range(2)
                  for c in range(1, most + 1) if a + b + c <= most]
    elif len(sides) == 1:
        s = sides[0]
        plans += [[(s, a)] for a in range(1, most + 1)]
        others = [p for p in products if p != s]
        order = (lambda z, a, c: [(s, a), (z, c)]) if left else (lambda z, a, c: [(z, c), (s, a)])
        plans += [order(z, a, c) for z in others for a in range(2) for c in range(1, most + 1) if a + c <= most]
    else:  # a shelf with no packs at all: nothing to tell us the product
        plans += [[(p, a)] for p in products for a in range(1, most + 1)]
    return [[(p, c) for p, c in plan if c > 0] for plan in plans]


def _plan_cost(plan, left, right, length, spacing) -> float:
    unknown = sum(1 for p, _ in plan if p not in (left, right) and (left or right))
    return _explain(length, spacing, plan) + UNKNOWN_SECTION_COST * unknown


def fill_stretch(left: str | None, right: str | None, x_from: int, x_to: int, y2: int, spacing: float) -> list[Gap]:
    """The empty facings between two neighbours (None means the edge of the photo)."""
    length = x_to - x_from
    if length < spacing + 28:
        return []
    plans = _candidate_plans(left, right, length, spacing)
    best = min(plans, key=lambda plan: (_plan_cost(plan, left, right, length, spacing), sum(c for _, c in plan)))
    if not best:
        return []
    cost = _plan_cost(best, left, right, length, spacing)
    facings = [p for p, c in best for _ in range(c)]
    free = length - (len(facings) + 1) * spacing
    scale = free / sum(_widths(p) for p in facings)
    protos = prototypes.load()
    gaps, x = [], x_from + spacing
    for p in facings:
        w = _widths(p) * scale
        cx, nominal_w, nominal_h = x + w / 2, protos[p]["width"], protos[p]["height"]
        score = max(0.55, min(0.95, 0.95 - 0.12 * cost))
        gaps.append(Gap(round(cx - nominal_w / 2), round(cx + nominal_w / 2), y2 - nominal_h, y2, score))
        x += w + spacing
    return gaps


def find_gaps(packs: list, y2: int, spacing: float, width: int = 640) -> list[Gap]:
    """All empty facings on one shelf, given its packs (objects with .label, .x1, .x2) sorted left to right."""
    gaps: list[Gap] = []
    edges = [(None, 0)] + [(p.label, p.x2) for p in packs]
    nexts = [(p.label, p.x1) for p in packs] + [(None, width)]
    for (left, x_from), (right, x_to) in zip(edges, nexts):
        gaps += fill_stretch(left, right, x_from, x_to, y2, spacing)
    return gaps
