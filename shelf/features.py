"""Per-column measurements of one shelf: how occupied each column is, and its colour."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Rows (counted up from the board top) that every pack covers: the shortest pack is about 29 px tall, and the
# price tags only reach 6 px above the board.
BAND_TOP, BAND_BOTTOM = 26, 9
BACK_ROWS = (4, 10)          # rows under the board above where the back wall is always visible
OCCUPIED_SHARE = 0.04        # a column is occupied when its colour differs from the back wall by this share of it...
NOISE_FLOOR = 14.0           # ...but never by less than this (grey levels): sensor noise matters most in dark photos
STRENGTH_SCALE = 56.0        # scales the distance to about 1.0 for a pack standing on a dark wall


def chromaticity(rgb: np.ndarray) -> np.ndarray:
    """Share of each colour channel: it stays the same when the light gets brighter or darker."""
    return rgb / np.maximum(rgb.sum(axis=-1, keepdims=True), 1e-6)


@dataclass
class ShelfColumns:
    back: np.ndarray        # (W, 3) back wall colour in each column (so a shadow or a bright side cancels out)
    occupancy: np.ndarray   # (W,) fraction of the band's pixels that differ from the back wall
    strength: np.ndarray    # (W,) average distance from the back wall, smoothed
    colour_sums: np.ndarray  # (W + 1, 3) running sum of the band's mean colour: fast average over any x range


def differs_from_back(mean_rows: np.ndarray, back: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distance of each column's colour from the back wall, and whether that is clearly more than noise."""
    distance = np.linalg.norm(mean_rows - back, axis=-1)
    limit = np.maximum(OCCUPIED_SHARE * np.linalg.norm(back, axis=-1), NOISE_FLOOR)
    return distance, distance > limit


def measure(image: np.ndarray, y1: int, y2: int) -> ShelfColumns:
    img = image.astype(np.float32)
    back = np.median(img[y1 + BACK_ROWS[0]:y1 + BACK_ROWS[1]], axis=0)
    column_colour = img[y2 - BAND_TOP:y2 - BAND_BOTTOM].mean(axis=0)  # averaging the rows averages the noise away
    distance, occupied = differs_from_back(column_colour, back)
    strength = np.minimum(distance / np.maximum(np.linalg.norm(back, axis=-1), STRENGTH_SCALE), 1.5)
    sums = np.vstack([np.zeros((1, 3), np.float32), np.cumsum(column_colour, axis=0)])
    return ShelfColumns(back=back, occupancy=occupied.astype(np.float32), strength=strength, colour_sums=sums)


def mean_colour(cols: ShelfColumns, x1: int, x2: int) -> np.ndarray:
    """Average band colour over the columns x1..x2-1."""
    x1, x2 = max(0, x1), min(len(cols.occupancy), x2)
    return (cols.colour_sums[x2] - cols.colour_sums[x1]) / max(x2 - x1, 1)


def occupied_runs(cols: ShelfColumns, min_width: int = 20) -> list[tuple[int, int]]:
    """Stretches of columns that hold something (a pack or several packs standing close together)."""
    mask = cols.occupancy > 0.5
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    return [(int(a), int(b)) for a, b in zip(starts, ends) if b - a >= min_width]
