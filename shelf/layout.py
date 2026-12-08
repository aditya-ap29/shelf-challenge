"""Find the shelf boards in a photo, using what we know of the camera set-up.

Every photo is 640x480 with 3 or 4 shelves.  The boards are full-width bands whose thickness falls in a small
range, so we try every layout that is possible, keep the one whose board edges are the sharpest, and then snap each
board's top edge to the exact row.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

H = 480
SNAP_RANGE = 3        # how far (rows) the exact board edge may be from the layout's estimate
SNAP_ROWS_ABOVE, SNAP_ROWS_BELOW = 3, 4


@dataclass(frozen=True)
class Shelf:
    y1: int  # first row of the shelf (just under the board above)
    y2: int  # the board top: products stand here


def _layouts():
    """Every (n shelves, top, mid, bottom, level) the camera set-up allows."""
    for n in (3, 4):
        for bottom in range(18, 23):
            for mid in range(11, 15):
                for top in range(8, 13):
                    level = (H - top - bottom - (n - 1) * mid) // n
                    if H - bottom - (n - 1) * mid - n * level == top:
                        yield n, top, mid, bottom, level


def _score(medians: np.ndarray, n: int, top: int, mid: int, bottom: int, level: int) -> tuple[float, list[int]]:
    """How well a layout fits: sharp board edges, and every board the same colour."""
    y2s = [top + level * (i + 1) + mid * i for i in range(n)]
    edges = [top] + [y + mid for y in y2s[:-1]]  # where a board meets the back wall
    jump = np.mean([np.linalg.norm(medians[e + 3] - medians[e - 3]) for e in edges])
    heights = [mid] * (n - 1) + [bottom]
    colours = np.array([np.median(medians[y + 4:y + h - 2], axis=0) for y, h in zip(y2s, heights)]
                       + [np.median(medians[1:top - 1], axis=0)])
    spread = np.linalg.norm(colours - np.median(colours, axis=0), axis=1).mean()
    return float(jump - 2 * spread), y2s


def _snap_to_board_top(medians: np.ndarray, y2: int, board_height: int) -> int:
    """The exact row where the board starts.

    We look a few rows either side of the layout's estimate for the row where "unlike the board" above turns into
    "like the board" below. Judging by contrast, not by the first board-like row, stops a pack whose colour is close
    to the board's from pulling the edge up.
    """
    colour = np.median(medians[y2 + 4:y2 + board_height - 2], axis=0)
    unlike_board = np.linalg.norm(medians - colour, axis=1)
    candidates = range(max(SNAP_ROWS_ABOVE, y2 - SNAP_RANGE), y2 + SNAP_RANGE + 1)
    return max(candidates, key=lambda y: unlike_board[y - SNAP_ROWS_ABOVE:y].mean() - unlike_board[y:y + SNAP_ROWS_BELOW].mean())


def find_shelves(image: np.ndarray) -> list[Shelf]:
    """The shelves of one photo (an HxWx3 array), top to bottom."""
    medians = np.median(image.astype(np.float32), axis=1)
    best = max(((*_score(medians, n, top, mid, bottom, level), n, top, mid, bottom) for n, top, mid, bottom, level in _layouts()),
               key=lambda r: r[0])
    _, y2s, n, top, mid, bottom = best
    shelves, y1 = [], top
    for i, y2 in enumerate(y2s):
        board_height = mid if i < n - 1 else bottom
        shelves.append(Shelf(y1=y1, y2=_snap_to_board_top(medians, y2, board_height)))
        y1 = y2 + board_height
    return shelves
