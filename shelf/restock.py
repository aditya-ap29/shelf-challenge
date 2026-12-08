"""Part B: turn the detections into a restock list the store team can act on."""
from __future__ import annotations

MIN_SCORE = 0.5


def _centre(box: list[float]) -> tuple[float, float]:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def _find_shelf(shelves: list[dict], cy: float) -> dict | None:
    return next((s for s in shelves if s["y1"] <= cy < s["y2"]), None)


def _find_section(shelf: dict, cx: float) -> int | None:
    return next((i for i, sec in enumerate(shelf["sections"]) if sec["x1"] <= cx < sec["x2"]), None)


def _count_gaps(detections: list[dict], plan: dict) -> dict[tuple[int, int], int]:
    """Gaps per (index of shelf, index of section) of one photo."""
    counts: dict[tuple[int, int], int] = {}
    for d in detections:
        if d.get("label") != "gap" or d.get("score", 1.0) < MIN_SCORE:
            continue
        cx, cy = _centre(d["box"])
        shelf = _find_shelf(plan["shelves"], cy)
        section = _find_section(shelf, cx) if shelf else None
        if section is not None:
            key = (plan["shelves"].index(shelf), section)
            counts[key] = counts.get(key, 0) + 1
    return counts


def _line(location: str, shelf: dict, section: dict, n: int) -> str:
    return f"{location}, shelf {shelf['shelf']}: {n} gap{'s' if n != 1 else ''}, restock {section['product']}"


def restock(detections_by_image: dict[str, list[dict]], planogram: dict[str, dict]) -> list[str]:
    """The restock list for a set of shelf photos.

    detections_by_image: {"shelf_0001.jpg": [what detect() returned for that photo], ...}
    planogram: as in data/shelves/planogram.json:
        {"shelf_0001.jpg": {"location": "Aisle 1, bay 1", "shelves": [
            {"shelf": 1, "y1": 11, "y2": 113, "sections": [{"x1": 0, "x2": 210, "product": "Cereal"}, ...]},
            ...]}}

    Count the gaps: detections with label "gap" and score >= 0.5. A gap belongs to the shelf where
    y1 <= the centre y of its box < y2, and to the section where x1 <= the centre x of its box < x2.
    For every section with at least one gap, write one line:
        "Aisle 1, bay 1, shelf 2: 3 gaps, restock Biscuits"     ("1 gap" when there is only one)
    Lines go photo by photo in planogram order, then shelf 1 (the top) first, then sections left to right.
    """
    lines: list[str] = []
    for name, plan in planogram.items():
        counts = _count_gaps(detections_by_image.get(name, []), plan)
        for (si, ci), n in sorted(counts.items()):
            shelf = plan["shelves"][si]
            lines.append(_line(plan["location"], shelf, shelf["sections"][ci], n))
    return lines
