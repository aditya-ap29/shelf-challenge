"""Score the detector on the photos the model never tuned on (the last 50), the way the hidden checks do.

    python scripts/evaluate.py [--from 250] [--to 300]

Prints: mAP@0.5 (all classes), the share of shelves with the right number of gaps, and how many restock lines
are right when built from the detections and from the true boxes.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shelf import CLASSES, detect, restock  # noqa: E402

import os
DATA = Path(os.environ.get("SHELF_DATA", ROOT / "data" / "shelves"))


def iou(a, b) -> float:
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(iw, 0) * max(ih, 0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def average_precision(preds: list[tuple[str, float, list]], truths: dict[str, list], threshold: float = 0.5) -> float:
    """AP of one class: preds are (image, score, box); truths are {image: [boxes]}."""
    total = sum(len(v) for v in truths.values())
    if total == 0:
        return float("nan")
    used = {k: [False] * len(v) for k, v in truths.items()}
    hits = []
    for name, _, box in sorted(preds, key=lambda p: -p[1]):
        best, best_i = 0.0, -1
        for i, t in enumerate(truths.get(name, [])):
            v = iou(box, t)
            if v > best:
                best, best_i = v, i
        ok = best >= threshold and not used[name][best_i]
        if ok:
            used[name][best_i] = True
        hits.append(ok)
    tp = np.cumsum(hits)
    recall = tp / total
    precision = tp / (np.arange(len(hits)) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    prev = np.concatenate([[0], recall[:-1]])
    return float(((recall - prev) * envelope).sum())


def gaps_per_shelf(dets, plan) -> list[int]:
    out = []
    for s in plan["shelves"]:
        out.append(sum(1 for d in dets if d["label"] == "gap" and d.get("score", 1) >= 0.5
                       and s["y1"] <= (d["box"][1] + d["box"][3]) / 2 < s["y2"]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="lo", type=int, default=250)
    ap.add_argument("--to", dest="hi", type=int, default=300)
    args = ap.parse_args()
    labels = json.loads((DATA / "labels.json").read_text())
    plan = json.loads((DATA / "planogram.json").read_text())
    names = list(labels)[args.lo:args.hi]
    t0 = time.time()
    dets = {n: detect(DATA / "images" / n) for n in names}
    per_photo = (time.time() - t0) / len(names)

    aps = {}
    for c in CLASSES:
        preds = [(n, d["score"], d["box"]) for n in names for d in dets[n] if d["label"] == c]
        truths = {n: [b["box"] for b in labels[n] if b["label"] == c] for n in names}
        aps[c] = average_precision(preds, truths)
    right = total = 0
    for n in names:
        truth = [{"label": b["label"], "box": b["box"], "score": 1.0} for b in labels[n]]
        for a, b in zip(gaps_per_shelf(dets[n], plan[n]), gaps_per_shelf(truth, plan[n])):
            right += a == b
            total += 1
    sub = {n: plan[n] for n in names}
    expected = restock({n: [{"label": b["label"], "box": b["box"], "score": 1.0} for b in labels[n]] for n in names}, sub)
    mine = restock(dets, sub)
    print("AP@0.5 per class:", {k: round(v, 3) for k, v in aps.items()})
    print(f"mAP@0.5: {np.nanmean(list(aps.values())):.3f}")
    print(f"gap count right on {right}/{total} shelves ({100 * right / total:.1f}%)")
    print(f"restock lines: {len(set(mine) & set(expected))}/{len(expected)} exactly right, {len(mine)} written; {per_photo:.2f}s per photo")


if __name__ == "__main__":
    main()
