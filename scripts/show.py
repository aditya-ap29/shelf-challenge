"""Draw what detect() finds on a photo, print it, and show the restock lines.

    python scripts/show.py shelf_0001.jpg            # saves outputs/shelf_0001_detected.png and opens it
    python scripts/show.py shelf_0001.jpg --no-open  # only save it
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shelf import detect, restock  # noqa: E402

DATA = Path(os.environ.get("SHELF_DATA", ROOT / "data" / "shelves"))
COLOURS = {"gap": (255, 0, 0), "Biscuits": (0, 120, 255), "Cereal": (0, 160, 0), "Juice": (0, 200, 200),
           "Soap": (150, 0, 200), "Noodles": (255, 140, 0), "Tea": (120, 80, 0)}


def draw(image_path: Path, detections: list[dict], out: Path) -> None:
    image = Image.open(image_path).convert("RGB")
    pen = ImageDraw.Draw(image)
    for d in detections:
        x1, y1, x2, y2 = d["box"]
        colour = COLOURS.get(d["label"], (0, 0, 0))
        pen.rectangle([x1, y1, x2, y2], outline=colour, width=3 if d["label"] == "gap" else 2)
        pen.text((x1 + 3, y1 + 2), f"{d['label']} {d['score']:.2f}", fill=colour)
    out.parent.mkdir(exist_ok=True)
    image.save(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("image", help="a photo name from data/shelves/images, or a path")
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()
    path = Path(args.image)
    if not path.exists():
        path = DATA / "images" / args.image
    detections = detect(path)
    out = ROOT / "outputs" / f"{path.stem}_detected.png"
    draw(path, detections, out)

    print(json.dumps(detections[:5], indent=1), f"... ({len(detections)} detections in total)")
    plan = json.loads((DATA / "planogram.json").read_text())
    if path.name in plan:
        print("\nRestock list:")
        print("\n".join(restock({path.name: detections}, {path.name: plan[path.name]})) or "(nothing to restock)")
    print(f"\nPicture saved to {out}")
    if not args.no_open and hasattr(os, "startfile"):
        os.startfile(out)  # Windows: opens the picture


if __name__ == "__main__":
    main()
