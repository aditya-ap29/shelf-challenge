# AZ4C Campus Assignment, Level 3: Empty Shelf Detection

Welcome. This is the Level 3 problem of AZ4C's campus drive (computer vision). It should take **about 10 to 12
hours**, and you have **3 days** to submit it. You only need free tools: Python 3.10 or newer, Git, a GitHub account,
and (if you want to train a model) a free Google Colab GPU.

> **Keep the `shelf` folder and its function names as they are.** Our hidden tests run your code through
> them, so a renamed or moved folder can't be graded. Add your own files and modules around them. We grade
> one problem: if you started another level first, delete that level's folder before you hand in.

## The business

Nimbus Mart is a (fictional) supermarket chain. When a shelf goes empty, customers walk away and the sale is lost.
Today a person walks the aisles twice a day to spot gaps. Nimbus Mart has put a fixed camera in front of each shelf
bay and wants a restock list from the photos, like this:

```
Aisle 4, bay 2, shelf 2: 3 gaps, restock Biscuits
```

## The problem

Each photo shows one bay with 3 or 4 shelves. There are 6 products (all fictional brands): **Biscuits, Cereal,
Juice, Soap, Noodles, Tea**. Each has its own pack size and colours. A **gap** is one empty facing: the space where
one pack should stand. The photos are not perfect: the light changes, one side can be darker, there can be a shadow,
price tags hide the bottom of some packs, and there is blur, noise and JPEG compression.

The **planogram** says which product belongs on which part of each shelf. You use it to turn gaps into the list.

## Research first (15 points)

Before you build, compare **two** ways to detect the packs and the gaps, and write it up in `RESEARCH.md` (one page).
Some options:

- a small pretrained **YOLO** model (for example YOLOv8n or YOLO11n from Ultralytics), fine-tuned on your images in
  free Google Colab;
- a **torchvision** detector (for example Faster R-CNN with a MobileNet backbone), fine-tuned the same way;
- **classical computer vision** with numpy and Pillow: colours, edges, the empty back of the shelf, the pack sizes.

Say what you compared, what you chose and why, how many images you labelled or used, and one number that shows it
works: the **mAP@0.5** on images you kept aside. Explain mAP in your own words (what IoU 0.5 means, and what
precision and recall are).

These photos are synthetic, so they are simpler than real store photos. A careful classical method can do well here.
Whatever you choose, tell us what would change on real photos.

## Get started

```bash
python data/generate.py --me your.email@example.com   # use the email your invitation was sent to
pip install -r requirements.txt
python -m pytest            # the sample tests: they fail until you write your code
```

`generate.py` makes **your own** photos in `data/shelves/` (about 30 seconds, about 30 MB):

| File | What it is |
| --- | --- |
| `images/shelf_0001.jpg` ... | 300 photos, 640x480 |
| `labels/shelf_0001.txt` ... | YOLO labels: `class_id cx cy w h` (0 to 1) |
| `labels.json` | the same boxes in pixels: `{"shelf_0001.jpg": [{"label": "Tea", "box": [x1, y1, x2, y2]}]}` |
| `planogram.json` | for each photo: the location and, per shelf, its rows (`y1`, `y2`) and sections (`x1`, `x2`, product) |
| `restock.txt` | the right restock list for these 300 photos (made from the true boxes) |
| `data.yaml`, `train.txt`, `val.txt` | ready for Ultralytics: first 250 photos to train, last 50 to check |

Every student gets different photos, so please use your invitation email: we make new photos from it to check your
work. Don't commit `data/shelves/` (it is in `.gitignore`). In Colab, clone your repo and run `generate.py` there.

## Part A: detect (required)

Write `detect(image_path)` in `shelf/detector.py`. It returns every pack and every gap in one photo:

```python
[{"label": "Biscuits", "box": [x1, y1, x2, y2], "score": 0.93}, {"label": "gap", "box": [...], "score": 0.81}, ...]
```

The docstring is the exact contract. If you train a model, keep the weights in your repo (under 50 MB) and load them
in `detect()`, so it runs offline on our machine. It must handle 50 photos in under 30 minutes on a CPU.

## Part B: the restock list (required)

Write `restock(detections_by_image, planogram)` in `shelf/restock.py`. It places each gap on its shelf and section
and returns lines like `"Aisle 4, bay 2, shelf 2: 3 gaps, restock Biscuits"`. The docstring gives the exact rules.

Write **your own tests** in `tests/` for the cases you found tricky. We read them.

## Licences (all free for this assignment)

- Ultralytics YOLO: **AGPL-3.0**. Fine for a student assignment; a company would need a commercial licence or would
  have to publish its code.
- torchvision: **BSD-3-Clause**. Free to use, including in products.
- numpy, Pillow, pytest: permissive open-source licences.

Say in `RESEARCH.md` which licence your choice has and what it would mean for Nimbus Mart.

## Deliverables

1. A **public GitHub repository** with your code, your tests, `RESEARCH.md`, and this README with the "Your notes"
   section filled in.
2. A **video of at most 5 minutes** (screen and voice): run your code on a few photos, show the restock list, and
   explain one design choice in your own words. Upload it unlisted to YouTube, Loom or Google Drive.

Use the submit link in your invitation email to send us both links before the deadline.

## How we score

| Part | Points |
| --- | --- |
| Hidden checks on 50 new photos made for you: detect runs (5), mAP@0.5 (20), gap count per shelf (10), restock list from true boxes (5), restock list from your own detections (10). Scored in steps, so partial work earns partial points | 50 |
| `RESEARCH.md` | 15 |
| Video | 15 |
| Code quality | 10 |
| Your own tests | 5 |
| README and AI note | 5 |
| Level 3 bonus | +10 |

AI tools (ChatGPT, Copilot and others) are allowed. Be honest about how you used them: it counts. Working code you
understand beats clever code you can't explain. Good luck.

## Your notes

**How to run**

```bash
pip install -r requirements.txt
python data/generate.py --me your.email@example.com
python scripts/fit_prototypes.py          # learns each product's colour and size from the first 250 photos
python -m pytest                          # the sample tests and my own tests
python scripts/evaluate.py                # mAP@0.5, gap counts and restock lines on the last 50 photos
python scripts/baseline_simple.py         # the simpler method I compared against (see RESEARCH.md)
python scripts/show.py shelf_0001.jpg     # draw the detections on a photo and print its restock list
```

`from shelf import detect, restock` is all the hidden tests need. There are no model weights and no network use; it
runs on a CPU in about 0.5 to 2 s per photo. `fit_prototypes.py` writes `shelf/prototypes.json`, which is committed.

**What I built (classical computer vision with numpy and Pillow)**

1. `shelf/layout.py` finds the shelf boards. The camera set-up allows only a few board thicknesses, so I try every
   possible layout, keep the one with the sharpest board edges and one consistent board colour, and then place each
   board's top edge on the exact row.
2. `shelf/features.py` measures every column of a shelf against the back wall of that same column, so uneven light and
   shadows cancel out. It uses rows that every pack covers and the price tags never reach.
3. `shelf/decompose.py` splits each occupied stretch into packs with dynamic programming: each pack must have one of
   the six product widths (plus or minus 3 px) and that product's colour. This separates touching packs and names the product.
4. `shelf/gaps.py` uses the fact that a shelf is `spacing, facing, spacing, facing, ...`, so a hole of a given length
   holds a predictable number of empty facings. It picks the count (and product) that explains the length best.
5. `shelf/restock.py` is Part B, following the rules in its docstring.

**What was hard**

- Dark photos: comparing single pixels with the wall was mostly noise. Averaging the rows of each column first, with a
  noise floor, fixed it.
- Pale Soap packs on bright walls: the packs were overexposed, only 25 to 40 grey levels from the wall, and my limit
  was too strict, so whole rows of packs went missing. Lowering the limit raised gap counts from about 95.5% to about 98%.
- Board edges: a pack whose colour is close to the board's pulled the edge up by several pixels. Choosing the row with
  the strongest contrast fixed it.
- Empty sections: if a whole section of one product is empty, its width cannot be seen, so the gap size is a guess.
  This causes most of the remaining wrong shelves.

**What I would improve with more time**

- Estimate the spacing from the whole shelf (the facings must add up to the full width) instead of from the visible gaps.
- Make the gap scores reflect real confidence, so that the 0.5 limit is more meaningful.
- For real store photos, fine-tune a detector such as YOLO on labelled photos. My method only works because these photos
  are synthetic (see section 6 of RESEARCH.md).

**How I used AI tools**

I used an AI assistant (Claude) throughout this assignment. It wrote most of the code and the first drafts of the
tests, `RESEARCH.md` and these notes, and it ran the experiments in its own sandbox that led to the fixes above. I ran the
code on my own laptop with my own email's data, ran the tests and the evaluation scripts, produced the numbers in
`RESEARCH.md` from my own runs, and tried a real-looking photo to see where the method breaks. I read through the code
so that I can explain it. The decisions about what to compare, what to submit and what to say about real photos were mine.