# Research note (one page)

## 1. The question

Which way of finding packs and gaps in Nimbus Mart's shelf photos should we use, and does it work?

## 2. What I compared

Both options are classical (numpy and Pillow, no neural network). They share the same shelf-board finder and the same
per-column measurements, and differ in how a stretch of packs is understood. I did not train YOLO or a torchvision
detector (see section 6).

| | Option A: simple runs | Option B: tiling search + spacing arithmetic (chosen) |
| --- | --- | --- |
| How it works (2 lines) | Each occupied stretch is one pack, named by its average colour. A hole between stretches is cut into equal facings with a fixed 7 px spacing. | Each stretch is split by dynamic programming into packs that match a product's width (plus or minus 3 px) and colour. The facings in a hole come from `(m+1) * spacing + widths`, with the product taken from the neighbours. |
| Where it ran | CPU (my laptop) | CPU (my laptop) |
| Images used to train or tune | 250 (only to learn product colours and sizes) | 250 (the same) |
| Images kept aside to check | 50 (the last 50) | 50 (the last 50) |
| Time to train or tune | a few seconds | a few seconds |
| mAP@0.5 on the kept-aside images | 0.971 | **0.981** |
| Gap count right, per shelf (%) | 96.5% (166 of 172) | **98.3%** (169 of 172) |
| Restock lines exactly right | 155 of 160 | **158 of 160** |
| Time per photo | about 0.05 to 0.09 s | about 0.5 to 2 s |
| Licence | my own code; numpy BSD-3 and Pillow HPND, both permissive | the same |

Both are measured on my own photos. For a wider check I generated two more datasets from other emails (300 photos
each) and ran both options with colour prototypes fitted only on my own photos:

| Photos | Option A mAP@0.5 | Option B mAP@0.5 | Option A gap count right | Option B gap count right |
| --- | --- | --- | --- | --- |
| My email, all 300 (250 were used to fit colours) | 0.965 | 0.987 | 96.4% | 97.9% |
| Extra dataset "alpha", 300 new photos | 0.972 | 0.990 | 96.4% | 98.1% |
| Extra dataset "beta", 300 new photos | 0.969 | 0.991 | 95.2% | 98.6% |

## 3. What I chose and why

Option B. On the 50 photos kept aside it raised mAP@0.5 from 0.971 to 0.981 and the share of shelves with the right
gap count from 96.5% to 98.3%, and it was better on both extra datasets too. The gain comes from the "gap" class
(AP 0.903 against 0.860 on my kept-aside photos): Option A cannot split packs that touch, and it cannot tell how many
empty facings fit in a hole. Option B is slower, but about 2 s per photo is still far inside the 30-minute limit
for 50 photos.

Two measurement fixes mattered more than the choice between the options. Comparing the average colour of each column
with the back wall (not single pixels) removed the noise that made dark photos unusable, and lowering the
"differs from the wall" limit rescued pale, overexposed Soap packs on bright walls. Both came from looking at the photos
the detector got wrong.

## 4. mAP in my own words

A box is a hit when it has the right label and overlaps the true box enough. IoU (intersection over union) is the
overlap area divided by the area covered by both boxes together; at IoU 0.5 the overlap must be at least half of that.
Precision is the share of my boxes that are hits, and recall is the share of the true objects I found. I sort my boxes by
score and walk down the list, which gives a precision-recall curve for each class; the area under it is that class's
average precision (AP), and mAP is the mean of the AP over the seven classes (six products and "gap").

## 5. One number that shows it works

mAP@0.5 of 0.981 on 50 photos I did not fit on, with the gap count right on 98.3% of shelves and 158 of 160 restock lines
exactly right. On 600 photos from two other emails the same method scored 0.990 and 0.991.

## 6. What would change on real store photos

These photos are easy: flat colours, six known products with fixed sizes, a fixed camera, even spacing, and light that
changes only from left to right. I also tried both options on one realistic supermarket-style photo (glossy boxes,
metal shelf edges, a textured wall). I did not score it, because it has no labels, but both options failed: Option A
returned 6 boxes for about 25 visible packs, and Option B returned 27 boxes that mostly had the wrong product name or
sat on empty space. The reason is that both rely on fixed pack sizes, colours and spacing. For real photos I would
label a few hundred real shelf photos and fine-tune a detector such as YOLO11n or a torchvision Faster R-CNN, and
keep the classical code only as a sanity check. Licence note: Ultralytics YOLO is AGPL-3.0, so Nimbus Mart would need a
commercial licence or would have to publish its code; torchvision is BSD-3-Clause and free to use in a product. My
chosen method uses only permissive libraries, so Nimbus Mart could use it freely.

## 7. Sources

- Ultralytics YOLO documentation: https://docs.ultralytics.com
- torchvision detection models: https://pytorch.org/vision/stable/models.html
- Average precision and IoU: the Pascal VOC detection evaluation (Everingham et al.)