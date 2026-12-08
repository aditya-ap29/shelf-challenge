"""Our own tests for Part A on small synthetic photos (no data files needed)."""
import numpy as np
from PIL import Image

from shelf import detect
from shelf.gaps import fill_stretch
from shelf.layout import find_shelves



def test_fill_stretch_counts_empty_facings_between_two_packs():
    # two Tea packs (width 46) with spacing 7: after the left pack, 2 empty facings fit before the right pack
    left_end = 100
    right_start = left_end + 7 + 2 * (46 + 7)
    gaps = fill_stretch("Tea", "Tea", left_end, right_start, y2=200, spacing=7)
    assert len(gaps) == 2
    assert all(g.y2 == 200 and g.y2 - g.y1 == 66 and g.x2 - g.x1 == 46 for g in gaps)


def test_fill_stretch_gives_nothing_when_packs_are_just_one_spacing_apart():
    assert fill_stretch("Soap", "Soap", 100, 107, y2=200, spacing=7) == []


def test_fill_stretch_handles_an_empty_left_edge():
    gaps = fill_stretch(None, "Juice", 0, 7 + 34 + 7 + 34 + 7 + 12, y2=300, spacing=7)  # room for two Juice facings
    assert len(gaps) == 2 and gaps[0].x1 < gaps[1].x1


def test_find_shelves_on_a_plain_photo_still_returns_3_or_4_shelves():
    image = np.full((480, 640, 3), 120, np.uint8)
    assert len(find_shelves(image)) in (3, 4)


def test_detect_output_contract_on_a_blank_image(tmp_path):
    path = tmp_path / "blank.jpg"
    Image.fromarray(np.full((480, 640, 3), 90, np.uint8)).save(path)
    for d in detect(path):
        x1, y1, x2, y2 = d["box"]
        assert x1 < x2 and y1 < y2 and 0 <= d["score"] <= 1


def test_a_pale_pack_on_a_bright_wall_still_counts_as_occupied():
    """Regression: overexposed Soap packs sit only ~30 grey levels from a bright wall and used to be missed."""
    from shelf.features import measure, occupied_runs

    image = np.full((480, 640, 3), (195, 228, 214), np.uint8)
    image[60:110, 100:146] = (225, 240, 250)          # a pale pack, 46 px wide
    runs = occupied_runs(measure(image, y1=10, y2=110))
    assert any(abs(a - 100) <= 2 and abs(b - 146) <= 2 for a, b in runs)
