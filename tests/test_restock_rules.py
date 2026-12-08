"""Our own tests for Part B: the tricky cases of the restock rules."""
from shelf import restock

PLAN = {
    "a.jpg": {"location": "Aisle 1, bay 1", "shelves": [
        {"shelf": 1, "y1": 10, "y2": 110, "sections": [{"x1": 0, "x2": 300, "product": "Tea"},
                                                      {"x1": 300, "x2": 640, "product": "Soap"}]},
        {"shelf": 2, "y1": 120, "y2": 220, "sections": [{"x1": 0, "x2": 640, "product": "Biscuits"}]}]},
    "b.jpg": {"location": "Aisle 1, bay 2", "shelves": [
        {"shelf": 1, "y1": 10, "y2": 110, "sections": [{"x1": 0, "x2": 640, "product": "Juice"}]}]},
}


def gap(x1, y1, x2, y2, score=0.9):
    return {"label": "gap", "box": [x1, y1, x2, y2], "score": score}


def test_score_of_exactly_half_counts_and_just_below_does_not():
    assert restock({"a.jpg": [gap(10, 40, 50, 110, 0.5)]}, PLAN) == ["Aisle 1, bay 1, shelf 1: 1 gap, restock Tea"]
    assert restock({"a.jpg": [gap(10, 40, 50, 110, 0.499)]}, PLAN) == []


def test_section_boundary_uses_the_centre_and_x2_is_exclusive():
    centre_at_300 = gap(280, 40, 320, 110)       # centre x = 300 -> belongs to the second section
    centre_at_299 = gap(279, 40, 319, 110)       # centre x = 299 -> first section
    assert restock({"a.jpg": [centre_at_300]}, PLAN) == ["Aisle 1, bay 1, shelf 1: 1 gap, restock Soap"]
    assert restock({"a.jpg": [centre_at_299]}, PLAN) == ["Aisle 1, bay 1, shelf 1: 1 gap, restock Tea"]


def test_shelf_is_chosen_by_the_centre_y_not_the_bottom():
    # bottom edge dips into the next shelf's rows, but the centre is still on shelf 1
    assert restock({"a.jpg": [gap(10, 60, 50, 125)]}, PLAN) == ["Aisle 1, bay 1, shelf 1: 1 gap, restock Tea"]


def test_gap_between_shelves_is_ignored():
    assert restock({"a.jpg": [gap(10, 112, 50, 118)]}, PLAN) == []


def test_other_labels_are_not_counted_and_photos_keep_planogram_order():
    dets = {"b.jpg": [gap(10, 40, 50, 110)],
            "a.jpg": [{"label": "Tea", "box": [10, 40, 50, 110], "score": 0.99}, gap(400, 40, 440, 110),
                      gap(450, 40, 490, 110), gap(10, 150, 80, 220)]}
    assert restock(dets, PLAN) == ["Aisle 1, bay 1, shelf 1: 2 gaps, restock Soap",
                                   "Aisle 1, bay 1, shelf 2: 1 gap, restock Biscuits",
                                   "Aisle 1, bay 2, shelf 1: 1 gap, restock Juice"]


def test_photo_without_detections_gives_no_lines():
    assert restock({}, PLAN) == []
