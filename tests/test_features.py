import numpy as np

from osm_districts.features import build_grid, count_matrix, industrial_area, log_lq, neighborhood
from osm_districts.osm import FEATURE_NAMES

BBOX = (60.0, 30.0, 60.02, 30.04)  # около 2×2 км


def cell_of(lat, lon, cell_km=1.0):
    s, w, lat_step, lon_step, rows, cols = build_grid(BBOX, cell_km)
    return int((lat - s) / lat_step) * cols + int((lon - w) / lon_step)


def test_objects_counted_in_their_cell():
    els = [
        {"type": "node", "lat": 60.001, "lon": 30.001, "tags": {"amenity": "cafe"}},
        {"type": "way", "center": {"lat": 60.015, "lon": 30.03}, "tags": {"amenity": "school"}},
        {"type": "node", "lat": 60.001, "lon": 30.001, "tags": {"amenity": "bench"}},  # не признак
        {"type": "node", "lat": 61.0, "lon": 30.001, "tags": {"amenity": "cafe"}},  # вне bbox
    ]
    X, centers = count_matrix(els, BBOX, 1.0)
    assert X.sum() == 2
    assert X[cell_of(60.001, 30.001), FEATURE_NAMES.index("cafe")] == 1
    assert X[cell_of(60.015, 30.03), FEATURE_NAMES.index("school")] == 1
    assert len(centers) == len(X)


def test_lq_is_zero_for_city_average_composition():
    X = np.array([[10, 20, 30], [1, 2, 3], [5, 10, 15]], dtype=float)
    assert np.allclose(log_lq(X), 0)


def test_lq_positive_for_overrepresented_category():
    X = np.array([[50, 1], [1, 50], [10, 10]], dtype=float)
    L = log_lq(X)
    assert L[0, 0] > 0 > L[0, 1]
    assert L[1, 1] > 0 > L[1, 0]


def test_neighborhood_sums_3x3_window():
    V = np.ones((3 * 4, 1))
    W = neighborhood(V, 3, 4, 3).reshape(3, 4)
    assert W[1, 1] == 9  # внутренняя ячейка: полное окно
    assert W[0, 0] == 4  # угол: окно обрезано краем сетки
    assert W[0, 1] == 6


def test_industrial_area_covers_exactly_one_cell():
    s, w, lat_step, lon_step, rows, cols = build_grid(BBOX, 1.0)
    ring = [(w, s), (w + lon_step, s), (w + lon_step, s + lat_step), (w, s + lat_step), (w, s)]
    el = {"type": "way", "geometry": [{"lon": x, "lat": y} for x, y in ring]}
    ind = industrial_area([el], BBOX, 1.0)
    assert ind[0] == 1.0
    assert np.all(ind[1:] == 0)
