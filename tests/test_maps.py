from osm_districts.maps import district_outlines, segments

BBOX = (-1.0, -1.0, 2.0, 2.0)  # (south, west, north, east)
CITY = {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]}


def rect(x0, x1, y0, y1, step=0.05):
    """Контур прямоугольника в формате Overpass (lon/lat) с точками через step."""
    n = lambda a, b: max(2, round(abs(b - a) / step) + 1)
    lin = lambda a, b, k: [a + (b - a) * i / (k - 1) for i in range(k)]
    pts = ([(x, y0) for x in lin(x0, x1, n(x0, x1))] + [(x1, y) for y in lin(y0, y1, n(y0, y1))]
           + [(x, y1) for x in lin(x1, x0, n(x0, x1))] + [(x0, y) for y in lin(y1, y0, n(y0, y1))])
    return [{"lon": x, "lat": y} for x, y in pts]


def relation(name, level, geom):
    return {"type": "relation", "tags": {"name": name, "admin_level": level},
            "members": [{"type": "way", "role": "outer", "geometry": geom}]}


def test_segments_split_on_points_outside_bbox():
    geom = [{"lon": 0, "lat": 0}, {"lon": 1, "lat": 0}, None, {"lon": 2, "lat": 0}, {"lon": 3, "lat": 0}, None]
    assert segments(geom) == [[(0, 0), (1, 0)], [(2, 0), (3, 0)]]


def test_only_districts_inside_city_are_labelled():
    inner = [relation(f"{i} район", "9", rect(i / 3, (i + 1) / 3, 0, 1)) for i in range(3)]
    # соседи области касаются города общей границей x = 1
    outer = [relation(f"сосед {i}", "9", rect(1, 1.8, i / 3, (i + 1) / 3)) for i in range(3)]
    names = {n for n, *_ in district_outlines(inner + outer, BBOX, CITY)}
    assert names == {"0 район", "1 район", "2 район"}


def test_level_with_district_names_preferred():
    districts = [relation(f"{i} район", "9", rect(i / 3, (i + 1) / 3, 0, 1)) for i in range(3)]
    settlements = [relation(f"поселение {i}", "8", rect(i / 4, (i + 1) / 4, 0, 1)) for i in range(4)]
    names = {n for n, *_ in district_outlines(districts + settlements, BBOX)}
    assert names == {"0 район", "1 район", "2 район"}
