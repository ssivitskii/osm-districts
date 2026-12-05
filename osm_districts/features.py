"""Сетка ячеек и признаки: состав объектов, плотность, доля промзоны, застройка."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .osm import FEATURE_NAMES, FEATURES, fetch, industrial_query, poi_query, rings

SMOOTH_ALPHA = 10.0  # псевдо-объектов, притягивающих долю ячейки к средней по городу
IND_AREA_MIN = 0.3  # промзона: >= 30% площади ячейки под landuse=industrial|port
PCA_FEATURES = [*FEATURE_NAMES, "density", "industrial_area"]


def build_grid(bbox, cell_km):
    s, w, n, e = bbox
    lat_step = cell_km / 111.0
    lon_step = cell_km / (111.0 * np.cos(np.radians((s + n) / 2)))
    rows = int(np.ceil((n - s) / lat_step))
    cols = int(np.ceil((e - w) / lon_step))
    return s, w, lat_step, lon_step, rows, cols


def classify_feature(tags):
    for cat, filters in FEATURES.items():
        for key, val in filters:
            if key in tags and (val is None or tags[key] == val):
                return cat
    return None


def count_matrix(elements, bbox, cell_km):
    """-> (число объектов каждой категории по ячейкам, центры ячеек (lat, lon))."""
    s, w, lat_step, lon_step, rows, cols = build_grid(bbox, cell_km)
    counts = np.zeros((rows * cols, len(FEATURE_NAMES)))
    for el in elements:
        cat = classify_feature(el.get("tags", {}))
        if el["type"] == "node":
            lat, lon = el["lat"], el["lon"]
        elif el.get("center"):
            lat, lon = el["center"]["lat"], el["center"]["lon"]
        else:
            continue
        if cat is None:
            continue
        r, c = int((lat - s) / lat_step), int((lon - w) / lon_step)
        if 0 <= r < rows and 0 <= c < cols:
            counts[r * cols + c, FEATURE_NAMES.index(cat)] += 1
    i = np.arange(rows * cols)
    centers = np.column_stack([s + (i // cols + 0.5) * lat_step, w + (i % cols + 0.5) * lon_step])
    return counts, centers


def industrial_area(elements, bbox, cell_km, sub=10):
    """Доля площади каждой ячейки под landuse=industrial|port по sub x sub контрольным точкам.
    Нужна потому, что промзона в OSM — один большой полигон и при подсчёте объектов даёт 1."""
    from matplotlib.path import Path as MplPath
    s, w, lat_step, lon_step, rows, cols = build_grid(bbox, cell_km)
    lats = s + (np.arange(rows * sub) + 0.5) * lat_step / sub
    lons = w + (np.arange(cols * sub) + 0.5) * lon_step / sub
    LON, LAT = np.meshgrid(lons, lats)
    pts = np.column_stack([LON.ravel(), LAT.ravel()])
    covered = np.zeros(len(pts), dtype=bool)
    for el in elements:
        for ring in rings(el):
            if len(ring) < 4:
                continue
            r = np.array(ring)
            m = ((pts[:, 0] >= r[:, 0].min()) & (pts[:, 0] <= r[:, 0].max()) &
                 (pts[:, 1] >= r[:, 1].min()) & (pts[:, 1] <= r[:, 1].max()) & ~covered)
            if m.any():
                idx = np.flatnonzero(m)
                covered[idx[MplPath(r).contains_points(pts[idx])]] = True
    return covered.reshape(rows, sub, cols, sub).mean(axis=(1, 3)).ravel()


def neighborhood(V, rows, cols, window):
    """Сумма значений по окну window x window ячеек вокруг каждой ячейки: район шире одной ячейки."""
    if window <= 1:
        return V
    G = V.reshape(rows, cols, -1)
    r = window // 2
    P = np.pad(G, ((r, r), (r, r), (0, 0)))
    out = sum(P[i:i + rows, j:j + cols] for i in range(window) for j in range(window))
    return out.reshape(rows * cols, -1)


def to_shares(X, alpha=SMOOTH_ALPHA):
    """Сглаженные доли: (count + a*доля_города) / (total + a); 1 кафе из 3 объектов — не «33% кафе»."""
    city = X.sum(axis=0) / X.sum()
    return (X + alpha * city) / (X.sum(axis=1, keepdims=True) + alpha)


def log_lq(X):
    """log location quotient: во сколько раз доля категории выше городской. Не зависит от размера
    города и ставит редкие категории (кафе, офисы) на одну шкалу с частыми (магазины)."""
    S = to_shares(X)
    return np.log(S / S.mean(axis=0))


def log_density(X):
    return np.log1p(X.sum(axis=1, keepdims=True))


@dataclass
class City:
    """Признаки города. Все массивы по полной сетке, кроме F (только ячейки keep)."""
    bbox: tuple
    cell_km: float
    rows: int
    cols: int
    X: np.ndarray        # число объектов по категориям в самой ячейке
    ind: np.ndarray      # доля площади ячейки под промзоной
    centers: np.ndarray  # центры ячеек (lat, lon)
    keep: np.ndarray     # ячейки, где объектов >= min_objects
    F: np.ndarray        # признаки модели для ячеек keep
    names: list          # названия столбцов F

    @property
    def rc(self):
        """Строка и столбец сетки каждой ячейки keep (для пространственной CV)."""
        flat = np.flatnonzero(self.keep)
        return np.column_stack([flat // self.cols, flat % self.cols])


def city_features(bbox, cache_dir: Path, cell_km=1.0, window=3, min_objects=10, buildings=None):
    """Признаки: log LQ и log плотности по окну window x window, доля промзоны самой ячейки
    (по окну жилой квартал у большого завода наследовал бы его площадь) и, если переданы
    здания (массив buildings.load), — признаки застройки по окну."""
    X, centers = count_matrix(fetch(poi_query(bbox), cache_dir, "poi")["elements"], bbox, cell_km)
    ind = industrial_area(fetch(industrial_query(bbox), cache_dir, "industrial")["elements"],
                          bbox, cell_km)
    *_, rows, cols = build_grid(bbox, cell_km)
    XW = neighborhood(X, rows, cols, window)
    keep = X.sum(axis=1) >= min_objects
    F = np.hstack([log_lq(XW[keep]), log_density(XW[keep]), ind[keep][:, None]])
    names = list(PCA_FEATURES)
    if buildings is not None:
        from .buildings import BUILDING_FEATURES, building_features, building_grid
        G = building_grid(buildings, bbox, cell_km)
        F = np.hstack([F, building_features(neighborhood(G, rows, cols, window)[keep], window, cell_km)])
        names += BUILDING_FEATURES
    return City(bbox, cell_km, rows, cols, X, ind, centers, keep, F, names)
