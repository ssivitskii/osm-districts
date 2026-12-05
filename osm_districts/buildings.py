"""Признаки застройки по зданиям OSM: площадь пятна, этажность, число зданий.

Здания берутся из выгрузки OSM (.osm.pbf, например с download.bbbike.org или download.geofabrik.de):
весь город одним запросом Overpass не отдаёт. Нужен пакет osmium (pip install "osm-districts[pbf]").
"""

import re
from pathlib import Path

import numpy as np

from .features import build_grid

LEVELS_RE = re.compile(r"\d+(?:\.\d+)?")
BUILDING_FEATURES = ["bld_coverage", "bld_log_count", "bld_log_mean_area", "bld_levels"]


def cache_path(cache_dir, bbox):
    return Path(cache_dir) / ("buildings_" + "_".join(f"{x:.4f}" for x in bbox) + ".npz")


def parse_levels(v):
    m = LEVELS_RE.search(v or "")
    if not m:
        return np.nan
    x = float(m.group())
    return x if 0 < x < 100 else np.nan  # отсекаем явные ошибки разметки


def footprint(coords):
    """Площадь (м²) и центр полигона по формуле шнурков в локальной проекции; coords — [(lat, lon)]."""
    lat, lon = np.array(coords).T
    x = (lon - lon.mean()) * 111320.0 * np.cos(np.radians(lat.mean()))
    y = (lat - lat.mean()) * 110540.0
    area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    return area, lat.mean(), lon.mean()


def from_pbf(pbf, bbox, cache_dir):
    """Здания из выгрузки .osm.pbf -> массив (lat, lon, площадь м², этажность) с кэшем .npz.
    Учитывает и мультиполигоны с внутренними дворами (дома в историческом центре)."""
    import osmium

    s, w, n, e = bbox
    rows = []

    class Handler(osmium.SimpleHandler):
        def area(self, a):
            if "building" not in a.tags:
                return
            try:
                total, lat_c, lon_c = 0.0, None, None
                for outer in a.outer_rings():
                    ar, la, lo = footprint([(nd.lat, nd.lon) for nd in outer])
                    if lat_c is None:  # центр здания — по первому внешнему контуру
                        lat_c, lon_c = la, lo
                    total += ar
                    for inner in a.inner_rings(outer):
                        total -= footprint([(nd.lat, nd.lon) for nd in inner])[0]
            except osmium.InvalidLocationError:
                return  # узел за пределами выгрузки
            if lat_c is not None and s <= lat_c <= n and w <= lon_c <= e:
                rows.append((lat_c, lon_c, max(total, 0.0), parse_levels(a.tags.get("building:levels"))))

    Handler().apply_file(str(pbf), locations=True)
    b = np.array(rows).reshape(-1, 4)
    cache_path(cache_dir, bbox).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path(cache_dir, bbox), b=b)
    return b


def load(bbox, cache_dir):
    """Здания из кэша (после from_pbf) или None, если их нет."""
    p = cache_path(cache_dir, bbox)
    return np.load(p)["b"] if p.exists() else None


def building_grid(b, bbox, cell_km):
    """Суммы по ячейкам: число зданий, площадь пятен, площадь с известной этажностью, Σ площадь*этажи."""
    s, w, lat_step, lon_step, rows, cols = build_grid(bbox, cell_km)
    r = ((b[:, 0] - s) / lat_step).astype(int)
    c = ((b[:, 1] - w) / lon_step).astype(int)
    ok = (r >= 0) & (r < rows) & (c >= 0) & (c < cols)
    idx = r[ok] * cols + c[ok]
    area, lev = b[ok, 2], b[ok, 3]
    known = ~np.isnan(lev)
    G = np.zeros((rows * cols, 4))
    np.add.at(G[:, 0], idx, 1)
    np.add.at(G[:, 1], idx, area)
    np.add.at(G[:, 2], idx[known], area[known])
    np.add.at(G[:, 3], idx[known], area[known] * lev[known])
    return G


def building_features(GW, window, cell_km):
    """Признаки по окну (GW — суммы building_grid, уже просуммированные по окну)."""
    cell_m2 = (cell_km * 1000) ** 2 * window ** 2
    n, area, area_known, lev_area = GW.T
    coverage = area / cell_m2  # доля площади окна под зданиями
    log_count = np.log1p(n)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_area = np.log(area / n)
        levels = lev_area / area_known  # средняя этажность, взвешенная по площади
    # где зданий нет или этажность не размечена — медиана по городу
    mean_area = np.where(np.isfinite(mean_area), mean_area, np.nanmedian(mean_area[np.isfinite(mean_area)]))
    levels = np.where(np.isfinite(levels), levels, np.nanmedian(levels[np.isfinite(levels)]))
    return np.column_stack([coverage, log_count, mean_area, levels])
