"""Карта типов районов в стиле OpenStreetMap: дороги, вода, границы и подписи районов города."""

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.patches import Rectangle
from matplotlib.path import Path

from .osm import basemap_query, fetch

TYPE_COLORS = {"центр": "#d62828", "спальный": "#f77f00", "промзона": "#7b2cbf",
               "прочее": "#9e9e9e", "мало данных": "#e0e0e0"}
ROAD_WIDTH = {"motorway": 2.6, "trunk": 2.2, "primary": 1.8, "secondary": 1.3}
BG, WATER, BORDER = "#f2efe9", "#aad3df", "#5a5a5a"


def segments(geom):
    """Непрерывные куски линии: при out geom(bbox) точки за пределами bbox приходят как null."""
    out, cur = [], []
    for p in geom or []:
        if p is None:
            if len(cur) >= 2:
                out.append(cur)
            cur = []
        else:
            cur.append((p["lon"], p["lat"]))
    if len(cur) >= 2:
        out.append(cur)
    return out


def _share_inside(city_shape, tol=0.001):
    """Доля точек контура внутри границы города (GeoJSON Polygon/MultiPolygon из Nominatim).
    Точки ближе tol градуса (~100 м) к границе города не учитываются: по общей границе соседний
    район области иначе наполовину попадает «внутрь»."""
    polys = [city_shape["coordinates"]] if city_shape["type"] == "Polygon" else city_shape["coordinates"]
    paths = [Path(poly[0]) for poly in polys]

    def share(pts):
        votes = []
        for p in pts:
            grown = any(pa.contains_point(p, radius=tol) for pa in paths)
            shrunk = any(pa.contains_point(p, radius=-tol) for pa in paths)
            if grown == shrunk:  # точка не у самой границы
                votes.append(grown)
        return sum(votes) / len(votes) if votes else 0.0
    return share


def district_outlines(elements, bbox, city_shape=None):
    """Границы районов: из уровней admin_level 5/6/8/9 (у разных городов районы размечены на
    разных уровнях) берётся тот, где в bbox от 3 до 30 границ и больше всего названий «… район»:
    так отсекаются муниципальные округа (их сотня) и сельские поселения вокруг города.
    Если известен контур города, учитываются только районы внутри него: больше половины точек
    контура внутри или центр внутри и хотя бы четверть точек (контур из Nominatim бывает грубее
    границ районов). Соседние районы области касаются города лишь общей границей."""
    s, w, n, e = bbox
    share = _share_inside(city_shape) if city_shape else (lambda pts: 1.0)
    by_level = {}
    for el in elements:
        if el["type"] != "relation":
            continue
        segs = [seg for m in el.get("members", [])
                if m.get("type") == "way" and m.get("role", "") in ("outer", "")
                for seg in segments(m.get("geometry"))]
        pts = [p for seg in segs for p in seg]
        if not pts:
            continue
        x = (min(p[0] for p in pts) + max(p[0] for p in pts)) / 2
        y = (min(p[1] for p in pts) + max(p[1] for p in pts)) / 2
        if not (s < y < n and w < x < e):  # подпись — в центре bbox контура
            continue
        part = share(pts)
        if part > 0.5 or (part > 0.25 and share([(x, y)]) == 1):
            by_level.setdefault(el["tags"].get("admin_level"), []).append((el["tags"].get("name", ""), segs, (x, y)))
    fit = [v for v in by_level.values() if 3 <= len(v) <= 30]
    # городские районы чаще всего называются «… район»; иначе — уровень, где районов больше
    return max(fit, key=lambda v: (sum("район" in n for n, *_ in v), len(v))) if fit else []


def render(cells, bbox, cache_dir, out_png, title, cell_km=1.0, city_shape=None):
    """cells — [(lat, lon, тип)]. Если Overpass не отдал подложку, карта рисуется без дорог и границ."""
    try:
        els = fetch(basemap_query(bbox), cache_dir, "basemap")["elements"]
    except RuntimeError as exc:
        print(f"  {exc}: карта без подложки")
        els = []
    roads, rivers, water = [], [], []
    for el in els:
        if el["type"] != "way":
            continue
        t = el.get("tags", {})
        for c in segments(el.get("geometry")):
            if "natural" in t:
                water.append(c)
            elif "waterway" in t:
                rivers.append(c)
            elif "highway" in t:
                roads.append((c, t["highway"]))
    districts = district_outlines(els, bbox, city_shape)

    s, w, n, e = bbox
    coslat = math.cos(math.radians((s + n) / 2))  # тот же масштаб, что в сетке
    lat_step = cell_km / 111.0
    lon_step = lat_step / coslat
    ratio = (e - w) * coslat / (n - s)  # ширина / высота в километрах
    fig, ax = plt.subplots(figsize=(13, 13 / ratio + 0.8), facecolor=BG)
    ax.set_facecolor(BG)
    ax.add_collection(PolyCollection(water, facecolor=WATER, edgecolor="none", zorder=1))
    ax.add_collection(LineCollection(rivers, colors=WATER, linewidths=2.5, zorder=1))
    for lat, lon, t in cells:
        ax.add_patch(Rectangle((lon - lon_step / 2, lat - lat_step / 2), lon_step, lat_step,
                               facecolor=TYPE_COLORS[t], alpha=0.35, edgecolor="none", zorder=2))
    for coords, hw in sorted(roads, key=lambda x: -ROAD_WIDTH.get(x[1], 1.0)):
        xs, ys = zip(*coords)
        ax.plot(xs, ys, color="#ffffff", linewidth=ROAD_WIDTH.get(hw, 1.0), zorder=3, solid_capstyle="round")
    for name, segs, (x, y) in districts:
        ax.add_collection(LineCollection(segs, colors=BORDER, linewidths=1.1, linestyles="--", zorder=4))
        ax.text(x, y, name.replace(" район", ""), ha="center", va="center", fontsize=8.5,
                fontweight="bold", color="#333333", zorder=5, clip_on=True,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7))

    ax.set_xlim(w, e)
    ax.set_ylim(s, n)
    ax.set_aspect(1 / coslat)  # равные километры по обеим осям
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    handles = [Rectangle((0, 0), 1, 1, facecolor=c, alpha=0.6, edgecolor="none", label=t)
               for t, c in TYPE_COLORS.items()]
    leg = ax.legend(handles=handles, loc="lower left", title="Тип района", fontsize=9, title_fontsize=10)
    leg.get_frame().set_alpha(0.9)
    ax.set_title(f"Типы районов: {title}", fontsize=15, fontweight="bold", color="#222222")
    fig.text(0.99, 0.01, "© OpenStreetMap contributors (ODbL)", ha="right", fontsize=8, color="#444444")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150, facecolor=BG)
    plt.close(fig)
    return len(districts)
