"""Загрузка данных OpenStreetMap: Overpass API (с зеркалами и кэшем) и геокодер Nominatim."""

import hashlib
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

# основной сервер Overpass и публичные зеркала: при перегрузке основного пробуем следующие
MIRRORS = ["https://overpass-api.de/api/interpreter",
           "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
           "https://overpass.private.coffee/api/interpreter",
           "https://overpass.kumi.systems/api/interpreter"]
NOMINATIM = "https://nominatim.openstreetmap.org/search"
USER_AGENT = "osm-districts/0.1"

# категория признака -> OSM-фильтры (тег, значение; None — любое значение)
FEATURES = {
    "cafe": [("amenity", "cafe"), ("amenity", "restaurant"), ("amenity", "fast_food")],
    "school": [("amenity", "school")],
    "kindergarten": [("amenity", "kindergarten")],
    "bus_stop": [("highway", "bus_stop")],
    "shop": [("shop", None)],
    "office": [("office", None)],
    "factory": [("landuse", "industrial"), ("man_made", "works"), ("industrial", None)],
    "residential": [("building", "apartments"), ("building", "residential")],
    "park": [("leisure", "park")],
}
FEATURE_NAMES = list(FEATURES)
INDUSTRIAL_LANDUSE = "^(industrial|port)$"
DISTRICT_LEVELS = "^(5|6|8|9)$"  # уровни, на которых в OSM бывают районы города


def _box(bbox):
    s, w, n, e = bbox
    return f"({s},{w},{n},{e})"


def poi_query(bbox):
    parts = [f'nwr["{k}"="{v}"]{_box(bbox)};' if v else f'nwr["{k}"]{_box(bbox)};'
             for filters in FEATURES.values() for k, v in filters]
    return "[out:json][timeout:180];(" + "".join(parts) + ");out center tags;"


def industrial_query(bbox):
    b = _box(bbox)
    return (f'[out:json][timeout:180];(way["landuse"~"{INDUSTRIAL_LANDUSE}"]{b};'
            f'relation["landuse"~"{INDUSTRIAL_LANDUSE}"]{b};);out geom;')


def municipal_query(bbox):
    return (f'[out:json][timeout:180];relation["boundary"="administrative"]["admin_level"="8"]'
            f'{_box(bbox)};out geom;')


def basemap_query(bbox):
    b = _box(bbox)
    return ("[out:json][timeout:180];("
            f'way["highway"~"^(motorway|trunk|primary|secondary)$"]{b};'
            f'way["waterway"~"^(river|canal)$"]{b};'
            f'way["natural"="water"]{b};'
            f'relation["boundary"="administrative"]["admin_level"~"{DISTRICT_LEVELS}"]{b};'
            f");out geom{b};")  # геометрия обрезается по bbox: границы области иначе весят сотни МБ


def fetch(query, cache_dir: Path, kind: str):
    """Ответ Overpass на запрос. Кэш — по хэшу текста запроса, поэтому другой bbox
    не подхватит чужие данные."""
    cache = Path(cache_dir) / f"{kind}_{hashlib.sha1(query.encode()).hexdigest()[:12]}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    cache.parent.mkdir(parents=True, exist_ok=True)
    body = urllib.parse.urlencode({"data": query}).encode()
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}  # без Accept Overpass отвечает 406
    for attempt in range(8):
        url = MIRRORS[attempt % len(MIRRORS)]
        try:
            req = urllib.request.Request(url, data=body, headers=headers)
            with urllib.request.urlopen(req, timeout=240) as r:
                data = json.loads(r.read().decode("utf-8"))
            cache.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            return data
        except Exception as exc:  # 502/504/429 при загрузке сервера
            print(f"  {url.split('/')[2]}: {str(exc)[:60]}, попытка {attempt + 1}/8", flush=True)
            time.sleep(20 * (attempt // len(MIRRORS) + 1))
    raise RuntimeError("Overpass API и зеркала недоступны")


def geocode(place, cache_dir=None):
    """Название города -> (bbox (south, west, north, east), полное имя, контур GeoJSON или None)
    по Nominatim. Ответ кэшируется, чтобы не нагружать сервис повторными запросами."""
    params = {"q": place, "format": "json", "limit": 1, "polygon_geojson": 1, "polygon_threshold": 0.0001}
    url = NOMINATIM + "?" + urllib.parse.urlencode(params)
    cache = Path(cache_dir) / f"nominatim_{hashlib.sha1(url.encode()).hexdigest()[:12]}.json" if cache_dir else None
    if cache and cache.exists():
        res = json.loads(cache.read_text(encoding="utf-8"))
    else:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as r:
            res = json.loads(r.read().decode("utf-8"))
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    if not res:
        raise ValueError(f"Nominatim не нашёл «{place}»")
    s, n, w, e = (float(x) for x in res[0]["boundingbox"])
    shape = res[0].get("geojson")
    return (s, w, n, e), res[0]["display_name"], shape if shape and "Polygon" in shape["type"] else None


def rings(el):
    """Внешние контуры полигона: way целиком или сшитые outer-участки relation. Точки — (lon, lat)."""
    if el["type"] == "way":
        return [[(p["lon"], p["lat"]) for p in el.get("geometry", [])]]
    parts = [[(p["lon"], p["lat"]) for p in m["geometry"]]
             for m in el.get("members", []) if m.get("role") == "outer" and m.get("geometry")]
    out = []
    while parts:
        ring = parts.pop(0)
        changed = True
        while changed and ring[0] != ring[-1]:
            changed = False
            for i, q in enumerate(parts):
                if q[0] == ring[-1]:
                    ring += q[1:]
                elif q[-1] == ring[-1]:
                    ring += q[::-1][1:]
                elif q[-1] == ring[0]:
                    ring = q[:-1] + ring
                elif q[0] == ring[0]:
                    ring = q[::-1][:-1] + ring
                else:
                    continue
                parts.pop(i)
                changed = True
                break
        out.append(ring)
    return out
