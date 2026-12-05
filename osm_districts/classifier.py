"""С учителем: логистическая регрессия на размеченных ячейках, проверка и сохранение модели."""

import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import IND_AREA_MIN
from .osm import rings

CLASSES = ["центр", "спальный", "промзона"]
MAX_KM = 0.75  # точка разметки относится к ячейке, если центр ячейки ближе 750 м


def model():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=0.3, class_weight="balanced", max_iter=2000))


def _dist_km(centers, lat, lon):
    coslat = math.cos(math.radians(centers[:, 0].mean()))
    return np.hypot((centers[:, 0] - lat) * 111.0, (centers[:, 1] - lon) * 111.0 * coslat)


def attach(labels_csv, centers):
    """Точки разметки (lat, lon, type, place) -> {индекс ближайшей ячейки: (тип, место)}."""
    out, skipped = {}, []
    for lab in csv.DictReader(open(labels_csv, encoding="utf-8")):
        d = _dist_km(centers, float(lab["lat"]), float(lab["lon"]))
        i = int(d.argmin())
        if d[i] > MAX_KM:
            skipped.append(lab["place"])
        elif i in out and out[i][0] != lab["type"]:
            print(f"  конфликт разметки в одной ячейке: {lab['place']} ({lab['type']}) "
                  f"и {out[i][1]} ({out[i][0]})")
        else:
            out.setdefault(i, (lab["type"], lab["place"]))
    return out, skipped


def attach_mo(labels_csv, mo_elements, centers):
    """Ячейка получает тип муниципального округа, в который попадает её центр."""
    from matplotlib.path import Path as MplPath
    types = {r["mo"]: r["type"] for r in csv.DictReader(open(labels_csv, encoding="utf-8"))}
    found, out = set(), {}
    pts = centers[:, ::-1]  # (lon, lat)
    for el in mo_elements:
        name = el["tags"].get("name")
        if name not in types:
            continue
        found.add(name)
        for ring in rings(el):
            if len(ring) >= 4:
                for i in np.flatnonzero(MplPath(np.array(ring)).contains_points(pts)):
                    out[int(i)] = (types[name], name)
    if set(types) - found:
        print(f"  МО из разметки не найдены в OSM: {sorted(set(types) - found)}")
    return out


def expand_industrial(labels_csv, city, min_share=IND_AREA_MIN, radius_km=2.0):
    """Промышленная точка -> связная промзона вокруг неё: соседние (по стороне) ячейки, где под
    промзоной >= min_share площади, не дальше radius_km от точки. Иначе завод даёт одну ячейку,
    и промзон в обучении в десятки раз меньше, чем спальных ячеек. Ключи — индексы ячеек keep."""
    pos = np.full(len(city.keep), -1)
    pos[city.keep] = np.arange(city.keep.sum())
    out = {}
    for lab in csv.DictReader(open(labels_csv, encoding="utf-8")):
        if lab["type"] != "промзона":
            continue
        d = _dist_km(city.centers, float(lab["lat"]), float(lab["lon"]))
        start = int(d.argmin())
        seen, stack = {start}, [start]
        while stack:
            r, c = divmod(stack.pop(), city.cols)
            for rr, cc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                k = rr * city.cols + cc
                if (0 <= rr < city.rows and 0 <= cc < city.cols and k not in seen
                        and city.ind[k] >= min_share and d[k] <= radius_km):
                    seen.add(k)
                    stack.append(k)
        for j in seen - {start}:
            if pos[j] >= 0:
                out[int(pos[j])] = ("промзона", lab["place"])
    return out


def training_set(city, points=(), mo_labels=None, mo_elements=None):
    """Разметка ячеек keep: МО, затем связные промзоны вокруг промышленных точек, затем сами точки
    (точка конкретнее типа МО). -> (train {ячейка: (тип, группа)}, ячейки из расширения)."""
    Ck = city.centers[city.keep]
    train = attach_mo(mo_labels, mo_elements, Ck) if mo_labels else {}
    expanded = {}
    for path in points:
        expanded.update(expand_industrial(path, city))
    train.update(expanded)
    for path in points:
        pts, skipped = attach(path, Ck)
        train.update(pts)
        if skipped:
            print(f"  без ячейки (мало объектов рядом): {skipped}")
    return train, set(expanded) - {i for p in points for i in attach(p, Ck)[0]}


def spatial_cv(F, y, rc, block, buffer=2, folds=5):
    """CV блоками block x block ячеек; из обучения убираются ячейки ближе buffer ячеек к проверочным
    (при окне 3x3 признаки соседей до 2 ячеек считаются по общим данным)."""
    blocks = [f"{r // block}_{c // block}" for r, c in rc]
    pred = np.empty(len(y), dtype=object)
    for a, b in GroupKFold(n_splits=folds).split(F, y, blocks):
        dist = np.abs(rc[a][:, None, :] - rc[b][None, :, :]).max(axis=2).min(axis=1)
        a = a[dist > buffer]
        pred[b] = model().fit(F[a], y[a]).predict(F[b])
    return pred


def group_cv(F, y, groups, folds=5):
    pred = np.empty(len(y), dtype=object)
    for a, b in GroupKFold(n_splits=folds).split(F, y, groups):
        pred[b] = model().fit(F[a], y[a]).predict(F[b])
    return pred


def report(name, y_true, y_pred):
    y_true, y_pred = list(y_true), list(y_pred)
    conf = Counter(zip(y_true, y_pred))
    ok = sum(t == p for t, p in zip(y_true, y_pred))
    print(f"{name}: {ok}/{len(y_true)} = {ok / len(y_true):.0%}  " +
          "; ".join(f"{c} {conf[(c, c)]}/{y_true.count(c)}" for c in CLASSES))
    return ok / len(y_true)


# --- сохранение модели: JSON с параметрами стандартизации и коэффициентами (без pickle) ---

def save(clf, path, config):
    scaler, lr = clf[0], clf[-1]
    data = {**config, "classes": lr.classes_.tolist(), "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(), "coef": lr.coef_.tolist(),
            "intercept": lr.intercept_.tolist()}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


class SavedModel:
    def __init__(self, path):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        self.config = d
        self.classes = np.array(d["classes"])
        self.mean, self.scale = np.array(d["mean"]), np.array(d["scale"])
        self.coef, self.intercept = np.array(d["coef"]), np.array(d["intercept"])

    def predict_proba(self, F):
        z = (F - self.mean) / self.scale @ self.coef.T + self.intercept
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(axis=1, keepdims=True)


def predict(proba, classes, min_proba=0.5):
    """Класс с наибольшей вероятностью; «прочее», если она ниже min_proba."""
    pred = classes[proba.argmax(axis=1)]
    return np.where(proba.max(axis=1) < min_proba, "прочее", pred).astype(str)
