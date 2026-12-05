"""Сверка карты типов с контрольными точками: каждой точке — ближайшая ячейка."""

import csv
import math
from collections import Counter

from .classifier import CLASSES, MAX_KM


def _km(a, b):
    return math.hypot((a[0] - b[0]) * 111.0, (a[1] - b[1]) * 111.0 * math.cos(math.radians(a[0])))


def evaluate(cells_csv, labels_csv, max_km=MAX_KM):
    """Печатает матрицу ошибок, точность, полноту и ошибочные точки; возвращает точность."""
    cells = [((float(r["lat"]), float(r["lon"])), r["type"])
             for r in csv.DictReader(open(cells_csv, encoding="utf-8"))]
    labels = list(csv.DictReader(open(labels_csv, encoding="utf-8")))
    conf, errors = Counter(), []
    for lab in labels:
        p = (float(lab["lat"]), float(lab["lon"]))
        d, t = min((_km(p, c), t) for c, t in cells)
        pred = t if d <= max_km else "нет ячейки"
        conf[(lab["type"], pred)] += 1
        if pred != lab["type"]:
            errors.append(f"  {lab['place']}: разметка {lab['type']}, модель {pred}")
    preds = CLASSES + ["прочее", "мало данных", "нет ячейки"]
    head = "разметка \\ модель"
    print(f"{head:<18}" + "".join(f"{p[:11]:>12}" for p in preds))
    for t in CLASSES:
        print(f"{t:<18}" + "".join(f"{conf[(t, p)]:>12}" for p in preds))
    ok = sum(conf[(t, t)] for t in CLASSES)
    print(f"Точность: {ok}/{len(labels)} = {ok / len(labels):.0%}; полнота: " +
          ", ".join(f"{t} {conf[(t, t)]}/{sum(conf[(t, p)] for p in preds)}" for t in CLASSES))
    if errors:
        print("Ошибки:\n" + "\n".join(errors))
    return ok / len(labels)
