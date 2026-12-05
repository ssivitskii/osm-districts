"""Командная строка: osm-districts {run,cluster,train,evaluate,buildings}."""

import argparse
import csv
import math
import re
import sys
from collections import Counter
from importlib import resources
from pathlib import Path

import numpy as np

from . import buildings, classifier, clustering, maps
from .evaluate import evaluate
from .features import IND_AREA_MIN, city_features
from .osm import FEATURE_NAMES, fetch, geocode, municipal_query

DEFAULT_MODEL = resources.files("osm_districts") / "models" / "spb.json"


def _bbox(s):
    v = tuple(float(x) for x in s.split(","))
    if len(v) != 4:
        raise argparse.ArgumentTypeError("bbox: south,west,north,east")
    return v


MAX_SIDE_KM = 50  # больше — подложка карты не укладывается в таймаут Overpass


def _place(args):
    """-> (bbox, имя для файлов, подпись для карты). Контур города из Nominatim (для подписей
    районов на карте) кладётся в args.shape_; без сети при заданном --bbox работа продолжается без него."""
    args.shape_ = None
    try:
        bbox, full, args.shape_ = geocode(args.place, args.cache)
        print(f"{args.place}: {full}")
    except Exception as exc:
        if not args.bbox:
            raise
        print(f"  Nominatim недоступен ({str(exc)[:60]}): районы на карте без фильтра по границе города")
    if args.bbox:
        bbox = args.bbox
    print(f"  bbox {','.join(f'{x:.4f}' for x in bbox)}")
    s, w, n, e = bbox
    h, wd = (n - s) * 111, (e - w) * 111 * math.cos(math.radians((s + n) / 2))
    if max(h, wd) > MAX_SIDE_KM:
        print(f"  Внимание: рамка {wd:.0f}×{h:.0f} км. Загрузка займёт долго, подложка карты может не "
              f"загрузиться. Для города без пригородов задайте --bbox south,west,north,east")
    name = args.name or re.sub(r"[^\w]+", "-", args.place.lower()).strip("-")
    return bbox, name, args.place


def _write_cells(path, city, types, proba=None, classes=()):
    """CSV ячеек: признаки-счётчики, доля промзоны, вероятности классов и тип. Ячейки с малым числом
    объектов: «промзона», если под ней >= 30% площади, иначе «мало данных»."""
    keep, total = city.keep, city.X.sum(axis=1)
    sparse_ind = ~keep & (city.ind >= IND_AREA_MIN)
    sparse = (total > 0) & ~keep & ~sparse_ind
    rows = []
    for j, i in enumerate(np.flatnonzero(keep)):
        p = [f"{v:.2f}" for v in proba[j]] if proba is not None else []
        rows.append((i, p, types[j]))
    rows += [(i, [""] * len(classes), "промзона") for i in np.flatnonzero(sparse_ind)]
    rows += [(i, [""] * len(classes), "мало данных") for i in np.flatnonzero(sparse)]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["lat", "lon", *FEATURE_NAMES, "industrial_area", *[f"p_{c}" for c in classes], "type"])
        for i, p, t in rows:
            c = city.centers[i]
            w.writerow([f"{c[0]:.5f}", f"{c[1]:.5f}", *city.X[i].astype(int).tolist(),
                        f"{city.ind[i]:.2f}", *p, t])
    print(f"Типы ячеек: {dict(Counter(str(t) for *_, t in rows))}")
    return [(city.centers[i][0], city.centers[i][1], t) for i, _, t in rows]


def _finish(cells, cells_csv, bbox, args, title, suffix=""):
    out = Path(args.out) / args.name_
    n = maps.render(cells, bbox, args.cache, out / f"map{suffix}.png", title, city_shape=args.shape_)
    print(f"Результат: {cells_csv}, {out / f'map{suffix}.png'} (районов с границами: {n})")
    for lab in args.labels or []:
        print(f"\nКонтрольные точки {lab}:")
        evaluate(cells_csv, lab)


def cmd_run(args):
    bbox, args.name_, title = _place(args)
    m = classifier.SavedModel(args.model)
    cfg = m.config
    bld = buildings.load(bbox, args.cache) if cfg["buildings"] else None
    if cfg["buildings"] and bld is None:
        sys.exit("Модель обучена с признаками застройки: сначала osm-districts buildings --pbf ...")
    city = city_features(bbox, args.cache, cfg["cell_km"], cfg["window"], cfg["min_objects"], bld)
    proba = m.predict_proba(city.F)
    types = classifier.predict(proba, m.classes, cfg["min_proba"])
    path = Path(args.out) / args.name_ / "cells.csv"
    cells = _write_cells(path, city, types, proba, m.classes)
    _finish(cells, path, bbox, args, title)


def cmd_cluster(args):
    bbox, args.name_, title = _place(args)
    city = city_features(bbox, args.cache, args.cell_km, args.window, args.min_objects)
    types, pca, Z = clustering.run(city, args.window)
    out = Path(args.out) / args.name_
    path = out / "cells_clusters.csv"
    cells = _write_cells(path, city, types)
    out.mkdir(parents=True, exist_ok=True)
    clustering.plot_pca(Z, pca, types, out / "pca.png")
    _finish(cells, path, bbox, args, f"{title} (кластеры + правила)", "_clusters")


def cmd_train(args):
    """Обучение на разметке города с проверками; итоговая модель сохраняется в JSON."""
    bld = None
    if args.buildings:
        bld = buildings.load(args.bbox, args.cache)
        if bld is None:
            sys.exit("Нет кэша зданий: сначала osm-districts buildings --pbf ...")
    city = city_features(args.bbox, args.cache, args.cell_km, args.window, args.min_objects, bld)
    print(f"Признаков: {len(city.names)}" + (" (с застройкой)" if bld is not None else ""))
    mo = fetch(municipal_query(args.bbox), args.cache, "municipal")["elements"] if args.mo_labels else None
    train, expanded = classifier.training_set(city, args.points, args.mo_labels, mo)
    Ck = city.centers[city.keep]
    test, _ = classifier.attach(args.holdout, Ck) if args.holdout else ({}, [])
    leak = set(train) & set(test)
    test = {i: v for i, v in test.items() if i not in leak}
    print(f"Обучение: {len(train)} ячеек {dict(Counter(t for t, _ in train.values()))}, "
          f"из них расширением промзон: {len(expanded)}; отложено точек: {len(test)} "
          f"(исключено пересекающихся с обучением: {len(leak)})")

    idx = np.array(list(train))
    y = np.array([train[i][0] for i in idx])
    groups = np.array([train[i][1] for i in idx])
    F, rc = city.F[idx], city.rc[idx]
    base = np.array([i not in expanded for i in idx])  # без расширения: метка не из доли промзоны
    rules, _, _ = clustering.run(city, args.window, verbose=False)
    cv = classifier.group_cv(F, y, groups)
    sp = classifier.spatial_cv(F, y, rc, block=max(1, round(5 / args.cell_km)))
    classifier.report("CV по МО и точкам                  ", y, cv)
    classifier.report("Пространственная CV (блоки 5x5 км) ", y, sp)
    classifier.report("  то же, без ячеек расширения      ", y[base], sp[base])
    classifier.report("Кластеры + правила, те же ячейки   ", y[base], rules[idx][base])
    if test:
        ti = np.array(list(test))
        yt = np.array([test[i][0] for i in ti])
        classifier.report("Отложенные точки, логрегрессия     ", yt, classifier.model().fit(F, y).predict(city.F[ti]))
        classifier.report("Отложенные точки, кластеры+правила ", yt, rules[ti])

    # итоговая модель — на всей разметке, включая отложенные точки
    if args.holdout:
        train, _ = classifier.training_set(city, [*args.points, args.holdout], args.mo_labels, mo)
        idx = np.array(list(train))
        y = np.array([train[i][0] for i in idx])
    final = classifier.model().fit(city.F[idx], y)
    lr = final[-1]
    print("Крупнейшие коэффициенты (стандартизованные признаки):")
    for cls, coef in zip(lr.classes_, lr.coef_):
        top = np.argsort(-np.abs(coef))[:4]
        print(f"  {cls}: " + ", ".join(f"{city.names[j]} {coef[j]:+.2f}" for j in top))
    config = {"cell_km": args.cell_km, "window": args.window, "min_objects": args.min_objects,
              "min_proba": args.min_proba, "buildings": bld is not None, "features": city.names}
    classifier.save(final, args.model, config)
    print(f"Модель: {args.model}")


def cmd_buildings(args):
    bbox, name, _ = _place(args)
    b = buildings.from_pbf(args.pbf, bbox, args.cache)
    print(f"Зданий: {len(b)}, с этажностью: {np.mean(~np.isnan(b[:, 3])):.0%}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="osm-districts",
                                 description="Типы районов города (центр / спальный / промзона) по данным OpenStreetMap")
    ap.add_argument("--cache", type=Path, default=Path("cache"), help="кэш ответов OSM (по умолчанию ./cache)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def place_args(p):
        p.add_argument("place", help="город, например «Казань» или «Нижний Новгород»")
        p.add_argument("--bbox", type=_bbox, help="south,west,north,east вместо границ города из Nominatim")
        p.add_argument("--name", help="имя папки результатов (по умолчанию — из названия города)")

    def out_args(p):
        p.add_argument("--out", type=Path, default=Path("results"))
        p.add_argument("--labels", nargs="*", help="контрольные точки (lat,lon,type,place) для проверки")

    p = sub.add_parser("run", help="карта типов районов обученной моделью")
    place_args(p)
    out_args(p)
    p.add_argument("--model", default=str(DEFAULT_MODEL), help="модель JSON (по умолчанию — обученная на Петербурге)")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("cluster", help="без учителя: PCA + KMeans + правила")
    place_args(p)
    out_args(p)
    p.add_argument("--cell-km", type=float, default=1.0)
    p.add_argument("--window", type=int, default=3)
    p.add_argument("--min-objects", type=int, default=10)
    p.set_defaults(func=cmd_cluster)

    p = sub.add_parser("train", help="обучить и проверить модель на разметке города (по умолчанию — Петербург)")
    p.add_argument("--bbox", type=_bbox, default=(59.82, 30.08, 60.07, 30.62))
    p.add_argument("--points", nargs="+", default=["data/labels/spb_train.csv"])
    p.add_argument("--holdout", default="data/labels/spb_holdout.csv")
    p.add_argument("--mo-labels", default="data/labels/spb_mo.csv")
    p.add_argument("--buildings", action="store_true", help="с признаками застройки (нужен кэш зданий)")
    p.add_argument("--cell-km", type=float, default=1.0)
    p.add_argument("--window", type=int, default=3)
    p.add_argument("--min-objects", type=int, default=10)
    p.add_argument("--min-proba", type=float, default=0.5, help="ниже — «прочее»")
    p.add_argument("--model", default=str(DEFAULT_MODEL))
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("evaluate", help="сверить CSV ячеек с контрольными точками")
    p.add_argument("cells")
    p.add_argument("labels")
    p.set_defaults(func=lambda a: evaluate(a.cells, a.labels))

    p = sub.add_parser("buildings", help="здания из выгрузки .osm.pbf в кэш (для --buildings)")
    place_args(p)
    p.add_argument("--pbf", required=True)
    p.set_defaults(func=cmd_buildings)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
