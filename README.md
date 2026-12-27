<p><picture>
  <source media="(max-width: 600px)" srcset="docs/img/cover-mobile.svg">
  <img src="docs/img/cover.svg" width="100%" alt="osm-districts: centre, residential or industrial? Trained on St Petersburg, 82–96% right on control points in Kazan and Yekaterinburg.">
</picture></p>

[![tests](https://github.com/ssivitskii/osm-districts/actions/workflows/tests.yml/badge.svg)](https://github.com/ssivitskii/osm-districts/actions/workflows/tests.yml) · [Русская версия](README.ru.md)

Give it a city name and it labels every 1×1 km cell of a large city as **centre**, **residential** or **industrial**, using only what OpenStreetMap knows about the area: how many cafés, schools, bus stops, factories and residential buildings there are.

```bash
osm-districts run "Казань"   # Kazan
```

![Maps of three cities](docs/img/cities.png)

**Main result.** The model is trained on St Petersburg alone and works in other cities without retraining. On control points in Kazan and Yekaterinburg it is right 82–96% of the time. Clustering each city from scratch gets 32–47%.

The command line, the output files and the map labels are in Russian: `центр` is centre, `спальный` is residential, `промзона` is industrial, `прочее` is other.

## How it works

```
Overpass API ─► OSM objects ─► 1×1 km grid ─► features over a 3×3 window ─► logistic regression ─► map
                (9 categories,   (counts,         (log LQ, density,            (trained on St Petersburg,
                 industrial       industrial       industrial share)            stored as JSON)
                 polygons)        share)
```

**Cell features.** Mix and density are computed over a 3×3 window of cells, because a district is wider than one square.

- **log LQ** for 9 categories: how many times larger a category's share is in the window than in the whole city. The categories are cafés, schools, kindergartens, public transport stops, shops, offices, factories, residential buildings and parks. The shares are smoothed. LQ does not depend on city size, which is why the model transfers.
- **log density of objects.**
- **Share of the cell covered by `landuse=industrial|port`**, taken from the cell itself and not the window. Otherwise a residential block next to a large plant inherits the plant's area and turns "industrial".

**Model.** Logistic regression with balanced classes. If the highest probability is below 0.5, the cell is labelled "other". If it has fewer than 10 objects, it is marked "not enough data", or "industrial" when the industrial share is 30% or more.

**Training labels (St Petersburg).**
- Types of 46 municipal districts; mixed districts are left unlabelled.
- 49 points and 21 held-out points.
- Each industrial point spreads over the connected industrial zone around it: neighbouring cells with an industrial share of at least 30%, within 2 km.

**Unsupervised baseline (`cluster`).** Standardisation, PCA (90% of variance), then KMeans with the number of clusters chosen by silhouette. Clusters get their type from rules with thresholds set in advance.

## Results

All metrics were measured on OpenStreetMap data downloaded in December 2026. OSM keeps growing, so the numbers may differ slightly on fresh data.

**St Petersburg, the training city.**

| Check | Logistic regression | Clusters + rules |
|---|---|---|
| Spatial CV: 5×5 km blocks, 2-cell buffer; 223 cells labelled without the expansion | 91% | 90% |
| Held-out points (the 8 that do not share a cell with training data) | 6/8 | 6/8 |

**Transfer to other cities without retraining.** The control points were labelled by expert judgement. "Hard" ones are housing right next to factories, new developments on the outskirts and the edge of the centre.

| City | St Petersburg model | Clusters + rules on the city itself |
|---|---|---|
| Kazan, easy points | 27/28 (96%) | 9/28 (32%) |
| Kazan, hard points | 9/11 (82%) | 5/11 (45%) |
| Yekaterinburg, easy points | 22/23 (96%) | 8/23 (35%) |
| Yekaterinburg, hard points | 13/15 (87%) | 7/15 (47%) |

The rules break down on transfer. In a smaller city the silhouette picks 3 clusters, and the centre merges with residential areas into one "other". A classifier built on relative features does not have this problem.

**PCA (St Petersburg).** PC1 explains 35% of the variance: density and cafés against factories, so it runs from centre to industrial. PC2 explains 21%: schools and kindergartens against industrial area, so it runs from residential to industrial.

![PCA](docs/img/spb_pca.png)

**A new city with no labels.** For Nizhny Novgorod, `osm-districts run "Нижний Новгород"` is enough: the boundary comes from Nominatim. The map looks plausible: the centre falls on the Nizhegorodsky district, and the industrial zones on the GAZ car plant and Sormovo. There are no control points for this city, so accuracy was not measured.

![Nizhny Novgorod](docs/img/nizhny_novgorod.png)

## Install and run

```bash
git clone https://github.com/ssivitskii/osm-districts.git
cd osm-districts
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

```bash
# district map with the bundled model; the city boundary comes from Nominatim
osm-districts run "Нижний Новгород"
# your own bbox (south,west,north,east) and a check against control points
osm-districts run "Казань" --bbox 55.70,48.90,55.90,49.25 --labels data/labels/kazan.csv data/labels/kazan_hard.csv
# unsupervised: PCA + KMeans + rules, with a PCA plot
osm-districts cluster "Казань" --bbox 55.70,48.90,55.90,49.25
# retrain on the St Petersburg labels and print every check
osm-districts train
```

Results are written to `results/<city>/`:
- `cells.csv`: features, class probabilities and the type of each cell;
- `map.png`: the map;
- `pca.png`: the PCA plot, for `cluster`.

OSM and Nominatim responses are cached in `cache/`. The map names the districts that lie inside the city boundary from Nominatim. The first run for a city takes a few minutes: public Overpass servers are sometimes overloaded, and the script then tries the mirrors one by one.

**Building features (optional).** Building area and height in storeys come from an `.osm.pbf` extract, for example from [BBBike](https://download.bbbike.org/osm/bbbike/) or [Geofabrik](https://download.geofabrik.de/):

```bash
pip install -e ".[pbf]"
osm-districts buildings "Санкт-Петербург" --bbox 59.82,30.08,60.07,30.62 --pbf SanktPetersburg.osm.pbf
osm-districts train --buildings --model models/spb_buildings.json
```

In St Petersburg the building features did not change the metrics on labelled cells, but they fixed the new developments in Murino. The default model is trained without them so that it works in any city.

## Structure

```
osm_districts/
  osm.py         Overpass queries, mirrors and cache, Nominatim geocoder
  features.py    grid, counts, industrial share, window features
  clustering.py  PCA + KMeans + rules, PCA plot
  classifier.py  cell labelling, cross-validation, saving the model to JSON
  buildings.py   building features from .osm.pbf
  maps.py        OSM-style map with district boundaries
  cli.py         command line
  models/spb.json  model trained on St Petersburg
data/labels/     labels: St Petersburg districts and points, control points for Kazan and Yekaterinburg
tests/           offline tests: features, model, choice of districts on the map, CLI
```

Tests: `pip install -e ".[dev]" && pytest`.

## Limitations

- All labels are expert judgement, not official zoning. There are 26 hard control points, so a single point moves accuracy by 7–9 percentage points.
- Industrial cells added by the expansion are labelled from the same industrial share that serves as a feature. That is why the St Petersburg metrics only cover cells labelled without the expansion.
- A 1 km cell where housing stands right next to a factory stays mixed; this is the main source of errors. A 500 m grid was tested and was no better overall.
- There is no class for detached housing.
- Quality depends on how complete OSM is in a given city.

**Where the model applies.** Below are runs from the city name alone. The maps were judged by eye, as there are no control points for these cities.

| City | Result |
|---|---|
| Moscow inside the MKAD ring road (`--bbox 55.56,37.35,55.92,37.87`) | Plausible: the centre roughly fills the Third Ring Road, industry is in the east and south-east, residential areas are on the outskirts. |
| Moscow by name | Nominatim returns a 73×98 km box that includes New Moscow, and the CLI warns about it. Cell types are computed, 46% of them are "not enough data". If Overpass does not return the base layer, the map is drawn without roads. For cities like this it is better to set the box with `--bbox`. |
| Vyborg, about 75,000 people | Does not work: 78 of 102 cells are "not enough data", and the historic centre came out as "other". A 1 km grid is too coarse for small towns. |
| Berlin | Partly: the industrial zones (Siemensstadt, Schöneweide, Adlershof) and the prefab estates of Marzahn are found. All the old housing inside the S-Bahn ring is labelled "centre", and the suburbs of detached houses "residential". The model has learned how a Russian city is laid out. |

Features are computed relative to the whole box, so the result depends on it slightly. The Yekaterinburg metrics use `--bbox 56.74,60.45,56.95,60.78`; with the box 56.70,60.45,56.95,60.80 the hard points give 14/15 instead of 13/15.

## Data

Data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), ODbL licence. The code is released under the MIT licence.
