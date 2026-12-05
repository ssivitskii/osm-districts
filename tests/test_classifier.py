import numpy as np

from osm_districts import classifier
from osm_districts.cli import DEFAULT_MODEL


def test_saved_model_matches_sklearn(tmp_path):
    rng = np.random.default_rng(0)
    F = rng.normal(size=(300, 5)) * [1, 2, 3, 4, 5] + 10
    y = np.array(classifier.CLASSES)[(F[:, 0] > 10).astype(int) + (F[:, 1] > 10)]
    clf = classifier.model().fit(F, y)
    path = tmp_path / "m.json"
    classifier.save(clf, path, {"window": 3})
    m = classifier.SavedModel(path)
    assert list(m.classes) == list(clf.classes_)
    assert np.allclose(m.predict_proba(F), clf.predict_proba(F), atol=1e-12)
    assert m.config["window"] == 3


def test_low_confidence_becomes_other():
    classes = np.array(["центр", "спальный", "промзона"])
    proba = np.array([[0.9, 0.05, 0.05], [0.4, 0.35, 0.25]])
    assert list(classifier.predict(proba, classes, 0.5)) == ["центр", "прочее"]


def test_default_model_is_packaged_and_valid():
    m = classifier.SavedModel(DEFAULT_MODEL)
    assert set(m.classes) == set(classifier.CLASSES)
    p = m.predict_proba(np.zeros((2, len(m.mean))))
    assert np.allclose(p.sum(axis=1), 1)
