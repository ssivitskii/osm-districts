"""Без учителя: PCA + KMeans по признакам ячеек, тип кластера — по правилам."""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from .features import IND_AREA_MIN, PCA_FEATURES, log_density, log_lq, neighborhood
from .osm import FEATURE_NAMES

FACTORY_LQ_MIN = 2.0  # промзона: заводских объектов вдвое больше, чем в среднем по городу
TYPE_COLORS = {"центр": "tab:red", "спальный": "tab:orange", "промзона": "tab:purple", "прочее": "tab:gray"}


def cluster(X, ind, min_k=3, max_k=8, seed=0):
    """Стандартизация -> PCA (90% дисперсии) -> KMeans, k по силуэту."""
    Xs = StandardScaler().fit_transform(np.hstack([log_lq(X), log_density(X), ind[:, None]]))
    pca = PCA(n_components=0.9, random_state=seed)
    Z = pca.fit_transform(Xs)
    best = None
    for k in range(min_k, max_k + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Z)
        score = silhouette_score(Z, km.labels_)
        if best is None or score > best[0]:
            best = (score, k, km.labels_)
    return best, pca, Z


def label_clusters(X, ind, labels):
    """Тип каждому кластеру по его профилю; пороги заданы заранее, а не подобраны по разметке:
      промзона — в среднем >= 30% площади под промзоной, или заводских объектов >= 2x среднего
                 при жилье/школах/садах ниже среднего;
      центр    — кафе и офисы в среднем в 1.5x чаще, чем по городу, и плотность выше средней на 0.5 sd;
      спальный — жильё, школы и сады представлены сильнее, чем кафе и офисы;
      иначе    — прочее."""
    idx = {n: i for i, n in enumerate(FEATURE_NAMES)}
    L = log_lq(X)
    dens = log_density(X).ravel()
    dens_z = (dens - dens.mean()) / dens.std()
    names, profiles = {}, {}
    for k in np.unique(labels):
        m = labels == k
        lq = np.exp(L[m].mean(axis=0))  # геометрическое среднее LQ по кластеру
        service = np.mean([lq[idx["cafe"]], lq[idx["office"]]])
        housing = np.mean([lq[idx[f]] for f in ("residential", "school", "kindergarten")])
        dz, ia = dens_z[m].mean(), ind[m].mean()
        if ia >= IND_AREA_MIN or (lq[idx["factory"]] >= FACTORY_LQ_MIN and housing < 1):
            names[k] = "промзона"
        elif service > 1.5 and dz > 0.5:
            names[k] = "центр"
        elif housing > service:
            names[k] = "спальный"
        else:
            names[k] = "прочее"
        profiles[k] = np.append(lq, [dz, ia])
    return names, profiles


def run(city, window=3, verbose=True):
    """-> (тип каждой ячейки keep, PCA, проекции Z). Признаки по окну window x window;
    ячейка, где под промзоной >= 30% собственной площади, — промзона независимо от кластера."""
    XW = neighborhood(city.X, city.rows, city.cols, window)[city.keep]
    indW = (neighborhood(city.ind[:, None], city.rows, city.cols, window).ravel() / window ** 2)[city.keep]
    (score, k, labels), pca, Z = cluster(XW, indW)
    names, profiles = label_clusters(XW, indW, labels)
    types = np.array([names[lab] for lab in labels], dtype=object)
    types[city.ind[city.keep] >= IND_AREA_MIN] = "промзона"
    if verbose:
        print(f"PCA: {pca.n_components_} компонент, {pca.explained_variance_ratio_.sum():.0%} дисперсии; "
              f"KMeans k={k}, silhouette={score:.3f}")
        for c in sorted(profiles):
            print(f"  кластер {c} ({names[c]}, ячеек {int((labels == c).sum())}): " +
                  ", ".join(f"{f}={profiles[c][i]:.2f}" for i, f in enumerate(FEATURE_NAMES)) +
                  f", density_z={profiles[c][-2]:.2f}, ind_area={profiles[c][-1]:.2f}")
        for i, (ev, comp) in enumerate(zip(pca.explained_variance_ratio_[:2], pca.components_), 1):
            top = np.argsort(-np.abs(comp))[:3]
            print(f"  PC{i}: {ev:.0%} дисперсии; веса: " +
                  ", ".join(f"{PCA_FEATURES[j]} {comp[j]:+.2f}" for j in top))
    return types.astype(str), pca, Z


def plot_pca(Z, pca, types, out_png):
    """Проекция ячеек на PC1-PC2 (цвет — тип) и веса признаков в этих компонентах (стрелки)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ev = pca.explained_variance_ratio_
    fig, ax = plt.subplots(figsize=(9, 8))
    types = np.asarray(types)
    for t, color in TYPE_COLORS.items():
        m = types == t
        if m.any():
            ax.scatter(Z[m, 0], Z[m, 1], s=14, alpha=0.6, color=color, label=f"{t} ({m.sum()})")
    load = pca.components_[:2].T
    scale = 0.9 * np.abs(Z[:, :2]).max() / np.abs(load).max()
    for name, (x, y) in zip(PCA_FEATURES, load):
        ax.arrow(0, 0, x * scale, y * scale, color="black", alpha=0.7, width=0.01,
                 head_width=0.12, length_includes_head=True)
        ax.text(x * scale * 1.1, y * scale * 1.1, name, fontsize=9, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.75))
    ax.axhline(0, color="#cccccc", lw=0.8, zorder=0)
    ax.axvline(0, color="#cccccc", lw=0.8, zorder=0)
    ax.set_xlabel(f"PC1 ({ev[0]:.0%} дисперсии)")
    ax.set_ylabel(f"PC2 ({ev[1]:.0%} дисперсии)")
    ax.set_title("PCA: ячейки по типам и вклад признаков")
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
