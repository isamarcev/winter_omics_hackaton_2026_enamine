"""Two-dimensional maps of the wells — question 5.

Every method here is a way of looking, and each loses something different.
PCA keeps global distances and shows only the two largest axes of variation.
t-SNE and UMAP keep neighbourhoods and discard the rest: the distance between
two clusters and the size of a cluster carry no meaning, and with 52 wells a
different seed or neighbourhood size can redraw the picture. Nothing computed
from these coordinates feeds any number in the analysis.
"""

from __future__ import annotations

import logging

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from cellpainting.exceptions import EvaluationError

logger = logging.getLogger(__name__)

METHODS: tuple[str, ...] = ("pca", "tsne", "umap")
AXES: dict[str, tuple[str, str]] = {
    "pca": ("PC1", "PC2"),
    "tsne": ("t-SNE 1", "t-SNE 2"),
    "umap": ("UMAP 1", "UMAP 2"),
}
#: t-SNE requires a perplexity below the number of points.
MIN_ROWS = 4


def embed(
    processed: pd.DataFrame, method: str, seed: int = 42, neighbours: int = 8
) -> pd.DataFrame:
    """Project wells to two dimensions.

    Args:
        processed: wells by features, normalized.
        method: ``pca``, ``tsne`` or ``umap``.
        seed: the random state; t-SNE and UMAP depend on it visibly.
        neighbours: the neighbourhood size — perplexity for t-SNE,
            ``n_neighbors`` for UMAP; capped so that it fits the data.

    Returns:
        Two named columns aligned with ``processed``. The explained variance
        of a PCA is kept in ``attrs["explained"]``.

    Raises:
        EvaluationError: the method is unknown or there are too few wells.
    """
    if method not in METHODS:
        raise EvaluationError(f"embedding method must be one of {list(METHODS)}")
    if len(processed) < MIN_ROWS or processed.shape[1] < 2:
        raise EvaluationError("An embedding needs at least four wells and two features")
    values = processed.fillna(0.0).to_numpy(dtype=float)
    size = max(2, min(neighbours, len(processed) - 2))
    explained: list[float] = []
    if method == "pca":
        model = PCA(n_components=2, random_state=seed)
        coordinates = model.fit_transform(values)
        explained = [float(share) for share in model.explained_variance_ratio_]
    elif method == "tsne":
        coordinates = TSNE(
            n_components=2, perplexity=size, init="pca", random_state=seed
        ).fit_transform(values)
    else:
        coordinates = _umap(values, size, seed)
    frame = pd.DataFrame(coordinates, index=processed.index, columns=list(AXES[method]))
    frame.attrs["explained"] = explained
    return frame


def _umap(values, neighbours: int, seed: int):
    """UMAP, imported late: loading it costs seconds that a PCA run should not pay."""
    import umap

    # why: pinning the layout pipeline keeps the picture stable across umap releases.
    model = umap.UMAP(
        n_neighbors=neighbours, random_state=seed, n_jobs=1, compatibility_layout=True
    )
    return model.fit_transform(values)
