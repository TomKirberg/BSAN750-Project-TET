"""Pure K-Means clustering and cluster diagnostics."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


@dataclass
class KMeansOutcome:
    estimator: KMeans
    metrics: dict[str, dict[str, float]]
    tables: dict[str, pd.DataFrame]
    plots: dict[str, Any]
    notes: list[str]


def fit_kmeans(frame: pd.DataFrame, features: list[str], k: int = 3,
               standardize: bool = True, seed: int = 42, n_init: int = 10,
               reference: str | None = None) -> KMeansOutcome:
    """Fit K-Means and return original-unit summaries and model-selection curves."""
    if not features or any(feature not in frame for feature in features):
        raise ValueError("Choose existing numeric features for clustering.")
    values = frame[features].copy()
    if values.isna().any().any() or not all(pd.api.types.is_numeric_dtype(values[col]) for col in features):
        raise ValueError("Clustering features must be numeric and complete. Clean them in step 2.")
    if len(values) < 2 or not 1 <= k < len(values):
        raise ValueError("Choose k from 1 to one less than the number of rows.")
    scaler = StandardScaler().fit(values) if standardize else None
    transformed = scaler.transform(values) if scaler is not None else values.to_numpy(dtype=float)
    estimator = KMeans(n_clusters=k, random_state=seed, n_init=n_init).fit(transformed)
    labels = estimator.labels_
    centers = scaler.inverse_transform(estimator.cluster_centers_) if scaler is not None else estimator.cluster_centers_
    centers_frame = pd.DataFrame(centers, columns=features, index=[f"Cluster {i}" for i in range(k)])
    labeled = values.copy()
    labeled["Cluster"] = labels
    sizes = pd.Series(labels).value_counts().sort_index().rename_axis("Cluster").rename("Count").to_frame()
    means = labeled.groupby("Cluster", observed=False)[features].mean()
    means.index = [f"Cluster {i}" for i in means.index]
    max_k = min(10, len(values) - 1)
    curve_rows = []
    for candidate_k in range(1, max_k + 1):
        candidate = KMeans(n_clusters=candidate_k, random_state=seed, n_init=n_init).fit(transformed)
        curve_rows.append({"k": candidate_k, "inertia": float(candidate.inertia_),
                           "silhouette": float(silhouette_score(transformed, candidate.labels_)) if candidate_k > 1 else np.nan})
    if transformed.shape[1] > 1:
        pca = PCA(n_components=2).fit_transform(transformed)
    else:
        pca = np.column_stack((transformed[:, 0], np.zeros(len(transformed))))
    scatter = pd.DataFrame({"Component 1": pca[:, 0], "Component 2": pca[:, 1], "Cluster": labels})
    tables = {"sizes": sizes, "centers": centers_frame, "means": means,
              "selection": pd.DataFrame(curve_rows)}
    if reference is not None and reference in frame:
        tables["reference"] = pd.crosstab(pd.Series(labels, name="Cluster"), frame[reference].rename("Reference label"))
    silhouette = float(silhouette_score(transformed, labels)) if 1 < k < len(values) else float("nan")
    plot_caption = ("The scatter plot uses the first two principal components of the selected features."
                    if transformed.shape[1] > 1 else
                    "The scatter plot shows the single selected feature on the first axis.")
    notes = [plot_caption]
    if silhouette == silhouette:
        notes.append("Silhouette scores closer to 1 indicate clearer separation; values near 0 indicate overlap.")
    return KMeansOutcome(estimator, {"train": {"inertia": float(estimator.inertia_), "silhouette": silhouette}},
                         tables, {"scatter": scatter, "scatter_caption": plot_caption}, notes)
