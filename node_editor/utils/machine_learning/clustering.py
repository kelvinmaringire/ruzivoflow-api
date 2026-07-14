"""
Clustering node — unsupervised grouping with scikit-learn.

Supports four algorithms chosen for breadth without overwhelming users:
  - kmeans — general-purpose partitioning
  - dbscan — density-based clustering and noise/outlier detection
  - agglomerative — hierarchical clustering
  - birch — scalable clustering for large datasets

Pipeline: Cleaning → (optional Preprocess) → Clustering → downstream charts / export.

Missing values and row filtering are not handled here — use the Cleaning node upstream.

formData (snake_case; camelCase aliases accepted):
  - node_item_id
  - algorithm (kmeans|dbscan|agglomerative|birch)
  - n_clusters, scale_features, cluster_label_column
  - feature_columns, id_column, exclude_columns / ignored_columns
  - dbscan: eps, min_samples, metric
  - agglomerative: linkage, distance_threshold
  - kmeans: max_iter, kmeans_algorithm (lloyd|elkan, default lloyd), random_state
  - birch: threshold, branching_factor
  - theme, preview_max_rows

response_data:
  - parquet_file_id — input rows with cluster labels appended
  - cluster_config, cluster_metrics (includes cluster_sizes, cluster_centers when available)
  - plotly_figure — PCA scatter (or cluster-size bar chart when PCA is unavailable)
  - stats, preview_max_rows
"""
from __future__ import annotations

import io
import json
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import sklearn
from django.core.files.base import ContentFile
from plotly.io.json import to_json_plotly
from sklearn.cluster import AgglomerativeClustering, Birch, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler
from wagtail.documents.models import Document
from wagtail.models import Collection

from node_editor.models import NodeItem
from node_editor.utils.plotly_table import (
    dataframe_to_plotly_table,
    resolve_preview_max_rows,
)

_ALGORITHMS = frozenset({"kmeans", "dbscan", "agglomerative", "birch"})
_LINKAGE_TYPES = frozenset({"ward", "complete", "average", "single"})
_DBSCAN_METRICS = frozenset({"euclidean", "manhattan", "cosine", "minkowski"})
_KMEANS_ALGORITHMS = frozenset({"lloyd", "elkan"})
_DEFAULT_KMEANS_ALGORITHM = "lloyd"
_DEFAULT_RANDOM_STATE = 42
_DEFAULT_N_CLUSTERS = 3
_DEFAULT_CLUSTER_COLUMN = "cluster"
_VALID_CHART_THEMES = frozenset({
    "plotly_dark",
    "plotly",
    "plotly_white",
    "simple_white",
    "ggplot2",
    "seaborn",
    "presentation",
    "none",
})


def _pick(d: dict, *keys, default=None):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def _truthy(v) -> bool:
    if v is True:
        return True
    if v is False or v is None:
        return False
    if isinstance(v, (int, float)) and v == 1:
        return True
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def _json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.floating, float)):
        if math.isnan(value) or math.isinf(value):
            return None
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(v) for v in value.tolist()]
    return value


def _int_param(form_data: dict, *keys, default: int) -> int:
    raw = _pick(form_data, *keys, default=default)
    try:
        return int(raw)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{keys[0]} must be an integer.") from e


def _float_param(form_data: dict, *keys, default: float) -> float:
    raw = _pick(form_data, *keys, default=default)
    try:
        return float(raw)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{keys[0]} must be a number.") from e


def _parse_column_list(raw) -> List[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        return [c.strip() for c in raw.split(",") if c.strip()]
    return [str(c).strip() for c in raw if str(c).strip()]


def _normalize_algorithm(raw) -> str:
    algo = str(raw or "kmeans").strip().lower()
    aliases = {
        "k-means": "kmeans",
        "k_means": "kmeans",
        "hierarchical": "agglomerative",
        "hierarchical_clustering": "agglomerative",
        "agg": "agglomerative",
    }
    algo = aliases.get(algo, algo)
    if algo not in _ALGORITHMS:
        raise ValueError(
            f'algorithm must be one of: {", ".join(sorted(_ALGORITHMS))}.'
        )
    return algo


def _id_column(form_data: dict) -> Optional[str]:
    raw = _pick(form_data, "id_column", "idColumn")
    if raw and str(raw).strip():
        return str(raw).strip()
    return None


def _ignored_columns(form_data: dict) -> List[str]:
    id_col = _id_column(form_data)
    raw = _pick(
        form_data,
        "exclude_columns",
        "excludeColumns",
        "ignored_columns",
        "ignoredColumns",
    )
    return [c for c in _parse_column_list(raw) if c != id_col]


def _passthrough_columns(form_data: dict) -> List[str]:
    id_col = _id_column(form_data)
    return [id_col] if id_col else []


def _find_upstream_ml_config(node_item: Optional[NodeItem]) -> Dict[str, Any]:
    node = node_item.parent if node_item else None
    while node is not None:
        response = node.response_data or {}
        ml_config = response.get("ml_config")
        if isinstance(ml_config, dict) and ml_config.get("selected_features"):
            return ml_config
        node = node.parent
    return {}


def _numeric_feature_columns(
    df: pd.DataFrame,
    *,
    explicit: Optional[Sequence[str]],
    passthrough: Sequence[str],
    ignored: Sequence[str],
    upstream_features: Optional[Sequence[str]],
) -> List[str]:
    skip = {*passthrough, *ignored}

    if explicit:
        cols = [str(c) for c in explicit if str(c) not in skip]
    elif upstream_features:
        cols = [str(c) for c in upstream_features if str(c) in df.columns and str(c) not in skip]
    else:
        cols = [
            str(c) for c in df.columns
            if str(c) not in skip and pd.api.types.is_numeric_dtype(df[c])
        ]

    non_numeric = [c for c in cols if c in df.columns and not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise ValueError(
            f'Feature column "{non_numeric[0]}" is not numeric. '
            "Use Preprocess upstream or choose numeric columns only."
        )

    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f'Feature column not found: "{missing[0]}"')

    return cols


def _resolve_feature_columns(
    df: pd.DataFrame,
    form_data: dict,
    node_item: Optional[NodeItem],
) -> Tuple[List[str], List[str], List[str]]:
    passthrough = _passthrough_columns(form_data)
    ignored = _ignored_columns(form_data)

    explicit_raw = _pick(form_data, "feature_columns", "featureColumns")
    explicit = None
    if explicit_raw is not None:
        if not isinstance(explicit_raw, list):
            raise ValueError("feature_columns must be a list of column names.")
        explicit = explicit_raw

    upstream = _find_upstream_ml_config(node_item).get("selected_features")
    feature_cols = _numeric_feature_columns(
        df,
        explicit=explicit,
        passthrough=passthrough,
        ignored=ignored,
        upstream_features=upstream,
    )
    if not feature_cols:
        raise ValueError(
            "No numeric feature columns found. Set feature_columns or connect Preprocess upstream."
        )
    return feature_cols, passthrough, ignored


def _feature_matrix(df: pd.DataFrame, feature_cols: List[str]) -> np.ndarray:
    matrix_df = df[feature_cols]
    for col in feature_cols:
        if matrix_df[col].isna().any():
            raise ValueError(
                f'Feature column "{col}" contains missing values. '
                "Handle missing values upstream with the Cleaning node."
            )
    X = matrix_df.to_numpy(dtype=float)
    if not np.isfinite(X).all():
        raise ValueError(
            "Feature matrix contains non-finite values (inf). "
            "Handle data quality upstream with the Cleaning node."
        )
    return X


def _scale_matrix(
    X: np.ndarray,
    *,
    scale: bool,
) -> Tuple[np.ndarray, Optional[StandardScaler]]:
    if not scale:
        return X, None
    scaler = StandardScaler()
    return scaler.fit_transform(X), scaler


def _normalize_kmeans_algorithm(raw) -> str:
    algo = str(raw or _DEFAULT_KMEANS_ALGORITHM).strip().lower()
    if algo not in _KMEANS_ALGORITHMS:
        raise ValueError(
            f'kmeans_algorithm must be one of: {", ".join(sorted(_KMEANS_ALGORITHMS))}.'
        )
    return algo


def _build_clusterer(form_data: dict, algorithm: str) -> Any:
    if algorithm == "kmeans":
        n_clusters = _int_param(form_data, "n_clusters", "nClusters", default=_DEFAULT_N_CLUSTERS)
        if n_clusters < 2:
            raise ValueError("n_clusters must be at least 2 for kmeans.")
        return KMeans(
            n_clusters=n_clusters,
            random_state=_int_param(
                form_data, "random_state", "randomState", default=_DEFAULT_RANDOM_STATE,
            ),
            n_init="auto",
            max_iter=_int_param(form_data, "max_iter", "maxIter", default=300),
            algorithm=_normalize_kmeans_algorithm(
                _pick(form_data, "kmeans_algorithm", "kmeansAlgorithm"),
            ),
        )

    if algorithm == "dbscan":
        eps = _float_param(form_data, "eps", default=0.5)
        min_samples = _int_param(form_data, "min_samples", "minSamples", default=5)
        metric = str(_pick(form_data, "metric", default="euclidean")).strip().lower()
        if metric not in _DBSCAN_METRICS:
            raise ValueError(
                f'metric must be one of: {", ".join(sorted(_DBSCAN_METRICS))}.'
            )
        if eps <= 0:
            raise ValueError("eps must be greater than 0.")
        if min_samples < 1:
            raise ValueError("min_samples must be at least 1.")
        return DBSCAN(eps=eps, min_samples=min_samples, metric=metric)

    if algorithm == "agglomerative":
        linkage = str(_pick(form_data, "linkage", default="ward")).strip().lower()
        if linkage not in _LINKAGE_TYPES:
            raise ValueError(
                f'linkage must be one of: {", ".join(sorted(_LINKAGE_TYPES))}.'
            )
        dist_threshold_raw = _pick(form_data, "distance_threshold", "distanceThreshold")
        if dist_threshold_raw is not None and str(dist_threshold_raw).strip() != "":
            distance_threshold = float(dist_threshold_raw)
            if distance_threshold <= 0:
                raise ValueError("distance_threshold must be greater than 0.")
            if linkage == "ward":
                raise ValueError(
                    "distance_threshold mode is not supported with ward linkage. "
                    "Use complete, average, or single."
                )
            return AgglomerativeClustering(
                n_clusters=None,
                distance_threshold=distance_threshold,
                linkage=linkage,
            )
        n_clusters = _int_param(form_data, "n_clusters", "nClusters", default=_DEFAULT_N_CLUSTERS)
        if n_clusters < 2:
            raise ValueError("n_clusters must be at least 2 for agglomerative.")
        return AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage)

    threshold = _float_param(form_data, "threshold", default=0.5)
    branching_factor = _int_param(form_data, "branching_factor", "branchingFactor", default=50)
    if threshold <= 0:
        raise ValueError("threshold must be greater than 0.")
    if branching_factor < 2:
        raise ValueError("branching_factor must be at least 2.")
    birch_kwargs: Dict[str, Any] = {
        "threshold": threshold,
        "branching_factor": branching_factor,
    }
    n_clusters_raw = _pick(form_data, "n_clusters", "nClusters")
    if n_clusters_raw is not None and str(n_clusters_raw).strip() != "":
        n_val = int(n_clusters_raw)
        if n_val < 2:
            raise ValueError("n_clusters must be at least 2 for birch.")
        birch_kwargs["n_clusters"] = n_val
    return Birch(**birch_kwargs)


def _cluster_label_name(form_data: dict) -> str:
    raw = _pick(form_data, "cluster_label_column", "clusterLabelColumn", default=_DEFAULT_CLUSTER_COLUMN)
    name = str(raw or _DEFAULT_CLUSTER_COLUMN).strip()
    if not name:
        raise ValueError("cluster_label_column cannot be empty.")
    return name


def _cluster_sizes(labels: np.ndarray) -> Dict[str, int]:
    labels = np.asarray(labels)
    sizes: Dict[str, int] = {}
    for label in sorted(set(labels.tolist())):
        key = "noise" if int(label) == -1 else str(int(label))
        sizes[key] = int((labels == label).sum())
    return sizes


def _extract_cluster_centers(
    clusterer: Any,
    feature_cols: List[str],
    scaler: Optional[StandardScaler],
) -> Optional[Dict[str, Any]]:
    centers_raw = getattr(clusterer, "cluster_centers_", None)
    if centers_raw is None:
        return None

    centers = np.asarray(centers_raw, dtype=float)
    if centers.ndim != 2 or centers.shape[1] != len(feature_cols):
        return None

    if scaler is not None:
        centers = scaler.inverse_transform(centers)

    return {
        "feature_columns": list(feature_cols),
        "centers": [
            {
                "cluster": cluster_idx,
                "center": {
                    col: _json_safe(float(val))
                    for col, val in zip(feature_cols, row)
                },
            }
            for cluster_idx, row in enumerate(centers)
        ],
    }


def _compute_cluster_metrics(
    X: np.ndarray,
    labels: np.ndarray,
    *,
    algorithm: str,
    inertia: Optional[float] = None,
) -> Dict[str, Any]:
    labels = np.asarray(labels)
    clustered_mask = labels >= 0
    clustered_labels = labels[clustered_mask]
    n_clusters = len({int(v) for v in labels.tolist() if int(v) >= 0})

    metrics: Dict[str, Any] = {
        "n_samples": len(labels),
        "n_clusters": n_clusters,
        "n_noise": int((labels == -1).sum()),
        "algorithm": algorithm,
        "cluster_sizes": _cluster_sizes(labels),
    }
    if inertia is not None:
        metrics["inertia"] = _json_safe(inertia)

    if n_clusters < 2 or clustered_mask.sum() < n_clusters + 1:
        metrics["silhouette_score"] = None
        metrics["davies_bouldin_score"] = None
        metrics["calinski_harabasz_score"] = None
        metrics["metrics_note"] = "Need at least 2 clusters and enough non-noise samples for quality metrics."
        return metrics

    X_eval = X[clustered_mask]
    for name, func in (
        ("silhouette_score", silhouette_score),
        ("davies_bouldin_score", davies_bouldin_score),
        ("calinski_harabasz_score", calinski_harabasz_score),
    ):
        try:
            metrics[name] = _json_safe(func(X_eval, clustered_labels))
        except Exception:
            metrics[name] = None

    return metrics


def _cluster_config_from_form(
    form_data: dict,
    *,
    algorithm: str,
    feature_columns: List[str],
    cluster_label_column: str,
    scale_features: bool,
    status: str = "pending",
) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {
        "algorithm": algorithm,
        "feature_columns": feature_columns,
        "cluster_label_column": cluster_label_column,
        "scale_features": scale_features,
        "status": status,
        "library": "sklearn",
        "sklearn_version": sklearn.__version__,
    }
    if algorithm == "dbscan":
        cfg.update({
            "eps": _pick(form_data, "eps", default=0.5),
            "min_samples": _pick(form_data, "min_samples", "minSamples", default=5),
            "metric": _pick(form_data, "metric", default="euclidean"),
        })
    elif algorithm == "agglomerative":
        cfg["linkage"] = _pick(form_data, "linkage", default="ward")
        distance_threshold = _pick(form_data, "distance_threshold", "distanceThreshold")
        if distance_threshold is not None and str(distance_threshold).strip() != "":
            cfg["distance_threshold"] = distance_threshold
        else:
            cfg["n_clusters"] = _pick(form_data, "n_clusters", "nClusters", default=_DEFAULT_N_CLUSTERS)
    elif algorithm == "birch":
        cfg.update({
            "threshold": _pick(form_data, "threshold", default=0.5),
            "branching_factor": _pick(form_data, "branching_factor", "branchingFactor", default=50),
        })
        n_clusters = _pick(form_data, "n_clusters", "nClusters")
        if n_clusters is not None and str(n_clusters).strip() != "":
            cfg["n_clusters"] = n_clusters
    elif algorithm == "kmeans":
        cfg.update({
            "n_clusters": _pick(form_data, "n_clusters", "nClusters", default=_DEFAULT_N_CLUSTERS),
            "random_state": _pick(form_data, "random_state", "randomState", default=_DEFAULT_RANDOM_STATE),
            "max_iter": _pick(form_data, "max_iter", "maxIter", default=300),
            "kmeans_algorithm": _normalize_kmeans_algorithm(
                _pick(form_data, "kmeans_algorithm", "kmeansAlgorithm"),
            ),
        })
    return cfg


def _resolve_chart_theme(form_data: Optional[dict]) -> str:
    raw = _pick(form_data or {}, "theme", "plotly_theme", "plotlyTheme", default="plotly_dark")
    theme = str(raw or "plotly_dark").strip()
    return theme if theme in _VALID_CHART_THEMES else "plotly_dark"


def _plotly_chart(fig, *, title: str, theme: str) -> dict:
    layout_kwargs: Dict[str, Any] = {
        "title": title,
        "autosize": True,
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "margin": dict(l=12, r=24, t=48, b=12),
    }
    if theme == "none":
        fig.update_layout(**layout_kwargs)
    else:
        fig.update_layout(template=theme, **layout_kwargs)
    return json.loads(to_json_plotly(fig))


def _label_display(label: int) -> str:
    return "Noise" if int(label) == -1 else str(int(label))


def _cluster_scatter_figure(
    coords: np.ndarray,
    labels: np.ndarray,
    *,
    algorithm: str,
    theme: str,
) -> dict:
    if coords.shape[0] == 0:
        return {"data": [], "layout": {}}

    chart_df = pd.DataFrame({
        "pc1": coords[:, 0],
        "pc2": coords[:, 1] if coords.shape[1] > 1 else np.zeros(len(coords)),
        "cluster": [_label_display(v) for v in labels],
    })
    fig = px.scatter(
        chart_df,
        x="pc1",
        y="pc2",
        color="cluster",
        labels={"pc1": "PC 1", "pc2": "PC 2", "cluster": "Cluster"},
        opacity=0.82,
    )
    fig.update_traces(marker=dict(size=8, line=dict(width=0.5, color="rgba(255,255,255,0.35)")))
    fig.update_layout(legend_title_text="Cluster")
    return _plotly_chart(fig, title=f"Clusters ({algorithm}) — PCA projection", theme=theme)


def _cluster_size_bar_figure(
    labels: np.ndarray,
    *,
    algorithm: str,
    theme: str,
) -> dict:
    sizes = _cluster_sizes(labels)
    chart_df = pd.DataFrame(
        {
            "cluster": ["Noise" if key == "noise" else key for key in sizes],
            "count": list(sizes.values()),
        },
    ).sort_values("count", ascending=True)
    fig = px.bar(
        chart_df,
        x="count",
        y="cluster",
        orientation="h",
        labels={"count": "Rows", "cluster": "Cluster"},
        color_discrete_sequence=["#6366f1"],
    )
    fig.update_traces(marker_line_width=0, opacity=0.92)
    return _plotly_chart(fig, title=f"Cluster sizes ({algorithm})", theme=theme)


def _build_cluster_figure(
    X: np.ndarray,
    labels: np.ndarray,
    form_data: dict,
    algorithm: str,
) -> dict:
    theme = _resolve_chart_theme(form_data)
    if X.shape[0] < 2 or X.shape[1] < 1:
        return _cluster_size_bar_figure(labels, algorithm=algorithm, theme=theme)

    if X.shape[1] >= 2:
        coords = PCA(n_components=2).fit_transform(X)
    else:
        coords = np.column_stack([X[:, 0], np.zeros(X.shape[0])])
    return _cluster_scatter_figure(coords, labels, algorithm=algorithm, theme=theme)


def execute_clustering(
    df: pd.DataFrame,
    form_data: dict,
    node_item: Optional[NodeItem] = None,
) -> Dict[str, Any]:
    if df.empty:
        raise ValueError("Cannot cluster an empty dataset.")

    algorithm = _normalize_algorithm(_pick(form_data, "algorithm", default="kmeans"))
    cluster_label_column = _cluster_label_name(form_data)
    if cluster_label_column in df.columns:
        raise ValueError(
            f'Output column "{cluster_label_column}" already exists. '
            "Choose a different cluster_label_column."
        )

    feature_cols, passthrough, ignored = _resolve_feature_columns(df, form_data, node_item)
    if len(df) < 2:
        raise ValueError("Need at least 2 rows for clustering.")

    scale_features = _truthy(_pick(form_data, "scale_features", "scaleFeatures", default=True))
    X, scaler = _scale_matrix(_feature_matrix(df, feature_cols), scale=scale_features)

    clusterer = _build_clusterer(form_data, algorithm)
    labels = np.asarray(clusterer.fit_predict(X), dtype=int)

    cluster_metrics = _compute_cluster_metrics(
        X,
        labels,
        algorithm=algorithm,
        inertia=getattr(clusterer, "inertia_", None),
    )
    cluster_centers = _extract_cluster_centers(clusterer, feature_cols, scaler)
    if cluster_centers is not None:
        cluster_metrics["cluster_centers"] = cluster_centers

    out_df = df.copy()
    out_df[cluster_label_column] = labels

    cluster_config = _cluster_config_from_form(
        form_data,
        algorithm=algorithm,
        feature_columns=feature_cols,
        cluster_label_column=cluster_label_column,
        scale_features=scale_features,
        status="complete",
    )
    cluster_config["passthrough_columns"] = passthrough
    cluster_config["ignored_columns"] = ignored

    return {
        "output_df": out_df,
        "cluster_config": cluster_config,
        "cluster_metrics": cluster_metrics,
        "plotly_figure": _build_cluster_figure(X, labels, form_data, algorithm),
    }


def _get_parquet_collection() -> Collection:
    collection = Collection.objects.filter(name="Parquet").first()
    if collection is not None:
        return collection
    root = Collection.get_first_root_node()
    if root is None:
        raise RuntimeError("Wagtail has no root collection.")
    return root.add_child(name="Parquet")


def _document_title(node_item: NodeItem, suffix: str = "") -> str:
    return f"{node_item.html_id}_{suffix}" if suffix else node_item.html_id


def _delete_legacy_clusterer_docs(node_item: NodeItem) -> None:
    """Remove old clusterer joblib docs from earlier versions that persisted them."""
    Document.objects.filter(title=_document_title(node_item, "clusterer")).delete()


def _persist_parquet(node_item: NodeItem, df: pd.DataFrame) -> Document:
    parquet_buffer = io.BytesIO()
    df.to_parquet(parquet_buffer, index=False, engine="pyarrow")
    parquet_buffer.seek(0)

    collection = _get_parquet_collection()
    title = _document_title(node_item)
    parquet_filename = f"{title}.parquet"
    existing_doc = Document.objects.filter(title=title).first()
    parquet_file = ContentFile(parquet_buffer.read(), name=parquet_filename)

    if existing_doc:
        existing_doc.collection = collection
        existing_doc.file.save(parquet_filename, parquet_file, save=True)
        return existing_doc

    return Document.objects.create(
        title=title,
        file=parquet_file,
        collection=collection,
    )


def _resolve_parquet_file_id(node_item: NodeItem, form_data: Optional[dict] = None) -> int:
    if node_item.parent:
        parent_response = node_item.parent.response_data or {}
        parquet_file_id = parent_response.get("parquet_file_id")
        if parquet_file_id is not None:
            return int(parquet_file_id)

    if form_data:
        input_data = form_data.get("input_data")
        if isinstance(input_data, dict) and input_data.get("parquet_file_id") is not None:
            return int(input_data["parquet_file_id"])

    raise ValueError("No input data. Connect this node to a data source and run the parent first.")


def _load_dataframe(parquet_file_id: int) -> pd.DataFrame:
    doc = Document.objects.get(id=parquet_file_id)
    with doc.file.open(mode="rb") as f:
        return pd.read_parquet(f)


def _load_parent_dataframe(
    node_item: NodeItem,
    form_data: Optional[dict] = None,
) -> pd.DataFrame:
    try:
        return _load_dataframe(_resolve_parquet_file_id(node_item, form_data))
    except Document.DoesNotExist:
        raise ValueError("Parquet document for input data does not exist.") from None


def _build_response_data(
    df: pd.DataFrame,
    form_data: dict,
    parquet_doc: Optional[Document],
    *,
    cluster_config: Dict[str, Any],
    cluster_metrics: Optional[Dict[str, Any]] = None,
    plotly_figure: Optional[dict] = None,
    message: Optional[str] = None,
) -> dict:
    preview_max_rows = resolve_preview_max_rows(form_data)
    result: Dict[str, Any] = {
        "plotly_figure": plotly_figure or dataframe_to_plotly_table(df, max_rows=preview_max_rows),
        "preview_max_rows": preview_max_rows,
        "stats": {
            "rows": len(df),
            "columns": len(df.columns),
            "column_names": list(df.columns),
        },
        "cluster_config": _json_safe(cluster_config),
    }
    if cluster_metrics is not None:
        result["cluster_metrics"] = _json_safe(cluster_metrics)
    if parquet_doc is not None:
        result["parquet_file_id"] = parquet_doc.id
        result["parquet_file_url"] = parquet_doc.file.url
        result["parquet_file_title"] = parquet_doc.title
    if message:
        result["message"] = message
    return result


def _empty_response(message: str, form_data: Optional[dict] = None) -> dict:
    form_data = form_data or {}
    try:
        algorithm = _normalize_algorithm(_pick(form_data, "algorithm", default="kmeans"))
    except ValueError:
        algorithm = "kmeans"
    return _build_response_data(
        pd.DataFrame(),
        form_data,
        None,
        cluster_config=_cluster_config_from_form(
            form_data,
            algorithm=algorithm,
            feature_columns=[],
            cluster_label_column=str(
                _pick(form_data, "cluster_label_column", "clusterLabelColumn", default=_DEFAULT_CLUSTER_COLUMN)
            ),
            scale_features=_truthy(_pick(form_data, "scale_features", "scaleFeatures", default=True)),
            status="unavailable",
        ),
        message=message,
    )


def init_clustering_from_parent(node_item: NodeItem) -> dict:
    """On connection: pass-through parent preview — clustering not executed yet."""
    if not node_item.parent:
        return _empty_response("No parent connected.")

    parent_response = node_item.parent.response_data or {}
    parquet_file_id = parent_response.get("parquet_file_id")
    if parquet_file_id is None:
        return _empty_response("Run the parent node first.")

    try:
        df = _load_dataframe(int(parquet_file_id))
    except Document.DoesNotExist:
        return _empty_response("Parent parquet document not found.")

    form_data = node_item.formData if isinstance(node_item.formData, dict) else {}
    try:
        algorithm = _normalize_algorithm(_pick(form_data, "algorithm", default="kmeans"))
        feature_cols, passthrough, ignored = _resolve_feature_columns(df, form_data, node_item)
        cluster_config = _cluster_config_from_form(
            form_data,
            algorithm=algorithm,
            feature_columns=feature_cols,
            cluster_label_column=_cluster_label_name(form_data),
            scale_features=_truthy(_pick(form_data, "scale_features", "scaleFeatures", default=True)),
            status="not_executed",
        )
    except ValueError as exc:
        return _build_response_data(
            df,
            form_data,
            _persist_parquet(node_item, df),
            cluster_config=_cluster_config_from_form(
                form_data,
                algorithm="kmeans",
                feature_columns=[],
                cluster_label_column=_DEFAULT_CLUSTER_COLUMN,
                scale_features=True,
                status="not_executed",
            ),
            message=str(exc),
        )

    cluster_config["passthrough_columns"] = passthrough
    cluster_config["ignored_columns"] = ignored

    return _build_response_data(
        df,
        form_data,
        _persist_parquet(node_item, df),
        cluster_config=cluster_config,
        message="Clustering not executed yet. Run the node to fit clusters and append labels.",
    )


def clustering(form_data: dict) -> dict:
    """Dispatcher entry (original_id: clustering)."""
    try:
        node_item_id = _pick(form_data, "node_item_id", "nodeItemId")
        if node_item_id is None:
            raise ValueError("node_item_id is required.")
        node_item = NodeItem.objects.get(id=node_item_id)

        result = execute_clustering(
            _load_parent_dataframe(node_item, form_data),
            form_data,
            node_item,
        )
        _delete_legacy_clusterer_docs(node_item)

        return _build_response_data(
            result["output_df"],
            form_data,
            _persist_parquet(node_item, result["output_df"]),
            cluster_config=result["cluster_config"],
            cluster_metrics=result["cluster_metrics"],
            plotly_figure=result["plotly_figure"],
        )
    except NodeItem.DoesNotExist:
        nid = _pick(form_data, "node_item_id", "nodeItemId")
        raise ValueError(f"NodeItem with id {nid} does not exist.") from None
    except ValueError:
        raise
    except Exception as e:
        raise RuntimeError(f"An error occurred: {e}") from e
