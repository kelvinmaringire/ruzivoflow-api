"""
Shared LightGBM Booster inference helpers.

Normalizes predict()/raw_score output shapes per LightGBM Python API:
https://lightgbm.readthedocs.io/en/stable/Python-API.html
"""
from __future__ import annotations

from typing import Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd


def softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def booster_num_classes(booster: lgb.Booster) -> int:
    raw = booster.params.get("num_class")
    if raw is not None:
        try:
            return max(int(raw), 2)
        except (TypeError, ValueError):
            pass
    return 2


def normalize_raw_scores(raw: np.ndarray, n_samples: int, n_classes: int) -> np.ndarray:
    """
    Reshape LightGBM raw_score output to (n_samples, n_classes).

    LightGBM may return (n_samples,), (n_samples, 1), (n_samples, n_classes),
    or a flat length n_samples * n_classes vector.
    """
    arr = np.asarray(raw, dtype=float)
    if arr.ndim == 1:
        if n_classes <= 2:
            if arr.shape[0] != n_samples:
                raise ValueError(
                    f"Expected {n_samples} binary raw scores, got shape {arr.shape}."
                )
            return arr.reshape(n_samples, 1)
        expected = n_samples * n_classes
        if arr.shape[0] != expected:
            raise ValueError(
                f"Cannot reshape raw scores with shape {arr.shape} to "
                f"({n_samples}, {n_classes})."
            )
        return arr.reshape(n_samples, n_classes)
    if arr.ndim == 2:
        if arr.shape == (n_samples, n_classes):
            return arr
        if n_classes <= 2 and arr.shape == (n_samples, 1):
            return arr
        raise ValueError(
            f"Unexpected raw score matrix shape {arr.shape}; "
            f"expected ({n_samples}, {n_classes})."
        )
    raise ValueError(f"Unexpected raw score tensor with {arr.ndim} dimensions.")


def binary_class_proba(booster: lgb.Booster, X: pd.DataFrame) -> np.ndarray:
    """Probability matrix (n_samples, 2) from default binary LightGBM predict."""
    n_samples = len(X)
    raw = np.asarray(booster.predict(X), dtype=float)
    if raw.ndim == 2:
        if raw.shape == (n_samples, 2):
            return raw
        if raw.shape == (n_samples, 1):
            pos = raw[:, 0]
            return np.column_stack([1.0 - pos, pos])
        raise ValueError(
            f"Unexpected binary predict matrix shape {raw.shape}; "
            f"expected ({n_samples}, 2) or ({n_samples}, 1)."
        )
    if raw.ndim == 1:
        if raw.shape[0] != n_samples:
            raise ValueError(
                f"Binary predict length {raw.shape[0]} does not match {n_samples} rows."
            )
        return np.column_stack([1.0 - raw, raw])
    raise ValueError(f"Binary predict must be 1D or 2D, got {raw.ndim}D.")


def validate_binary_proba(proba: np.ndarray, n_samples: int) -> np.ndarray:
    """Return validated (n_samples, 2) binary probability matrix."""
    arr = np.asarray(proba, dtype=float)
    if arr.ndim == 1:
        if arr.shape[0] != n_samples:
            raise ValueError(
                f"Binary probability vector length {arr.shape[0]} does not match "
                f"{n_samples} rows."
            )
        return np.column_stack([1.0 - arr, arr])
    if arr.ndim == 2:
        if arr.shape[0] != n_samples:
            raise ValueError(
                f"Binary probability matrix rows {arr.shape[0]} does not match "
                f"{n_samples} rows."
            )
        if arr.shape[1] == 2:
            return arr
        if arr.shape[1] == 1:
            pos = arr[:, 0]
            return np.column_stack([1.0 - pos, pos])
        raise ValueError(
            f"Binary probability matrix must have 1 or 2 columns, got shape {arr.shape}."
        )
    raise ValueError(f"Binary probabilities must be 1D or 2D, got {arr.ndim}D.")


def validate_multiclass_proba(
    proba: np.ndarray,
    n_samples: int,
    n_classes: int,
) -> np.ndarray:
    """Return validated (n_samples, n_classes) probability matrix."""
    arr = np.asarray(proba, dtype=float)
    if arr.ndim != 2:
        raise ValueError(
            f"Multiclass probabilities must be 2D, got {arr.ndim}D with shape {arr.shape}."
        )
    if arr.shape[0] != n_samples:
        raise ValueError(
            f"Multiclass probability rows {arr.shape[0]} does not match {n_samples} rows."
        )
    if arr.shape[1] != n_classes:
        raise ValueError(
            f"Multiclass probability columns {arr.shape[1]} does not match "
            f"{n_classes} model classes."
        )
    return arr


def normalize_classification_proba(
    proba: np.ndarray,
    n_samples: int,
    n_model_classes: int,
) -> np.ndarray:
    """Validate probability matrix shape for binary or multiclass boosters."""
    if n_model_classes <= 2:
        return validate_binary_proba(proba, n_samples)
    return validate_multiclass_proba(proba, n_samples, n_model_classes)


def binary_positive_scores(proba: np.ndarray, n_samples: int) -> np.ndarray:
    """Positive-class scores (length n_samples) for binary ROC/PR curves."""
    validated = validate_binary_proba(proba, n_samples)
    scores = validated[:, 1]
    if np.isnan(scores).any():
        raise ValueError("Binary positive-class probabilities contain NaN.")
    return scores


def multiclass_class_proba(booster: lgb.Booster, X: pd.DataFrame) -> np.ndarray:
    """Probability matrix (n_samples, n_classes) via raw scores + softmax."""
    n_samples = len(X)
    n_classes = booster_num_classes(booster)
    if n_classes <= 2:
        return binary_class_proba(booster, X)

    raw = booster.predict(X, raw_score=True)
    scores = normalize_raw_scores(raw, n_samples, n_classes)
    return softmax(scores)


def classification_predict(
    booster: lgb.Booster,
    X: pd.DataFrame,
    *,
    classification_threshold: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return (class predictions, probability matrix) for binary or multiclass boosters.
    Predictions are numeric class indices (0..k-1), not label-decoded.
    """
    n_model_classes = booster_num_classes(booster)
    if n_model_classes <= 2:
        proba = binary_class_proba(booster, X)
        pred = (proba[:, 1] >= classification_threshold).astype(int)
        return pred, proba

    pred = booster.predict(X)
    if pred.ndim != 1:
        pred = pred.reshape(-1)
    pred = pred.astype(int)
    if pred.shape[0] != len(X):
        raise ValueError(
            f"Multiclass predict length {pred.shape[0]} does not match {len(X)} rows."
        )
    proba = multiclass_class_proba(booster, X)
    return pred, proba
