"""Track A classical classification models and shared loader interface."""

from __future__ import annotations

from hieroglyph.classification.classical.base import (
    ClassicalClassifier,
    build_predictions_dataframe,
    filter_split_rows,
    filter_training_rows,
    load_classical_classifier,
    score_split_predictions,
    set_classical_seed,
    write_predictions_csv,
)
from hieroglyph.classification.classical.baselines import (
    MostFrequentClassifier,
    RandomClassifier,
)
from hieroglyph.classification.classical.features import (
    HogFeatureConfig,
    extract_features_batch,
    extract_features_cached,
    extract_single_feature,
    feature_dimension,
    prepare_grayscale_pil,
    preprocess_crop_canvas,
)
from hieroglyph.classification.classical.classical_hog_adapter import (
    ClassicalHOGAdapter,
    DEFAULT_CHECKPOINT as HOG_ADAPTER_DEFAULT_CHECKPOINT,
)
from hieroglyph.classification.classical.hog_svm import (
    HogSvmClassifier,
    compute_ovr_sample_weights,
    fit_temperature_on_val,
)

__all__ = [
    "ClassicalClassifier",
    "ClassicalHOGAdapter",
    "HogFeatureConfig",
    "HogSvmClassifier",
    "MostFrequentClassifier",
    "RandomClassifier",
    "build_predictions_dataframe",
    "compute_ovr_sample_weights",
    "extract_features_batch",
    "extract_features_cached",
    "extract_single_feature",
    "feature_dimension",
    "filter_split_rows",
    "filter_training_rows",
    "fit_temperature_on_val",
    "load_classical_classifier",
    "prepare_grayscale_pil",
    "preprocess_crop_canvas",
    "score_split_predictions",
    "set_classical_seed",
    "write_predictions_csv",
]
