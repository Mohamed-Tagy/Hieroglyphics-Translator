"""Track E detection package: YOLO dataset conversion, training, and inference."""

from hieroglyph.detection.yolo_data import (
    build_yolo_dataset,
    coco_box_to_yolo,
    convert_coco_split_to_yolo,
    get_sign_category_id,
)
from hieroglyph.detection.yolo_runner import (
    build_coco_predictions,
    default_unsliced_output_path,
    get_inference_config,
    get_train_config,
    load_detection_config,
    predict_unsliced_coco,
    select_inference_conf,
    train_yolo,
)

__all__ = [
    "build_coco_predictions",
    "build_yolo_dataset",
    "coco_box_to_yolo",
    "convert_coco_split_to_yolo",
    "default_unsliced_output_path",
    "get_inference_config",
    "get_sign_category_id",
    "get_train_config",
    "load_detection_config",
    "predict_unsliced_coco",
    "select_inference_conf",
    "train_yolo",
]
