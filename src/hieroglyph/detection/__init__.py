"""Track E detection package: YOLO dataset conversion, training, and inference."""

from hieroglyph.detection.yolo_data import (
    build_yolo_dataset,
    coco_box_to_yolo,
    convert_coco_split_to_yolo,
)
from hieroglyph.detection.yolo_runner import (
    load_detection_config,
    predict_unsliced_coco,
    train_yolo,
)

__all__ = [
    "build_yolo_dataset",
    "coco_box_to_yolo",
    "convert_coco_split_to_yolo",
    "load_detection_config",
    "predict_unsliced_coco",
    "train_yolo",
]
