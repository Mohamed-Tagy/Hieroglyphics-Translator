"""Track E pipeline infrastructure (validation-ground-truth mapping + crop extraction).

Classifier integration is out of scope for this package. The modules here are
classifier-agnostic: they map validation ground truth and extract crops from
detector boxes, preserving original-page coordinates and stable ids.
"""

from hieroglyph.pipeline.crop_extract import detections_from_coco, extract_crops, make_detection_id
from hieroglyph.pipeline.gt_mapping import GtRecord, build_validation_mapping, gt_records_to_frame
from hieroglyph.pipeline.matching import (
    MatchingResult,
    MatchPair,
    assign_detection_ids,
    box_iou_xywh,
    match_predictions_to_gt,
)
from hieroglyph.pipeline.schema import Crop, Detection, MappingReport

__all__ = [
    "Crop",
    "Detection",
    "MappingReport",
    "GtRecord",
    "MatchPair",
    "MatchingResult",
    "assign_detection_ids",
    "box_iou_xywh",
    "build_validation_mapping",
    "detections_from_coco",
    "extract_crops",
    "gt_records_to_frame",
    "make_detection_id",
    "match_predictions_to_gt",
]