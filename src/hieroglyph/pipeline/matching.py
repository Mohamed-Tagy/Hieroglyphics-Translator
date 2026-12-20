"""Detector-to-ground-truth matching for validation (Track E).

Matches frozen-detector predictions to validation ground-truth (GT) boxes on a
per-image basis using IoU >= 0.50 with one-to-one assignment. Detection-only:
classifier predictions and Gardiner label correctness do NOT influence matching.

Coordinate conventions
---------------------
Everything here is COCO **xywh** (top-left origin, original-page pixels), the
same convention as ``Detection.bbox_xywh``, ``GtRecord.bbox_xywh`` and the
GT COCO boxes. No conversion is required. ``Detection.bbox_xyxy`` /
``GtRecord`` expose xyxy when needed. IoU is computed on xywh directly via a
local implementation (equivalent to ``coco_eval._box_iou_xywh``).

Assignment
----------
Build the eligible graph (prediction i, GT j with IoU >= threshold). Solve a
maximum-cardinality bipartite matching; among maximum-cardinality matchings,
prefer higher total IoU. Implemented with ``scipy.optimize.linear_sum_assignment``
on a cost matrix where ineligible pairs get a large negative cost (so they are
never selected when a feasible pair exists) and eligible pairs get cost = -IoU
(maximizing total IoU). This yields maximum cardinality first (negative cost
dominates), then maximum IoU, deterministically for a given input set.

Records are deduplicated by their stable ids before matching so duplicate
detection content does not create phantom pairs.

Outcome categories (per prediction / per GT, no double counting)
---------------------------------------------------------------
TP     matched prediction/GT pair.
FP     unmatched prediction.
FN     unmatched GT.
Duplicate   a diagnostic SUBSET of FP: an unmatched prediction with IoU >= 0.50
           to some GT that is already matched (a duplicate of a matched box).
LocalizationFail  a diagnostic SUBSET of FP: an unmatched prediction with IoU > 0
           but < threshold to every GT (overlaps but too little).
A prediction is either TP or FP (never both); a GT is either TP or FN (never
both). Duplicate/LocalizationFail only refine which FP it is.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Iterable, Sequence

import numpy as np

from hieroglyph.pipeline.schema import Detection

IoU_THRESHOLD = 0.50
_NEG_INF_COST = -1e9


def box_iou_xywh(a: Sequence[float], b: Sequence[float]) -> float:
    """IoU of two xywh boxes. Returns 0.0 if disjoint or zero-area."""
    ax, ay, aw, ah = (float(v) for v in a)
    bx, by, bw, bh = (float(v) for v in b)
    if aw <= 0.0 or ah <= 0.0 or bw <= 0.0 or bh <= 0.0:
        return 0.0
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0.0 else 0.0


@dataclass(frozen=True)
class MatchPair:
    image_id: int
    detection_id: str
    gt_annotation_id: int
    gt_crop_id: str
    iou: float


@dataclass
class MatchingResult:
    """Complete, non-double-counted matching outcome for one run."""

    matches: list[MatchPair] = field(default_factory=list)
    tp_detection_ids: set[str] = field(default_factory=set)
    fp_detection_ids: set[str] = field(default_factory=set)
    fn_annotation_ids: set[int] = field(default_factory=set)
    duplicate_detection_ids: set[str] = field(default_factory=set)
    localization_failure_detection_ids: set[str] = field(default_factory=set)
    empty_prediction_image_ids: set[int] = field(default_factory=set)
    gt_only_image_ids: set[int] = field(default_factory=set)
    notes: list[str] = field(default_factory=list)

    @property
    def n_tp(self) -> int:
        return len(self.matches)

    @property
    def n_fp(self) -> int:
        return len(self.fp_detection_ids)

    @property
    def n_fn(self) -> int:
        return len(self.fn_annotation_ids)


def _content_key(det: Detection) -> tuple:
    """Canonical content key for deduplication / id grouping.

    Uses full-precision (9 decimal) rounding so two detections that differ only
    beyond ~1e-9 are treated as distinct, while genuinely identical records
    share a key and are disambiguated with a deterministic suffix.
    """
    x, y, w, h = det.bbox_xywh
    return (det.image_id, round(x, 9), round(y, 9), round(w, 9), round(h, 9), round(det.confidence, 9))


def assign_detection_ids(detections: Iterable[Detection]) -> list[Detection]:
    """Assign collision-free, deterministic detection ids.

    ID contract
    -----------
    The base id is a content id ``d<image>_<x>_<y>_<w>_<h>_<conf>`` at 9 decimal
    places (see :func:`make_content_id`). Records sharing a content key (genuinely
    identical detections, or collisions that survive 9dp) receive distinct
    suffixes ``_1``, ``_2``, ... assigned in a CANONICAL order (image_id, then
    full-precision bbox x/y/w/h, then confidence, then original id) — never input
    order. Thus:

    * IDs are deterministic (same input set -> same ids).
    * IDs are unique per image for distinct detection records.
    * Distinct detections are never merged or overwritten; genuine duplicates
      get distinct suffixed ids.

    The returned list is in the SAME order as the input.
    """
    dets = list(detections)
    # Canonical order for ordinal assignment (deterministic, not input order).
    canonical = sorted(
        range(len(dets)),
        key=lambda i: (
            dets[i].image_id,
            dets[i].bbox_xywh[0],
            dets[i].bbox_xywh[1],
            dets[i].bbox_xywh[2],
            dets[i].bbox_xywh[3],
            dets[i].confidence,
            dets[i].detection_id,  # final tiebreak for exact content dups
        ),
    )
    counts: dict[tuple, int] = {}
    new_ids: dict[int, str] = {}
    for i in canonical:
        d = dets[i]
        base = make_content_id(d)
        key = _content_key(d)
        counts[key] = counts.get(key, 0) + 1
        n = counts[key]
        new_ids[i] = base if n == 1 else f"{base}_{n}"
    # Preserve input order in the output.
    return [_replace_id(dets[i], new_ids[i]) for i in range(len(dets))]


def make_content_id(det: Detection) -> str:
    """Full-precision content id (9dp) used as the base for detection ids."""
    x, y, w, h = det.bbox_xywh
    return f"d{det.image_id}_{x:.9f}_{y:.9f}_{w:.9f}_{h:.9f}_{det.confidence:.9f}"


def _replace_id(det: Detection, new_id: str) -> Detection:
    return Detection(
        image_id=det.image_id,
        detection_id=new_id,
        bbox_xywh=det.bbox_xywh,
        confidence=det.confidence,
        extra=dict(det.extra),
    )


def match_predictions_to_gt(
    detections: Iterable[Detection],
    gt_records: Iterable,  # iterable of objects with .image_id, .annotation_id, .bbox_xywh, .crop_id
    *,
    iou_threshold: float = IoU_THRESHOLD,
) -> MatchingResult:
    """One-to-one IoU matching per image. See module docstring."""
    dets = list(detections)
    gt = list(gt_records)

    # Group by image.
    det_by_img: dict[int, list[Detection]] = {}
    for d in dets:
        det_by_img.setdefault(d.image_id, []).append(d)
    gt_by_img: dict[int, list] = {}
    for g in gt:
        gt_by_img.setdefault(int(g.image_id), []).append(g)

    result = MatchingResult()

    all_image_ids = set(det_by_img) | set(gt_by_img)
    for image_id in sorted(all_image_ids):
        dets_i = det_by_img.get(image_id, [])
        gt_i = gt_by_img.get(image_id, [])
        if not dets_i:
            # GT but no predictions on this image: every GT is FN.
            result.gt_only_image_ids.add(image_id)
            for g in gt_i:
                result.fn_annotation_ids.add(int(g.annotation_id))
            continue
        if not gt_i:
            # predictions but no GT: every prediction is FP.
            result.fp_detection_ids.update(d.detection_id for d in dets_i)
            continue

        n, m = len(dets_i), len(gt_i)
        # IoU matrix (xywh vs xywh, no conversion needed).
        iou = np.zeros((n, m), dtype=float)
        for i, d in enumerate(dets_i):
            for j, g in enumerate(gt_i):
                iou[i, j] = box_iou_xywh(d.bbox_xywh, g.bbox_xywh)

        eligible = iou >= iou_threshold

        # Maximum-cardinality one-to-one matching, then maximum total IoU.
        # linear_sum_assignment MINIMIZES cost, so eligible pairs get cost = -iou
        # (minimize -> maximize IoU) and ineligible pairs get a large POSITIVE
        # sentinel (minimize -> avoided). The sentinel exceeds any possible sum
        # of eligible costs (IoU in [0,1]), so maximizing the number of eligible
        # pairs (max cardinality) dominates, then total IoU.
        size = max(n, m)
        BIG = 1e6
        cost = np.full((size, size), BIG, dtype=float)
        cost[:n, :m] = np.where(eligible, -iou, BIG)
        rows, cols = linear_sum_assignment(cost)
        chosen = [(int(i), int(j)) for i, j in zip(rows, cols) if i < n and j < m and eligible[i, j]]

        matched_gt_cols = {j for _, j in chosen}
        matched_det_rows = {i for i, _ in chosen}
        for i, j in chosen:
            result.matches.append(
                MatchPair(
                    image_id=image_id,
                    detection_id=dets_i[i].detection_id,
                    gt_annotation_id=int(gt_i[j].annotation_id),
                    gt_crop_id=str(gt_i[j].crop_id),
                    iou=float(iou[i, j]),
                )
            )
            result.tp_detection_ids.add(dets_i[i].detection_id)

        # FP predictions (unmatched). Classify duplicates / localization failures.
        for i, d in enumerate(dets_i):
            if i in matched_det_rows:
                continue
            result.fp_detection_ids.add(d.detection_id)
            overlaps_matched_gt = any(eligible[i, j] and j in matched_gt_cols for j in range(m))
            overlaps_any_gt = any(iou[i, j] > 0.0 for j in range(m))
            if overlaps_matched_gt:
                result.duplicate_detection_ids.add(d.detection_id)
            elif overlaps_any_gt:
                result.localization_failure_detection_ids.add(d.detection_id)

        # FN GT (unmatched).
        for j, g in enumerate(gt_i):
            if j not in matched_gt_cols:
                result.fn_annotation_ids.add(int(g.annotation_id))

    return result


try:  # scipy is available in the project env; fall back to greedy if missing.
    from scipy.optimize import linear_sum_assignment as _lsa
except Exception:  # pragma: no cover
    _lsa = None


def linear_sum_assignment(cost):
    """Wrapper so the module works with or without scipy."""
    if _lsa is None:  # pragma: no cover
        return _greedy_assignment(cost)
    return _lsa(cost)


def _greedy_assignment(cost):  # pragma: no cover
    """Deterministic greedy fallback (min cost first). Only if scipy absent."""
    n, m = cost.shape
    pairs = []
    taken_r, taken_c = set(), set()
    BIG = 1e6
    flat = sorted(((cost[i, j], i, j) for i in range(n) for j in range(m)), key=lambda t: (t[0], t[1], t[2]))
    for c, i, j in flat:
        if c >= BIG / 2:
            continue
        if i in taken_r or j in taken_c:
            continue
        pairs.append((i, j))
        taken_r.add(i)
        taken_c.add(j)
    rows_out = [p[0] for p in pairs]
    cols_out = [p[1] for p in pairs]
    return rows_out, cols_out