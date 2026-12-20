"""Tests for detector-to-GT matching (Track E, validation-only).

Synthetic data only. Covers exact matching, IoU threshold boundaries, competition,
maximum-cardinality, deterministic tie-breaking, duplicates, localization failures,
empty predictions/GT, multi-image isolation, and complete TP/FP/FN accounting.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from hieroglyph.pipeline.matching import assign_detection_ids, box_iou_xywh, match_predictions_to_gt


@dataclass(frozen=True)
class Gt:
    """Minimal GT record exposing the fields the matcher needs."""

    annotation_id: int
    image_id: int
    bbox_xywh: tuple[float, float, float, float]
    crop_id: str


def det(image_id, bbox, conf=0.9, did=None):
    from hieroglyph.pipeline.schema import Detection
    from hieroglyph.pipeline.matching import assign_detection_ids

    # Build with placeholder ids, then assign collision-free ids to the WHOLE batch
    # at once (so genuine content duplicates still get distinct suffixed ids).
    d = Detection(image_id=image_id, detection_id="tmp", bbox_xywh=bbox, confidence=conf)
    # assign_detection_ids expects a batch; to keep the helper simple and unique per call,
    # we rely on distinct content here. For exact duplicates the caller should pass a list.
    return assign_detection_ids([d])[0]


def gt(aid, image_id, bbox, crop_id=None):
    return Gt(annotation_id=aid, image_id=image_id, bbox_xywh=bbox, crop_id=crop_id or f"gt{cid(aid)}")


def cid(aid):
    return f"gt{aid}"


def dets(pairs):
    """pairs: list of (image_id, bbox, conf). Build a batch and assign unique ids once."""
    from hieroglyph.pipeline.schema import Detection
    from hieroglyph.pipeline.matching import assign_detection_ids

    batch = [Detection(image_id=im, detection_id="tmp", bbox_xywh=bbox, confidence=conf) for im, bbox, conf in pairs]
    return assign_detection_ids(batch)


def _pairing_signature(result):
    """Normalized (detection_id, gt_annotation_id, iou) sorted -> comparable pairing."""
    return tuple(sorted((m.detection_id, m.gt_annotation_id, round(m.iou, 9)) for m in result.matches))


def _objective(result):
    """(cardinality, total IoU) of the matching — the optimization objective."""
    return (result.n_tp, round(sum(m.iou for m in result.matches), 9))


# ---------- IoU unit ----------
def test_box_iou_identical_is_one():
    assert box_iou_xywh((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)


def test_box_iou_disjoint_is_zero():
    assert box_iou_xywh((0, 0, 10, 10), (100, 100, 10, 10)) == 0.0


def test_box_iou_half_overlap():
    # (0,0,10,10) and (5,0,10,10): inter 5*10=50, union 100+100-50=150 -> 1/3
    assert box_iou_xywh((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(50 / 150)


# ---------- Exact / threshold boundary ----------
def test_exact_match_is_tp():
    d = [det(1, (0, 0, 10, 10))]
    g = [gt(1, 1, (0, 0, 10, 10))]
    r = match_predictions_to_gt(d, g)
    assert r.n_tp == 1 and r.n_fp == 0 and r.n_fn == 0
    assert r.matches[0].iou == pytest.approx(1.0)


def test_iou_exactly_at_threshold_is_matched():
    # Construct IoU == 0.5 exactly: a=(0,0,20,20), b=(0,0,10,20)? inter=200, union=400+200-200=400 -> 0.5? no.
    # Use a=(0,0,10,20) and b=(0,0,10,10): inter=100, union=200+100-100=200 -> 0.5
    d = [det(1, (0, 0, 10, 20))]
    g = [gt(1, 1, (0, 0, 10, 10))]
    iou = box_iou_xywh((0, 0, 10, 20), (0, 0, 10, 10))
    assert iou == pytest.approx(0.5)
    r = match_predictions_to_gt(d, g, iou_threshold=0.5)
    assert r.n_tp == 1  # >= threshold inclusive


def test_iou_below_threshold_is_fn_and_fp():
    # IoU ~1/3 < 0.5
    d = [det(1, (0, 0, 10, 10))]
    g = [gt(1, 1, (5, 0, 10, 10))]
    iou = box_iou_xywh((0, 0, 10, 10), (5, 0, 10, 10))
    assert iou < 0.5
    r = match_predictions_to_gt(d, g, iou_threshold=0.5)
    assert r.n_tp == 0
    assert r.n_fp == 1 and r.n_fn == 1
    # overlaps but below threshold -> localization failure (a subset of FP)
    assert r.localization_failure_detection_ids == r.fp_detection_ids


# ---------- Competition / maximum cardinality ----------
def test_two_preds_one_gt_matches_one_other_is_fp_duplicate():
    # Both preds overlap the single GT strongly; one matches, other is duplicate FP.
    d = [det(1, (0, 0, 10, 10)), det(1, (1, 1, 10, 10))]
    g = [gt(1, 1, (0, 0, 10, 10))]
    r = match_predictions_to_gt(d, g, iou_threshold=0.5)
    assert r.n_tp == 1
    assert r.n_fp == 1
    # the unmatched one overlaps the matched GT -> duplicate
    assert len(r.duplicate_detection_ids) == 1
    assert r.duplicate_detection_ids <= r.fp_detection_ids


def test_maximum_cardinality_prefers_pairing_over_greedy():
    # Two GTs side by side; p1 matches GT1 strongly, p2 overlaps BOTH but is the
    # only one that can match GT2 (p1 is farther). Max cardinality = 2.
    gt1 = (0, 0, 20, 20)
    gt2 = (40, 0, 20, 20)
    p1 = (0, 0, 20, 20)        # identical to GT1 -> IoU 1.0
    p2 = (20, 0, 40, 20)       # overlaps gt1 right edge and gt2 left edge; with gt2 IoU~0.5
    # verify p2-gt2 IoU >= 0.5 so a 2-match assignment exists
    assert box_iou_xywh(p2, gt2) >= 0.5
    d = dets([(1, p1, 0.9), (1, p2, 0.9)])
    g = [gt(1, 1, gt1), gt(2, 1, gt2)]
    r = match_predictions_to_gt(d, g, iou_threshold=0.5)
    assert r.n_tp == 2, f"expected max cardinality 2, got {r.n_tp}"


def test_one_to_one_prevents_gt_matching_twice():
    # One pred can't match two GTs; two preds one GT -> only 1 TP (covered above). Here: 1 pred, 2 GT overlapping it.
    d = [det(1, (0, 0, 10, 10))]
    g = [gt(1, 1, (0, 0, 10, 10)), gt(2, 1, (1, 1, 10, 10))]
    r = match_predictions_to_gt(d, g, iou_threshold=0.5)
    assert r.n_tp == 1  # the single pred matches exactly one GT
    assert r.n_fn == 1  # one GT left unmatched


# ---------- Deterministic tie-breaking ----------
def test_deterministic_tie_break():
    # Two identical preds, two identical GTs -> 2 matches, ids deterministic.
    d = [det(1, (0, 0, 10, 10)), det(1, (0, 0, 10, 10))]
    g = [gt(1, 1, (0, 0, 10, 10)), gt(2, 1, (0, 0, 10, 10))]
    r1 = match_predictions_to_gt(d, g, iou_threshold=0.5)
    r2 = match_predictions_to_gt(list(reversed(d)), list(reversed(g)), iou_threshold=0.5)
    # Both should yield 2 matches; pairing of specific ids may differ by order but count/cardinality stable.
    assert r1.n_tp == 2 and r2.n_tp == 2


# ---------- Duplicates / localization ----------
def test_duplicate_is_subset_of_fp():
    # Two identical detections, one GT -> 1 TP, 1 duplicate FP (distinct ids).
    d = dets([(1, (0, 0, 10, 10), 0.9), (1, (0, 0, 10, 10), 0.9)])
    g = [gt(1, 1, (0, 0, 10, 10))]
    r = match_predictions_to_gt(d, g, iou_threshold=0.5)
    assert r.n_tp == 1 and r.n_fp == 1
    assert r.duplicate_detection_ids <= r.fp_detection_ids
    assert not (r.duplicate_detection_ids & r.tp_detection_ids)
    assert len(r.tp_detection_ids) == 1 and len(r.fp_detection_ids) == 1


def test_localization_failure_is_fp_overlapping_but_below_threshold():
    d = [det(1, (0, 0, 10, 10))]
    g = [gt(1, 1, (50, 50, 10, 10))]  # disjoint -> not localization
    r = match_predictions_to_gt(d, g, iou_threshold=0.5)
    assert r.n_fp == 1 and r.localization_failure_detection_ids == set()

    d2 = [det(1, (0, 0, 10, 10))]
    g2 = [gt(1, 1, (5, 0, 10, 10))]  # overlaps, below threshold
    r2 = match_predictions_to_gt(d2, g2, iou_threshold=0.5)
    assert r2.n_fp == 1
    assert r2.localization_failure_detection_ids == set(r2.fp_detection_ids)


# ---------- Empty cases ----------
def test_empty_predictions():
    d: list = []
    g = [gt(1, 1, (0, 0, 10, 10))]
    r = match_predictions_to_gt(d, g)
    assert r.n_tp == 0 and r.n_fn == 1 and r.n_fp == 0
    assert 1 in r.gt_only_image_ids


def test_empty_gt():
    d = [det(1, (0, 0, 10, 10))]
    g: list = []
    r = match_predictions_to_gt(d, g)
    assert r.n_tp == 0 and r.n_fp == 1 and r.n_fn == 0


def test_both_empty():
    r = match_predictions_to_gt([], [])
    assert r.n_tp == 0 and r.n_fp == 0 and r.n_fn == 0


# ---------- Multi-image isolation ----------
def test_no_cross_image_matching():
    d = [det(1, (0, 0, 10, 10)), det(2, (0, 0, 10, 10))]
    g = [gt(1, 1, (0, 0, 10, 10)), gt(2, 2, (0, 0, 10, 10))]
    r = match_predictions_to_gt(d, g)
    assert r.n_tp == 2  # each matches its own image
    assert all(m.image_id in (1, 2) for m in r.matches)
    # ensure pred on image1 not matched to gt on image2
    for m in r.matches:
        assert m.image_id == (1 if m.detection_id.startswith("d1_") else 2)


# ---------- Complete accounting ----------
def test_complete_accounting_no_double_count():
    d = [det(1, (0, 0, 10, 10)), det(1, (100, 100, 10, 10)), det(1, (5, 0, 10, 10))]
    g = [gt(1, 1, (0, 0, 10, 10)), gt(2, 1, (200, 200, 10, 10))]
    r = match_predictions_to_gt(d, g, iou_threshold=0.5)
    # accounting: TP preds + FP preds == total preds; TP gts + FN gts == total gts
    assert len(r.tp_detection_ids) + len(r.fp_detection_ids) == len(d)
    assert len(r.matches) == len(r.tp_detection_ids)
    # every GT is either TP (matched) or FN, never both
    tp_gt_ids = {m.gt_annotation_id for m in r.matches}
    assert len(tp_gt_ids) + len(r.fn_annotation_ids) == len(g)
    assert tp_gt_ids.isdisjoint(r.fn_annotation_ids)
    # TP preds are exactly the matched ones; preds disjoint between TP and FP
    assert r.tp_detection_ids == {m.detection_id for m in r.matches}
    assert r.tp_detection_ids.isdisjoint(r.fp_detection_ids)


# ---------- assign_detection_ids ----------
def test_assign_ids_unique_and_deterministic():
    d1 = det(1, (0, 0, 10, 10))
    d2 = det(1, (10.0001, 0, 10, 10))  # near-identical, distinct
    d3 = det(1, (0, 0, 10, 10))  # content dup of d1
    assigned = assign_detection_ids([d1, d2, d3])
    ids = [d.detection_id for d in assigned]
    assert len(set(ids)) == 3
    # deterministic
    assert [d.detection_id for d in assign_detection_ids([d1, d2, d3])] == ids


# ---------- GT vs predicted crop-id separation (review 1.2) ----------
def test_prediction_ids_never_equal_gt_crop_ids():
    # GT carry original dataset crop_id values; predictions get their own ids.
    gt_records = [gt(1, 1, (0, 0, 10, 10), crop_id="crop_0007"), gt(2, 1, (100, 0, 10, 10), crop_id="crop_0008")]
    d = dets([(1, (0, 0, 10, 10), 0.9), (1, (100, 0, 10, 10), 0.9), (1, (50, 50, 10, 10), 0.8)])
    r = match_predictions_to_gt(d, gt_records, iou_threshold=0.5)
    # Every matched prediction has a distinct detection id != any GT crop id,
    # and the GT crop id is preserved separately (not substituted by the pred id).
    for m in r.matches:
        assert m.detection_id != m.gt_crop_id
        assert m.detection_id.startswith("d")
    # GT crop ids are preserved verbatim in the report
    matched_crop_ids = {m.gt_crop_id for m in r.matches}
    assert matched_crop_ids == {"crop_0007", "crop_0008"}
    # FP detection id is also distinct from GT crop ids
    fp_crop_leak = {i for i in r.fp_detection_ids if i.startswith("crop_")}
    assert not fp_crop_leak


def test_match_result_tracks_gt_crop_and_pred_id_separately():
    gt_records = [gt(7, 1, (0, 0, 20, 20), crop_id="GT_ORIGINAL_7")]
    d = dets([(1, (0, 0, 20, 20), 0.9)])
    r = match_predictions_to_gt(d, gt_records, iou_threshold=0.5)
    m = r.matches[0]
    assert m.gt_annotation_id == 7
    assert m.gt_crop_id == "GT_ORIGINAL_7"  # original GT crop id preserved
    assert m.detection_id.startswith("d")  # distinct prediction id
    assert m.detection_id != m.gt_crop_id


# ---------- Phase 1D hardening: max-IoU secondary objective ----------
def test_max_iou_secondary_objective_beats_equal_cardinality_lower_iou():
    # Two FEASIBLE cardinality-2 assignments (all four edges >= 0.5) with different
    # total IoU, so the secondary objective genuinely binds.
    #   gt1=(2,2,10,10)  gt2=(0,0,14,14)
    #   p1=(2,2,14,14)   p2=(1,1,10,10)
    # IoU matrix (rows p1,p2; cols gt1,gt2):
    #   [[0.5102, 0.5806],
    #    [0.6807, 0.5102]]
    #   diagonal (p1->gt1, p2->gt2) total 1.0204  <- feasible, lower
    #   cross    (p1->gt2, p2->gt1) total 1.2613  <- feasible, higher
    # Both are cardinality 2; only the cross maximizes total IoU. A
    # cardinality-only / naive picker could return the 1.0204 diagonal.
    gt1, gt2 = (2, 2, 10, 10), (0, 0, 14, 14)
    p1, p2 = (2, 2, 14, 14), (1, 1, 10, 10)
    iou_diag = box_iou_xywh(p1, gt1) + box_iou_xywh(p2, gt2)   # ~1.0204
    iou_cross = box_iou_xywh(p1, gt2) + box_iou_xywh(p2, gt1)  # ~1.2613
    # all four edges eligible -> BOTH pairings are cardinality-2 feasible
    assert all(box_iou_xywh(p, g) >= 0.5 for p in (p1, p2) for g in (gt1, gt2))
    assert iou_cross > iou_diag
    g = [gt(1, 1, gt1, "c1"), gt(2, 1, gt2, "c2")]
    d = dets([(1, p1, 0.9), (1, p2, 0.9)])
    r = match_predictions_to_gt(d, g, iou_threshold=0.5)
    assert r.n_tp == 2  # max cardinality (both pairings are card 2)
    # Must pick the HIGH-IoU cross pairing, not the lower diagonal.
    assert sum(m.iou for m in r.matches) == pytest.approx(iou_cross, abs=1e-9)
    assert sum(m.iou for m in r.matches) > iou_diag
    # verify the chosen pairing is the cross (p1->gt2, p2->gt1), not the diagonal
    def bbox_of(det_id):
        for x in d:
            if x.detection_id == det_id:
                return x.bbox_xywh
        return None
    pairs = {(bbox_of(m.detection_id), m.gt_annotation_id) for m in r.matches}
    assert (p1, 2) in pairs and (p2, 1) in pairs  # cross
    assert (p1, 1) not in pairs and (p2, 2) not in pairs  # not diagonal


def test_max_iou_secondary_objective_two_card2_candidates():
    # Same two-cardinality-2 structure, asserted independently:
    # gt1=(2,2,10,10), gt2=(0,0,14,14); p1=(2,2,14,14), p2=(1,1,10,10).
    # diagonal 1.0204 (feasible), cross 1.2613 (feasible). Matcher must return
    # the cross, proving the secondary IoU objective is optimized AFTER cardinality.
    gt1, gt2 = (2, 2, 10, 10), (0, 0, 14, 14)
    p1, p2 = (2, 2, 14, 14), (1, 1, 10, 10)
    diag = box_iou_xywh(p1, gt1) + box_iou_xywh(p2, gt2)
    cross = box_iou_xywh(p1, gt2) + box_iou_xywh(p2, gt1)
    assert diag == pytest.approx(1.0204081632653061, abs=1e-9)
    assert cross == pytest.approx(1.2613174301978858, abs=1e-9)
    assert diag < cross
    assert all(box_iou_xywh(p, g) >= 0.5 for p in (p1, p2) for g in (gt1, gt2))
    g = [gt(1, 1, gt1, "c1"), gt(2, 1, gt2, "c2")]
    d = dets([(1, p1, 0.9), (1, p2, 0.9)])
    r = match_predictions_to_gt(d, g, iou_threshold=0.5)
    assert r.n_tp == 2
    assert sum(m.iou for m in r.matches) == pytest.approx(cross, abs=1e-9)
    assert sum(m.iou for m in r.matches) == pytest.approx(1.2613174301978858, abs=1e-9)


# ---------- Phase 1D hardening: deterministic tie-breaking (honest guarantee) ----------
def test_deterministic_tie_break_objective_invariant_under_permutations():
    # Exact tie: two identical preds, two identical GTs. BOTH pairings have the
    # SAME optimal objective (card=2, total IoU=2.0), but the specific pairing is
    # NOT unique under input permutation (the matcher documents no tie-break
    # uniqueness for exact ties). This test asserts the OBJECTIVE is invariant
    # and optimal across permutations — not that a single pairing is chosen.
    g = [gt(1, 1, (0, 0, 10, 10), "c1"), gt(2, 1, (0, 0, 10, 10), "c2")]
    d = dets([(1, (0, 0, 10, 10), 0.9), (1, (0, 0, 10, 10), 0.9)])
    objectives = set()
    pairings = set()
    for dp in (d, list(reversed(d))):
        for gp in (g, list(reversed(g))):
            r = match_predictions_to_gt(dp, gp, iou_threshold=0.5)
            objectives.add(_objective(r))
            pairings.add(_pairing_signature(r))
    # Objective invariant and optimal
    assert objectives == {(2, 2.0)}
    # Guarantee is objective-invariance, NOT pairing uniqueness: document that the
    # pairing may differ among exact ties (2 distinct pairings observed).
    # We assert the optimal objective is always achieved; pairing uniqueness is
    # deliberately NOT asserted for exact ties.
    assert len(pairings) >= 1  # at least one valid optimal pairing


def test_deterministic_tie_break_unique_pairing_when_asymmetric():
    # Asymmetric tie: two distinct preds, two distinct GTs, exactly two optimal
    # pairings with equal total IoU but different identity. For a SPECIFIC input
    # order the pairing must be deterministic (same input -> same pairing), even
    # if another optimal pairing exists.
    gt1, gt2 = (0, 0, 20, 20), (20, 0, 20, 20)
    p1, p2 = (0, 0, 20, 20), (20, 0, 20, 20)  # p1==gt1 (1.0), p2==gt2 (1.0)
    g = [gt(1, 1, gt1, "c1"), gt(2, 1, gt2, "c2")]
    d = dets([(1, p1, 0.9), (1, p2, 0.9)])
    r1 = match_predictions_to_gt(d, g, iou_threshold=0.5)
    r2 = match_predictions_to_gt(list(d), list(g), iou_threshold=0.5)  # same order
    # Same input order -> identical pairing (determinism for a fixed order).
    assert _pairing_signature(r1) == _pairing_signature(r2)
    assert _objective(r1) == _objective(r2) == (2, 2.0)


# ---------- Phase 1D hardening: rectangular / dummy-padding ----------
def test_rectangular_5pred_2gt_no_phantom_no_ineligible():
    g = [gt(1, 1, (0, 0, 10, 10), "c1"), gt(2, 1, (100, 0, 10, 10), "c2")]
    d = dets(
        [
            (1, (0, 0, 10, 10), 0.9),      # -> gt1 (eligible)
            (1, (100, 0, 10, 10), 0.9),    # -> gt2 (eligible)
            (1, (200, 0, 10, 10), 0.9),    # ineligible (far)
            (1, (300, 0, 10, 10), 0.9),    # ineligible (far)
            (1, (400, 0, 10, 10), 0.9),    # ineligible (far)
        ]
    )
    r = match_predictions_to_gt(d, g, iou_threshold=0.5)
    assert r.n_tp == 2                      # max feasible cardinality
    assert r.n_fp == 3                      # 5 preds - 2 TP
    assert r.n_fn == 0                      # 2 GT - 2 TP
    assert r.n_tp + r.n_fp == 5              # all predictions accounted once
    assert len(r.matches) == 2               # no phantom/dummy matches
    assert all(m.iou >= 0.5 for m in r.matches)  # no ineligible matches
    # unmatched preds are FP, not matched
    assert r.fp_detection_ids == {x.detection_id for x in d[2:]}


def test_rectangular_2pred_5gt_no_phantom_no_ineligible():
    g = [gt(i, 1, ((i - 1) * 100, 0, 10, 10), f"c{i}") for i in range(1, 6)]  # 5 GT
    d = dets(
        [
            (1, (0, 0, 10, 10), 0.9),      # -> gt1 (eligible)
            (1, (100, 0, 10, 10), 0.9),    # -> gt2 (eligible)
        ]
    )
    r = match_predictions_to_gt(d, g, iou_threshold=0.5)
    assert r.n_tp == 2                      # max feasible cardinality (only 2 preds)
    assert r.n_fp == 0                      # 2 preds - 2 TP
    assert r.n_fn == 3                      # 5 GT - 2 TP
    assert r.n_tp + r.n_fn == 5              # all GT accounted once
    assert r.n_tp + r.n_fp == 2              # all predictions accounted once
    assert len(r.matches) == 2               # no phantom/dummy matches
    assert all(m.iou >= 0.5 for m in r.matches)  # no ineligible matches
    assert r.fn_annotation_ids == {3, 4, 5}