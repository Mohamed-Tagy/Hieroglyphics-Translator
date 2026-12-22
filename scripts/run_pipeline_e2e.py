"""End-to-end pipeline CLI: page -> frozen detector -> crops -> classifier -> output.

Runs the pipeline on VALIDATION pages only (test is forbidden in this phase).
Detection records can come from a pre-computed file (``--detections``) or by
running the frozen Track E detector (``--run-detector``).

Classifier selection (``--classifier``):
  ``none``     detection-only; no classifier is selected or loaded.
  ``dino-ft``  Track D fine-tuned DINOv2 via the existing adapter.
               Requires the checkpoint and the Hugging Face DINOv2 backbone.
               If the backbone is not cached, this is reported BLOCKED and no
               download is attempted (pass --allow-download only with explicit
               authorization).
  ``hog-svm``  Track A classical HOG-SVM via the local joblib checkpoint
               (default: models/classical/a_hog-svm_p1_seed0.joblib).
               No download. A missing/incompatible checkpoint is reported as
               BLOCKED/ERROR and exits non-zero without a fallback.

Output is structured JSON: one row per detection, preserving the original box
and detection confidence, the clipped extraction box (when different), and the
predicted code/classifier score when classification ran. Nothing is silently
dropped; failures carry an explicit status/reason.

Examples (validation only):
  # detection-only, using existing val detection records
  python scripts/run_pipeline_e2e.py --detections results/predictions/det_yolo26s_unsliced-val.json --classifier none --out results/predictions/e2e/val_detection_only.json

  # Track A classical HOG-SVM (local checkpoint, no download)
  python scripts/run_pipeline_e2e.py --detections <val.json> --classifier hog-svm --out <out.json>

  # Track D fine-tuned (BLOCKED without the HF backbone; no download by default)
  python scripts/run_pipeline_e2e.py --detections <val.json> --classifier dino-ft --out <out.json>

This script does not commit/push and does not touch test data.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Frozen Track E settings (configs/detection/frozen_detection.yaml, primary seed 1).
FROZEN_SEED1_WEIGHTS = REPO_ROOT / "models/yolo/yolo26s_a2_i640_nbs4_seed1/weights/best.pt"
FROZEN_IMGSZ = 768
FROZEN_IOU = 0.5
FROZEN_MAX_DET = 3000
FROZEN_EXPORT_CONF = 0.001  # map/export confidence (frozen map export)

# Default Track A HOG-SVM checkpoint (P1 seed 0, the primary locked model).
DEFAULT_HOG_SVM_CHECKPOINT = REPO_ROOT / "models/classical/a_hog-svm_p1_seed0.joblib"

# Track D fine-tuned DINOv2 backbone (must be cached locally; no download by default).
TRACK_D_BACKBONE_REPO = "facebook/dinov2-small"
TRACK_D_BACKBONE_REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
# Files the snapshot must contain for a usable local backbone.
TRACK_D_BACKBONE_FILES = frozenset(
    {"config.json", "model.safetensors", "preprocessor_config.json"}
)


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else (REPO_ROOT / path)


def _load_pages(split: str) -> dict[int, "object"]:  # noqa: F821 - PIL lazily
    from hieroglyph.evaluation.pipeline import load_pages

    coco = load_pages(split)
    pages: dict[int, "object"] = {}  # noqa: F821
    from PIL import Image

    from hieroglyph.utils import paths

    root = paths.processed_dir() / "pages"
    for image in coco["images"]:
        image_id = int(image["id"])
        path = root / image["file_name"]
        if path.is_file():
            pages[image_id] = Image.open(path).convert("RGB")
    return pages


def _load_detections(path: Path) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and "annotations" in data:
        # Accept COCO-style annotations (list under "annotations").
        return data["annotations"]
    if isinstance(data, list):
        return data
    raise ValueError(f"detection file {path} is neither a list nor a COCO dict")


def _run_detector(split: str, out_path: Path) -> list[dict]:
    """Run the frozen detector on a split (validation only) and save COCO preds."""
    from hieroglyph.detection.yolo_runner import predict_unsliced_coco

    if not FROZEN_SEED1_WEIGHTS.is_file():
        raise FileNotFoundError(f"frozen weights not found: {FROZEN_SEED1_WEIGHTS}")
    predictions = predict_unsliced_coco(
        weights_path=FROZEN_SEED1_WEIGHTS,
        split=split,
        conf=FROZEN_EXPORT_CONF,
        imgsz=FROZEN_IMGSZ,
        max_det=FROZEN_MAX_DET,
        iou=FROZEN_IOU,
        output_path=out_path,
        mode="map",
        model_name="yolo26s_a2_i640_nbs4_seed1_frozen",
    )
    return predictions


def _check_trackd_available() -> tuple[bool, str]:
    """Whether the exact Track D DINOv2 backbone (repo + revision + files) is cached locally (no download).

    Uses the installed huggingface_hub API (>=2.8): CachedRepoInfo.revisions is a
    frozenset of CachedRevisionInfo(commit_hash, snapshot_path, files). We verify
    the exact repository, the exact revision commit_hash, and that the snapshot
    contains the required files. This is NOT weakened to a repo-name-only check.
    """
    try:
        from huggingface_hub import scan_cache_dir

        cache = scan_cache_dir()
        for repo in cache.repos:
            if repo.repo_id.lower() != TRACK_D_BACKBONE_REPO.lower():
                continue
            # Verify the exact revision commit_hash and required files.
            for rev_info in getattr(repo, "revisions", frozenset()):
                if rev_info.commit_hash != TRACK_D_BACKBONE_REVISION:
                    continue
                have = {f.file_name for f in rev_info.files}
                if not TRACK_D_BACKBONE_FILES.issubset(have):
                    missing = sorted(TRACK_D_BACKBONE_FILES - have)
                    return (
                        False,
                        f"facebook/dinov2-small @{TRACK_D_BACKBONE_REVISION} present "
                        f"but missing files: {missing}",
                    )
                return (
                    True,
                    f"cached: {repo.repo_id} @ {rev_info.commit_hash} "
                    f"({len(have)} files)",
                )
            # Repo present but the exact revision is not cached.
            cached_revs = sorted(getattr(ri, "commit_hash", "?") for ri in getattr(repo, "revisions", frozenset()))
            return (
                False,
                f"facebook/dinov2-small present but revision "
                f"{TRACK_D_BACKBONE_REVISION} not cached (have: {cached_revs})",
            )
        return False, f"{TRACK_D_BACKBONE_REPO} not in local HF cache"
    except Exception as exc:  # pragma: no cover - defensive
        return False, f"could not inspect HF cache: {exc}"


def _write_blocked_or_error(args, *, status: str, reason: str, n_detections: int) -> int:
    """Emit a structured blocked/error payload and return exit code 2."""
    out = {
        "split": args.split,
        "status": status,
        "reason": reason,
        "detector": "frozen YOLO26s seed1",
        "classifier": args.classifier,
        "classification_enabled": True,
        "classifier_loaded": False,
        "n_detections": n_detections,
    }
    out_path = _resolve(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"{status.upper()}: {reason}")
    return 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--split", default="val", choices=["val"], help="split (validation only)"
    )
    parser.add_argument("--detections", type=Path, default=None,
                        help="pre-computed detection records (JSON list or COCO dict)")
    parser.add_argument("--run-detector", action="store_true",
                        help="run the frozen Track E detector on the split first")
    parser.add_argument("--detector-out", type=Path, default=None,
                        help="output path for --run-detector predictions")
    parser.add_argument("--classifier", default="none",
                        choices=["none", "dino-ft", "hog-svm"],
                        help="none (detection-only), dino-ft (Track D fine-tuned), "
                             "or hog-svm (Track A classical HOG-SVM)")
    parser.add_argument("--hog-checkpoint", type=Path, default=None,
                        help="Track A HOG-SVM checkpoint (default: "
                             "models/classical/a_hog-svm_p1_seed0.joblib)")
    parser.add_argument("--min-score", type=float, default=0.0,
                        help="keep detections with score >= this (0 = keep all)")
    parser.add_argument("--out", type=Path, required=True,
                        help="output structured JSON path")
    parser.add_argument("--allow-download", action="store_true",
                        help="ALLOW downloading the Track D backbone (default: no download)")
    args = parser.parse_args()

    # 1. Gather detection records (never test).
    if args.run_detector:
        det_out = args.detector_out or (
            REPO_ROOT / "results/predictions/e2e" / f"det_frozen-{args.split}.json"
        )
        detections = _run_detector(args.split, _resolve(det_out))
    elif args.detections is not None:
        detections = _load_detections(_resolve(args.detections))
    else:
        parser.error("provide --detections <file> or --run-detector")

    # Apply min_score. Detections with score >= min_score are processed and emitted;
    # those below the threshold are excluded and counted in n_below_min_score as
    # an explicit, documented threshold filter (not a silent drop).
    kept = [d for d in detections if float(d.get("score", 0.0)) >= args.min_score]
    below = [d for d in detections if float(d.get("score", 0.0)) < args.min_score]

    # 2. Pages (validation only).
    pages = _load_pages(args.split)

    # 3. Classifier selection with explicit lazy/availability handling.
    classifier = None
    classifier_name = None
    classifier_loaded = False
    classification_enabled = args.classifier != "none"

    if classification_enabled:
        if args.classifier == "dino-ft":
            ok, detail = _check_trackd_available()
            if not ok:
                if not args.allow_download:
                    # BLOCKED: report and exit non-zero WITHOUT downloading.
                    return _write_blocked_or_error(
                        args,
                        status="blocked",
                        reason=(
                            "Track D backbone not cached locally and download not "
                            "authorized. Real Track D inference is BLOCKED / NOT VERIFIED. "
                            f"({detail}) No fallback classifier was used."
                        ),
                        n_detections=len(kept),
                    )
                # Explicit download authorization: load the adapter (downloads).
                from hieroglyph.classification.transformer.fine_tuned_adapter import (
                    FineTunedDinoAdapter,
                )

                adapter = FineTunedDinoAdapter()
                adapter.load()  # may download; only here, and only with --allow-download
                classifier, classifier_name, classifier_loaded = (
                    adapter,
                    "dino-ft",
                    True,
                )
            else:
                from hieroglyph.classification.transformer.fine_tuned_adapter import (
                    FineTunedDinoAdapter,
                )

                adapter = FineTunedDinoAdapter()
                adapter.load()  # backbone cached -> no download
                classifier, classifier_name, classifier_loaded = (
                    adapter,
                    "dino-ft",
                    True,
                )

        elif args.classifier == "hog-svm":
            # Track A classical HOG-SVM: local joblib model, no download.
            # A missing/incompatible checkpoint is a clear actionable error
            # (no silent fallback, no fabrication).
            from hieroglyph.classification.classical.classical_hog_adapter import (
                ClassicalHOGAdapter,
            )

            ckpt = args.hog_checkpoint or DEFAULT_HOG_SVM_CHECKPOINT
            adapter = ClassicalHOGAdapter(checkpoint=ckpt)
            try:
                adapter.load()  # lazy; raises FileNotFoundError/TypeError/ValueError
            except FileNotFoundError as exc:
                return _write_blocked_or_error(
                    args,
                    status="blocked",
                    reason=f"Track A HOG-SVM checkpoint not found: {exc} No fallback classifier was used.",
                    n_detections=len(kept),
                )
            except (TypeError, ValueError) as exc:
                return _write_blocked_or_error(
                    args,
                    status="error",
                    reason=f"Track A HOG-SVM checkpoint incompatible: {exc} No fallback classifier was used.",
                    n_detections=len(kept),
                )
            classifier, classifier_name, classifier_loaded = (
                adapter,
                "hog-svm",
                True,
            )

    # 4. Run the orchestrator (imports lazily; no download here).
    from hieroglyph.pipeline.e2e import run_pipeline

    # Only detections at/above min_score are classified/emitted as detections;
    # the rest are counted in metadata (n_below_min_score) as an explicit,
    # documented threshold filter -- not a silent discard.
    output = run_pipeline(
        pages,
        kept,
        classifier=classifier,
        classifier_name=classifier_name,
        classifier_loaded=classifier_loaded,
    )

    # 5. Structured output.
    out_path = _resolve(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "split": args.split,
        "detector": "frozen YOLO26s seed1 (imgsz 768, iou 0.5, max_det 3000)",
        "classifier": classifier_name,
        "classification_enabled": output.classification_enabled,
        "classifier_loaded": classifier_loaded,
        "min_score": args.min_score,
        "n_detections_total": len(detections),
        "n_below_min_score": len(below),
        "n_rows": len(output.rows),
        "n_classified": output.n_classified,
        "n_detection_only": output.n_detection_only,
        "n_with_errors": output.n_with_errors,
        "rejected_records": output.extra.get("rejected_records", []),
        "rows": [
            {
                "image_id": r.image_id,
                "detection_id": r.detection_id,
                "bbox_xywh": list(r.bbox_xywh),                 # ORIGINAL detector box
                "detection_confidence": r.detection_confidence,  # ORIGINAL detection conf
                "clipped_bbox_xywh": list(r.clipped_bbox_xywh)
                if r.clipped_bbox_xywh
                else None,                                     # extraction clip (if any)
                "crop_status": r.crop_status,
                "crop_reason": r.crop_reason,
                "predicted_label": r.predicted_label,            # None if not classified
                "classifier_score": r.classifier_score,          # separate from detection conf
                "classifier_name": r.classifier_name,
                "status": r.status,
                "reason": r.reason,
            }
            for r in output.rows
        ],
        "notes": {
            "track_a_always_predicts": args.classifier == "hog-svm",
            "track_a_score_is_calibrated": args.classifier == "hog-svm",
            "track_a_score_is_calibrated_reject": False,
            "track_d_always_predicts": args.classifier == "dino-ft",
            "track_d_score_is_calibrated_reject": False,
            "limitation": (
                "Track A HOG-SVM always returns one of its own classes (no reject/"
                "unknown outcome); its temperature-scaled probability is a calibrated "
                "class probability but not an 'is this a sign' rejection threshold. "
                "Track D fine-tuned DINOv2 always returns one of its 751 classes; "
                "its max softmax is not a calibrated reject score."
                if classification_enabled
                else "Detection-only: no classifier was used; labels/scores absent."
            ),
        },
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"wrote {out_path}: rows={len(output.rows)} classified={output.n_classified} "
        f"detection_only={output.n_detection_only} errors={output.n_with_errors}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())