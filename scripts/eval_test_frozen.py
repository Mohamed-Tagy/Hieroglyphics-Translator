"""Phase 5A — Frozen test evaluator (ONE-TIME, authorized test execution only).

Runs the approved frozen Track E detector (plain inference, imgsz 768, conf 0.001,
iou 0.5, max_det 3000) on the TEST split for seeds 0/1/2 in a single invocation,
then evaluates each with the same Phase 4 COCO evaluator.

AUTHORIZATION (must ALL pass BEFORE any test manifest/image is touched):
  1. --allow-test present AND --frozen-sha == approved SHA.
  2. configs/detection/frozen_detection.yaml recomputed SHA == approved SHA.
  3. All checkpoint files exist and SHA-256 == hashes recorded in the frozen YAML.
  4. Required frozen settings present and valid (seed1 primary, imgsz 768, plain,
     iou 0.5, max_det 3000, export conf 0.001, operating threshold 0.25, maxDets).
  5. Output directory does not already exist.

Only after all of the above does the script open pages_test.json or any test image.

Predictions are NEVER filtered/repaired. If the evaluator rejects an invalid
prediction, that seed's evaluation is marked FAILED and reported (partial outputs
preserved); the script does not silently modify predictions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
APPROVED_SHA = "4be1e9cc174f600a492ac80c7852f3ab217092d28e1fef70e4e0768eda22d011"
FROZEN_YAML = REPO_ROOT / "configs/detection/frozen_detection.yaml"
TEST_MANIFEST = REPO_ROOT / "data/splits/pages_test.json"
TRAIN_MANIFEST = REPO_ROOT / "data/splits/pages_train.json"
PAGES_CSV = REPO_ROOT / "data/splits/pages.csv"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fail(msg: str) -> "NoReturn":
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(2)


def load_and_validate_frozen(approved_sha: str) -> dict:
    """All frozen-config/hash checks. No test access here."""
    if not FROZEN_YAML.is_file():
        fail(f"frozen YAML not found: {FROZEN_YAML}")
    actual = sha256_file(FROZEN_YAML)
    if actual != approved_sha:
        fail(f"frozen YAML SHA mismatch: actual={actual} approved={approved_sha}")

    import yaml

    cfg = yaml.safe_load(FROZEN_YAML.read_text(encoding="utf-8"))

    # Required checkpoints: seed0/1/2 each with path + sha256
    ckpts = cfg.get("checkpoints") or {}
    for s in ("seed0", "seed1", "seed2"):
        if s not in ckpts or "path" not in ckpts[s] or "sha256" not in ckpts[s]:
            fail(f"frozen YAML missing checkpoint entry: {s}")
        p = REPO_ROOT / ckpts[s]["path"]
        if not p.is_file():
            fail(f"checkpoint missing: {p}")
        got = sha256_file(p)
        if got != ckpts[s]["sha256"]:
            fail(f"checkpoint SHA mismatch for {s}: actual={got} recorded={ckpts[s]['sha256']}")

    # Pretrained init must exist (recorded in YAML) — verify presence + record hash
    pre = cfg.get("pretrained_initialization") or {}
    if not pre.get("path"):
        fail("frozen YAML missing pretrained_initialization.path")
    pre_p = REPO_ROOT / pre["path"]
    if not pre_p.is_file():
        fail(f"pretrained init missing: {pre_p}")

    # Required frozen settings
    sc = cfg.get("selected_configuration") or {}
    ev = (cfg.get("reproducibility") or {}).get("evaluator") or {}
    required = {
        "primary_seed": 1,
        "training_imgsz": 640,
        "selected_inference_imgsz": 768,
        "inference_method": "plain",
        "iou": 0.5,
        "max_det": 3000,
        "map_export_conf": 0.001,
        "operating_conf_threshold": 0.25,
    }
    for k, exp in required.items():
        if k not in sc:
            fail(f"frozen YAML missing selected_configuration.{k}")
        if sc[k] != exp:
            fail(f"frozen YAML {k}={sc[k]!r} != required {exp!r}")
    if ev.get("maxDets") != [100, 1000, 3000]:
        fail(f"frozen YAML evaluator.maxDets != [100,1000,3000]: {ev.get('maxDets')}")
    if ev.get("iou") != 0.5:
        fail(f"frozen YAML evaluator.iou != 0.5: {ev.get('iou')}")
    if float(ev.get("conf_map_export", -1)) != 0.001:
        fail(f"frozen YAML evaluator.conf_map_export != 0.001: {ev.get('conf_map_export')}")

    # Method must be plain (no SAHI)
    if sc.get("inference_method") != "plain":
        fail(f"frozen YAML inference_method != plain: {sc.get('inference_method')}")
    if sc.get("sahi") is not None:
        fail("frozen YAML selects SAHI (sahi not null); this evaluator is plain-only")

    return {
        "yaml_sha256": actual,
        "checkpoints": ckpts,
        "pretrained": pre,
        "selected": sc,
        "evaluator": ev,
    }


def versions() -> dict:
    import ultralytics, torch, sys, sahi

    return {
        "ultralytics": ultralytics.__version__,
        "torch": torch.__version__,
        "python": sys.version.split()[0],
        "sahi": sahi.__version__,
    }


def git_info() -> dict:
    import subprocess

    commit = subprocess.run(
        ["git", "log", "--oneline", "-1"], cwd=REPO_ROOT, capture_output=True, text=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True, text=True
    ).stdout.strip()
    return {
        "commit": commit.split()[0] if commit else "NOT RECORDED",
        "dirty": bool(dirty),
    }


def operating_at_fixed(gt_data: dict, preds: list, thr: float) -> dict:
    """P/R/F1 at the fixed operating threshold, reusing coco_eval.evaluate_operating_points."""
    from hieroglyph.detection.coco_eval import evaluate_operating_points

    rows, _best = evaluate_operating_points(gt_data, preds, thresholds=[thr])
    return rows[0] if rows else {"threshold": thr, "precision": 0.0, "recall": 0.0, "f1": 0.0}


def build_summary(per_seed: list[dict], primary_seed: int) -> dict:
    def agg(keyfn):
        vals = [keyfn(r) for r in per_seed if r.get("status") == "ok" and keyfn(r) is not None]
        if len(vals) < 2:
            return {"mean": statistics.mean(vals) if vals else None, "sd": None, "n": len(vals)}
        return {
            "mean": round(statistics.mean(vals), 6),
            "sd": round(statistics.stdev(vals), 6),  # ddof=1
            "n": len(vals),
        }

    summary = {}
    metric_map = {
        "AP": lambda r: r["coco_metrics"]["AP"],
        "AP50": lambda r: r["coco_metrics"]["AP50"],
        "AP75": lambda r: r["coco_metrics"]["AP75"],
        "AR_100": lambda r: r["coco_metrics"]["AR_100"],
        "AR_1000": lambda r: r["coco_metrics"]["AR_1000"],
        "AR_3000": lambda r: r["coco_metrics"]["AR_3000"],
        "macro_per_page_ap50": lambda r: r["macro_per_page_ap50"],
        "woL3_50_AP50": lambda r: r["without_largest_pages"].get("AP50"),
        "total_predictions": lambda r: r["total_predictions"],
        "pages_at_max_dets_cap": lambda r: r["pages_at_max_dets_cap"],
        "op_precision_0.25": lambda r: r["op_0.25"]["precision"],
        "op_recall_0.25": lambda r: r["op_0.25"]["recall"],
        "op_f1_0.25": lambda r: r["op_0.25"]["f1"],
        "meh_ap50": lambda r: r["by_source"].get("meh", {}).get("AP50"),
        "unas_ap50": lambda r: r["by_source"].get("unas", {}).get("AP50"),
        "small_ap50": lambda r: r["size_terciles"].get("small", {}).get("AP50"),
        "medium_ap50": lambda r: r["size_terciles"].get("medium", {}).get("AP50"),
        "large_ap50": lambda r: r["size_terciles"].get("large", {}).get("AP50"),
    }
    for name, fn in metric_map.items():
        summary[name] = agg(fn)

    summary["_primary_seed"] = primary_seed
    summary["_n_seeds_ok"] = sum(1 for r in per_seed if r.get("status") == "ok")
    summary["_n_seeds_total"] = len(per_seed)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--allow-test", action="store_true", help="Required to permit test-split execution")
    ap.add_argument("--frozen-sha", required=True, help="Approved frozen YAML SHA-256 (must match exactly)")
    ap.add_argument("--output-dir", required=True, type=Path, help="New output directory (must not exist)")
    args = ap.parse_args(argv)

    # ---- AUTHORIZATION: all checks BEFORE any test access ----
    if not args.allow_test:
        fail("--allow-test is required to run the frozen test evaluation")
    if args.frozen_sha != APPROVED_SHA:
        fail(f"--frozen-sha {args.frozen_sha!r} != approved {APPROVED_SHA}")
    if args.output_dir.exists():
        fail(f"output directory already exists (refusing to overwrite): {args.output_dir}")

    frozen = load_and_validate_frozen(args.frozen_sha)

    # Only now is it safe to reference the test manifest.
    if not TEST_MANIFEST.is_file():
        fail(f"test manifest not found after authorization: {TEST_MANIFEST}")

    sc = frozen["selected"]
    imgsz = int(sc["selected_inference_imgsz"])
    conf = float(sc["map_export_conf"])          # 0.001 export
    op_thr = float(sc["operating_conf_threshold"])  # 0.25 operating
    iou = float(sc["iou"])
    max_det = int(sc["max_det"])
    primary_seed = int(sc["primary_seed"])

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)  # must be new (re-checked)
    (out / "predictions").mkdir()
    (out / "metrics").mkdir()

    # Record authorization/config context
    auth = {
        "approved_sha": APPROVED_SHA,
        "frozen_yaml_sha256": frozen["yaml_sha256"],
        "authorized_at_utc": datetime.now(timezone.utc).isoformat(),
        "frozen_selected": sc,
        "frozen_evaluator": frozen["evaluator"],
        "checkpoint_hashes": {k: v["sha256"] for k, v in frozen["checkpoints"].items()},
        "pretrained": frozen["pretrained"],
        "pretrained_sha256": sha256_file(REPO_ROOT / frozen["pretrained"]["path"]),
        "versions": versions(),
        "git": git_info(),
        "command": " ".join([sys.executable, *sys.argv]),
    }
    (out / "authorization.json").write_text(json.dumps(auth, indent=2), encoding="utf-8")

    gt_data = json.loads(TEST_MANIFEST.read_text(encoding="utf-8"))

    per_seed: list[dict] = []
    for s in (0, 1, 2):
        key = f"seed{s}"
        ck = frozen["checkpoints"][f"seed{s}"]
        weights = REPO_ROOT / ck["path"]
        pred_path = out / "predictions" / f"test_seed{s}_predictions.json"
        metrics_path = out / "metrics" / f"test_seed{s}_metrics.json"
        entry = {"seed": s, "weights_path": str(weights), "status": "ok"}

        try:
            from hieroglyph.detection.yolo_runner import predict_unsliced_coco
            from hieroglyph.detection.coco_eval import evaluate_coco_predictions

            preds = predict_unsliced_coco(
                weights_path=weights,
                split="test",
                conf=conf,
                imgsz=imgsz,
                max_det=max_det,
                iou=iou,
                output_path=pred_path,
                allow_test=True,
                model_name=f"yolo26s_a2_i640_nbs4_seed{s}",
                seed=s,
            )
            entry["num_predictions"] = len(preds)
            entry["predictions_sha256"] = sha256_file(pred_path)

            report = evaluate_coco_predictions(
                pred_path,
                split="test",
                allow_test=True,
                gt_path=TEST_MANIFEST,
                train_gt_path=TRAIN_MANIFEST,
                pages_csv_path=PAGES_CSV,
                output_path=metrics_path,
                include_breakdowns=True,
                exclude_image_ids=[3, 50],
            )
            entry["metrics_sha256"] = sha256_file(metrics_path)
            entry["coco_metrics"] = report["coco_metrics"]
            entry["macro_per_page_ap50"] = report["macro_per_page_ap50"]
            entry["without_largest_pages_AP50"] = report["without_largest_pages"].get("AP50")
            entry["total_predictions"] = report["total_predictions"]
            entry["pages_at_max_dets_cap"] = report["pages_at_max_dets_cap"]
            entry["by_source"] = report["by_source"]
            entry["size_terciles"] = report["size_terciles"]
            entry["f1_optimal_operating_point"] = report["f1_optimal_operating_point"]
            entry["op_0.25"] = operating_at_fixed(gt_data, preds, op_thr)
        except Exception as e:  # noqa: BLE001 - report, never silently repair
            entry["status"] = "failed"
            entry["error"] = f"{type(e).__name__}: {e}"
        per_seed.append(entry)
        print(f"[seed {s}] status={entry['status']}" + (
            f" preds={entry.get('num_predictions')}" if entry["status"] == "ok" else f" error={entry.get('error')}"
        ), flush=True)

    summary = build_summary(per_seed, primary_seed)
    summary["primary_seed"] = primary_seed
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out / "per_seed.json").write_text(json.dumps(per_seed, indent=2, default=str), encoding="utf-8")

    # Execution log
    log = (
        f"Phase 5 frozen test evaluation\n"
        f"authorized_at_utc: {auth['authorized_at_utc']}\n"
        f"approved_sha: {APPROVED_SHA}\n"
        f"frozen_yaml_sha256: {frozen['yaml_sha256']}\n"
        f"command: {auth['command']}\n"
        f"settings: plain imgsz={imgsz} conf_export={conf} op_thr={op_thr} iou={iou} max_det={max_det}\n"
        f"seeds: 0,1,2 (primary={primary_seed})\n"
        + "".join(
            f"seed{r['seed']}: status={r['status']} preds={r.get('num_predictions')}\n" for r in per_seed
        )
    )
    (out / "run.log").write_text(log, encoding="utf-8")

    # Console summary
    print("\n=== per-seed results ===")
    for r in per_seed:
        if r["status"] == "ok":
            m = r["coco_metrics"]
            print(
                f"seed{r['seed']}: AP={m['AP']:.4f} AP50={m['AP50']:.4f} AP75={m['AP75']:.4f} "
                f"AR3000={m['AR_3000']:.4f} macro={r['macro_per_page_ap50']:.4f} "
                f"woL={r['without_largest_pages_AP50']:.4f} preds={r['total_predictions']} "
                f"cap={r['pages_at_max_dets_cap']} "
                f"op0.25 P={r['op_0.25']['precision']:.4f} R={r['op_0.25']['recall']:.4f} F1={r['op_0.25']['f1']:.4f}"
            )
        else:
            print(f"seed{r['seed']}: FAILED - {r.get('error')}")
    print(f"\nwrote outputs to: {out}")
    return 0 if all(r["status"] == "ok" for r in per_seed) else 3


if __name__ == "__main__":
    raise SystemExit(main())