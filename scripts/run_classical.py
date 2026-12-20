"""Train, validate, sweep, or run locked inference for Track A classical classifiers."""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from hieroglyph.classification.classical import (
    ClassicalClassifier,
    HogFeatureConfig,
    HogSvmClassifier,
    MostFrequentClassifier,
    RandomClassifier,
    build_predictions_dataframe,
    extract_features_cached,
    feature_dimension,
    filter_split_rows,
    filter_training_rows,
    score_split_predictions,
    set_classical_seed,
    write_predictions_csv,
)
from hieroglyph.evaluation.scoring import load_crops, load_labels
from hieroglyph.utils import paths


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


def _resolve_crop_paths(df: pd.DataFrame) -> list[Path]:
    crops_root = paths.processed_dir() / "crops"
    out: list[Path] = []
    for rel in df["path"].tolist():
        p = crops_root / str(rel)
        if not p.is_file():
            raise FileNotFoundError(f"Missing crop image on disk: {p}")
        out.append(p)
    return out


def _subset_metric_map(scores_df: pd.DataFrame) -> dict[str, float]:
    """Flatten subset rows into ``{subset_metric: value}`` for ablation tables."""
    flat: dict[str, float] = {}
    for _, row in scores_df.iterrows():
        sub = str(row["subset"])
        for m in ("top1", "macro_f1", "balanced_accuracy"):
            val = row.get(m, float("nan"))
            flat[f"{sub}_{m}"] = float(val) if pd.notna(val) else float("nan")
    return flat


def _run_single_config(
    cfg_path: Path,
    *,
    split: str,
    allow_test: bool,
    save_checkpoint: bool,
    seeds_override: list[int] | None = None,
) -> pd.DataFrame:
    """Train on ``train`` and evaluate/predict on ``split`` for one config YAML."""
    if split == "test" and not allow_test:
        raise ValueError("Refusing to evaluate/predict on 'test' without --allow-test")

    cfg = _load_yaml(cfg_path)
    track = str(cfg.get("track", "a"))
    model_name = str(cfg["model"])
    protocol = str(cfg["protocol"])
    if seeds_override is not None:
        seeds = [int(s) for s in seeds_override]
    elif "seeds" in cfg:
        seeds = [int(s) for s in cfg["seeds"]]
    else:
        seeds = [int(cfg.get("seed", 0))]

    crops = load_crops()
    labels = load_labels()
    train_df = filter_training_rows(crops, protocol)
    val_df = filter_split_rows(crops, protocol, "val")
    eval_df = filter_split_rows(crops, protocol, split)

    # Verify crop files exist on disk
    train_paths = _resolve_crop_paths(train_df)
    val_paths = _resolve_crop_paths(val_df)
    eval_paths = val_paths if split == "val" else _resolve_crop_paths(eval_df)

    feat_cfg: HogFeatureConfig | None = None
    X_train = None
    X_val = None
    X_eval = None
    if model_name == "hog-svm":
        feat_cfg = HogFeatureConfig.from_dict(cfg.get("features", {}))
        n_jobs = int(cfg.get("n_jobs", -1))
        use_cache = bool(cfg.get("cache_features", True))
        X_train = extract_features_cached(
            list(train_df["crop_id"]),
            train_paths,
            feat_cfg,
            use_cache=use_cache,
            n_jobs=n_jobs,
        )
        X_val = extract_features_cached(
            list(val_df["crop_id"]),
            val_paths,
            feat_cfg,
            use_cache=use_cache,
            n_jobs=n_jobs,
        )
        X_eval = (
            X_val
            if split == "val"
            else extract_features_cached(
                list(eval_df["crop_id"]),
                eval_paths,
                feat_cfg,
                use_cache=use_cache,
                n_jobs=n_jobs,
            )
        )

    all_seed_scores: list[pd.DataFrame] = []
    models_dir = paths.REPO_ROOT / "models" / "classical"

    for seed in seeds:
        set_classical_seed(seed)
        t0 = time.perf_counter()
        clf: ClassicalClassifier

        if model_name == "most-frequent":
            mf = MostFrequentClassifier()
            mf.fit_from_crops(crops, protocol, valid_labels=labels)
            top5_preds = mf.predict_n(len(eval_df))
            clf = mf
        elif model_name == "random":
            pool = str(cfg.get("candidate_pool", "seen_train"))
            rc = RandomClassifier(seed=seed, candidate_pool=pool)
            rc.fit_from_crops(crops, protocol, all_labels=labels)
            top5_preds = rc.predict_n(len(eval_df), seed=seed)
            clf = rc
        elif model_name == "hog-svm":
            assert (
                feat_cfg is not None
                and X_train is not None
                and X_val is not None
                and X_eval is not None
            )
            svm_cfg = cfg.get("svm", {})
            svm = HogSvmClassifier(
                feat_cfg,
                C=float(svm_cfg.get("C", 3.0)),
                class_weight=str(svm_cfg.get("class_weight", "balanced_sqrt")),
                tol=float(svm_cfg.get("tol", 1e-3)),
                max_iter=int(svm_cfg.get("max_iter", 2000)),
                calibrate_temperature=bool(svm_cfg.get("calibrate_temperature", True)),
                seed=seed,
                n_jobs=int(cfg.get("n_jobs", -1)),
            )
            svm.fit_features(
                X_train,
                list(train_df["label"]),
                X_val=X_val,
                y_val=list(val_df["label"]),
                valid_labels=labels,
            )
            print(
                f"  [hog-svm {protocol} seed={seed}] classes={len(svm.classes_)}, "
                f"T={svm.temperature_:.4f}, n_unconverged={svm.n_unconverged_}",
                flush=True,
            )
            top5_preds = svm.predict_top5_features(X_eval)
            clf = svm
        else:
            raise ValueError(f"Unsupported Track A model '{model_name}'")

        elapsed = time.perf_counter() - t0
        pred_df = build_predictions_dataframe(list(eval_df["crop_id"]), top5_preds)

        if save_checkpoint:
            ckpt_path = models_dir / f"{track}_{model_name}_{protocol}_seed{seed}.joblib"
            clf.save(ckpt_path)

        if split == "test":
            out_csv = (
                paths.results_dir()
                / "predictions"
                / f"{track}_{model_name}_{protocol}_seed{seed}.csv"
            )
            write_predictions_csv(
                pred_df,
                out_csv,
                expected_ids=set(eval_df["crop_id"]),
                labels=labels,
                split="test",
                allow_test=allow_test,
            )
            print(f"Wrote contract-checked test prediction CSV: {out_csv} ({elapsed:.2f}s)")

        scores = score_split_predictions(
            crops,
            pred_df,
            protocol,
            split=split,
            labels=labels,
        )
        scores.insert(0, "seed", seed)
        scores.insert(0, "protocol", protocol)
        scores.insert(0, "model", model_name)
        scores["runtime_sec"] = round(elapsed, 3)
        all_seed_scores.append(scores)

    combined = pd.concat(all_seed_scores, ignore_index=True)
    main_rows = combined[combined["subset"] == "main"]
    print(f"\n=== {track}_{model_name} | protocol={protocol} | split={split} | seeds={seeds} ===")
    print(
        main_rows[
            [
                "model",
                "protocol",
                "seed",
                "n_signs",
                "n_classes",
                "top1",
                "macro_f1",
                "balanced_accuracy",
                "runtime_sec",
            ]
        ].to_string(index=False, float_format="%.4f")
    )
    if len(seeds) > 1:
        print(
            f"Mean ± std (main): "
            f"top1={main_rows['top1'].mean():.4f}±{main_rows['top1'].std():.4f}, "
            f"macro_f1={main_rows['macro_f1'].mean():.4f}±{main_rows['macro_f1'].std():.4f}, "
            f"bal_acc={main_rows['balanced_accuracy'].mean():.4f}±{main_rows['balanced_accuracy'].std():.4f}"
        )
    return combined


def _run_hog_svm_sweep(sweep_path: Path, out_csv: Path) -> pd.DataFrame:
    """Execute validation-only baselines + Stage 1 & Stage 2 HOG+SVM sweeps on P1 & P3 val."""
    raw = _load_yaml(sweep_path)
    crops = load_crops()
    labels = load_labels()
    n_jobs = int(raw.get("n_jobs", -1))
    use_cache = bool(raw.get("cache_features", True))

    rows: list[dict[str, Any]] = []

    def _record_row(
        *,
        stage: str,
        protocol: str,
        name: str,
        model: str,
        seed: int,
        feat_cfg: HogFeatureConfig | None,
        C: float | None,
        class_weight: str | None,
        temperature: float | None,
        scores_df: pd.DataFrame,
        feat_sec: float,
        fit_sec: float,
    ) -> dict[str, Any]:
        flat = _subset_metric_map(scores_df)
        main_row = scores_df[scores_df["subset"] == "main"].iloc[0]
        rec: dict[str, Any] = {
            "stage": stage,
            "protocol": protocol,
            "name": name,
            "model": model,
            "seed": seed,
            "img_size": feat_cfg.img_size if feat_cfg else None,
            "resize_mode": feat_cfg.resize_mode if feat_cfg else None,
            "orientations": feat_cfg.orientations if feat_cfg else None,
            "pixels_per_cell": feat_cfg.pixels_per_cell if feat_cfg else None,
            "use_projections": feat_cfg.use_projections if feat_cfg else None,
            "feature_dim": feature_dimension(feat_cfg) if feat_cfg else 0,
            "C": C,
            "class_weight": class_weight,
            "temperature": round(temperature, 4) if temperature is not None else None,
            "n_val_signs": int(main_row["n_signs"]),
            "n_val_classes": int(main_row["n_classes"]),
            "top1": round(float(main_row["top1"]), 6),
            "macro_f1": round(float(main_row["macro_f1"]), 6),
            "balanced_accuracy": round(float(main_row["balanced_accuracy"]), 6),
            "source_unas_macro_f1": round(flat.get("source_unas_macro_f1", float("nan")), 6),
            "source_mmm_macro_f1": round(flat.get("source_mmm_macro_f1", float("nan")), 6),
            "source_meh_macro_f1": round(flat.get("source_meh_macro_f1", float("nan")), 6),
            "train_1_macro_f1": round(flat.get("train_1_macro_f1", float("nan")), 6),
            "train_2-5_macro_f1": round(flat.get("train_2-5_macro_f1", float("nan")), 6),
            "train_6-20_macro_f1": round(flat.get("train_6-20_macro_f1", float("nan")), 6),
            "train_>20_macro_f1": round(flat.get("train_>20_macro_f1", float("nan")), 6),
            "feat_sec": round(feat_sec, 3),
            "fit_sec": round(fit_sec, 3),
        }
        rows.append(rec)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        return rec

    # 0. Floor baselines on P1 val and P3 val
    for protocol in ("p1", "p3"):
        val_df = filter_split_rows(crops, protocol, "val")
        _resolve_crop_paths(val_df)  # integrity check

        t0 = time.perf_counter()
        mf = MostFrequentClassifier().fit_from_crops(crops, protocol, valid_labels=labels)
        mf_preds = build_predictions_dataframe(list(val_df["crop_id"]), mf.predict_n(len(val_df)))
        mf_scores = score_split_predictions(crops, mf_preds, protocol, split="val", labels=labels)
        _record_row(
            stage="baseline",
            protocol=protocol,
            name="most_frequent_seed0",
            model="most-frequent",
            seed=0,
            feat_cfg=None,
            C=None,
            class_weight=None,
            temperature=None,
            scores_df=mf_scores,
            feat_sec=0.0,
            fit_sec=time.perf_counter() - t0,
        )

        for seed in (0, 1, 2):
            t0 = time.perf_counter()
            rc = RandomClassifier(seed=seed, candidate_pool="seen_train").fit_from_crops(
                crops, protocol, all_labels=labels
            )
            rc_preds = build_predictions_dataframe(
                list(val_df["crop_id"]), rc.predict_n(len(val_df), seed=seed)
            )
            rc_scores = score_split_predictions(
                crops, rc_preds, protocol, split="val", labels=labels
            )
            _record_row(
                stage="baseline",
                protocol=protocol,
                name=f"random_seen_seed{seed}",
                model="random",
                seed=seed,
                feat_cfg=None,
                C=None,
                class_weight=None,
                temperature=None,
                scores_df=rc_scores,
                feat_sec=0.0,
                fit_sec=time.perf_counter() - t0,
            )

    # Prepare train/val dataframes & paths for P1 and P3
    split_data: dict[str, tuple[pd.DataFrame, list[Path], pd.DataFrame, list[Path]]] = {}
    for protocol in ("p1", "p3"):
        tr_df = filter_training_rows(crops, protocol)
        va_df = filter_split_rows(crops, protocol, "val")
        split_data[protocol] = (
            tr_df,
            _resolve_crop_paths(tr_df),
            va_df,
            _resolve_crop_paths(va_df),
        )

    # Stage 1: Representation ablation on P1 val (and P3 val for key representations)
    s1_defaults = raw.get("stage1_svm", {"C": 0.3, "class_weight": "balanced_sqrt", "seed": 0})
    s1_C = float(s1_defaults.get("C", 0.3))
    s1_cw = str(s1_defaults.get("class_weight", "balanced_sqrt"))
    s1_seed = int(s1_defaults.get("seed", 0))
    s1_tol = float(s1_defaults.get("tol", 1e-3))
    s1_max_iter = int(s1_defaults.get("max_iter", 2000))

    s1_entries: list[dict[str, Any]] = list(raw.get("stage1_representations", []))
    best_p1_s1_key = (-1.0, -1.0, -1.0)
    best_p1_feat_cfg: HogFeatureConfig | None = None
    best_p1_feat_name = ""

    best_p3_s1_key = (-1.0, -1.0, -1.0)
    best_p3_feat_cfg: HogFeatureConfig | None = None
    best_p3_feat_name = ""

    s1_scores_cache: dict[tuple[str, str, float, str], tuple[pd.DataFrame, float]] = {}

    for protocol in ("p1", "p3"):
        tr_df, tr_paths, va_df, va_paths = split_data[protocol]
        for entry in s1_entries:
            rep_name = str(entry["name"])
            fcfg = HogFeatureConfig.from_dict(entry)

            t_feat = time.perf_counter()
            X_tr = extract_features_cached(
                list(tr_df["crop_id"]),
                tr_paths,
                fcfg,
                use_cache=use_cache,
                n_jobs=n_jobs,
            )
            X_va = extract_features_cached(
                list(va_df["crop_id"]),
                va_paths,
                fcfg,
                use_cache=use_cache,
                n_jobs=n_jobs,
            )
            feat_sec = time.perf_counter() - t_feat

            set_classical_seed(s1_seed)
            t_fit = time.perf_counter()
            svm = HogSvmClassifier(
                fcfg,
                C=s1_C,
                class_weight=s1_cw,
                tol=s1_tol,
                max_iter=s1_max_iter,
                calibrate_temperature=True,
                seed=s1_seed,
                n_jobs=n_jobs,
            )
            svm.fit_features(
                X_tr,
                list(tr_df["label"]),
                X_val=X_va,
                y_val=list(va_df["label"]),
                valid_labels=labels,
            )
            val_preds = build_predictions_dataframe(
                list(va_df["crop_id"]),
                svm.predict_top5_features(X_va),
            )
            fit_sec = time.perf_counter() - t_fit
            scores = score_split_predictions(crops, val_preds, protocol, split="val", labels=labels)
            s1_scores_cache[(protocol, rep_name, s1_C, s1_cw)] = (scores, svm.temperature_)
            rec = _record_row(
                stage="stage1_repr",
                protocol=protocol,
                name=rep_name,
                model="hog-svm",
                seed=s1_seed,
                feat_cfg=fcfg,
                C=s1_C,
                class_weight=s1_cw,
                temperature=svm.temperature_,
                scores_df=scores,
                feat_sec=feat_sec,
                fit_sec=fit_sec,
            )
            print(
                f"[Stage1 {protocol}] {rep_name:32s} dim={rec['feature_dim']:4d} | "
                f"macro_f1={rec['macro_f1']:.4f} bal_acc={rec['balanced_accuracy']:.4f} "
                f"top1={rec['top1']:.4f} (feat={feat_sec:.1f}s, fit={fit_sec:.1f}s)",
                flush=True,
            )

            key = (rec["macro_f1"], rec["balanced_accuracy"], rec["top1"])
            if protocol == "p1" and key > best_p1_s1_key:
                best_p1_s1_key = key
                best_p1_feat_cfg = fcfg
                best_p1_feat_name = rep_name
            if protocol == "p3" and key > best_p3_s1_key:
                best_p3_s1_key = key
                best_p3_feat_cfg = fcfg
                best_p3_feat_name = rep_name
            del svm, X_tr, X_va
            gc.collect()

    # Stage 2: Regularization C x class_weight grid on winning feature config for P1 and P3
    s2_cfg = raw.get("stage2_grid", {})
    c_values = [float(x) for x in s2_cfg.get("C", [0.05, 0.15, 0.3, 1.0])]
    cw_values = [str(x) for x in s2_cfg.get("class_weight", ["none", "balanced_sqrt", "balanced"])]
    s2_seed = int(s2_cfg.get("seed", 0))

    assert best_p1_feat_cfg is not None and best_p3_feat_cfg is not None
    winners_by_protocol = {
        "p1": (best_p1_feat_name, best_p1_feat_cfg),
        "p3": (best_p3_feat_name, best_p3_feat_cfg),
    }

    for protocol in ("p1", "p3"):
        rep_name, fcfg = winners_by_protocol[protocol]
        tr_df, tr_paths, va_df, va_paths = split_data[protocol]
        X_tr = extract_features_cached(
            list(tr_df["crop_id"]), tr_paths, fcfg, use_cache=use_cache, n_jobs=n_jobs
        )
        X_va = extract_features_cached(
            list(va_df["crop_id"]), va_paths, fcfg, use_cache=use_cache, n_jobs=n_jobs
        )
        print(
            f"\n=== Stage 2 Grid ({protocol} val) using winning Stage 1 features: {rep_name} ({fcfg.cache_tag()}) ==="
        )

        for c_val in c_values:
            for cw_mode in cw_values:
                grid_name = f"s2_{rep_name}_C{c_val}_cw-{cw_mode}"
                cached_hit = (
                    s1_scores_cache.get((protocol, rep_name, c_val, cw_mode))
                    if s2_seed == s1_seed
                    else None
                )
                if cached_hit is not None:
                    scores, temp_val = cached_hit
                    fit_sec = 0.0
                else:
                    set_classical_seed(s2_seed)
                    t_fit = time.perf_counter()
                    svm = HogSvmClassifier(
                        fcfg,
                        C=c_val,
                        class_weight=cw_mode,
                        tol=s1_tol,
                        max_iter=s1_max_iter,
                        calibrate_temperature=True,
                        seed=s2_seed,
                        n_jobs=n_jobs,
                    )
                    svm.fit_features(
                        X_tr,
                        list(tr_df["label"]),
                        X_val=X_va,
                        y_val=list(va_df["label"]),
                        valid_labels=labels,
                    )
                    val_preds = build_predictions_dataframe(
                        list(va_df["crop_id"]),
                        svm.predict_top5_features(X_va),
                    )
                    fit_sec = time.perf_counter() - t_fit
                    scores = score_split_predictions(
                        crops, val_preds, protocol, split="val", labels=labels
                    )
                    temp_val = svm.temperature_
                    del svm
                    gc.collect()

                rec = _record_row(
                    stage="stage2_svm_grid",
                    protocol=protocol,
                    name=grid_name,
                    model="hog-svm",
                    seed=s2_seed,
                    feat_cfg=fcfg,
                    C=c_val,
                    class_weight=cw_mode,
                    temperature=temp_val,
                    scores_df=scores,
                    feat_sec=0.0,
                    fit_sec=fit_sec,
                )
                print(
                    f"[Stage2 {protocol}] C={c_val:<5g} cw={cw_mode:13s} T={temp_val:5.2f} | "
                    f"macro_f1={rec['macro_f1']:.4f} bal_acc={rec['balanced_accuracy']:.4f} "
                    f"top1={rec['top1']:.4f} ({fit_sec:.1f}s)",
                    flush=True,
                )

        del X_tr, X_va
        gc.collect()

    ablation_df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    ablation_df.to_csv(out_csv, index=False)
    print(f"\nSaved complete HOG+SVM + baseline validation ablation table to: {out_csv}")
    return ablation_df


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for Track A classical classifiers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "config",
        nargs="?",
        type=Path,
        default=None,
        help="Path to classical classifier YAML config",
    )
    parser.add_argument(
        "--sweep",
        type=Path,
        default=None,
        help="Path to validation-only HOG+SVM sweep YAML config",
    )
    parser.add_argument(
        "--split",
        choices=("val", "test"),
        default="val",
        help="Evaluation split (default: val)",
    )
    parser.add_argument(
        "--allow-test",
        action="store_true",
        help="Required explicit flag to permit inference on the held-out test split",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Optional override list of integer random seeds",
    )
    parser.add_argument(
        "--no-save-checkpoint",
        action="store_true",
        help="Skip saving fitted classifier checkpoint under models/classical/",
    )
    parser.add_argument(
        "--ablation-out",
        type=Path,
        default=None,
        help="Optional output CSV path for --sweep validation ablation table",
    )
    args = parser.parse_args(argv)

    if args.sweep is not None:
        if args.split != "val":
            parser.error("--sweep is restricted strictly to --split val")
        out_csv = args.ablation_out or (
            paths.results_dir() / "metrics" / "a_hog_svm_val_ablation.csv"
        )
        _run_hog_svm_sweep(args.sweep, out_csv)
        return

    if args.config is None:
        parser.error("Provide either a config YAML path or --sweep <sweep_yaml>")

    if args.split == "test" and not args.allow_test:
        parser.error("--split test requires explicit --allow-test flag")

    try:
        _run_single_config(
            args.config,
            split=args.split,
            allow_test=args.allow_test,
            save_checkpoint=not args.no_save_checkpoint,
            seeds_override=args.seeds,
        )
    except FileExistsError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
