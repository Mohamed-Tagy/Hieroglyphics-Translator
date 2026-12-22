"""Run real validation-image smoke calls and compare with the existing adapters."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from fastapi.testclient import TestClient

from app.main import app
from app.services import decode_image
from hieroglyph.pipeline.e2e import run_pipeline
from hieroglyph.utils.paths import processed_dir

DEST = Path(__file__).resolve().parent / "handoff/sample_responses"
CROP = processed_dir() / "crops/unas/unas_070000.png"
PAGE = processed_dir() / "pages/unas/unas_07.jpg"


def run(export: bool):
    start = perf_counter()
    with TestClient(app) as client:
        print(f"Startup: {perf_counter() - start:.3f} s", flush=True)

        def check(name, response, expected=200):
            assert response.status_code == expected, (name, response.status_code, response.text)
            assert response.headers["content-type"].startswith("application/json")
            body = response.json()
            print(
                name,
                response.status_code,
                body.get("latency_ms"),
                body.get("predicted_label"),
                body.get("total_classified"),
                flush=True,
            )
            if export:
                DEST.mkdir(exist_ok=True)
                (DEST / f"{name}.json").write_text(json.dumps(body, indent=2), encoding="utf-8")
            return body

        registry = app.state.registry
        health = check(
            "health", client.get("/health"), 200 if registry.health().crop_ready else 503
        )
        models = check("models", client.get("/models"))
        for classifier in models["classifiers"]:
            name = classifier["id"]
            if not classifier["available"]:
                check(
                    f"unavailable_{name}",
                    client.post(
                        "/predict/crop",
                        data={"classifier": name},
                        files={"image": ("crop.png", CROP.read_bytes())},
                    ),
                    503,
                )
                continue
            adapter = registry.require(name)
            data = CROP.read_bytes()
            result = check(
                f"{name}_crop",
                client.post(
                    "/predict/crop", data={"classifier": name}, files={"image": ("crop.png", data)}
                ),
            )
            label, score = adapter.predict([decode_image(data)])[0]
            assert result["predicted_label"] == label
            assert abs(result["classifier_score"] - score) <= 1e-5
            for detector in models["detectors"]:
                det = detector["id"]
                if not detector["available"]:
                    check(
                        f"unavailable_{det}",
                        client.post(
                            "/predict/page",
                            data={"classifier": name, "detector": det},
                            files={"image": ("page.jpg", PAGE.read_bytes())},
                        ),
                        503,
                    )
                    continue
                data = PAGE.read_bytes()
                result = check(
                    f"{det}_{name}_page",
                    client.post(
                        "/predict/page",
                        data={"classifier": name, "detector": det},
                        files={"image": ("page.jpg", data)},
                    ),
                )
                image = decode_image(data)
                records = [
                    r
                    for r in registry.require(det)(image)
                    if r["score"] >= result["conf_threshold"]
                ]
                direct = run_pipeline(
                    {1: image},
                    records,
                    classifier=adapter,
                    classifier_name=name,
                    classifier_loaded=True,
                )
                assert len(direct.rows) == result["total_detections"]
                for row, returned in zip(direct.rows, result["detections"]):
                    assert row.predicted_label == returned["predicted_label"]
                    assert list(row.bbox_xywh) == returned["bbox_xywh"]
                    assert row.detection_confidence == returned["detection_confidence"]
                    assert abs(row.classifier_score - returned["classifier_score"]) <= 1e-5
                print(f"Direct pipeline comparison passed: {det}/{name}", flush=True)
        check("glossary", client.get("/glossary/G17"), 200 if registry.glossary else 503)
        check("unknown_code", client.get("/glossary/not-a-code"), 404)
        check("invalid_request", client.post("/predict/crop"), 422)
        check(
            "invalid_image",
            client.post(
                "/predict/crop",
                data={"classifier": "hog-svm"},
                files={"image": ("invalid.png", b"invalid")},
            ),
            400,
        )
        if export:
            (DEST.parent / "openapi.json").write_text(
                json.dumps(app.openapi(), indent=2), encoding="utf-8"
            )
        assert health["crop_ready"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", action="store_true")
    run(parser.parse_args().export)
