from concurrent.futures import ThreadPoolExecutor
import csv
import json
from io import BytesIO
from threading import Event

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import create_app
from app.config import Settings, MAX_BYTES, RUNTIME
from app.registry import LOADERS
from app.services import decode_image


def image_bytes(fmt="PNG", size=(40, 30), mode="RGB"):
    stream = BytesIO()
    Image.new(mode, size).save(stream, format=fmt)
    return stream.getvalue()


class Classifier:
    def predict(self, images):
        return [("G17", 0.8) for _ in images]


def records(image):
    return [
        {"image_id": 1, "bbox": [30, 20, 20, 20], "score": 0.7},
        {"image_id": 1, "bbox": [5, 5, 0, 4], "score": 0.9},
        {"image_id": 1, "bbox": [5, 5, 8, 4], "score": 0.6},
    ]


def missing(settings):
    raise FileNotFoundError("secret local path")


def make_loaders():
    return {
        "hog-svm": lambda s: Classifier(),
        "dino-ft": missing,
        "contour": lambda s: records,
        "yolo": missing,
    }


def make_settings():
    return Settings(glossary=RUNTIME / "nonexistent-test-glossary.csv")


def crop(client, data=None, classifier="hog-svm"):
    return client.post(
        "/predict/crop",
        data={"classifier": classifier},
        files={"image": ("image.png", data if data is not None else image_bytes())},
    )


def page(client, **fields):
    return client.post(
        "/predict/page",
        data={"classifier": "hog-svm", "detector": "contour", **fields},
        files={"image": ("image.png", image_bytes())},
    )


@pytest.mark.parametrize("ready", [set(LOADERS), {"hog-svm"}, {"contour"}, set()])
def test_readiness_and_once(ready):
    calls = []

    def loader(name):
        def load(settings):
            calls.append(name)
            if name not in ready:
                return missing(settings)
            return Classifier() if name in {"hog-svm", "dino-ft"} else records

        return load

    with TestClient(
        create_app(make_settings(), loaders={name: loader(name) for name in LOADERS})
    ) as client:
        for _ in range(2):
            health = client.get("/health")
            catalog = client.get("/models").json()
            assert len(catalog["classifiers"] + catalog["detectors"]) == 4
            assert health.json()["crop_ready"] == bool(ready & {"hog-svm", "dino-ft"})
            assert health.json()["page_ready"] == bool(
                ready & {"hog-svm", "dino-ft"} and ready & {"contour", "yolo"}
            )
            assert health.status_code == (200 if ready & {"hog-svm", "dino-ft"} else 503)
        assert calls == list(LOADERS)


@pytest.fixture
def client():
    with TestClient(create_app(make_settings(), loaders=make_loaders())) as client:
        yield client


def test_routes(client):
    assert crop(client).json()["predicted_label"] == "G17"
    assert crop(client, classifier="dino-ft").json()["error"]["code"] == "model_unavailable"
    assert crop(client, classifier="other").status_code == 422
    assert client.post("/predict/crop").status_code == 422
    assert client.get("/glossary/G17").status_code == 503
    assert client.get("/glossary/wrong").status_code == 404
    assert "secret local" not in client.get("/models").text
    for threshold in ["nan", "inf", "0", "1.1"]:
        assert page(client, conf_threshold=threshold).status_code == 422


def test_geometry_and_counts(client):
    result = page(client).json()
    assert result["total_detections"] == result["total_classified"] == 1
    assert result["total_errors"] == result["rejected_count"] == 1
    row = result["detections"][0]
    assert row["bbox_xywh"] == [30, 20, 20, 20]
    assert row["clipped_bbox_xywh"] == [30, 20, 10, 10]
    assert row["detection_confidence"] == 0.7 and row["classifier_score"] == 0.8
    assert page(client, conf_threshold="1").json()["detections"] == []


@pytest.mark.parametrize(
    "data,status",
    [
        (image_bytes("JPEG"), 200),
        (image_bytes(mode="RGBA"), 200),
        (image_bytes("GIF"), 415),
        (b"invalid", 400),
        (image_bytes(size=(4001, 4000), mode="1"), 413),
        (b"x" * (MAX_BYTES + 1), 413),
    ],
    ids=["jpeg", "transparent", "gif", "damaged", "pixels", "bytes"],
)
def test_images(client, data, status):
    assert crop(client, data).status_code == status


def test_orientation(client):
    output = BytesIO()
    image = Image.new("RGB", (40, 30))
    exif = image.getexif()
    exif[274] = 6
    image.save(output, format="JPEG", exif=exif)
    assert crop(client, output.getvalue()).json()["image_size"] == {"width": 30, "height": 40}


def test_white_transparency():
    assert decode_image(image_bytes(mode="RGBA")).getpixel((0, 0)) == (255, 255, 255)


def test_chunked_limit(client):
    def chunks():
        for _ in range(12):
            yield b"x" * (1024 * 1024)

    result = client.post(
        "/predict/crop",
        content=chunks(),
        headers={"content-type": "multipart/form-data; boundary=test"},
    )
    assert result.status_code == 413


def test_glossary(tmp_path):
    settings = make_settings()
    labels = json.loads(settings.labels.read_text())
    settings.glossary = tmp_path / "fixture.csv"
    with settings.glossary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["label", "codepoint", "description", "function", "sound", "source"]
        )
        writer.writeheader()
        for label in labels:
            writer.writerow(
                {
                    "label": label,
                    "codepoint": "",
                    "description": "",
                    "function": "",
                    "sound": "",
                    "source": "",
                }
            )
    with TestClient(create_app(settings, loaders=make_loaders())) as client:
        assert client.get("/models").json()["glossary_available"]
        assert client.get("/glossary/G17").json()["description"] == ""
        assert crop(client).json()["glossary"]["label"] == "G17"


def test_busy_and_release():
    entered, release = Event(), Event()

    class Slow:
        def predict(self, images):
            entered.set()
            release.wait(5)
            raise ValueError("internal secret")

    loaders = make_loaders()
    loaders["hog-svm"] = lambda s: Slow()
    with (
        TestClient(create_app(make_settings(), loaders=loaders)) as client,
        ThreadPoolExecutor() as pool,
    ):
        future = pool.submit(crop, client)
        try:
            assert entered.wait(5)
            assert client.get("/health").status_code == 200
            assert crop(client).status_code == 429
        finally:
            release.set()
        assert future.result().status_code == 500
        assert crop(client).status_code == 500
