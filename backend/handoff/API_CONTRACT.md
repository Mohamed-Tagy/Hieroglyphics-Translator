# Flutter HTTP contract v1

Design agreed for implementation. Examples in [mock_responses.json](mock_responses.json) are synthetic UI fixtures only. Compare this document with exported openapi.json and sanitized sample_responses/ after Windows verification. Do not invent measured responses.

## Transport

One configurable BASE_URL, e.g. http://192.168.1.10:8000 on a trusted private LAN. No route prefix, auth, cookies or persistence. GET returns JSON. POST uses multipart/form-data with the binary file field image and plain text form fields. Let the HTTP library set the multipart boundary. Accept JPEG and PNG up to 10 MiB and 16,000,000 decoded pixels. Convert HEIC to oriented JPEG on the phone before upload. UTF-8 JSON. Milliseconds are server processing time including preprocessing and model calls, excluding network transfer and startup.

| Method | Path | Inputs | Success |
|---|---|---|---|
| GET | /health | none | 200 if any classifier ready, otherwise 503 with health body |
| GET | /models | none | 200 even when components unavailable |
| POST | /predict/page | image, detector, classifier, optional conf_threshold | 200 PageResult |
| POST | /predict/crop | image, classifier | 200 CropResult |
| GET | /glossary/{code} | canonical case-sensitive Gardiner code | 200 GlossaryEntry, 404 unknown code, 503 unavailable source |

## Types

All fields required unless explicitly optional. A question mark permits JSON null. Numeric scores are finite in [0,1]. Latencies are nonnegative. Do not round before rendering.

- Classifier ID is hog-svm or dino-ft. Detector ID is contour or yolo. Send explicit IDs. An unknown ID returns 422. A recognized unavailable ID returns 503.
- Health has status (ready, degraded or unavailable), crop_ready and page_ready booleans. Ready means both classifiers and both detectors are loaded. Degraded means a classifier works but some model is absent. Unavailable means zero usable classifiers. Page readiness requires at least one classifier and one detector. Glossary availability is independent.
- Models has classifiers and detectors arrays plus glossary_available boolean. Always include all four options. Each entry has id, available boolean, reason string?, device string?, top5_available boolean and default_threshold number?. Only detectors have a non-null threshold. No local paths in reason.
- ImageSize has width and height positive integers after EXIF orientation. Box is exactly four numbers [left, top, width, height] in oriented image pixels. Origin is the top-left. No normalized or center coordinates.
- GlossaryEntry has label, codepoint, description, function, sound and source strings. Preserve missing fields as empty strings. When the whole glossary is unavailable use null on predictions. Flutter displays "No description available" for either case. Use sourced text verbatim.
- Both prediction responses carry image_size, classifier, latency_ms and disclaimer string. Suggested disclaimer is "Gardiner sign identification only. No sentence translation."
- CropResult also has predicted_label string, classifier_score number, glossary GlossaryEntry? and top5 string[]?. If available, include up to five distinct canonical codes with the predicted code first. Otherwise return null. No synthetic rankings.
- PageResult also has detector, conf_threshold (effective number), total_detections, total_classified, total_errors, rejected_count (all four counts are integers), and detections array. total_detections equals array length. total_errors includes rejected_count. With no boxes return 200 and an empty array. Requested threshold must be finite in [0.001,1]. Omit to use contour 0.70 or yolo 0.25. The threshold applies only to detection scores.
- Each Detection has id string (pipeline detection_id), bbox_xywh Box, clipped_bbox_xywh Box?, detection_confidence number, predicted_label string?, classifier_score number?, status string, reason string? and glossary GlossaryEntry?. Preserve pipeline statuses ok, invalid_box, missing_page, classifier_error and detection_only. Unclassified rows keep null label and score. Preserve original geometry. Clip for rendering only. Never expose internal paths or stack traces.

## Errors

Except health, use {"error":{"code":"model_unavailable","message":"Selected classifier is unavailable."}}. Normalize FastAPI validation errors to this shape. Clients should tolerate non-JSON transport failures too.

| HTTP | code | Client action |
|---|---|---|
| 400 | invalid_image | Pick another file |
| 404 | unknown_code | Show metadata unavailable |
| 413 | image_too_large | Request a smaller image |
| 415 | unsupported_format | Convert or choose JPEG/PNG |
| 422 | invalid_request | Check required fields, enum or threshold |
| 429 | busy | Wait and offer retry |
| 503 | model_unavailable or glossary_unavailable | Refresh capabilities, let the user choose |
| 500 | inference_failed | Report failure, keep selected image |

## Smoke requests from macOS

Use a real private address and local validation images. Run advertised options only for success checks. Also deliberately request a disabled option to verify 503.

```sh
BASE_URL=http://192.168.1.10:8000
curl "$BASE_URL/health"
curl "$BASE_URL/models"
curl -F image=@page.jpg -F detector=contour -F classifier=hog-svm "$BASE_URL/predict/page"
curl -F image=@page.jpg -F detector=yolo -F classifier=dino-ft "$BASE_URL/predict/page"
curl -F image=@crop.png -F classifier=hog-svm "$BASE_URL/predict/crop"
curl -F image=@crop.png -F classifier=dino-ft "$BASE_URL/predict/crop"
curl "$BASE_URL/glossary/G17"
```
