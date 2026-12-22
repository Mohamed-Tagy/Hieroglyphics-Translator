# Architecture decisions | Option A

These are implementation decisions for the local demo. [API_CONTRACT.md](handoff/API_CONTRACT.md) defines the wire format. [AGENT_PLAN.md](AGENT_PLAN.md) defines the checks.

## Request lifecycle

```mermaid
flowchart LR
  Phone[Flutter] -->|multipart| API[FastAPI on port 8000]
  API --> Decode[Decode and orient RGB]
  Decode -->|page| Detect[Contour or YOLO]
  Detect -->|COCO xywh| E2E[Shared run_pipeline]
  Decode -->|crop| Classify[Selected adapter]
  E2E --> Classify
  Classify --> Result[Rows or crop result]
  Glossary[Optional local glossary] --> Result
  Result -->|JSON| Phone
```

## Module boundaries

| Proposed path under backend/ | Responsibility |
|---|---|
| app/main.py | App factory, lifespan, exception handlers, routers |
| app/config.py | Repository-relative paths, environment overrides, limits and CPU default |
| app/api/ | Parse multipart fields, dependency injection, HTTP mapping |
| app/schemas/ | Pydantic request enums, responses, nullable fields and errors |
| app/core/registry.py | Load trusted artifacts once and record per-component readiness |
| app/services/ | Image validation, detectors, pipeline invocation and glossary lookup |
| tests/ | Contract tests with fakes, real-adapter smoke tests and LAN checklist |

Keep small modules. Routes call services. Services consume the registry and public project functions. Never import CLI entry points for side effects. Keep the registry injectable so tests run without model downloads.

## Decisions and consequences

| ID | Decision and rationale | Check |
|---|---|---|
| 01 | Monorepo with backend-only changes. A single source of ML behavior prevents preprocessing drift. | T1, T5 |
| 02 | One FastAPI app, one Uvicorn worker, one container. The laptop holds one copy of each loaded model. | T2, T9 |
| 03 | Load each adapter independently during lifespan, with lazy optional imports. Record a safe reason for failure. Never substitute a different model. | T2, T3 |
| 04 | CPU first. Run blocking inference off the async event loop. Limit to one active prediction across both endpoints and return 429 when busy. Keep health responsive. | T8 |
| 05 | Accept JPEG and PNG only, limit encoded file size to 10 MiB and decoded area to 16 million pixels. Check dimensions before full decode. Bound multipart input including chunked requests and close temporary uploads. No retained images, raw bytes or filenames in logs. | T4 |
| 06 | Apply EXIF transpose once, composite transparency over white, convert to RGB. Preserve oriented dimensions. Return original and clipped boxes separately. Flutter paints on the matching image. | T6 |
| 07 | Use native scores separately. Neither is a translation confidence or an unknown-class detector. Avoid comparing raw scores across models. | T5, T6 |
| 08 | Use a read-only Unicode lookup. Missing metadata stays visible. No generated text, scraped descriptions or online translation. | T7 |
| 09 | JSON with typed schemas and explicit unavailable states lets Flutter develop against fixtures. Export real OpenAPI only from the running implementation. | T3, T10 |
| 10 | Read-only model and HF cache mounts, CPU dependencies, offline runtime. Prepare assets before starting the demo. | T9 |
| 11 | Trusted private LAN only. No public hosting or router forwarding. Native Flutter needs no browser CORS. Support an explicit origin allowlist if a web client is used. | T10 |
| 12 | Stateless processing. Comparison uses two sequential crop calls on the same bytes. No session storage, extra endpoint or database. | T8, T10 |

## Inference invariants

1. Resolve paths from the repository root. Use existing hieroglyph.utils.paths helpers for shared data. Validate trusted files before loading. For HOG check 751 P1 classes and seed 0. For DINO use the adapter's exact mapping validation. Never accept model uploads.
2. Load contour settings with ContourDetectorConfig.from_dict on the detector section of the loaded YAML. Call detect_signs_on_image on a uint8 grayscale array. Keep COCO pixel xywh. Default display threshold 0.70 follows the existing contour + frozen linear pipeline config. This is a demo starting point, unvalidated for the new combinations.
3. For YOLO only use the verified frozen seed 1 detector with plain inference, imgsz 768, IoU 0.5, max_det 3000 and operating threshold 0.25. Use native PIL input, disable saving, convert returned xyxy to top-left xywh in original image pixels. The export threshold 0.001 is not the operating default. Apply the requested display threshold consistently before cropping. Respect each detector's configured minimum.
4. For each accepted box construct a record with image_id 1, category_id 1, bbox and score. Invoke run_pipeline({1: rgb_image}, records, classifier=adapter, classifier_name=selected_id, classifier_loaded=True) only with a loaded adapter. Preserve row order, failures and aggregate rejected-record count. Never silently truncate a page. A valid empty page response is distinct from a failed detector.
5. For one crop call adapter.predict([rgb_image]) directly. Both inspected adapters expose label and score. Do not reach into private model fields. Ship top-1 first. Expose optional ranked labels only where a supported public API produces them exactly.
6. For glossary lookup read canonical CSV columns in GUIDELINES section 5. If the source exists but the shared CSV does not, a backend-local build tool may produce an ignored runtime CSV from verified Unikemet 16.0.0 using kEH_JSesh and the documented fields. Keep all 817 rows. Never modify shared data or guess ambiguous matches. Report coverage. If unavailable, keep prediction endpoints usable.

## Runtime configuration

Proposed environment keys are PORT (8000), DEVICE (cpu), HOG_CHECKPOINT, DINO_CHECKPOINT, DINO_MAPPING, YOLO_CHECKPOINT, HF_HOME, GLOSSARY_CSV and optional CORS_ORIGINS. Use backend/.env.example with placeholders. Do not read Silo secrets. Check port conflicts with a running Silo stack. Changing the host port requires updating Flutter BASE_URL.

Build from backend/ as the Docker context. Mount only required repository directories at /workspace/src, /workspace/configs, /workspace/data/splits and /workspace/models read-only. Mount the prepared cache and optional runtime assets separately. Place app code at /workspace/backend, set PYTHONPATH=/workspace/src and run from /workspace/backend. This preserves the existing paths helper's root discovery and keeps raw data out of the image. Use writable temporary paths for third-party runtime settings. Mount the complete Hugging Face cache including blobs, not just snapshot symlinks. Set HF_HUB_OFFLINE=1 before importing Transformers. A disconnected restart is the offline acceptance test.
