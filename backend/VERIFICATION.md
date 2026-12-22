# Backend verification — 22 December 2026

## Scope and base

Implementation is on the requested `backend` branch, base `743eac784ea1b9fe5c23c81feef5f570a4751d3a`. `git merge-base --is-ancestor 743eac7 HEAD` passed. A remote reference check returned the same commit. The approved planning files were absent on this branch and recovered verbatim from commit `6d1267dd381c04ae4baf1b0cc938639340cb2a2a` on local `main` into `backend/`. This preserves the compatible ML base and the approved interface.

Only `backend/` deliverables were authored. No changes to research source, model adapters, existing tests, dataset split or evaluation files, no retraining, no model tuning, no Flutter implementation, no commit or push. Runtime assets, dependencies, logs and archives are ignored under `backend/.runtime/`. Validation input IDs are recorded below. Synthetic Flutter fixture JSON remains distinct from the live exported samples.

## Implementation

- `app/main.py` — app factory with injectable loaders, lifecycle initialization, multipart byte limit, typed routes, normalized errors, CORS allowlist and a single inference gate. CPU work runs on the thread pool so health remains responsive.
- `app/config.py`, `app/registry.py` — repository-relative settings and independent capability checks. HOG and contour load independently. DINO loads only the exact packaged checkpoint with its authoritative mapping and a locally prepared pinned backbone. YOLO verifies the frozen seed-1 hash before loading. Missing components remain listed and return HTTP 503 when selected.
- `app/services.py`, `app/schemas.py` — bounded JPEG/PNG decode, EXIF orientation, transparency compositing, separate model scores, shared `run_pipeline` invocation, threshold and original/clipped geometry preservation, explicit rejected counts and sourced glossary enrichment. The decoder uses Pillow's JPEG/PNG decoders directly because Ultralytics globally patches `Image.open` with an optional HEIF importer that failed on damaged bytes. Contour defaults to 0.70 and YOLO defaults to 0.25 per the approved plan. DINO uses batches of 16 to limit CPU inference memory. No demo threshold was tuned in this implementation.
- `prepare_assets.py`, `build_glossary.py` — trusted local DINO package extraction and checksum verification, offline backbone cache preparation, and an 817-row Unicode 16.0.0 glossary generator based on the shared label normalization helper.
- `tests/test_api.py`, `smoke.py` — injected contract checks and real validation-image calls with direct adapter/pipeline comparisons. `handoff/openapi.json` is exported from the actual app and `handoff/sample_responses/` contains real UTF-8-compatible JSON responses.
- `Dockerfile`, `docker-compose.yml`, `requirements.txt`, `.dockerignore`, `.env.example`, `README.md` — one CPU service, read-only asset mounts, offline HF cache, health probe and documented native Windows fallback.

## Local assets

| Component | Verified availability |
|---|---|
| HOG-SVM | `models/classical/a_hog-svm_p1_seed0.joblib` loaded successfully. Adapter metadata confirms P1, 751 classes, seed 0. |
| Contour detector | Existing contour YAML and detector function loaded, real page processed. |
| Fine-tuned DINOv2 | Trusted ZIP checkpoint extracted into ignored `.runtime/dino/`. Actual byte count 89,470,050 and SHA-256 `cef9f9be49ec42ba576145733af41ca46360600c5c46e3254fc2a65c0b792bd0` match `check.json`. Adapter loaded the exact class mapping and ran real CPU inference. Final `python backend/prepare_assets.py` verified the prepared checkpoint again. |
| HF backbone | Downloaded exact `facebook/dinov2-small` revision `ed25f3a31f01632728cabb09d1542f84ab7b0056` into `.runtime/hf`. Verified `config.json` (547 bytes), `model.safetensors` (88,249,960 bytes), `preprocessor_config.json` (436 bytes). Windows symlink creation initially failed with WinError 1314, so the verified cached config blob was copied into its pinned snapshot. Offline adapter load then succeeded. |
| Frozen YOLO | Absent. Required `models/yolo/yolo26s_a2_i640_nbs4_seed1/weights/best.pt`, SHA-256 `2f4c1a2ce78467922b8ed30f4668d2e1a7e390c1f8d20bd685028275cb588538`. No real YOLO request could be executed. No model substitution. |
| Glossary | Shared CSV and raw source were initially absent. Downloaded official [Unikemet 16.0.0](https://www.unicode.org/Public/16.0.0/ucd/Unikemet.txt) to the ignored runtime. Local CSV contains 817 unique canonical rows, 757 Unicode matches, 730 descriptions and zero ambiguous codes. Independently compared all description, function and sound fields against the exact source. |

## Native Windows environment and commands

Python 3.11.15 (Anaconda Silo interpreter), FastAPI 0.111.0, Starlette 0.37.2, Pydantic 2.13.5, Uvicorn 0.52.4, python-multipart 0.0.32, NumPy 1.26.4, Pillow 10.4.0, scikit-learn 1.8.0, scikit-image 0.24.0, OpenCV 4.11.0.86, torch 2.16.0, torchvision 0.29.0, Transformers 5.27.1, Hugging Face Hub 2.8.0, tokenizers 0.23.1, safetensors 0.8.0, Ultralytics 8.4.248, pytest 9.1.1, HTTPX 0.29.0. The backend-only target directories supply torchvision and the newer Transformers stack. The original Silo packages were preserved. The host reported 12 logical CPUs, 15.69 GiB total memory, and 2.49 GiB available during the concurrent Docker build.

The originally installed torchvision 0.18.1 failed with missing `torchvision::nms`. After installing torchvision 0.29.0 into `.runtime/deps`, Transformers 4.42.1 still failed on DINO checkpoint attention parameter names. Installing the training-era Transformers 5.27.1 and its required dependencies into `.runtime/transformers` resolved both issues without changing the original ML package. The Windows tested overlay has older tokenizers metadata declaring a conflicting Hub upper bound, although its vision inference worked. The Docker requirements select 0.23.3 whose declared Hub range is compatible.

Run the exact tested native setup from the repository root. The prepared runtime directories exist on this machine.

```powershell
$python = "$env:USERPROFILE/miniconda3/envs/silo/python.exe"
$env:PYTHONPATH = "$((Resolve-Path backend/.runtime/transformers).Path);$((Resolve-Path backend/.runtime/deps).Path);$((Resolve-Path src).Path);$((Resolve-Path backend).Path)"
$env:HF_HOME = (Resolve-Path backend/.runtime/hf).Path
$env:HF_HUB_OFFLINE = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:TEMP = (Resolve-Path backend/.runtime).Path
$env:TMP = $env:TEMP
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
& $python -m uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 8000 --workers 1
```

Native live socket verification used port 8001 while reserving 8000 for Docker. If Compose occupies 8000, stop it before using the native command, or explicitly select another free port and update Flutter's one `BASE_URL`. A clean Python 3.11 environment setup is documented in README. The Windows clean-venv setup has not been separately tested.

## Phase 1 and Phase 3 — real inference and tests

`data/splits/crops.csv` validation crop `unas_070000` (23×77) and `data/splits/pages.csv` validation page `unas_07` (1141×1638) were used. No test split was used to select parameters. These are demo integration measurements, not research evaluation metrics.

The completed real smoke run `python backend/smoke.py --export` started in 18.913 seconds. Its responses and measured processing times follow.

| Request | HTTP | Actual result | Server processing ms |
|---|---:|---|---:|
| `/health` | 200 | degraded, crop_ready=true, page_ready=true | — |
| `/models` | 200 | HOG, DINO, contour and glossary available, YOLO unavailable | — |
| `/predict/crop` hog-svm | 200 | M17, score 0.999485 | 4.957 |
| `/predict/crop` dino-ft | 200 | M17, score 0.8602035641670227 | 149.617 |
| `/predict/page` contour + hog-svm | 200 | 213 detections, 213 classified, 0 errors/rejections | 897.405 |
| `/predict/page` contour + dino-ft | 200 | 213 detections, 213 classified, 0 errors/rejections | 25,740.793 |
| `/predict/page` yolo + either classifier | 503 | model_unavailable | — |
| `/glossary/G17` | 200 | sourced Unicode entry | — |
| `/glossary/not-a-code` | 404 | unknown_code | — |
| `/predict/crop` missing fields | 422 | invalid_request | — |
| `/predict/crop` damaged bytes | 400 | invalid_image | — |

Both crop calls matched the direct adapters on identical decoded pixels with absolute score tolerance 1e-5. Both page calls matched direct shared `run_pipeline` rows with the same label, box, detection confidence and classifier score within tolerance. All four successful prediction calls have actual sample JSON. Top-five is null because the approved adapter APIs provide top-1 only.

The test and smoke commands are listed below.

```powershell
& $python -m pytest -q backend/tests tests/test_pipeline_e2e.py tests/test_classical_hog_adapter.py tests/test_fine_tuned_adapter.py --tb=short --basetemp backend/.runtime/pytest-final -o cache_dir=backend/.runtime/pytest_cache
& $python backend/smoke.py --export
```

Combined suite observed **66 passed, one pending-deprecation warning in 256.27 seconds**. An earlier combined run had two pytest setup errors because a 10 MiB bytes fixture was used as a generated test ID. Explicit bounded IDs fixed it. An early real smoke run caught the Ultralytics/Pillow damaged-image interaction. After the direct decoder fix, a real loaded registry returned 400 for arbitrary damaged bytes, a truncated PNG signature and a truncated JPEG signature. The full real smoke run completed successfully. The final backend-only suite after schema and upload-bound refinements observed **17 passed, one pending-deprecation warning in 3.35 seconds**. All six actual health, catalog and prediction success samples validated against their final Pydantic response models. OpenAPI was regenerated from the actual final schemas.

| Acceptance ID | Evidence |
|---|---|
| T1 | Passed base and ownership checks, imported both real adapters, verified ignored runtime paths. |
| T2 | Injected loaders exercised all-ready, classifier-only, detector-only and empty states. One load per component across repeated requests. Health and catalog agree. |
| T3 | All five routes, explicit model IDs, 422 validation, 503 disabled route, normalized safe errors. |
| T4 | JPEG/PNG, transparent pixels, EXIF rotation, damaged/genuine unsupported format, upload size, chunked body, pixel limits. |
| T5 | Both real validation crop results matched direct adapters. |
| T6 | Both available real detector/classifier pairs matched direct pipeline. Controlled threshold equality, clipping, empty results and rejected-row counts checked. YOLO combinations blocked by missing weights. |
| T7 | Actual Unicode source and canonical row coverage verified. Controlled missing metadata and absent source responses tested. |
| T8 | With a controlled slow classifier, health stayed responsive, competing prediction returned 429 and the lock released after failure. Real crop/page comparisons were repeated. |
| T9 | Passed Compose config, final build, health, imports, read-only mounts, real prediction calls, network-disconnected startup and restart, and restoration of the published service. |
| T10 | OpenAPI exported from the native app matched the actual Docker HTTP OpenAPI JSON exactly. Live HTTP on native and Docker loopback and host LAN IP returned 200 health. Native live HOG crop returned M17 at 61.397 ms. Native live DINO contour page returned 213/213 classified, 0 errors at 40,035.872 ms. Docker returned `Content-Type: application/json`. Independent physical device verification is pending owner access. |

## Docker and LAN

Docker Desktop was started by the implementation agent. Docker client/server both 29.4.1, Compose 5.1.3. The initial engine was stopped, and sandboxed access to its named pipe failed. Approved unsandboxed commands succeeded in accessing the engine. Two intermediate build attempts identified the Linux CPU torch/torchvision metadata pair and the tokenizers/Hub resolver conflict. The final Dockerfile selects CPU torch 2.14.0 and torchvision 0.29.0, and requirements select tokenizers 0.23.3. The first successful build exposed a generic Compose project name collision with an existing orphan container, so only the temporary demo container was removed and the dedicated `hieroglyph-demo` project was created. An intermediate isolated container had HTTP 503 health because both existing classifier modules import pandas and the contour module imports pycocotools. Direct in-container tracebacks confirmed those imports. Adding pandas 2.3.3 and pycocotools 2.0.11 resolved startup. No existing orphan container was removed.

The final image built successfully, `docker compose ps` reported healthy, and `pip check` returned `No broken requirements found`. Core imports reported torch 2.14.0+cpu, torchvision 0.29.0+cpu, Transformers 5.27.1, OpenCV 4.11.0, scikit-learn 1.8.0, FastAPI 0.111.0 and tokenizers 0.23.3. `docker inspect` reported all five mounts read-only (`/workspace/src`, `/workspace/configs`, `/workspace/data/splits`, `/workspace/models`, `/workspace/backend/.runtime`).

Actual HTTP results over the Docker loopback socket used the same validation IDs as the native smoke run.

| Request | HTTP | Actual result | Server processing ms |
|---|---:|---|---:|
| `/health` | 200 | degraded, both readiness flags true | — |
| `/models` | 200 | HOG, DINO, contour and glossary available, YOLO unavailable | — |
| Crop HOG | 200 | M17, score 0.999485 | 13.929 |
| Crop DINO | 200 | M17, score 0.8602035045623779 | 205.773 |
| Page contour + HOG | 200 | 213 detections and classifications, 0 errors/rejections | 570.525 |
| Page contour + DINO | 200 | 213 detections and classifications, 0 errors/rejections | 21,691.416 |
| Page YOLO + HOG | 503 | model_unavailable | — |
| `/glossary/G17` | 200 | U+13153, exact sourced Unicode fields | — |
| Damaged upload | 400 | invalid_image | — |
| Missing image field | 422 | invalid_request | — |

Docker response evidence is retained locally under `.runtime/docker-*-*.json` and build logs under `.runtime/docker-*.log`. A host-only request to the actual Wi-Fi address on port 8000 returned HTTP 200. The first damaged-upload curl command failed locally with HTTP 000 because its fixture path had been created incorrectly. A corrected ignored fixture produced the actual HTTP 400 above. The stray temporary file was removed.

### Offline restart

Stopped only the published demo container, launched a disposable container with the same read-only mounts and `--network none`, confirmed the network mode, and verified `/health` and `/models` on its internal loopback. All three available components and the glossary loaded from local assets. Repeated the test after `docker restart` with the same `none` network mode. Both starts returned health HTTP 200 after 14.89 seconds measured by the readiness poll. The disposable container was removed, and the published Compose service was started again. Its health returned 200 after 14.34 seconds and it later reported healthy. The real post-restart DINO crop returned HTTP 200 with M17, score 0.8602035045623779 and processing time 141.576 ms. This confirms local model loading without network access and successful restoration of the live service.

The deployed `/openapi.json` matched the exported native JSON as an entire parsed object. Post-restart HTTP responses used `application/json` and the host Wi-Fi URL returned 200 health.

```powershell
docker compose -f backend/docker-compose.yml config --quiet
docker compose -f backend/docker-compose.yml up -d --build
docker compose -f backend/docker-compose.yml ps
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/models
docker compose -f backend/docker-compose.yml restart backend
docker compose -f backend/docker-compose.yml down
```

The actual active Wi-Fi IPv4 address was tested on the host with HTTP 200 and shared in the active chat for the device test. It is intentionally omitted from repository handoff files. Windows `Get-NetConnectionProfile` reported the Wi-Fi profile as `Public`. No firewall or network profile settings were changed. The physical-phone/Mac check requires the owner and a second device on a trusted network. See `handoff/NETWORK_SETUP.md`.

The final Compose container `hieroglyph-demo-backend-1` is running and healthy on host port 8000. The temporary native listener on port 8001 is stopped. A final `git diff --check` succeeded, `git status --short --untracked-files=all` listed 39 untracked deliverables exclusively under `backend/`, and an independent trailing-whitespace scan found none. `git check-ignore` confirmed that the prepared weights, glossary and runtime dependency directory are ignored.

## Known limits and Astra review

- Obtain the exact frozen YOLO seed-1 checkpoint and repeat both YOLO page combinations before advertising YOLO as available.
- A successful recognition returns a Gardiner code from the model's own classes. Classifier and detector scores are separate. Whole-sentence translation and unseen-sign rejection are outside the demo scope.
- CPU DINO page inference took longer than HOG, with variation during concurrent builds. Results and times reflect these actual runs.
- Second-device connectivity remains unverified by this agent. The owner can open the live `/health` endpoint and submit a real image on a physical device.
