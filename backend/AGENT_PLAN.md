# Sol 6.2 | Backend execution plan

**Objective** Serve real sign recognition from Windows to Flutter over a private LAN within a two-hour demo window. Implement the complete backend in one pass through three phases. Time boxes are targets, not measurements. Start Flutter in parallel using the [contract](handoff/API_CONTRACT.md). Preserve the last working path if an optional asset is missing.

Read [context](CONTEXT.md), [architecture](ARCHITECTURE.md) and [network setup](handoff/NETWORK_SETUP.md). The user chose Option A. Keep the five routes and wire names stable. Do not start the academic walkthrough or implement Flutter.

## Phase 1 | Working API and inference | minutes 0–50

### First 10 minutes — preflight

- Read the repository instructions. Inspect Git status, current branch and local main. Check `git merge-base --is-ancestor 743eac7 HEAD`. If missing, ensure local main contains 743eac7. Use a dedicated shared/backend-demo branch based on compatible main if safe under team rules. Keep these backend docs with the work. Untracked docs survive a safe switch only if paths do not collide. If the docs are already committed on an older branch, integrate compatible main without losing them. Never reset, stash, overwrite, discard, force or blindly pull into a dirty tree. On conflicts report the precise blocker.
- Confirm the actual adapters and signatures on this checkout. Inspect scripts/run_pipeline_e2e.py for conventions, configs/detection/frozen_detection.yaml, configs/detection/contour_baseline.yaml, tests/test_pipeline_e2e.py, tests/test_classical_hog_adapter.py and tests/test_fine_tuned_adapter.py. Do not run dataset-wide CLI evaluation.
- Check the silo Conda interpreter, imports, available CPU memory, port 8000, docker version and docker compose version. Check Python dependencies including python-multipart, HTTPX, pytest, PyTorch, Transformers, OpenCV, scikit-image and scikit-learn. Use an isolated backend environment if versions conflict. Leave Silo untouched. Start dependency preparation early.
- Verify HOG actually loads. Extract only expected DINO files from the trusted ZIP to an ignored local runtime directory without overwriting existing assets. Compare file size and SHA-256 to check.json. Supply explicit paths. Inspect the exact HF revision and all required files, including symlink targets. Document the one-time online preparation command for the pinned revision if missing. Keep downloads out of request processing. Check YOLO seed 1 hash against frozen YAML. Report missing artifacts immediately, continue with available models.
- Prepare backend-only ignore rules before creating runtime files, .env, caches or logs. No data, weights, uploaded images or credentials in Git. Do not write outside the backend scope in the repository.

### Minutes 10–50 — deliver a usable vertical slice

1. Create app factory, settings, Pydantic schemas, normalized errors, lifespan registry and GET /health and /models. Use [the module boundaries](ARCHITECTURE.md). Expose failures independently. Start with verified HOG and contours.
2. Implement bounded decoding and POST /predict/crop. Verify one validation crop against the direct adapter. Add DINO loading and independent capability checks. Missing DINO must not prevent HOG use.
3. Implement POST /predict/page using in-memory detector outputs and the shared pipeline. Validate alignment, thresholds, clipped coordinates, errors and counts. Implement both detector paths. Verify YOLO only with the frozen trusted file. Missing weights must leave its ID visible and unavailable.
4. Implement GET /glossary/{code} and optional enrichment. Read the existing shared CSV if available. Otherwise support a local build from verified Unicode 16.0.0 per the architecture. If neither exists, return explicit unavailable status and null enrichment. Never fabricate metadata.
5. Run T1–T8 below. Publish the actual local API address and capability summary to the user. Tell the Flutter developer which cases are live. Keep the host command in the README.

**Exit gate** At minimum a real HOG crop and real contour + HOG page call succeed. If either fails, prioritize fixing it over optional features. Report DINO and YOLO separately as verified, failed or blocked. A stub-only run does not pass this gate.

## Phase 2 | Docker and private LAN | minutes 50–90

- Create backend/requirements.txt, Dockerfile, docker-compose.yml, .dockerignore, .env.example and README.md. Pin tested Linux-compatible dependencies. Prefer CPU PyTorch and a compatible single OpenCV distribution where possible. Do not blindly copy a Windows CUDA freeze. Check package imports in the built image.
- Follow the mount layout in ARCHITECTURE.md. Compose paths resolve relative to backend/. Use a single worker, offline cached backbone and a health check using Python standard library. Do not embed weights or repository datasets in image layers. Support HOG-only startup without optional host paths. Avoid auto-creating absent file mounts.
- Run Compose config validation, build, start, check health, repeat real crop/page calls, restart and check again with Internet disconnected where possible. Document measured startup and request times without claiming a performance target.
- Follow handoff/NETWORK_SETUP.md. Check loopback, host LAN IP, then a second device. If the engine or build blocks progress, keep the native Windows server available, document the exact Docker failure and continue handoff. Never claim that a native launch verifies Docker.

**Exit gate** T9 and T10 evidence. If device access requires the owner, leave the exact request pending. Do not open public ingress or change firewall settings automatically.

## Phase 3 | Evidence and review | minutes 90–120

- Run the backend suite and the three relevant existing adapter/pipeline test modules with the correct interpreter. Keep generated artifacts isolated. Compare the published schemas, status codes and Content-Type with the contract. Fix deviations in the backend first.
- Generate backend/handoff/openapi.json from the real app. Save sanitized actual JSON in backend/handoff/sample_responses/ for health, models, each working classifier's page and crop calls, errors and glossary when available. Use validation inputs and record their IDs separately. Never rename a synthetic fixture as a real response. No OpenAPI placeholders.
- Update backend/README.md with commands for install, asset preparation, native run, Compose, logs, smoke tests, restart, network and teardown. Annotate handoff status with verified capabilities and known limitations.
- Produce backend/VERIFICATION.md with commit base, environment versions, exact commands, per-case evidence and remaining blockers. Include model availability, case IDs, actual HTTP codes, measured latency, unexecuted checks and reasons. Check git diff --check and git status including untracked files. Do not commit or push.
- Return control to Astra for independent review. On a later fix pass reproduce a reported defect, add regression coverage, apply the smallest change, rerun affected tests and report the result.

## Acceptance matrix

| ID | Test and expected evidence |
|---|---|
| T1 | Confirm base commit and adapter imports. Inspect changed paths, including untracked assets. Only backend/ deliverables should be new. No changes to research files. |
| T2 | With injected loaders verify each loads once across repeated requests. Test all ready, one missing, classifier-only and zero classifiers. Health status and page_ready must agree with /models. |
| T3 | Verify all five routes. Assert 422 for invalid ID, missing fields, NaN or invalid threshold. Known disabled model returns 503. No silent fallback or internal path leakage. |
| T4 | JPEG, PNG, transparency, EXIF rotation, damaged bytes, wrong actual format, oversized stream and excessive decoded dimensions. Check status and cleanup. |
| T5 | Compare /predict/crop on a validation crop to each available direct adapter on identical decoded pixels. Assert same label and score within documented numerical tolerance, canonical class and valid nullable ranking. |
| T6 | Test threshold equality, no detections, clipped boxes, invalid rows, rejected counts and separate scores with controlled records. For each available detector × classifier pair run a real validation page, compare rows to direct run_pipeline. Mark missing combinations blocked. |
| T7 | Glossary lookup covers valid, unknown, missing description and absent file. If built, check canonical 817-row coverage, unique codes, source provenance and unchanged fields. |
| T8 | During a controlled slow prediction verify /health responds, competing prediction receives 429 and the gate releases after failure. Test sequential comparison and repeated calls. |
| T9 | Verify Compose configuration, imports, startup, health, real predictions, mounted asset access, offline restart and absence of unplanned downloads. |
| T10 | Compare OpenAPI and real JSON to the contract. Verify another device can reach /health and send a real image. Separate phone evidence from host tests. |

## Time pressure

Protect real page and crop inference, Flutter interoperability and deployment evidence. Cut optional top-five ranking and visual polish first. Keep the glossary endpoint and model availability contract even when sources are missing. If the time budget expires, summarize working commands, exact blockers and the shortest remaining steps. Never imply a successful two-model demo without real DINO inference.
