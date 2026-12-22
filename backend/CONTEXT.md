# Hieroglyph recognition demo | Windows to macOS

**Status at planning handoff** The student selected Option A. At that point no HTTP service, container, real API responses or mobile app had been verified. The Windows implementation and test evidence are now recorded in [VERIFICATION.md](VERIFICATION.md). The defense walkthrough comes after the demo.
**Status** Planning handoff only. No HTTP service, container, real API responses or mobile app have been verified by this package. The student selected Option A. The defense walkthrough comes after the demo.

## Start here

- Implementation agent on Windows — read [the execution plan](AGENT_PLAN.md), [architecture](ARCHITECTURE.md) and [HTTP contract](handoff/API_CONTRACT.md). The [Sol prompt](SOL_PROMPT.md) is ready to paste.
- Flutter agent on macOS — start with [Flutter context](handoff/FLUTTER_CONTEXT.md) and [the Flutter prompt](handoff/FLUTTER_AGENT_PROMPT.md). Only the base URL crosses machines. No Python or model files belong in the app.
- Reviewer — compare the implementation with the acceptance matrix in the plan and inspect the evidence before announcing readiness.

## What the audience sees

A phone sends one inscription photo or one isolated glyph to a Windows laptop over a trusted private Wi-Fi network. The server returns sign locations and Gardiner catalogue codes. The phone draws interactive boxes. A tap shows the crop and any sourced Unicode metadata. This system identifies signs. It does not translate sentences or infer history.

Option A permits two independent detector choices (Track A contours, Track E YOLO if the real trained weights exist) and two P1 classifiers (Track A HOG + SVM, Track D fine-tuned DINOv2). Track E also supplies the shared pipeline. B and C remain part of the research. Exclude them from deployment. Never delete research code or outputs.

The shared data-v1 summary records 36,245 crops, 817 canonical codes and 751 P1 training classes. Always use the repository mapping and packaged model order. Never train, tune, score test data, create new mappings or publish demo latency as a research result. Use validation images for integration checks.

## Repository boundary

Read [GUIDELINES](../GUIDELINES.md), [project idea](../docs/PROJECT_IDEA.md) and [decisions](../docs/decisions.md) first. Implement under backend/ only for this task. Import the ML package unchanged. No edits to src/, scripts/, data/, configs/, results/, models/, existing tests or shared docs. Local runtime assets can be prepared outside tracked paths. No commits, pushes, new weights in Git or disclosure of secrets. The team should record the new backend directory and coordinate the demo and glossary with Track E before merging. A future mobile directory is separate work.

## Evidence and assumptions

At inspection the working branch a/classical-models was e85e3e3. Local main and cached origin/main pointed to 743eac7 (PR #24). The HOG adapter exists on that main revision. Planning files alone do not update the branch. Verify ancestry before coding. A later compatible main is acceptable. No live remote freshness claim is made here.

| Component | Inspected location or required condition |
|---|---|
| Shared pipeline | src/hieroglyph/pipeline/e2e.py, run_pipeline accepts PIL image dictionary and COCO records. It does not invoke a detector. |
| A classifier | src/hieroglyph/classification/classical/classical_hog_adapter.py, ClassicalHOGAdapter. Trusted models/classical/a_hog-svm_p1_seed0.joblib present. |
| D classifier | src/hieroglyph/classification/transformer/fine_tuned_adapter.py, FineTunedDinoAdapter. ZIP present at models/track-d-demo-model.zip. Member track-d-demo-model/d_dinov2-small-ft_p1_seed0.pt, 89,470,050 bytes. Verify against packaged check.json. The adapter default has two nested track-d-demo-model directories. Supply explicit checkpoint and matching class_mapping.json paths instead of guessing. |
| D backbone | facebook/dinov2-small revision ed25f3a31f01632728cabb09d1542f84ab7b0056. Default cache snapshot absent at inspection. Check configured cache too. Require config.json, model.safetensors and preprocessor_config.json as in scripts/run_pipeline_e2e.py. |
| A detector | src/hieroglyph/detection/contours.py and configs/detection/contour_baseline.yaml. CPU, no trained weights. |
| E detector | configs/detection/frozen_detection.yaml, checkpoints.seed1.path and sha256. Expected models/yolo/yolo26s_a2_i640_nbs4_seed1/weights/best.pt was absent in the inspected checkout and not tracked on inspected main. Obtain only the team's matching artifact. |
| Glossary | data/glossary.csv and data/raw/unicode/Unikemet.txt absent at inspection. Optional until an approved source is available. |
| Runtime | Windows, candidate Conda env silo, Python 3.11 target. Verify versions. Docker CLI present, Linux engine unreachable during inspection. Start Docker Desktop early. |

## What carries over from Silo

The reference repository at C:\projects\Repos\Silo uses FastAPI routers, lifespan, Compose health checks and a gateway on 8000 that calls separate AI services. Keep a single configurable base URL, health checks and startup initialization. For this demo one Python process can call all inference functions directly. Omit the gateway hop, database, auth, WebSockets, persistent uploads and background queues. Silo is a design reference only and must remain untouched.
