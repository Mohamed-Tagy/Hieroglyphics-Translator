# Hieroglyph recognition API

One local FastAPI service implements the [approved HTTP contract](handoff/API_CONTRACT.md). It uses the existing detector and classifier adapters, then passes detected boxes and oriented RGB pixels to the shared `run_pipeline` function. The model registry loads each component once at startup. A single prediction runs at a time and health and availability checks remain responsive. Scores and geometry retain the meaning defined by their original models. Sign identification is provided without sentence translation.

## Native Windows

Run all commands from the repository root. Prepare a clean Python 3.11 environment with the following commands.

```powershell
py -3.11 -m venv backend/.venv
$python = (Resolve-Path backend/.venv/Scripts/python.exe).Path
& $python -m pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install -r backend/requirements.txt
$env:PYTHONPATH = (Resolve-Path src).Path
New-Item -ItemType Directory -Force backend/.runtime | Out-Null
```

The machine used for verification had the existing `silo` interpreter with its own incompatible libraries. Backend-only overlays were installed under `.runtime` and Silo's installed packages were preserved. See [VERIFICATION.md](VERIFICATION.md) for the exact tested command and environment.

### Optional model preparation

The local P1 seed-0 HOG joblib must be at `models/classical/a_hog-svm_p1_seed0.joblib`. It is loaded independently of any deep model. Contours use the committed detector config.

For DINO, prepare the trusted packaged checkpoint and the pinned public backbone cache before going offline.

```powershell
& $python backend/prepare_assets.py --download-backbone
```

If the backbone is already cached locally, omit `--download-backbone`. The script checks the checkpoint's byte count and SHA-256. The runtime independently verifies the checkpoint hash and required files in the exact revision snapshot. For YOLO, obtain the team's exact frozen seed-1 checkpoint and put it at `models/yolo/yolo26s_a2_i640_nbs4_seed1/weights/best.pt`. The registry refuses a mismatched SHA-256.

If `data/glossary.csv` exists, native startup reads it. Otherwise build an ignored local glossary from the exact official source.

```powershell
Invoke-WebRequest 'https://www.unicode.org/Public/16.0.0/ucd/Unikemet.txt' -OutFile backend/.runtime/Unikemet.txt
& $python backend/build_glossary.py backend/.runtime/Unikemet.txt
```

For Compose, if the team's approved CSV exists, copy it into `backend/.runtime/glossary.csv` before startup. Optional missing files leave their model/metadata entries unavailable. No runtime downloads occur during prediction.

### Run

```powershell
$env:HF_HOME = (Resolve-Path backend/.runtime).Path + '/hf'
$env:HF_HUB_OFFLINE = '1'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
& $python -m uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 8000 --workers 1
```

Use `DEVICE`, `HF_HOME`, `HOG_CHECKPOINT`, `DINO_CHECKPOINT`, `DINO_MAPPING`, `YOLO_CHECKPOINT`, `GLOSSARY_CSV` and `CORS_ORIGINS` environment variables to override defaults. Paths may be repository-relative or absolute. Keep one worker and use trusted local model paths. If port 8000 is occupied, choose a free port and update the client base URL.

## Docker Desktop (Linux containers)

```powershell
New-Item -ItemType Directory -Force backend/.runtime | Out-Null
docker version
docker compose -f backend/docker-compose.yml config --quiet
docker compose -f backend/docker-compose.yml up -d --build
docker compose -f backend/docker-compose.yml ps
docker compose -f backend/docker-compose.yml logs -f backend
```

Only the backend application and dependencies are built into the image. The Compose project is named `hieroglyph-demo` to isolate its service/network from other projects on this workstation. The source tree, configs, shared splits, trusted weights and prepared runtime cache are read-only bind mounts. Access the endpoint on host port 8000. Set `PORT` to override the published port, or use the optional `backend/.env.example` settings when invoking Compose from `backend/`. The internal service remains on 8000. CPU PyTorch is selected.

```powershell
docker compose -f backend/docker-compose.yml restart backend
docker compose -f backend/docker-compose.yml down
```

## Smoke tests and handoff

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/models
curl.exe -F 'classifier=hog-svm' -F 'image=@data/processed/crops/unas/unas_070000.png' http://127.0.0.1:8000/predict/crop
curl.exe -F 'classifier=dino-ft' -F 'detector=contour' -F 'image=@data/processed/pages/unas/unas_07.jpg' http://127.0.0.1:8000/predict/page
Invoke-RestMethod http://127.0.0.1:8000/glossary/G17
```

Run the following commands for tests and real direct-adapter comparisons from a prepared native environment.

```powershell
$env:PYTHONPATH = "$((Resolve-Path src).Path);$((Resolve-Path backend).Path)"
& $python -m pytest -q backend/tests tests/test_pipeline_e2e.py tests/test_classical_hog_adapter.py tests/test_fine_tuned_adapter.py
& $python backend/smoke.py --export
```

Real samples are recorded in `handoff/sample_responses/` and the exported schema in `handoff/openapi.json`. The original mock file is a synthetic UI fixture. The actual validation input IDs are documented in the verification report.

For Mac and phone, use the host's private Wi-Fi IPv4 address and the published port, e.g. `http://192.168.1.10:8000`. Check the [network setup](handoff/NETWORK_SETUP.md) for the second-device request and owner-controlled firewall steps. Use only one service at a time on the chosen host port. No user-uploaded images are intentionally retained.
