# Flutter handoff | macOS

Start from [the HTTP contract](API_CONTRACT.md), [synthetic fixtures](mock_responses.json) and [LAN setup](NETWORK_SETUP.md). The Windows server owns all ML. No model download, database, authentication, history or translation. Mock mode is for development only and must be visibly labelled. Never substitute mock data after a live request fails.

## Screens in build order

1. Connection settings. Accept one editable BASE_URL with scheme and port. Strip trailing slash, persist only the address. Test /health and /models, show ready, degraded or unreachable. Disable unavailable models with reasons. Refresh on reconnect.
2. Home and preview. Choose camera or gallery, preview the oriented image, select Page or Single sign, then classifier. Page also requires detector. Prefer yolo and dino-ft if ready for a new session. Otherwise display available choices explicitly. Never silently change an existing selection. No threshold slider needed initially.
3. Processing. Disable duplicate submissions, support cancel and manual retry. Use a short connection timeout and configurable longer inference timeout. Keep image on failures. Never block the UI thread.
4. Results. Show total classified, server latency, selected model IDs and disclaimer. For pages paint tappable boxes, support zoom and pan, and distinguish zero detections from failed rows. For a crop show code, score and optional ranked labels. Show detection and classification scores separately.
5. Detail sheet. Display the cropped image, label, scores, verbatim glossary fields and source. For absent descriptions show "No description available". Do not generate Egyptian translations.
6. Optional comparison. Send identical single-crop bytes sequentially to both available classifiers. Display labels, score and latency separately. No claim that larger confidence proves higher accuracy.

## Geometry and client models

Suggested Dart types are ApiClient, Health, ModelCatalog, ModelOption, ImageSize, BoundingBox, Detection, PageResult, CropResult, GlossaryEntry and ApiError. Parse JSON numbers via num.toDouble() where needed. Preserve nullable fields. Keep the network layer separate from widgets.

Normalize orientation before upload and display the same oriented bytes. For BoxFit.contain let W,H be server image_size and w,h the viewport. Scale s = min(w/W,h/H). Offsets dx = (w-W*s)/2 and dy = (h-H*s)/2. Map [x,y,bw,bh] to [dx+x*s,dy+y*s,bw*s,bh*s]. Intersect with the image for painting. Put the painter and image in the same InteractiveViewer child. Invert zoom/pan once for hit testing. A 1000×500 image in 300×300 yields scale 0.3 and vertical offset 75. Box [100,50,200,100] paints at [30,90,60,30].

Test portrait EXIF rotation, landscape letterboxing, zoom, overlapping boxes, absent descriptions, invalid rows, no boxes, a disabled model, disconnect and retry. Verify one real page and one real crop on a physical phone. Record OS and device results separately from simulator checks.

## Handoff status

The Windows backend has real native verification for `hog-svm`, `dino-ft` and `contour`. `yolo` is listed as unavailable until the trusted frozen checkpoint is supplied. The optional Unicode 16.0.0 glossary is prepared locally; `/models` advertises its availability. Both crop calls and both contour page combinations were executed successfully. The API's [OpenAPI document](openapi.json) and [real sample responses](sample_responses/) are available. Use the private base URL supplied by the Windows owner and check live `/models` before sending a request. Physical-device verification is still pending. Keep the synthetic fixture in explicit mock mode. The [verification report](../VERIFICATION.md) records the measured results and deployment status.
Before backend completion use the fixture only. After completion pull the same revision as the server and compare openapi.json and sample_responses/ with this contract. Missing files mean real verification is pending. No model files, dataset images, private IPs or credentials should be committed with the handoff.
