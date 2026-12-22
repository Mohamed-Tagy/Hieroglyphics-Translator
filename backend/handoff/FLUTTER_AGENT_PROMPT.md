# Prompt for the macOS implementation agent

Build the Flutter client for the university hieroglyph recognition demo. Read the repo guidelines, backend/handoff/FLUTTER_CONTEXT.md, API_CONTRACT.md and NETWORK_SETUP.md. Check for generated openapi.json and real sample_responses/. If absent use mock_responses.json only in an explicitly labelled development mode. Implement in the agreed mobile directory only. Leave the backend, research code, datasets and weights untouched.

Prioritize editable BASE_URL and connection check, camera/gallery preview, explicit page or crop mode, capability-based detector and classifier selectors, multipart upload, responsive busy/error/retry states, interactive boxes and a metadata sheet. Then add sequential crop comparison if both classifiers work. Keep the UI readable with a restrained charcoal, sandstone and gold palette. Never invent descriptions, scores or translations. Preserve unavailable models, null scores and row errors. No silent mock fallback.

Use one typed API client and test JSON decoding, orientation, BoxFit.contain geometry, zoom hit testing, empty detections and offline states. Run Flutter analysis and tests. Verify live requests on a physical device if available. Report files changed, commands, real results and blocked checks. No commit or push unless requested.
