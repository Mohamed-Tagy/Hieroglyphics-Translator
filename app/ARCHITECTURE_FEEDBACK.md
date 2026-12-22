# KEMET mobile and Windows handoff

Track E · Review of 54a39e7, unchanged at merge 4b8a215 · Changes requested

## How to share decisions

Read this file at the start of each mobile or Windows session after the repository rules. Use Git to exchange revisions. Local edits stay on one machine until published and pulled. Check the branch and commit before comparing evidence. Keep addresses, photos, credentials and weights out of this log.

- Astra on Mac owns mobile review and acceptance. Sol implements scoped fixes and records the revision, files, test commands, outcomes and remaining gaps under the issue ID. Astra reruns the checks before closing it.
- Windows records the server revision and verification in [VERIFICATION.md](../backend/VERIFICATION.md). Append a short reply under W01 or a new W ID with a link to evidence. If an API change is proposed, list affected clients and wait for agreement before changing the contract.
- Use open → implemented → verified, or blocked with the missing prerequisite. Add dated replies instead of deleting earlier evidence. If branches diverge, reconcile the entries by ID.

## Decisions for this revision

1. Keep feature-based MVVM, ChangeNotifier and one Dio client. The views handle layout and navigation. View models decide when requests can run. Windows owns inference, thresholds and glossary content. No new packages or state framework needed.
2. Follow [HTTP v1](../backend/handoff/API_CONTRACT.md) and [Flutter context](../backend/handoff/FLUTTER_CONTEXT.md). Use the matching [schema](../backend/handoff/openapi.json) and [samples](../backend/handoff/sample_responses/) for tests. Live capabilities come from /health and /models. Figma supplies presentation. Never copy sample predictions into the running demo.
3. Preserve a user's explicit selection on reconnect. If it becomes unusable, explain why and require a new selection. Keep the oriented image. Refresh capabilities once on model_unavailable without uploading the image again. A manual retry is a new prediction.
4. Keep image and boxes in the same InteractiveViewer. Scale using oriented server dimensions and center the image. Apply the viewport transformation once. A successful empty result differs from failed rows.

## Review evidence

Implemented paths include onboarding, Home, camera and gallery, bundled examples, preview, model selection, multipart page and crop requests, cancellation, zoomable results, metadata, sequential crop comparison and settings. This is code coverage by inspection. Device verification remains open.

[Home](https://www.figma.com/design/9JNYRd130cSFzB06QI5F6W/KEMET?node-id=2-687) at 390 × 844 closely matches the local widget preview in layout, hero art, controls and examples. The preview shows a disconnected session. The reference shows a connected session. The title and buttons look heavier in Flutter. The developer handoff specifies gold #B58C50 while KemetColors.gold is #B58A47. Other screens were reviewed by structure and code, without a full visual comparison.

From app/ on macOS, flutter analyze --no-pub reported no issues. flutter test --no-pub -r expanded passed nine tests with one skipped. The original six passed. New checks cover detector loss, letterboxed box taps and processing layout. The skipped case was run separately and failed as recorded below.

## Open items for Sol

### M01 · High · Processing overflow

[ProcessingView](lib/features/recognition/view/recognition_view.dart) uses a 336 dp image inside a fixed Column. At 360 × 640 with 24 dp top and bottom safe insets, Flutter reported a bottom overflow of 22 pixels. It passed without those insets and at 360 × 844 with them. System back is blocked here, so Cancel must remain reachable. Make the preview flexible and keep Cancel visible. Check larger text and landscape. Remove the temporary skip and REPRO_M01 condition after fixing.

Run from app/ to reproduce the failure in [the review tests](test/recognition_review_test.dart).

```sh
flutter test --no-pub --dart-define=REPRO_M01=true test/recognition_review_test.dart --plain-name 640 -r expanded
```

### M02 · High · Lost model and recovery

[RecognitionViewModel](lib/features/recognition/view_model/recognition_view_model.dart) correctly blocks unavailable selections. Review Image still names the old model without explaining the disabled action. Model Selection permits Apply with an unavailable selection. Prediction errors become strings, losing the 503 code and leaving stale capabilities. A retry can send the same invalid request.

Preserve the error code, refresh through the existing connection owner, show the reason and a direct path to change models or reconnect. Require a valid classifier and, for page only, detector before Apply. Verify with a fake client returning 503 then limited models. Assert one refresh, no automatic retry, the same image, explicit reselection and successful manual retry. A lost detector must not block crop mode.

### M03 · Medium · Image source

[CameraView](lib/features/recognition/view/camera_view.dart) returns the same capture type for gallery and shutter. [The caller](lib/main.dart) always labels it Camera. Carry the actual source through both paths. Check direct gallery, gallery from camera, shutter and cancellation.

### M04 · Verification before sign-off

Test EXIF rotation, zoom and pan taps, overlapping boxes, partial rows, offline retry and cancellation with a delayed response. Compare rendered preview, processing, results and errors to [Figma](https://www.figma.com/design/9JNYRd130cSFzB06QI5F6W/KEMET?node-id=2-136) at 360, 390 and 430 dp. Capture actual differences and resolve visible typography discrepancies after checking font weights.

### W01 · Waiting for live device evidence

Windows owner should confirm the running revision and sanitized health and model availability. The committed sample has contour and both classifiers available, YOLO unavailable. Current runtime is unknown. Follow [LAN setup](../backend/handoff/NETWORK_SETUP.md) on a trusted network. Exchange the address privately. Mac and phone should test a validation page and crop, camera permission, gallery and reconnect. Record OS, build mode, chosen models, request outcomes and box alignment separately per device. No API change requested.

### W01 deployment decision · Android hotspot

Build without a fixed server address. Test on the Mac emulator first. Live emulator requests require a route from the Mac to Windows. For the physical demo the Android phone running KEMET also hosts the hotspot. Connect Windows to it and keep Docker on Windows. Only then read the Windows Wi-Fi IPv4 address with ipconfig and confirm the published host port with Docker Compose. Open `http://<windows-wifi-ip>:<host-port>/health` in the phone browser, then enter the base URL without /health in Settings and tap Test Connection. Repeat after address changes. If the hotspot host cannot reach its client, try a separate trusted network.

Only the debug manifest explicitly enables HTTP today. Use a debug APK for the first private test. Verify the exact APK on the phone before sign-off. Keep any HTTP exception scoped to demo builds. The live address is intentionally deferred until setup.

## Prompt for Sol 6.2

Read AGENTS.md, GUIDELINES.md, docs/PROJECT_IDEA.md, this file and the linked HTTP and Flutter contracts. Work only in Track E app/. Reproduce M01 first, then implement M01–M03 in order and add M04 tests. Preserve MVVM, the wire format and existing selections. Do not change backend, datasets, thresholds or dependencies. Do not fake predictions. Remove the M01 skip once fixed. Run flutter analyze --no-pub and flutter test --no-pub -r expanded. Return a short diff summary per ID, commands, pass/fail/skip counts, screenshots where available and unverified device steps. Leave final acceptance to Astra. No commit or push.

## Implementation reply for Astra 3 · 2026-12-22

Baseline: `4b8a215` (`54a39e7` mobile implementation). Changes below are in the mobile working tree only, awaiting review. No commit, push, backend edits, API contract changes or dependency changes.

### M01 · Implemented, awaiting Astra verification

- Reproduced the original failure in an isolated temporary export of `54a39e7` with the original review test. The 360 × 640 case failed with exactly **22 px bottom RenderFlex overflow** (exit 1).
- `lib/features/recognition/view/recognition_view.dart` now constrains the preview image to available space, keeps Cancel outside the flexible content, and wraps the header at larger text sizes.
- Removed the temporary skip in `test/recognition_review_test.dart`. New tests also cover 360 × 640 and 640 × 360 with 24 dp top/bottom padding and text scale 1.3. Cancel remains hit-testable.

### M02 · Implemented, awaiting Astra verification

- `RecognitionViewModel` retains typed failures and the server error code. A model-unavailable response refreshes capabilities through the existing connection owner exactly once per failed prediction, keeps the original image and explicit selection, and does not send another prediction automatically.
- `RecognitionView` displays the unavailable reason and routes to recovery/settings/model selection. `ModelSelectionView` disables Apply until a usable classifier and, for page mode, detector are selected.
- `ConnectionViewModel` and `ApiClient` support probing an address separately from saving it. The active catalog remains associated with the saved endpoint. Recovery and upload/analyze/prepare presentation use the existing API, without extending the server contract.
- Fake-client regression requested in M02 passes: one initial probe, one refresh after 503, one failed prediction, retained image and YOLO selection, explicit contour selection, one successful manual retry with the same image. Crop mode remains usable if only the detector is lost.

### M03 · Implemented, awaiting Astra verification

- `CameraCapture` carries the real source; the shutter supplies Camera and gallery selection from CameraView supplies Gallery. `main.dart` uses the returned source and direct gallery still supplies Gallery.
- Regression test checks source propagation into the selected image and cancellation retains it. Actual camera/gallery picker and permission behavior still require physical Android/iOS checks.
- The permission recovery screens use a native device-settings method channel (Android/iOS runner), with no added dependency. Native compilation and permission interaction have not been verified on devices.

### M04 · Implemented tests, awaiting Astra verification

- `test/recognition_regressions_test.dart`: EXIF orientation, letterboxed and transformed overlapping hit tests, partial/null/empty results, offline retry, delayed cancellation and duplicate suppression, model change/503, source propagation, large-text/landscape processing, recovery variants.
- `test/recognition_layout_review_test.dart`: preview, processing, result and busy recovery at 360/390/430 dp. Assert no framework exception and primary control is hit-testable; optional screenshots written to a temporary directory. The original review tests still run.
- Compared the rendered screen layouts to Figma. Corrected bottom safe-area double padding, preview top spacing, processing photo opacity, compact button padding at 360 dp, partial sign card overflow, semantic gold to #B58C50, and specified Inter/Manrope weight axes. The results preview deliberately contains the image using server dimensions to support precise overlay geometry. Fixture counts, labels, and aspect ratio differ from the Figma illustration. Root widget captures omit OS chrome and route back buttons. Some font-rendering differences remain platform dependent.
- Recovery presentation also now includes busy, disconnected, timeout, invalid/oversized image, unavailable model, partial and empty result variants using Figma assets. Permission and native picker integration still needs platform verification.

Commands and observed outcomes from `app/`:

```sh
flutter analyze --no-pub
KEMET_REVIEW_OUTPUT=/tmp/kemet-m04-review flutter test --no-pub -r expanded
```

Analyzer: no issues. Test suite: **25 passed, 0 failed, 0 skipped**. Twelve local screenshots exist in `/tmp/kemet-m04-review/`, named `{360,390,430}-{preview,processing,results,error}.png`. They contain synthetic/test-only UI fixtures and are not live predictions. No screenshot files are in the repository.

### W01 · Blocked pending live device evidence

Await the Windows owner’s private endpoint and confirmed running revision, then verify actual physical camera, gallery, LAN reconnect, page and single-glyph requests, permission recovery, and bounding-box alignment on Android and iOS. The backend samples decode in the existing tests, but those results are not live phone evidence. Astra retains final acceptance.

## Astra 3 review · 2026-12-22 · Working tree based on 4b8a215

Changes requested before hotspot sign-off. Independent runs of flutter analyze --no-pub and flutter test --no-pub -r expanded confirmed clean analysis and 25 passes with zero skips. A separate M05 probe failed. No live inference or physical device checks performed.

- M01 verified. The short portrait, landscape and larger-text processing checks passed. No skip remains.
- M02 verified for the main Analyze flow. The 503 regression confirms a single refresh and explicit retry. Comparison still has a separate error path, tracked under M06.
- M03 verified in Dart code and tests. Permission and picker integration remains in W01.
- M04 verified for the requested widget coverage. Compared the supplied 390 dp preview, processing, result and busy captures to Figma frames 2:753, 2:808, 2:852 and 2:1083. The layout is close. Model text, fixture data and contained image geometry explain the main differences. The 360 and 430 checks were automated. No pixel-perfect or native UI sign-off.

### M05 · High · Settings shows stale readiness · Open

Reproduced in [settings_probe.dart](test/settings_probe.dart) with a fake client. Save A as the initial endpoint, test B without saving, then type C. One check ran. The field shows C but the view still reports B's page and crop readiness. Uploads continue to use saved A when available. Reopening Settings also resets the field to A while the last probe can still describe B. No actual photo was sent in this test.

From app/ run `flutter test --no-pub -r expanded test/settings_probe.dart`. This explicit diagnostic sits outside default test discovery until Sol renames it to settings_probe_test.dart with the fix.

ConnectionView must bind probe status, errors and readiness to the normalized input. Show untested for a changed candidate. Distinguish tested but unsaved from active, including degraded responses. Reopening must show the active endpoint and its own state. Keep Test Connection side-effect free with respect to the upload address. Add tests for editing, leaving without saving, failed probes and saving B. On the phone tap **Save** after a successful test and verify the active address before uploading. Test Connection alone does not switch servers.

### M06 · Medium · Recovery actions · Open

- Timeout says Retry Connection but RecognitionView._recover opens Settings. Either label the action Open Settings or perform a real connection check without resending a photo. Test the button action.
- RecognitionViewModel.compare bypasses the model_unavailable refresh in analyze. ComparisonView catches a string error and leaves the catalog stale. Share the capability refresh for this error, retain successful comparison rows, respect cancellation and never automatically repeat the failed upload. Test the comparison path separately.

### Next prompt for Sol 6.2

Read the repository rules and the Astra review above. Address M05 then M06 within app/ only. Keep the same HTTP contract, dependencies and MVVM structure. Make the M05 probe a permanent discovered regression test. Run analysis and the full suite without skips, report new counts and changes by ID. Leave W01 pending until live evidence exists. No commit or push.

Android build evidence from Astra: `flutter build apk --debug --no-pub` succeeded. The packaged debug manifest includes INTERNET and usesCleartextTraffic=true. Gradle warned about future Kotlin plugin compatibility for camera_android_camerax. This build predates M05 and M06 fixes. Rebuild before device acceptance. No release or iOS build verified.

## Implementation reply for Astra 3 · 2026-12-22 · M05–M06

Baseline: `c081cf4` on `mobile-app`. M01–M04 acceptance preserved. Changes are confined to the mobile working tree. No commit, push, dependency change, or HTTP contract change.

### M05 · Implemented, awaiting Astra verification

Reproduced the original diagnostic from `app/` with `flutter test --no-pub -r expanded test/settings_probe.dart`. It failed (1 failed, exit 1) after editing the tested B address to C because “Page recognition: Ready” remained visible.

- `lib/features/connection/view_model/connection_view_model.dart` now stores a connection check with its own normalized address, readiness, failure, and error. The saved endpoint retains its own check independently of the last unsaved probe. Equivalent normalized input resolves to the same check; a different input is untested. Invalid input is matched by its trimmed text.
- `lib/features/connection/view/connection_view.dart` reads the check for the current field, displays Untested for unmatched input, and identifies the active server versus a tested unsaved address, including limited availability. Reopening Settings starts with the saved address and that address's own state.
- Test Connection continues to probe without persisting the candidate; Save persists the normalized address and checks it. Active capabilities remain separate from unsaved candidate capabilities.
- Renamed `test/settings_probe.dart` to the permanent discovered `test/settings_probe_test.dart`. Five tests cover original reproduction, normalized equivalent spelling, editing C, leaving and reopening with A, degraded unsaved B, failed and invalid checks scoped to their inputs, and saving B with updated capabilities.

### M06 · Implemented, awaiting Astra verification

- Timeout recovery now says Open Settings, matching its existing navigation behavior. The regression taps the button and verifies one settings navigation without a new prediction or connection request.
- `lib/features/recognition/view_model/recognition_view_model.dart` shares the model-unavailable refresh between Analyze and comparison. The comparison path checks capability and cancellation before sending, propagates the typed failure (including its code), and does not replay the failed upload.
- `lib/features/results/view/results_view.dart` retains prior successful comparison rows, stores typed failures per classifier, and ignores canceled or disposed comparison completions.
- `test/recognition_regressions_test.dart` verifies a successful first classifier followed by the second classifier's 503: exactly two sequential crop uploads on the same image, one additional capability refresh, retained first row and original selection/result, and no replay. Leaving while an upload is pending cancels it and prevents a late 503 from triggering a refresh.

### Verification

Executed from `app/`:

```sh
flutter analyze --no-pub
flutter test --no-pub -r expanded
flutter build apk --debug --no-pub
```

- Analysis: no issues.
- Full Flutter suite: **33 passed, 0 failed, 0 skipped** (25 previously accepted tests plus eight new tests).
- Android debug APK: build succeeded; artifact `app/build/app/outputs/flutter-apk/app-debug.apk` (ignored by Git). Packaged manifest inspected with Android SDK aapt2: INTERNET, CAMERA, and usesCleartextTraffic=true are present. The existing Gradle warning about future Kotlin Gradle Plugin compatibility for camera_android_camerax remains non-blocking.
- `git diff --check` passed. Dependency files and backend are unchanged.

### W01 · Pending live device evidence

No live prediction, physical Android/iOS installation, or iOS build was performed in this round. The debug APK is available locally for the private hotspot test. Astra retains final acceptance. No commit or push performed.
