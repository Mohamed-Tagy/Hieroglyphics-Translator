# Phone design hand-off for the Kemet app

From Track C (poster, slides, video) to Track E and the app owners. This note is a design proposal for the recognition and results screens that `app/README.md` leaves for "the Figma design". It changes no code. The app owners decide what to build.

The screens are drawn at 390 × 844 and use only what the backend returns today, as written in `backend/handoff/API_CONTRACT.md`. Every number on them comes from the recorded real responses in `backend/handoff/sample_responses/`: validation page `unas_07` (contour + dino-ft) and validation crop `unas_070000` (both classifiers). No test-split image is used.

Design canvas (Phone page, screens P01 to P09): https://claude.ai/artifact/MrQYEAvTbaq7p1CdEX4ELC#page-phone. The link opens only for people it has been shared with; ask Khairy for access.

## Screens

They follow the build order in `backend/handoff/FLUTTER_CONTEXT.md`.

| Screen | Purpose | API used | States it covers |
|---|---|---|---|
| P01 Connect | Enter and test the server address | `GET /health`, `GET /models` | ready, degraded, unreachable; disabled models with their `reason` |
| P02 Home | Take a photo or choose one | none | connected line from `/health` |
| P03 Your picture | Preview, Whole page or One sign, reader, how to box | `/models` | YOLO shown disabled with its reason; never changes an existing choice silently |
| P04 Reading | Waiting for the answer | `POST /predict/page` | timer and Cancel; the server sends no progress, so there is no progress bar |
| P05 Results | The page with every box | PageResult | counts (`total_detections`, `total_classified`), `latency_ms`, model names, `disclaimer` |
| P06 Sign details | Bottom sheet for one box | Detection, GlossaryEntry | crop, code, classifier score and box score kept apart, glossary fields verbatim with `source` |
| P07 One sign | The same crop sent to both readers in turn | `POST /predict/crop` × 2 | labels, scores and latency side by side, with the note that scores are not comparable |
| P08 Can't reach the server | Transport failure or 500 | errors | the picture is kept; Try again; a dark line for 429 `busy` |
| P09 No signs found | 200 with an empty `detections` array | PageResult | shown as a result, not an error |

Error mapping for the other codes in the contract: 413 `image_too_large` and 415 `unsupported_format` go back to P02 with one line ("Choose a JPG or PNG under 10 MB"); 503 `model_unavailable` refreshes `/models` and returns to P03; 404 `unknown_code` and a null glossary show "No description available." in P06.

## Names shown to people

| API value | Shown as |
|---|---|
| `hog-svm` | Reader A · edge patterns (HOG + SVM) |
| `dino-ft` | Reader D · general vision (DINOv2, fine-tuned) |
| `contour` | Outlines |
| `yolo` | Trained detector |
| `classifier_score` | Reader D's score (or Reader A's) |
| `detection_confidence` | box score |
| `disclaimer` | shown as sent, in red, under the results |

Readers B and C keep their letters so the poster and slides use the same names for all four.

## Look

Colours (from the Sign finder design system):

| Name | Hex | Use |
|---|---|---|
| paper | `#efe8d8` | page ground |
| paper-raised | `#fbf8f1` | inputs, the bottom sheet |
| paper-sunk | `#e6ddc8` | behind the page image |
| ink | `#1b1814` | text, primary buttons, closing rules |
| ink-soft | `#3a352d` | lead paragraphs |
| ink-muted | `#4e483f` | captions, labels, scores |
| rubric | `#a3301e` | boxes, the selected box, the disclaimer, focus ring, the main action |
| rubric-wash | `rgba(163,48,30,0.2)` | fill of the selected box only |
| rule | `#c9bfa9` | hairlines |

Type: Spectral (300 for headings, 400 for text), Spectral SC for small labels with 0.12em spacing, IBM Plex Mono for codes, scores and times, Noto Sans Egyptian Hieroglyphs for the sign itself. All four are on Google Fonts under the SIL Open Font Licence. Bundling them as assets or adding a font package is a new dependency, so it is the app owners' call.

Sizes: headings 34 to 52 px, body 16 to 18 px, captions 12 to 14 px. Every tap target is at least 48 px high. Square corners throughout; a 1 px ink outline instead of shadows, except the bottom sheet.

## Motion

| Moment | Animation |
|---|---|
| Boxes arrive (P05) | each box scales from 1.6 to 1 and fades in, 260 ms, staggered 9 ms in reading order (top to bottom, then left to right) |
| Bottom sheet (P06) | slides up from the bottom, 380 ms, ease-out |
| Status and cards (P01, P07) | rise 12 px and fade in, 400 ms |
| Reading (P04) | a thin red line sweeps over the dimmed picture and back, 2.4 s |

When the phone asks for reduced motion (`MediaQuery.disableAnimations` in Flutter), every animation becomes a plain fade.

## Not in this design, and why

- **Unsure readings.** The laptop design marks readings under an "unsure line". That line was measured on validation for Reader C's score only. The API has no unsure flag and Reader C is not on the server, so the phone screens leave it out rather than invent a line for Reader D.
- **Other possible signs.** Both classifiers return `top5: null`, so the sheet shows one code.
- **Comparing four readers and the Beat the reader game.** Only Readers A and D are served, and the game is not in the app plan.
- **YOLO.** It appears as unavailable until its trusted weights are on the server.

Adding Reader C to the backend would bring the first three back. Track C can help wire its model in if the team wants that.

## Not verified

- The screens have not been checked on a phone or in Flutter; they are static drawings.
- The 20 to 40 second wait on P04 is the range in `backend/VERIFICATION.md` for one page on the demo laptop, not a promise.
