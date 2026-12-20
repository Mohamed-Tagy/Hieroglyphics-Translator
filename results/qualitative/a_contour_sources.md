# Track A Qualitative Figure Sources

Source provenance and licensing for the Track A contour-detection qualitative test examples (`data-v1`, `pages_test.json`), per `GUIDELINES.md` Section 7 and `results/README.md`:

| File | Test `page_id` (`image_id`) | Dataset & Split | Citation & Licence | What It Demonstrates |
|---|---|---|---|---|
| `a_contour_qualitative_1.png` | `meh_15` (`16`) | MEH (`split == test`) | Golyadkin et al., ICCV 2025, CC BY-SA 4.0 | Clean ink book edition with ruled vertical dividers and a cross-hatched lacuna region (`362` GT signs; ruled lines cleanly stripped, while hatched damage triggers false positives). |
| `a_contour_qualitative_2.png` | `unas_05` (`2`) | Pyramid of Unas (`split == test`) | Franken & van Gemert, ACM MM 2013 (plates from Piankoff, 1955; research use) | Dense 12-column carved limestone plate (`455` GT signs; `300/455` matched at `IoU >= 0.50` with zero learned parameters). |
| `a_contour_qualitative_3.png` | `meh_338` (`30`) | MEH (`split == test`) | Golyadkin et al., ICCV 2025, CC BY-SA 4.0 | 3D museum photograph of a painted statue (`46` GT signs on the two kilt columns; illustrates expected classical failure mode where non-semantic edges on faces, wigs, and rough stone trigger high-contrast contour boxes). |
