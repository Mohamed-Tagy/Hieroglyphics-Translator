"""Evaluate the 8 Phase-2d unsliced grid configs and write grid_metrics.json."""
import json
from pathlib import Path

root = Path('results/phase2d/20261219_044708')
out = {}
for d in sorted(root.glob('unsliced_*')):
    p = d / 'predictions.json'
    if not p.exists():
        continue
    from hieroglyph.detection.coco_eval import evaluate_coco_predictions

    r = evaluate_coco_predictions(p, 'val', include_breakdowns=True)
    cm = r.get('coco_metrics') or {}
    w = r.get('without_largest_pages') or {}
    out[d.name] = {
        'AP': cm.get('AP'), 'AP50': cm.get('AP50'),
        'macro_per_page_ap50': r.get('macro_per_page_ap50'),
        'AP50_without_largest': w.get('AP50'),
        'AR_maxDets3000': cm.get('AR_3000'),
        'total_predictions': r.get('total_predictions'),
        'pages_at_max_dets_cap': r.get('pages_at_max_dets_cap') or r.get('pages_hit_max_det'),
    }
    m = out[d.name]
    print(f"{d.name}: AP={m['AP']:.4f} AP50={m['AP50']:.4f} "
          f"macro={m['macro_per_page_ap50']:.4f} w/oL={m['AP50_without_largest']:.4f} "
          f"AR3000={m['AR_maxDets3000']:.3f} preds={m['total_predictions']} "
          f"maxdetPg={m['pages_at_max_dets_cap']}", flush=True)

(root / 'grid_metrics.json').write_text(json.dumps(out, indent=2))
print('DONE', flush=True)