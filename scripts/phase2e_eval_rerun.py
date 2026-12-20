"""Evaluate the Phase-2e SAHI re-run configs (per_call_max_det=3000) and unsliced re-run."""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else 'results/phase2e/rerun_20261219_055143')
kind = sys.argv[2] if len(sys.argv) > 2 else 'sahi'  # 'sahi' or 'unsliced'

out = {}
pattern = 'sahi_*' if kind == 'sahi' else 'unsliced_*'
for d in sorted(root.glob(pattern)):
    p = d / 'predictions.json'
    if not p.exists():
        continue
    from hieroglyph.detection.coco_eval import evaluate_coco_predictions

    r = evaluate_coco_predictions(p, 'val', include_breakdowns=True)
    cm = r.get('coco_metrics') or {}
    w = r.get('without_largest_pages') or {}
    entry = {
        'AP': cm.get('AP'), 'AP50': cm.get('AP50'),
        'macro_per_page_ap50': r.get('macro_per_page_ap50'),
        'AP50_without_largest': w.get('AP50'),
        'AR_maxDets3000': cm.get('AR_3000'),
        'total_predictions': r.get('total_predictions'),
        'pages_at_max_dets_cap': r.get('pages_at_max_dets_cap') or r.get('pages_hit_max_det'),
    }
    if kind == 'sahi':
        meta = json.loads((d / 'predictions.meta.json').read_text())
        entry.update({
            'per_call_max_det': meta.get('per_call_max_det'),
            'slices_hit_per_call_cap': meta.get('slices_hit_per_call_cap'),
            'max_boxes_in_any_slice_call': meta.get('max_boxes_in_any_slice_call'),
            'pages_hit_max_det_b': meta.get('pages_hit_max_det'),
            'slice_size': meta.get('slice_size'), 'overlap': meta.get('overlap'),
        })
    else:
        entry['kind'] = 'unsliced'
    out[d.name] = entry
    print(f"{d.name}: AP50={entry['AP50']:.4f} macro={entry['macro_per_page_ap50']:.4f} "
          f"preds={entry['total_predictions']} w/oL={entry['AP50_without_largest']:.4f}", flush=True)

name = 'sahi_rerun_metrics.json' if kind == 'sahi' else 'unsliced_rerun_metrics.json'
(root / name).write_text(json.dumps(out, indent=2, default=str))
print(f'DONE {name} ({len(out)} configs)')