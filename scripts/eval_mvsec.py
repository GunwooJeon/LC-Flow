"""Evaluate a predicted flow sequence on MVSEC.

  python scripts/eval_mvsec.py --pred out/indoor_flying3/flow_global.npy \
      --eval_data data/eval/mvsec_indoor_flying3_eval.npz
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lcflow.metrics import evaluate

p = argparse.ArgumentParser()
p.add_argument('--pred', required=True, help='.npy, (N, 260*346, 2) or (N, 260, 346, 2)')
p.add_argument('--eval_data', required=True, help='mvsec_<seq>_eval.npz')
p.add_argument('--pred_start_image', type=int, default=None,
               help='image index of pred[0]; default: meta.json next to --pred, else 21')
p.add_argument('--scale', type=float, default=1.0)
a = p.parse_args()

if a.pred_start_image is None:
    meta = os.path.join(os.path.dirname(os.path.abspath(a.pred)), 'meta.json')
    a.pred_start_image = json.load(open(meta))['first_image'] if os.path.exists(meta) else 21
pred = np.load(a.pred, mmap_mode='r', allow_pickle=True)
data = np.load(a.eval_data)
r = evaluate(pred, data, a.pred_start_image, is_car='outdoor' in os.path.basename(a.eval_data), scale=a.scale)
print(f"EPE {r['EPE']:.4f}  %Out {r['Out']:.4f}  PEE {r['PEE']:.4f}  frames {r['n']}")
