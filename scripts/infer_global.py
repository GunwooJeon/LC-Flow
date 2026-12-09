"""Dense flow on an MVSEC sequence: strided local grids (stride 3) + confidence-guided aggregation.

  python scripts/infer_global.py --seq indoor_flying3 --events data/events \
      --ckpt checkpoints/lcflow_local.pth --blend_ckpt checkpoints/lcflow_blend.pth --out out/indoor_flying3
Writes <out>/flow_global.npy (N, 260, 346, 2) and meta.json.
"""
import argparse, os, sys
import cv2
import numpy as np
from tqdm import tqdm
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lcflow.model import load_local_model
from lcflow.stream import LocalFlowStream
from lcflow.aggregator import Aggregator
from lcflow import data as D
from lcflow.io import SequenceWriter
from lcflow.vis import flow_to_bgr

p = argparse.ArgumentParser()
p.add_argument('--seq', required=True, choices=D.SEQUENCES)
p.add_argument('--events', required=True, help='folder with event_list_<seq>.npy')
p.add_argument('--ckpt', required=True)
p.add_argument('--blend_ckpt', required=True)
p.add_argument('--out', required=True)
p.add_argument('--stride', type=int, default=3)
p.add_argument('--num_scales', type=int, default=3)
p.add_argument('--k_blend', type=int, default=7)
p.add_argument('--reset_dt', type=float, default=0.03)
p.add_argument('--save_from', type=int, default=0, help='first slice to save (e.g. 10146 for the outdoor_day1 eval window)')
p.add_argument('--save_conf', action='store_true', help='also save upsampled confidence')
p.add_argument('--vis', action='store_true')
p.add_argument('--device', default='cuda')
a = p.parse_args()

model = load_local_model(a.ckpt, a.device, reset_dt=a.reset_dt)
stream = LocalFlowStream(model, stride=a.stride, max_events_per_grid=D.max_events_per_grid(a.seq, a.stride),
                         batch_size=4096, device=a.device)
agg = Aggregator(stream, num_scales=a.num_scales, k_blend=a.k_blend).load_blend(a.blend_ckpt, a.device).to(a.device).eval()

path = os.path.join(a.events, f'event_list_{a.seq}.npy')
n_all = len(np.load(path, allow_pickle=True))
n = n_all - a.save_from
fw = SequenceWriter(a.out, 'flow_global', n, (stream.H, stream.W, 2), D.FIRST_IMAGE + a.save_from)
cw = SequenceWriter(a.out, 'conf_global', n, (stream.H, stream.W, 1), D.FIRST_IMAGE + a.save_from) if a.save_conf else None
scale = D.flow_scale(a.seq)
zero = np.zeros((stream.H, stream.W, 2), np.float32)

for k, ev in enumerate(tqdm(D.load_slices(path), total=n_all)):
    if ev.shape[0] == 0:  # no events: zero output, state untouched
        flow, conf = zero, zero[..., :1]
    else:
        f, c = stream.step(ev)
        f = f * scale
        flow, conf = (x.cpu().numpy() for x in agg(f, c))
    if k < a.save_from:
        continue
    fw.append(flow)
    if cw: cw.append(conf)
    if a.vis:
        os.makedirs(os.path.join(a.out, 'vis_global'), exist_ok=True)
        cv2.imwrite(os.path.join(a.out, 'vis_global', f'{k:05d}.jpg'), flow_to_bgr(flow / scale))
fw.close()
if cw: cw.close()
print('saved to', a.out)
