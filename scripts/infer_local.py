"""Sparse local flow + confidence on an MVSEC sequence (one grid per pixel, continuous state).

  python scripts/infer_local.py --seq indoor_flying3 --events data/events \
      --ckpt checkpoints/lcflow_local.pth --out out/indoor_flying3
Writes <out>/flow_local.npy (N, 260*346, 2), <out>/conf_local.npy (N, 260*346, 1), meta.json.
"""
import argparse, os, sys
import cv2
import numpy as np
from tqdm import tqdm
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lcflow.model import load_local_model
from lcflow.stream import LocalFlowStream
from lcflow import data as D
from lcflow.io import SequenceWriter
from lcflow.vis import flow_to_bgr, conf_to_bgr

p = argparse.ArgumentParser()
p.add_argument('--seq', required=True, choices=D.SEQUENCES)
p.add_argument('--events', required=True, help='folder with event_list_<seq>.npy')
p.add_argument('--ckpt', required=True)
p.add_argument('--out', required=True)
p.add_argument('--reset_dt', type=float, default=0.03, help='reset a grid state after this gap (s)')
p.add_argument('--save_from', type=int, default=0, help='first slice to save (e.g. 10146 for the outdoor_day1 eval window)')
p.add_argument('--vis', action='store_true', help='also save flow / confidence images')
p.add_argument('--device', default='cuda')
a = p.parse_args()

model = load_local_model(a.ckpt, a.device, reset_dt=a.reset_dt)
stream = LocalFlowStream(model, stride=1, max_events_per_grid=D.max_events_per_grid(a.seq, 1),
                         batch_size=1024, device=a.device)
slices = np.load(os.path.join(a.events, f'event_list_{a.seq}.npy'), allow_pickle=True)
n = len(slices) - a.save_from
fw = SequenceWriter(a.out, 'flow_local', n, (stream.G, 2), D.FIRST_IMAGE + a.save_from)
cw = SequenceWriter(a.out, 'conf_local', n, (stream.G, 1), D.FIRST_IMAGE + a.save_from)
scale = D.flow_scale(a.seq)

for k, ev in enumerate(tqdm(D.load_slices(os.path.join(a.events, f'event_list_{a.seq}.npy')), total=len(slices))):
    flow, conf = stream.step(ev)
    if k < a.save_from:
        continue
    flow = flow.cpu().numpy() * scale
    conf = conf.cpu().numpy()
    fw.append(flow); cw.append(conf)
    if a.vis:
        os.makedirs(os.path.join(a.out, 'vis_local'), exist_ok=True)
        img = np.concatenate([flow_to_bgr(flow.reshape(stream.H, stream.W, 2) / scale),
                              conf_to_bgr(conf.reshape(stream.H, stream.W))], axis=1)
        cv2.imwrite(os.path.join(a.out, 'vis_local', f'{k:05d}.jpg'), img)
fw.close(); cw.close()
print('saved to', a.out)
