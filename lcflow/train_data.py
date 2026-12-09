"""Training samples for the local estimator: one grid, a short event history, GT flow.

Train (MVSEC outdoor_day2 sliced at the indoor frame interval, see OutdoorDay2):
  events of slice t: (lengths[t], 4) float32 (x, y, t, p), t relative to the slice start
  flows (T, 260, 346, 2) float32 GT flow per slice
  valid_indices (N, 2) int32 [slice, pixel index y*346+x]: samples (one grid per pixel)

Events are returned as (x, y, dt, p) where dt is the time since the previous event of the same grid.
"""
import os
import random
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm

W = 346

# Paper augmentation mix (random.choices over these, one draw per sample).
AUG_TYPES = ['reverse_polarity', 'reflect', 'rotate']
AUG_WEIGHTS = [20, 30, 30]

ROT_90 = torch.tensor([[0., -1.], [1., 0.]])
ROT_270 = torch.tensor([[0., 1.], [-1., 0.]])


def rotate_90(event, c):
    x, y = event[..., 0], event[..., 1]
    return torch.stack([c[0] + y - c[1], c[1] - (x - c[0]), event[..., 2], event[..., 3]], dim=-1)


def rotate_270(event, c):
    x, y = event[..., 0], event[..., 1]
    return torch.stack([(c[0] - (y - c[1])), (c[1] + (x - c[0])), event[..., 2], event[..., 3]], dim=-1)


def rotate_theta(event, c, theta):
    """Rotate pixel coordinates about the grid center by theta degrees (rounded to pixels)."""
    x, y = event[..., 0], event[..., 1]
    theta = torch.deg2rad(torch.tensor(theta))
    new_x = torch.round(c[0] + (x - c[0]) * torch.cos(theta) + (y - c[1]) * torch.sin(theta))
    new_y = torch.round(c[1] - (x - c[0]) * torch.sin(theta) + (y - c[1]) * torch.cos(theta))
    return torch.stack([new_x, new_y, event[..., 2], event[..., 3]], dim=-1)


def rotation_matrix(theta):
    theta = torch.deg2rad(torch.tensor(theta))
    return torch.tensor([[torch.cos(theta), -torch.sin(theta)], [torch.sin(theta), torch.cos(theta)]])


class TrainGrids(torch.utils.data.Dataset):
    def __init__(self, root, grid_size=15, dt_slice=0.0318, max_history=10):
        """max_history: a sample uses 1..max_history slices ending at the target slice."""
        self.data = OutdoorDay2(root)
        self.flows = self.data.flows
        self.lengths = self.data.lengths
        self.valid_indices = self.data.valid_indices()
        self.grid_size = grid_size
        self.dt_slice = dt_slice
        self.max_history = max_history

    def __len__(self):
        return self.valid_indices.shape[0]

    def __getitem__(self, idx):
        for _ in range(8000):  # a sample with no event in its history: take the next index
            r = self._get(idx)
            if r is not None:
                return r
            idx = (idx + 1) % self.valid_indices.shape[0]
        raise RuntimeError('no valid sample found after retries')

    def _get(self, idx):
        t_target, i_target = self.valid_indices[idx]
        start_t = max(0, t_target - random.randint(0, self.max_history - 1))
        yy, xx = i_target // W, i_target % W
        k = self.grid_size // 2

        # Slices are relative-time; dt across a slice boundary = (gap slices) * dt_slice - last_t + first_t.
        collected = []
        prev_last_t = 0.0
        gap_accum = self.dt_slice
        first = True
        for t in range(start_t, t_target + 1):
            l = self.lengths[t]
            if l == 0:
                gap_accum += self.dt_slice
                continue
            ev = self.data.events(t)
            m = (ev[:, 0] >= xx - k) & (ev[:, 0] <= xx + k) & (ev[:, 1] >= yy - k) & (ev[:, 1] <= yy + k)
            ev = ev[m].copy()
            if len(ev) == 0:
                gap_accum += self.dt_slice
                continue
            raw_t = ev[:, 2].copy()
            if len(ev) > 1:
                ev[1:, 2] = raw_t[1:] - raw_t[:-1]
            if first:
                ev[0, 2] = 0.0
                first = False
            else:
                ev[0, 2] = gap_accum - prev_last_t + raw_t[0]
            prev_last_t = raw_t[-1]
            gap_accum = self.dt_slice
            collected.append(ev)
        if not collected:
            return None

        event = torch.from_numpy(np.concatenate(collected, axis=0) if len(collected) > 1 else collected[0])
        event[:, 2] = torch.clamp(event[:, 2], min=0.0)
        flow = torch.from_numpy(np.array(self.flows[t_target, yy, xx])).float()  # copy: augment edits it in place
        center = torch.tensor([xx, yy], dtype=torch.float32)
        return augment(event, flow, center)


class OutdoorDay2:
    """Training data in the release layout (<root>/):
      events_xy.npy (E, 2) uint16, events_t.npy (E,) float32, events_p.npy (E,) int8: all events, slice after slice
      lengths.npy (T,) int32: events per slice; chunk_sizes.npy: slices per aggregator chunk (consecutive)
      flows.npy (T, 260, 346, 2) float32
      valid_mask.npy (T, 260*346/8) uint8: np.packbits of the training-sample pixel mask per slice
    """

    def __init__(self, root):
        self.root = root
        self.xy = np.load(os.path.join(root, 'events_xy.npy'), mmap_mode='r')
        self.t = np.load(os.path.join(root, 'events_t.npy'), mmap_mode='r')
        self.p = np.load(os.path.join(root, 'events_p.npy'), mmap_mode='r')
        self.lengths = np.load(os.path.join(root, 'lengths.npy'))
        self.offsets = np.concatenate([[0], np.cumsum(self.lengths, dtype=np.int64)])
        self.chunk_sizes = np.load(os.path.join(root, 'chunk_sizes.npy'))
        self.flows = np.load(os.path.join(root, 'flows.npy'), mmap_mode='r')

    def events(self, t):
        """(lengths[t], 4) float32 (x, y, t, p) of slice t."""
        a, b = self.offsets[t], self.offsets[t + 1]
        ev = np.empty((b - a, 4), np.float32)
        ev[:, :2] = self.xy[a:b]
        ev[:, 2] = self.t[a:b]
        ev[:, 3] = self.p[a:b]
        return ev

    def valid_indices(self, cache=None):
        """(N, 2) int32 [slice, pixel], sorted. Expanded once from valid_mask.npy into `cache` (3.4 GB)."""
        cache = cache or os.path.join(self.root, 'valid_indices.npy')
        if not os.path.exists(cache):
            vm = np.load(os.path.join(self.root, 'valid_mask.npy'), mmap_mode='r')
            n_px = self.flows.shape[1] * self.flows.shape[2]
            parts = []
            for s in tqdm(range(0, vm.shape[0], 500), desc='valid_indices'):
                r, c = np.nonzero(np.unpackbits(np.asarray(vm[s:s + 500]), axis=1, count=n_px))
                parts.append(np.stack([r + s, c], 1).astype(np.int32))
            np.save(cache + '.tmp.npy', np.concatenate(parts))
            os.replace(cache + '.tmp.npy', cache)
        return np.load(cache, mmap_mode='r')


def augment(event, flow, center):
    """Random +-90 deg rotation (p=0.5), then one of AUG_TYPES. The random-call order is part of the recipe."""
    if random.random() > 0.5:
        if random.random() > 0.5:
            event, flow = rotate_90(event, center), flow @ ROT_90
        else:
            event, flow = rotate_270(event, center), flow @ ROT_270

    aug = random.choices(AUG_TYPES, weights=AUG_WEIGHTS)[0]
    if aug == 'reverse_polarity':
        event[:, 3] = -event[:, 3]
    elif aug == 'reflect':
        if random.random() > 0.5:
            event[:, 1] = 2 * center[1] - event[:, 1]
            flow[1] = -flow[1]
        else:
            event[:, 0] = 2 * center[0] - event[:, 0]
            flow[0] = -flow[0]
    elif aug == 'rotate':
        theta = random.uniform(0, 360)
        event = rotate_theta(event, center, theta)
        flow = flow @ rotation_matrix(theta)
    return event, flow, center


def collate(batch):
    batch = [b for b in batch if b[0].shape[0] > 0]
    if not batch:
        return None
    events, flows, centers = zip(*batch)
    return pad_sequence(events, batch_first=True), torch.stack(flows), torch.stack(centers).T, [len(e) for e in events]
