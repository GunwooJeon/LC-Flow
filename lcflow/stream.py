"""Continuous local inference over an event stream.

Each grid keeps its GRU hidden state and last event time across calls, so the stream can be
fed in chunks of any size. A chunk only schedules computation; it is not an accumulation window.
"""
import numpy as np
import torch

H, W = 260, 346


class LocalFlowStream:
    def __init__(self, model, stride=1, height=H, width=W, max_events_per_grid=400,
                 batch_size=1024, device='cuda'):
        """stride=1: one grid per pixel (sparse local flow).
        stride>1: grids every `stride` px starting at grid_size//2 (input to the aggregator)."""
        self.model, self.device = model, device
        self.H, self.W = height, width
        self.k = model.grid_size // 2
        self.stride = stride
        self.offset = 0 if stride == 1 else self.k
        xs = np.arange(self.offset, width, stride)
        ys = np.arange(self.offset, height, stride)
        self.Wg, self.Hg = len(xs), len(ys)
        gx, gy = np.meshgrid(xs, ys)
        self.centers = torch.from_numpy(np.stack([gx.flatten(), gy.flatten()])).float().to(device)
        self.G = self.Hg * self.Wg
        self.max_events = max_events_per_grid
        self.batch_size = batch_size
        self.hidden_dim = model.processor.gru.hidden_size
        self.reset()

    def reset(self):
        self.hidden = torch.zeros((self.G, self.hidden_dim), device=self.device)
        self.last_t = torch.zeros((self.G,), device=self.device, dtype=torch.float64)
        self.first = True

    def _targets(self, ev):
        """For each event, indices of the grids whose (2k+1)^2 window contains it (-1 = none)."""
        x, y = ev[:, 0], ev[:, 1]
        r = int(np.ceil(self.k / self.stride)) + 1
        off = torch.arange(-r, r + 1, device=self.device)
        ox, oy = torch.meshgrid(off, off, indexing='ij')
        bx = torch.round((x - self.offset) / self.stride).long()
        by = torch.round((y - self.offset) / self.stride).long()
        tx = bx.unsqueeze(1) + ox.flatten().unsqueeze(0)
        ty = by.unsqueeze(1) + oy.flatten().unsqueeze(0)
        ok = (tx >= 0) & (tx < self.Wg) & (ty >= 0) & (ty < self.Hg)
        cx = self.offset + tx * self.stride
        cy = self.offset + ty * self.stride
        ok &= (torch.abs(x.unsqueeze(1) - cx) <= self.k) & (torch.abs(y.unsqueeze(1) - cy) <= self.k)
        idx = ty * self.Wg + tx
        idx[~ok] = -1
        return idx

    @torch.no_grad()
    def step(self, events):
        """events: (N, 4) array (x, y, t, p), t in seconds, sorted by time.
        Returns flow (G, 2) and confidence (G, 1); grids with no event in this chunk are 0."""
        if events.shape[0] == 0:
            return (torch.zeros((self.G, 2), device=self.device),
                    torch.zeros((self.G, 1), device=self.device))
        ev = torch.from_numpy(events).to(self.device)
        N = ev.shape[0]

        # Scatter events into per-grid sequences, keeping event order inside each grid.
        tgt = self._targets(ev)
        valid = tgt >= 0
        vt = tgt[valid].long()
        vs = torch.arange(N, device=self.device).unsqueeze(1).expand_as(tgt)[valid].long()
        _, perm = vt.sort(stable=True)
        st = vt[perm]
        new = torch.cat([torch.tensor([True], device=self.device), st[1:] != st[:-1]])
        gid = torch.cumsum(new, 0) - 1
        starts = torch.nonzero(new).flatten()
        pos = (torch.arange(len(st), device=self.device) - starts[gid])[perm.argsort()].long()
        keep = pos < self.max_events
        seq = torch.full((self.G, self.max_events, 4), -1.0, device=self.device, dtype=torch.float64)
        seq[vt[keep], pos[keep]] = ev[vs[keep]]

        lengths = (seq != -1.0).any(dim=2).sum(dim=1)
        empty = lengths == 0
        lengths_cpu = lengths.cpu()
        lengths_cpu[empty.cpu()] = 1

        # Absolute time -> time since the previous event of the same grid (across chunks).
        ts = seq[:, :, 2]
        dt = torch.zeros_like(ts)
        dt[:, 1:] = ts[:, 1:] - ts[:, :-1]
        if self.first:
            dt[:, 0] = 0.0
        else:
            d0 = ts[:, 0] - self.last_t
            d0[self.last_t == 0.0] = 0.0
            dt[:, 0] = d0
        self.last_t[~empty] = ts[~empty, lengths[~empty] - 1]
        seq[:, :, 2] = torch.clamp(dt, min=0.0)
        self.first = False

        flows, confs = [], []
        B = self.batch_size
        for i in range(0, self.G, B):
            hb = self.hidden[i:i + B]  # view: the reset rule writes into self.hidden
            f, c, h = self.model(seq[i:i + B], self.centers[:, i:i + B], lengths_cpu[i:i + B], hb)
            m = ~empty[i:i + B]
            self.hidden[i:i + B][m] = h[m]
            flows.append(f); confs.append(c)
        flow = torch.cat(flows, 0)
        conf = torch.cat(confs, 0)
        flow[empty] = 0
        conf[empty] = 0
        return flow, conf
