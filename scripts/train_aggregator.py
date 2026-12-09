"""Train the BlendCNN of the confidence-guided aggregator on MVSEC outdoor_day2.

  python scripts/train_aggregator.py --data_root data/train/outdoor_day2 \
      --local_ckpt checkpoints/lcflow_local.pth --out_dir runs/aggregator
--data_root: the training data of train_local.py (lcflow.train_data.OutdoorDay2). Its slices are
processed in the chunks given by chunk_sizes.npy (consecutive parts of one sequence).
Step 1 runs the frozen local model (stride 3) continuously over all chunks and caches the
upsampled flow + confidence to <out_dir>/cache/flowconf_chunk_<ii>.npy (~1 MB per slice).
Step 2 trains BlendCNN on random pixels: MSE between the blended multi-scale flow and GT.
Checkpoints: <out_dir>/blend_epoch<n>.pth; the paper model is blend_epoch50.pth (= checkpoints/lcflow_blend.pth).
"""
import argparse, os, random, sys
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lcflow.model import LCFlowLocal
from lcflow.aggregator import BlendCNN
from lcflow.train_data import OutdoorDay2

H, W = 260, 346
MAX_EVENTS_PER_GRID = 2000
GRID_BATCH = 1000

p = argparse.ArgumentParser()
p.add_argument('--data_root', required=True)
p.add_argument('--local_ckpt', required=True)
p.add_argument('--out_dir', required=True)
p.add_argument('--skip_cache', action='store_true',
               help='cache already built: skip step 1 (the local model is then not constructed, '
                    'which changes the RNG state used to initialise BlendCNN)')
p.add_argument('--stride', type=int, default=3)
p.add_argument('--reset_dt', type=float, default=0.03)
p.add_argument('--dt_slice', type=float, default=0.0318)
p.add_argument('--num_scales', type=int, default=3, help='scales 1, 2, 4, ...')
p.add_argument('--k_blend', type=int, default=7)
p.add_argument('--lr', type=float, default=1e-4)
p.add_argument('--epochs', type=int, default=50)
p.add_argument('--steps_per_epoch', type=int, default=2000)
p.add_argument('--slices_per_iter', type=int, default=1)
p.add_argument('--samples_per_slice', type=int, default=64)
p.add_argument('--num_workers', type=int, default=4)
p.add_argument('--log_every', type=int, default=100)
p.add_argument('--seed', type=int, default=42)
p.add_argument('--wandb', action='store_true')
a = p.parse_args()

random.seed(a.seed)
np.random.seed(a.seed)
torch.manual_seed(a.seed)
torch.cuda.manual_seed(a.seed)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
cache_dir = os.path.join(a.out_dir, 'cache')
os.makedirs(cache_dir, exist_ok=True)


data = OutdoorDay2(a.data_root)
chunk_start = np.concatenate([[0], np.cumsum(data.chunk_sizes)])


def chunk_ids():
    return range(1, len(data.chunk_sizes) + 1)


def chunk_slices(i):
    return range(chunk_start[i - 1], chunk_start[i])


def cache_path(i):
    return os.path.join(cache_dir, f'flowconf_chunk_{i:02d}.npy')


# ---------------- Step 1: local model -> flow/conf cache ----------------
class CacheBuilder:
    """Strided local inference as used to build the paper's training cache.

    Differs from lcflow.stream.LocalFlowStream only in precision: times are float32 and scaled by
    100 before differencing (the model sees dt*100 directly), and a grid keeps up to 2000 events."""

    def __init__(self, model):
        self.model = model
        k = model.grid_size // 2
        self.k, self.off = k, k
        xs, ys = np.arange(k, W, a.stride), np.arange(k, H, a.stride)
        self.Wg, self.Hg = len(xs), len(ys)
        gx, gy = np.meshgrid(xs, ys)
        self.centers = torch.from_numpy(np.stack([gx.flatten(), gy.flatten()])).float().to(device)
        self.G = self.Hg * self.Wg
        yy, xx = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing='ij')
        nx = 2.0 * (xx - k) / (a.stride * (self.Wg - 1)) - 1.0
        ny = 2.0 * (yy - k) / (a.stride * (self.Hg - 1)) - 1.0
        self.sampling_grid = torch.stack([nx, ny], dim=-1).unsqueeze(0).to(device)
        self.grid_events = torch.full((self.G, MAX_EVENTS_PER_GRID, 4), -1.0, device=device, dtype=torch.float32)
        self.reset()

    def reset(self):
        self.hidden = torch.zeros((self.G, self.model.processor.gru.hidden_size), device=device)
        self.last_t = torch.zeros((self.G,), device=device, dtype=torch.float32)
        self.never_seen = torch.ones((self.G,), dtype=torch.bool, device=device)

    def targets(self, ev):
        x, y = ev[:, 0], ev[:, 1]
        r = int(np.ceil(self.k / a.stride)) + 1
        off = torch.arange(-r, r + 1, device=device)
        ox, oy = torch.meshgrid(off, off, indexing='ij')
        bx = torch.round((x - self.off) / a.stride).long()
        by = torch.round((y - self.off) / a.stride).long()
        tx = bx.unsqueeze(1) + ox.flatten().unsqueeze(0)
        ty = by.unsqueeze(1) + oy.flatten().unsqueeze(0)
        ok = (tx >= 0) & (tx < self.Wg) & (ty >= 0) & (ty < self.Hg)
        cx = self.off + tx * a.stride
        cy = self.off + ty * a.stride
        ok = ok & (torch.abs(x.unsqueeze(1) - cx) <= self.k) & (torch.abs(y.unsqueeze(1) - cy) <= self.k)
        idx = ty * self.Wg + tx
        idx[~ok] = -1
        return idx

    def local(self, seq, centers, lengths, hidden):
        """LCFlowLocal.forward with seq[..., 2] already in dt*100."""
        m = self.model
        x, y, t, p_ = seq[:, :, 0], seq[:, :, 1], seq[:, :, 2], seq[:, :, 3]
        cx, cy = centers[0].unsqueeze(1), centers[1].unsqueeze(1)
        e = torch.stack([2 * (cx - x) / m.grid_size, 2 * (cy - y) / m.grid_size, t, p_], dim=2).float()
        reset = e[:, 0, 2] > a.reset_dt * 100
        hidden[reset] = 0
        e[reset, 0, 2] = 0
        h = m.processor(e, lengths, hidden)
        return m.processor.flow_head(h), m.processor.conf_head(h), h

    @torch.no_grad()
    def step(self, events, first):
        """events (N, 4) float32 of one slice -> (H, W, 3) upsampled flow + conf."""
        ev = torch.from_numpy(events).to(device)
        N = ev.shape[0]
        tgt = self.targets(ev)
        valid = tgt >= 0
        vt = tgt[valid].long()
        vs = torch.arange(N, device=device).unsqueeze(1).expand_as(tgt)[valid].long()
        _, perm = vt.sort(stable=True)
        st = vt[perm]
        new = torch.cat([torch.tensor([True], device=device), st[1:] != st[:-1]])
        gid = torch.cumsum(new, dim=0) - 1
        starts = torch.nonzero(new).flatten()
        pos = (torch.arange(len(st), device=device) - starts[gid])[perm.argsort()].long()
        keep = pos < MAX_EVENTS_PER_GRID
        ge = self.grid_events
        ge[vt[keep], pos[keep]] = ev[vs[keep]]

        lengths = (ge != -1.0).any(dim=2).sum(dim=1)
        lengths_cpu = lengths.cpu()
        empty = lengths == 0
        self.never_seen = self.never_seen & empty
        lengths_cpu[empty.cpu()] = 1

        ts = ge[:, :, 2] * 100
        dt = torch.zeros_like(ts)
        dt[:, 1:] = ts[:, 1:] - ts[:, :-1]
        if first:
            dt[:, 0] = 0.0
        else:
            d0 = ts[:, 0] - self.last_t + 100 * a.dt_slice
            d0[self.last_t == 0.0] = 0.0
            dt[:, 0] = d0
        self.last_t[~empty] = ts[~empty, lengths[~empty] - 1]
        ge[:, :, 2] = torch.clamp(dt, min=0.0)

        flows, confs = [], []
        for j in range(0, self.G, GRID_BATCH):
            f, c, h = self.local(ge[j:j + GRID_BATCH], self.centers[:, j:j + GRID_BATCH],
                                 lengths_cpu[j:j + GRID_BATCH], self.hidden[j:j + GRID_BATCH])
            m = ~empty[j:j + GRID_BATCH]
            self.hidden[j:j + GRID_BATCH][m] = h[m]
            flows.append(f); confs.append(c)
        ge.fill_(-1)
        flow, conf = torch.cat(flows, 0), torch.cat(confs, 0)
        flow[self.never_seen] = 0; conf[self.never_seen] = 0
        flow[empty] = 0; conf[empty] = 0

        f = flow.view(1, self.Hg, self.Wg, 2).permute(0, 3, 1, 2).float()
        c = conf.view(1, self.Hg, self.Wg, 1).permute(0, 3, 1, 2).float()
        v = (c > 1e-6).float()
        kw = dict(mode='bilinear', padding_mode='border', align_corners=True)
        f_up = F.grid_sample(f, self.sampling_grid, **kw)
        c_up = F.grid_sample(c, self.sampling_grid, **kw)
        keep = F.grid_sample(v, self.sampling_grid, **kw) >= 1.0 - 1e-6
        f_up, c_up = f_up * keep, c_up * keep
        return np.concatenate([f_up.squeeze(0).permute(1, 2, 0).cpu().numpy(),
                               c_up.squeeze(0).permute(1, 2, 0).cpu().numpy()], axis=-1)


if not a.skip_cache:
    model = LCFlowLocal(input_dim=4, hidden_dim=256, grid_size=15)
    model.load_state_dict(torch.load(a.local_ckpt))
    model.to(device).eval()
    builder = CacheBuilder(model)
    # The state runs on across chunk boundaries (chunks are consecutive parts of one sequence);
    # only the first dt of each chunk is set to 0. A chunk already in the cache resets the state.
    for i in chunk_ids():
        if os.path.exists(cache_path(i)):
            builder.reset()
            print(f'chunk {i}: cached, skipped')
            continue
        out = []
        for s, t in enumerate(tqdm(chunk_slices(i), desc=f'cache chunk {i}')):
            ev = data.events(t)
            out.append(np.zeros((H, W, 3), np.float32) if ev.shape[0] == 0 else builder.step(ev, first=s == 0))
        np.save(cache_path(i), np.stack(out))
    del model, builder
    torch.cuda.empty_cache()


# ---------------- Step 2: train BlendCNN ----------------
class FlowConfSlices(torch.utils.data.Dataset):
    def __init__(self):
        self.pairs, self.fc = [], {}
        for i in chunk_ids():
            if not os.path.exists(cache_path(i)):
                continue
            self.fc[i] = np.load(cache_path(i), mmap_mode='r')
            self.pairs += [(i, s) for s in range(self.fc[i].shape[0])]
        print(f'{len(self.pairs)} training slices')

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        i, s = self.pairs[idx]
        return torch.from_numpy(np.array(self.fc[i][s])), torch.from_numpy(np.array(data.flows[chunk_start[i - 1] + s]))


if a.wandb:
    import wandb
    wandb.init(project='lcflow-aggregator', config=vars(a))
scales = [2 ** i for i in range(a.num_scales)]
blend = BlendCNN(a.num_scales).to(device)
optimizer = torch.optim.Adam(blend.parameters(), lr=a.lr)
dataset = FlowConfSlices()
sampler = torch.utils.data.RandomSampler(dataset, replacement=True, num_samples=a.steps_per_epoch * a.slices_per_iter)
loader = torch.utils.data.DataLoader(dataset, batch_size=a.slices_per_iter, sampler=sampler,
                                     num_workers=a.num_workers, pin_memory=True)
K, pad = a.k_blend, a.k_blend // 2
oy = torch.arange(K, device=device)
ox = torch.arange(K, device=device)
global_step = 0

for epoch in range(a.epochs):
    sum_loss = sum_base = 0.0
    n_steps = 0
    blend.train()
    for step, (fc, gt) in enumerate(tqdm(loader, desc=f'epoch {epoch + 1}/{a.epochs}', total=a.steps_per_epoch)):
        flow = fc[:, :, :, :2].permute(0, 3, 1, 2).float().to(device, non_blocking=True)
        conf = fc[:, :, :, 2:3].permute(0, 3, 1, 2).float().to(device, non_blocking=True)
        gt = gt.permute(0, 3, 1, 2).float().to(device, non_blocking=True)

        # Per scale: confidence-weighted K x K average, and the raw (flow, conf) at full size.
        scale_flows, raw = [], []
        for s in scales:
            if s == 1:
                f_s, c_s, f_raw, c_raw = flow, conf, flow, conf
            else:
                f_s, c_s = F.avg_pool2d(flow, s), F.avg_pool2d(conf, s)
                f_raw = F.interpolate(f_s, size=(H, W), mode='bilinear', align_corners=True)
                c_raw = F.interpolate(c_s, size=(H, W), mode='bilinear', align_corners=True)
            avg = F.avg_pool2d(f_s * c_s, K, stride=1, padding=pad) / (F.avg_pool2d(c_s, K, stride=1, padding=pad) + 1e-6)
            if s > 1:
                avg = F.interpolate(avg, size=(H, W), mode='bilinear', align_corners=True)
            scale_flows.append(avg)
            raw.append(torch.cat([f_raw, c_raw], dim=1))
        feats = F.pad(torch.cat(raw, dim=1), [pad] * 4, mode='reflect')

        # Sample pixels with a local prediction and GT; K x K patches of the raw features.
        patches, gt_px, sf_px = [], [], [[] for _ in scales]
        for b in range(flow.shape[0]):
            valid = ((conf[b, 0] > 1e-6) & (gt[b, 0] != 0)).nonzero(as_tuple=False)
            n = valid.shape[0]
            if n < 10:
                continue
            yx = valid[torch.randperm(n, device=device)[:min(a.samples_per_slice, n)]]
            ys, xs = yx[:, 0], yx[:, 1]
            y_idx = ys.unsqueeze(1) + oy.unsqueeze(0)
            x_idx = xs.unsqueeze(1) + ox.unsqueeze(0)
            pt = feats[b][:, y_idx.unsqueeze(2).expand(-1, -1, K), x_idx.unsqueeze(1).expand(-1, K, -1)]
            patches.append(pt.permute(1, 0, 2, 3))
            gt_px.append(gt[b, :, ys, xs].T)
            for si in range(len(scales)):
                sf_px[si].append(scale_flows[si][b, :, ys, xs].T)
        if not patches:
            continue
        patches, gt_px = torch.cat(patches), torch.cat(gt_px)
        sf_px = [torch.cat(x) for x in sf_px]

        w = blend(patches)
        pred = sum(w[:, si:si + 1] * sf_px[si] for si in range(len(scales)))
        loss = F.mse_loss(pred, gt_px)
        base_loss = F.mse_loss(sum(sf_px) / len(scales), gt_px)  # plain mean over scales, for reference
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        sum_loss += loss.item(); sum_base += base_loss.item()
        n_steps += 1
        global_step += 1
        if global_step % a.log_every == 0:
            print(f'step {global_step} loss {loss.item()!r} mean-of-scales {base_loss.item()!r}')
            if a.wandb:
                wandb.log({'train_loss': loss.item(), 'baseline_loss': base_loss.item(), 'step': global_step})

    print(f'epoch {epoch + 1}: loss {sum_loss / max(n_steps, 1):.6f}  mean-of-scales {sum_base / max(n_steps, 1):.6f}')
    torch.save(blend.state_dict(), os.path.join(a.out_dir, f'blend_epoch{epoch + 1}.pth'))
