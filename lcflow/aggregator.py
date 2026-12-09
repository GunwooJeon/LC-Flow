"""Confidence-guided multi-scale aggregation: sparse grid flow -> dense flow field.

1. Bilinear upsampling of grid flow/confidence (a pixel is kept only if all 4 neighbouring grids are valid).
2. Per scale s in {1, 2, 4}: confidence-weighted K x K average.
3. BlendCNN predicts per-pixel softmax weights over scales from K x K patches of (flow, conf).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BlendCNN(nn.Module):
    def __init__(self, n_scales):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3 * n_scales, 32, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
            nn.Linear(64, 32), nn.ReLU(inplace=True),
            nn.Linear(32, n_scales))

    def forward(self, patches):
        return F.softmax(self.net(patches), dim=1)


class Aggregator(nn.Module):
    def __init__(self, stream, num_scales=3, k_blend=7, patch_batch=8192):
        """`stream`: the strided LocalFlowStream whose grid outputs are aggregated."""
        super().__init__()
        self.H, self.W = stream.H, stream.W
        self.Hg, self.Wg = stream.Hg, stream.Wg
        self.scales = [2 ** i for i in range(num_scales)]
        self.K = k_blend
        self.patch_batch = patch_batch
        self.blend = BlendCNN(num_scales)
        yy, xx = torch.meshgrid(torch.arange(self.H, dtype=torch.float32),
                                torch.arange(self.W, dtype=torch.float32), indexing='ij')
        s, o = stream.stride, stream.offset
        nx = 2.0 * (xx - o) / (s * (self.Wg - 1)) - 1.0
        ny = 2.0 * (yy - o) / (s * (self.Hg - 1)) - 1.0
        self.register_buffer('sampling_grid', torch.stack([nx, ny], dim=-1).unsqueeze(0), persistent=False)

    def load_blend(self, ckpt, device='cuda'):
        self.blend.load_state_dict(torch.load(ckpt, map_location=device))
        return self

    def upsample(self, flow, conf):
        f = flow.view(1, self.Hg, self.Wg, 2).permute(0, 3, 1, 2).float()
        c = conf.view(1, self.Hg, self.Wg, 1).permute(0, 3, 1, 2).float()
        v = (c > 1e-6).float()
        kw = dict(mode='bilinear', padding_mode='border', align_corners=True)
        f_up = F.grid_sample(f, self.sampling_grid, **kw)
        c_up = F.grid_sample(c, self.sampling_grid, **kw)
        keep = F.grid_sample(v, self.sampling_grid, **kw) >= 1.0 - 1e-6
        return f_up * keep, c_up * keep

    @torch.no_grad()
    def forward(self, flow, conf):
        """flow (G, 2), conf (G, 1) from the strided stream -> dense flow (H, W, 2), conf (H, W, 1)."""
        f_up, c_up = self.upsample(flow, conf)
        K, pad = self.K, self.K // 2
        size = (self.H, self.W)

        scale_flows, raw = [], []
        for s in self.scales:
            f_s, c_s = (f_up, c_up) if s == 1 else (F.avg_pool2d(f_up, s), F.avg_pool2d(c_up, s))
            avg = F.avg_pool2d(f_s * c_s, K, stride=1, padding=pad) / (F.avg_pool2d(c_s, K, stride=1, padding=pad) + 1e-6)
            if s > 1:
                avg = F.interpolate(avg, size=size, mode='bilinear', align_corners=True)
                raw.append(torch.cat([F.interpolate(f_s, size=size, mode='bilinear', align_corners=True),
                                      F.interpolate(c_s, size=size, mode='bilinear', align_corners=True)], dim=1))
            else:
                raw.append(torch.cat([f_up, c_up], dim=1))
            scale_flows.append(avg)

        feats = F.pad(torch.cat(raw, dim=1), [pad] * 4, mode='reflect')
        C = feats.shape[1]
        patches = feats.unfold(2, K, 1).unfold(3, K, 1).contiguous().view(-1, C, K, K)
        w = torch.cat([self.blend(patches[i:i + self.patch_batch])
                       for i in range(0, patches.shape[0], self.patch_batch)], dim=0)
        w = w.view(1, self.H, self.W, len(self.scales)).permute(0, 3, 1, 2)
        dense = sum(w[:, i:i + 1] * scale_flows[i] for i in range(len(self.scales)))
        return dense[0].permute(1, 2, 0), c_up[0].permute(1, 2, 0)
