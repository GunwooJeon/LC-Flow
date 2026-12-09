"""LC-Flow local estimator: a GRU per local grid, with flow and confidence heads.

Parameter names match the released checkpoints (load with strict=True).
"""
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

T_SCALE = 100.0  # event time embedding: dt * 100 (dt in seconds)


class CTGRUGridProcessor(nn.Module):
    def __init__(self, input_dim, hidden_dim, *, grid_size):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.grid_size = grid_size
        self.flow_head = nn.Sequential(
            nn.Linear(hidden_dim, 64), nn.ReLU(inplace=True),
            nn.Linear(64, 2))
        self.conf_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 2, hidden_dim // 4), nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 4, hidden_dim // 8), nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 8, hidden_dim // 16), nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 16, 1), nn.Sigmoid())
        # Unused in the paper model; kept so released checkpoints load with strict=True.
        self.embed_mlp = nn.Sequential(nn.Linear(4, 64), nn.ReLU(inplace=True), nn.Linear(64, 64))

    def forward(self, x_seq, lengths, hidden):
        packed = pack_padded_sequence(x_seq, lengths, batch_first=True, enforce_sorted=False)
        _, h_n = self.gru(packed, hidden.unsqueeze(0))
        return h_n.squeeze(0)


class LCFlowLocal(nn.Module):
    """Per-grid recurrent estimator.

    Input events per grid: (x, y, dt, p), where dt is the time since the previous event
    of the same grid. The hidden state is reset when dt exceeds `reset_dt` seconds.
    """

    def __init__(self, input_dim=4, hidden_dim=256, grid_size=15, reset_dt=0.03):
        super().__init__()
        self.grid_size = grid_size
        self.reset_dt = reset_dt
        self.processor = CTGRUGridProcessor(input_dim, hidden_dim, grid_size=grid_size)

    def embed_batch(self, events, centers):
        x, y, t, p = events[:, :, 0], events[:, :, 1], events[:, :, 2], events[:, :, 3]
        cx, cy = centers[0].unsqueeze(1), centers[1].unsqueeze(1)
        dx = 2 * (cx - x) / self.grid_size
        dy = 2 * (cy - y) / self.grid_size
        return torch.stack([dx, dy, t * T_SCALE, p], dim=2).float()

    def forward(self, raw_events, grid_centers, lengths, hidden):
        """`hidden` is updated in place where the reset rule fires (same as the paper code)."""
        embedded = self.embed_batch(raw_events, grid_centers)
        reset = embedded[:, 0, 2] > self.reset_dt * T_SCALE
        hidden[reset] = 0
        embedded[reset, 0, 2] = 0
        h = self.processor(embedded, lengths, hidden)
        return self.processor.flow_head(h), self.processor.conf_head(h), h


def load_local_model(ckpt, device='cuda', **kw):
    model = LCFlowLocal(**kw)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    return model.to(device).eval()
