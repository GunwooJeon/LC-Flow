"""Train the local estimator (GRU per grid + flow / confidence heads) on MVSEC outdoor_day2.

  python scripts/train_local.py --train_dir data/train/outdoor_day2 --out_dir runs/local --max_iter 450000
Stage 1 (first --warmstart_iter iterations): EPE loss only.
Stage 2: unified loss  mean(EPE * c - lambda_conf * log c).
Checkpoints <out_dir>/{warmstart,withconf}_<epoch>_<iter>.pth every --save_every iterations.
The paper model is withconf_0_450000.pth (= checkpoints/lcflow_local.pth).
"""
import argparse, os, random, sys
import numpy as np
import torch
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader
from tqdm import tqdm
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lcflow.model import LCFlowLocal
from lcflow.train_data import TrainGrids, collate

p = argparse.ArgumentParser()
p.add_argument('--train_dir', required=True, help='data/train/outdoor_day2 (see lcflow.train_data.OutdoorDay2)')
p.add_argument('--out_dir', required=True)
p.add_argument('--grid_size', type=int, default=15)
p.add_argument('--hidden_dim', type=int, default=256)
p.add_argument('--epochs', type=int, default=4)
p.add_argument('--max_iter', type=int, default=-1, help='stop after this iteration (inclusive) of the first epoch')
p.add_argument('--batch_size', type=int, default=512)
p.add_argument('--num_workers', type=int, default=14, help='changes the augmentation draws (per-worker seeds)')
p.add_argument('--lr', type=float, default=5e-4)
p.add_argument('--warmstart_iter', type=int, default=20000)
p.add_argument('--lambda_conf', type=float, default=0.2)
p.add_argument('--dt_slice', type=float, default=0.0318, help='slice interval of the training data (s)')
p.add_argument('--max_history', type=int, default=10, help='train history: 1..N slices')
p.add_argument('--save_every', type=int, default=10000)
p.add_argument('--log_every', type=int, default=100)
p.add_argument('--seed', type=int, default=42)
p.add_argument('--wandb', action='store_true')
a = p.parse_args()

random.seed(a.seed)
np.random.seed(a.seed)
torch.manual_seed(a.seed)
torch.cuda.manual_seed(a.seed)
os.makedirs(a.out_dir, exist_ok=True)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if a.wandb:
    import wandb
    wandb.init(project='lcflow-local', config=vars(a))


def log(d):
    if a.wandb:
        wandb.log(d)


trainset = TrainGrids(a.train_dir, a.grid_size, a.dt_slice, a.max_history)
train_loader = DataLoader(trainset, batch_size=a.batch_size, shuffle=True, collate_fn=collate,
                          num_workers=a.num_workers, persistent_workers=a.num_workers > 0, pin_memory=True)

model = LCFlowLocal(input_dim=4, hidden_dim=a.hidden_dim, grid_size=a.grid_size)
optimizer = torch.optim.Adam(model.parameters(), lr=a.lr)  # conf_head gets no gradient in stage 1
model.to(device)


def forward(events, centers, lengths):
    """Each sample starts from a zero state (no reset rule: the first dt of a sample is 0)."""
    x = model.embed_batch(events, centers)
    _, h = model.processor.gru(pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False))
    h = h.squeeze(0)
    return model.processor.flow_head(h), model.processor.conf_head(h)


def epe(pred, target):
    return torch.norm(pred - target, dim=-1)


for epoch in range(a.epochs):
    model.train()
    total_loss = 0.0
    for i, batch in enumerate(tqdm(train_loader, desc=f'epoch {epoch}')):
        if a.max_iter > 0 and i > a.max_iter:
            sys.exit(0)
        if batch is None:
            continue
        ev, flow, c, lengths = batch
        ev, flow, c = ev.to(device), flow.to(device), c.to(device)

        if epoch == 0 and i < a.warmstart_iter:  # stage 1: flow only
            optimizer.zero_grad()
            pred, _ = forward(ev, c, lengths)
            loss = epe(pred, flow).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10)
            optimizer.step()
            mode, ckpt = 'warmup', f'warmstart_{epoch}_{i}.pth'
        else:  # stage 2: unified loss, optimum c* = lambda_conf / EPE
            optimizer.zero_grad()
            pred, conf = forward(ev, c, lengths)
            if torch.isnan(pred).any() or torch.isnan(conf).any():
                print(f'iter {i}: NaN output, skipped')
                continue
            cc = conf.squeeze().clamp(1e-6, 1 - 1e-6)
            loss = (epe(pred, flow) * cc - a.lambda_conf * torch.log(cc)).mean()
            if torch.isnan(loss) or loss > 20:
                print(f'iter {i}: loss {loss.item()}, skipped')
                optimizer.zero_grad(set_to_none=True)
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5)
            optimizer.step()
            total_loss += loss.item()
            mode, ckpt = 'unified', f'withconf_{epoch}_{i}.pth'

        if i % a.log_every == 0:
            print(f'epoch {epoch} iter {i} {mode} loss {loss.item()!r}')
        log({f'train/{mode}_loss': loss.item(), 'train/iter': i, 'epoch': epoch})
        if i % a.save_every == 0 or (mode == 'unified' and i == len(train_loader) - 1):
            torch.save(model.state_dict(), os.path.join(a.out_dir, ckpt))

    print(f'[epoch {epoch}] mean unified loss {total_loss / len(train_loader):.4f}')
    torch.save(model.state_dict(), os.path.join(a.out_dir, f'withconf_{epoch}_end.pth'))
