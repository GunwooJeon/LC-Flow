"""MVSEC flow metrics (EPE, %Out, PEE) under the standard EV-FlowNet protocol.

Evaluated pixels: valid, non-zero GT flow and at least one event in the frame window.
Outdoor sequences ignore rows >= 190 (car hood). Inputs are 256x256 centre crops.
"""
import numpy as np

H, W = 260, 346
CROP = (slice(2, 258), slice(45, 301))  # 256x256 centre crop


def frame_errors(gt, pred, event_mask, is_car=False):
    rows = 190 if is_car else gt.shape[0]
    gt, pred, event_mask = gt[:rows], pred[:rows], event_mask[:rows]
    valid = event_mask & np.isfinite(gt).all(-1) & (np.linalg.norm(gt, axis=-1) > 0)
    g, p = gt[valid], pred[valid]
    ee = np.linalg.norm(g - p, axis=-1)
    epe = ee.mean()
    out = 1.0 - float((ee < 3.0).sum()) / (ee.shape[0] + 1e-5)
    dot = (p * g).sum(-1)
    pn = np.linalg.norm(p, axis=-1)
    pee = np.abs(dot / (pn + 1e-7) - pn).mean()
    return epe, out, pee


def to_full_res(pred):
    """(260*346, 2) or (260, 346, 2) -> (260, 346, 2)."""
    return np.asarray(pred, dtype=np.float32).reshape(H, W, 2)


def evaluate(pred_seq, eval_data, pred_start_image, is_car=False, scale=1.0):
    """pred_seq[k] is the flow from image (k + pred_start_image) to the next image."""
    epe, out, pee = [], [], []
    for gt, mask, img in zip(eval_data['gt_flow'], eval_data['event_mask'], eval_data['image_idx']):
        pred = to_full_res(pred_seq[img - pred_start_image])[CROP] * scale
        e, o, p = frame_errors(gt, pred, mask, is_car)
        epe.append(e); out.append(o); pee.append(p)
    return dict(EPE=float(np.mean(epe)), Out=100 * float(np.mean(out)), PEE=float(np.mean(pee)), n=len(epe))
