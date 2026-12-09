import cv2
import numpy as np


def flow_to_bgr(flow, mag_gain=1500):
    """(H, W, 2) flow -> BGR image (hue = direction, value = magnitude)."""
    h, w = flow.shape[:2]
    hsv = np.zeros((h, w, 3), dtype=np.uint8)
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv[..., 0] = (ang * 180 / np.pi / 2).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip(mag * mag_gain, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def conf_to_bgr(conf):
    """(H, W) confidence in [0, 1] -> JET colormap, black where there is no estimate."""
    out = np.zeros(conf.shape + (3,), dtype=np.uint8)
    m = conf > 0
    if m.any():
        out[m] = cv2.applyColorMap((conf[m] * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_JET).squeeze(1)
    return out
