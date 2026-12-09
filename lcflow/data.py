"""MVSEC event slices used in the paper.

event_list_<seq>.npy: object array, one (N, 4) array per image interval, columns (t, x, y, p).
Slice k covers image (k + FIRST_IMAGE) -> (k + FIRST_IMAGE + 1) of davis/left/image_raw_ts.
"""
import numpy as np

FIRST_IMAGE = 21
SEQUENCES = ['outdoor_day1', 'indoor_flying1', 'indoor_flying2', 'indoor_flying3']

# The model is trained at the indoor frame interval. Outdoor_day1 frames are shorter,
# so predicted displacements are rescaled by the interval ratio.
DT_INDOOR = 0.03185936516886456
DT_OUTDOOR = 0.02194129426523191


def flow_scale(seq):
    return DT_OUTDOOR / DT_INDOOR if seq.startswith('outdoor') else 1.0


def max_events_per_grid(seq, stride):
    """Per-grid event buffer used in the paper runs."""
    if seq.startswith('outdoor'):
        return 1300 if stride == 1 else 1400
    return 400


def load_slices(path):
    slices = np.load(path, allow_pickle=True)
    for s in slices:
        yield s[:, [1, 2, 0, 3]] if s.shape[0] else s  # -> (x, y, t, p)
