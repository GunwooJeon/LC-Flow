import json, os
import numpy as np


class SequenceWriter:
    """Writes per-slice arrays straight to .npy on disk (outdoor_day1 does not fit in RAM)."""

    def __init__(self, out_dir, name, n, shape, first_image):
        os.makedirs(out_dir, exist_ok=True)
        self.arr = np.lib.format.open_memmap(os.path.join(out_dir, f'{name}.npy'), mode='w+',
                                             dtype=np.float32, shape=(n,) + tuple(shape))
        self.i = 0
        meta = os.path.join(out_dir, 'meta.json')
        m = json.load(open(meta)) if os.path.exists(meta) else {}
        m['first_image'] = int(first_image)
        json.dump(m, open(meta, 'w'), indent=1)

    def append(self, x):
        self.arr[self.i] = x
        self.i += 1

    def close(self):
        self.arr.flush()
        del self.arr
