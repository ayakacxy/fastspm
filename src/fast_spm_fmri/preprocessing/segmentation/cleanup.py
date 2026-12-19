"""Six-class red-black MRF and SPM clean_gwc brain extraction."""
import numpy as np
from ...kernels.segmentation.cleanup import (
    _sweep,
    _grow,
    _finish,
)




def clean_tissues(p, affine, mrf=1., cleanup=1):
    q = np.zeros(p.shape, np.uint8)
    weight = (mrf / np.sum(affine[:3,:3]**2, axis=0)).astype(np.float32)
    dirty = np.empty(p.shape[:3], dtype=np.bool_)
    for iteration in range(10 if mrf else 1):
        first = iteration == 0
        if _sweep(p, q, weight, 0, dirty, first) + _sweep(p, q, weight, 1, dirty, first) == 0:
            break
    if cleanup:
        b = q[...,1].copy()
        tmp = np.empty(b.shape, np.int16)
        buf = np.empty_like(tmp)
        tissue = np.add(q[...,0], q[...,1], dtype=np.int16)
        threshold = 51 if cleanup == 2 else 38
        for phase in range(2):
            if phase:
                brain = b.copy()
                tissue += q[...,2]
            np.minimum(tissue, 255, out=tissue)
            for step in range(32):
                level = 153 if phase == 0 and step < 2 else threshold
                if not _grow(b, tissue, tmp, buf, level) and level == threshold:
                    break
        _finish(q, brain, b)
    return q
