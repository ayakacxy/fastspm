"""SPM-style Fourier slice timing correction for a single fMRI run."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import get_num_threads


def correct_slice_timing(data, tr_seconds, slice_times_seconds, reference_time_seconds, *, slice_axis=2):
    """Correct a 4D run using acquisition times in seconds and SPM's FFT extension."""
    image = np.asarray(data)
    if image.ndim != 4 or any(size == 0 for size in image.shape):
        raise ValueError("The input must be a nonempty (X, Y, Z, T) array.")
    if slice_axis not in (0, 1, 2):
        raise ValueError("The slice axis must be 0, 1, or 2.")
    if not np.isfinite(tr_seconds) or tr_seconds <= 0:
        raise ValueError("TR must be finite and positive.")
    times = np.asarray(slice_times_seconds, dtype=np.float64)
    if times.shape != (image.shape[slice_axis],):
        raise ValueError("Provide one acquisition time per slice.")
    if not np.all(np.isfinite(times)) or np.any(times < 0) or np.any(times > tr_seconds):
        raise ValueError("Slice times must be finite and within the TR.")
    if not np.isfinite(reference_time_seconds) or not 0 <= reference_time_seconds <= tr_seconds:
        raise ValueError("The reference time must be within the TR.")

    moved = np.moveaxis(image, slice_axis, 0)
    result = np.empty(moved.shape, dtype=np.float64)
    n_slices = moved.shape[0]
    n_volumes = image.shape[3]
    n_fft = 1 << n_volumes.bit_length()
    pad = n_fft - n_volumes
    # MATLAB's linspace returns the endpoint for a one-element extension.
    weights = np.linspace(0, 1, pad) if pad > 1 else np.ones(1)
    one_minus_weights = 1.0 - weights
    frequency = np.fft.rfftfreq(n_fft)

    def process_slice(index):
        frame = np.asarray(moved[index], dtype=np.float64)
        padded = np.empty((*frame.shape[:-1], n_fft), dtype=np.float64)
        padded[..., :n_volumes] = frame
        padded[..., n_volumes:] = frame[..., -1, None] * one_minus_weights + frame[..., :1] * weights
        shift = (times[index] - reference_time_seconds) / tr_seconds
        phase = np.exp(-2j * np.pi * shift * frequency)
        result[index] = np.fft.irfft(np.fft.rfft(padded, axis=-1) * phase, n=n_fft, axis=-1)[..., :n_volumes]

    workers = min(get_num_threads(), n_slices)
    if workers <= 1 or moved.size < 65536:
        for index in range(n_slices):
            process_slice(index)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(process_slice, range(n_slices)))
    return np.moveaxis(result, 0, slice_axis)
