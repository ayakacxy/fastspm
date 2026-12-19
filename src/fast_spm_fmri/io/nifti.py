"""Load scaled NIfTI data and preserve geometry and timing on write."""

from dataclasses import dataclass
import operator
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import nibabel as nib
from nibabel.spatialimages import HeaderDataError
import numpy as np
from ..kernels.array_ops import _copy_to_fortran_3d, _copy_to_fortran_4d
from .geometry import validate_affine


def to_fortran_parallel(array):
    """Return an F-contiguous view or parallel-copied array without dtype change."""
    if array.flags.f_contiguous:
        return array
    if array.ndim == 3 and array.size >= 65536 and array.dtype.isnative and array.dtype.kind in "fiu":
        out = np.empty(array.shape, dtype=array.dtype, order="F")
        _copy_to_fortran_3d(array, out)
        return out
    if array.ndim == 4 and array.size >= 65536 and array.dtype.isnative and array.dtype.kind in "fiu":
        out = np.empty(array.shape, dtype=array.dtype, order="F")
        _copy_to_fortran_4d(array, out)
        return out
    return np.asfortranarray(array)


def write_uncompressed_nifti(path, image, data):
    """Write a native-endian uncompressed NIfTI directly from an F-contiguous buffer."""
    staged = to_fortran_parallel(data)
    with Path(path).open("wb") as stream:
        image.header.write_to(stream)
        stream.write(memoryview(staged.T).cast("B"))


AffinePreference = Literal["auto", "sform", "qform"]
AffineSource = Literal["sform", "qform", "fallback"]
NiftiImage = nib.Nifti1Image | nib.Nifti2Image

_SPATIAL_SCALE = {"meter": 1000.0, "mm": 1.0, "micron": 0.001, "unknown": 1.0}
_TEMPORAL_SCALE = {"sec": 1.0, "msec": 0.001, "usec": 0.000001}


@dataclass(frozen=True)
class NiftiMetadata:
    """Original header geometry, units and data proxy scaling."""

    affine_source: AffineSource
    qform: np.ndarray | None
    qform_code: int
    sform: np.ndarray | None
    sform_code: int
    spatial_unit: str
    temporal_unit: str
    tr_seconds: float | None
    slope: float
    intercept: float


@dataclass(frozen=True)
class NiftiVolume:
    """An on-disk 3D or 4D NIfTI with a zero-based world-mm affine."""

    path: Path
    affine: np.ndarray
    metadata: NiftiMetadata
    _image: NiftiImage

    @property
    def shape(self):
        return self._image.shape

    @property
    def header(self):
        return self._image.header.copy()

    @property
    def data_dtype(self):
        """The on-disk storage dtype before slope and intercept are applied."""
        return np.dtype(self._image.get_data_dtype())

    @property
    def tr_seconds(self):
        return self.metadata.tr_seconds

    def save_registered(self, path, affine, *, unscaled=None):
        """Update only the sform of a staged copy, retaining native units and qform."""
        path = Path(path)
        matrix = validate_affine(affine).copy()
        matrix[:3] /= _SPATIAL_SCALE[self.metadata.spatial_unit]
        if unscaled is None:
            unscaled = np.asanyarray(self._image.dataobj.get_unscaled())
        staged = type(self._image)(unscaled, None, header=self.header)
        staged.set_sform(matrix, code=2)
        staged.header.set_slope_inter(self.metadata.slope, self.metadata.intercept)
        if path.suffix == ".nii" and unscaled.dtype == staged.get_data_dtype() and unscaled.dtype.isnative:
            write_uncompressed_nifti(path, staged, unscaled)
        else:
            nib.save(staged, path)

    def frame(self, index=0, *, dtype=np.float64):
        """Read one scaled XYZ frame without caching the full time series."""
        index = operator.index(index)
        frame_count = self.shape[3] if len(self.shape) == 4 else 1
        if not 0 <= index < frame_count:
            raise IndexError(f"Frame index {index} is outside [0, {frame_count}).")
        if len(self.shape) == 3:
            return np.asarray(self._image.dataobj, dtype=dtype)
        return np.asarray(self._image.dataobj[..., index], dtype=dtype)

    def frames(self, start=0, stop=None, *, dtype=np.float64):
        """Read a contiguous range of scaled frames in XYZ-by-time order."""
        start = operator.index(start)
        frame_count = self.shape[3] if len(self.shape) == 4 else 1
        stop = frame_count if stop is None else operator.index(stop)
        if not 0 <= start < stop <= frame_count:
            raise IndexError(f"Frame range [{start}, {stop}) is outside [0, {frame_count}).")
        if len(self.shape) == 3:
            return self.frame(dtype=dtype)[..., None]
        return np.asarray(self._image.dataobj[..., start:stop], dtype=dtype)


def _open_image(path):
    image = nib.load(path, mmap="r", keep_file_open=True)
    if not isinstance(image, (nib.Nifti1Image, nib.Nifti2Image)):
        raise ValueError(f"Expected a single-file NIfTI image: {path}")
    return image


def _read_only(array):
    if array is not None:
        array.setflags(write=False)
    return array


def _valid_form(affine):
    try:
        return validate_affine(affine) if affine is not None else None
    except ValueError:
        return None


def _millimetre_affine(affine, spatial_unit):
    matrix = affine.copy()
    matrix[:3, :] *= _SPATIAL_SCALE[spatial_unit]
    return matrix


def _geometry(image, affine_preference):
    if affine_preference not in ("auto", "qform", "sform"):
        raise ValueError("Affine preference must be 'auto', 'sform' or 'qform'.")
    header = image.header
    sform, sform_code = header.get_sform(coded=True)
    qform_code = int(header["qform_code"])
    try:
        qform, _ = header.get_qform(coded=True)
    except (HeaderDataError, ValueError):
        qform = None
    forms = {"sform": _valid_form(sform), "qform": _valid_form(qform)}
    if affine_preference == "auto":
        for source in ("sform", "qform"):
            if forms[source] is not None:
                break
        else:
            if sform_code or qform_code:
                raise ValueError("All coded NIfTI affines are invalid.")
            source = "fallback"
    else:
        source = affine_preference
        if forms[source] is None:
            raise ValueError(f"The requested NIfTI {source} is missing or invalid.")
    affine = validate_affine(header.get_base_affine()) if source == "fallback" else forms[source]
    spatial_unit, temporal_unit = header.get_xyzt_units()
    return (
        _read_only(_millimetre_affine(affine, spatial_unit)),
        source,
        _read_only(qform),
        qform_code,
        _read_only(sform),
        sform_code,
        spatial_unit,
        temporal_unit,
    )


def _repetition_time(image, temporal_unit):
    if len(image.shape) != 4 or temporal_unit not in _TEMPORAL_SCALE:
        return None
    spacing = float(image.header.get_zooms()[3])
    if not np.isfinite(spacing) or spacing <= 0:
        return None
    return spacing * _TEMPORAL_SCALE[temporal_unit]


def resolve_frame_window(total_frames, *, drop_first=0, drop_last=0, min_frames=2):
    """Validate drop_first/drop_last and return the kept half-open frame range (start, stop)."""
    total = operator.index(total_frames)
    first = operator.index(drop_first)
    last = operator.index(drop_last)
    minimum = operator.index(min_frames)
    if first < 0 or last < 0:
        raise ValueError(f"drop_first ({first}) and drop_last ({last}) must be non-negative integers.")
    stop = total - last
    kept = stop - first
    if kept < minimum:
        raise ValueError(
            f"Cannot keep at least {minimum} frames from {total} total frames "
            f"with drop_first={first} and drop_last={last} (kept={kept})."
        )
    return first, stop


def _check_volume_shape(shape):
    if len(shape) not in (3, 4) or min(shape) < 1:
        raise ValueError(f"Expected a nonempty 3D or 4D volume, got shape {shape}.")


def load_nifti(path, *, affine_preference: AffinePreference = "auto") -> NiftiVolume:
    """Load a NIfTI header and proxy, preferring coded sform over coded qform.

    An unknown spatial unit is interpreted as mm, as SPM does. A TR in seconds
    is reported only if the temporal unit and spacing are available.
    """
    path = Path(path)
    image = _open_image(path)
    _check_volume_shape(image.shape)
    affine, source, qform, qform_code, sform, sform_code, spatial_unit, temporal_unit = _geometry(
        image, affine_preference
    )
    metadata = NiftiMetadata(
        source, qform, qform_code, sform, sform_code, spatial_unit, temporal_unit,
        _repetition_time(image, temporal_unit), float(image.dataobj.slope), float(image.dataobj.inter),
    )
    return NiftiVolume(path, affine, metadata, image)


def load_deformation(path, *, affine_preference: AffinePreference = "auto", dtype=np.float32):
    """Read SPM XYZ1-by-3 or XYZ-by-3 coordinates and the grid affine.

    Field values are absolute source-world coordinates in mm. Only the grid
    affine is converted according to the header's spatial unit.
    """
    image = _open_image(Path(path))
    if min(image.shape, default=0) < 1:
        raise ValueError("The deformation grid is empty.")
    if len(image.shape) == 5 and image.shape[3:] == (1, 3):
        coordinates = image.dataobj[..., 0, :]
    elif len(image.shape) == 4 and image.shape[3] == 3:
        coordinates = image.dataobj
    else:
        raise ValueError(f"Expected an XYZ-by-1-by-3 or XYZ-by-3 deformation, got {image.shape}.")
    affine, *_ = _geometry(image, affine_preference)
    return np.asarray(coordinates, dtype=dtype), affine


def _set_output_forms(image, affine, like, space_code):
    if like is not None and space_code is None:
        metadata = like.metadata
        qform = _valid_form(metadata.qform)
        sform = _valid_form(metadata.sform)
        selected = sform if sform is not None else qform
        if selected is not None and np.array_equal(
            affine, _millimetre_affine(selected, metadata.spatial_unit)
        ):
            for form, code, setter in (
                (qform, metadata.qform_code, image.set_qform),
                (sform, metadata.sform_code, image.set_sform),
            ):
                if form is None:
                    setter(None, code=0, update_affine=False)
                else:
                    setter(_millimetre_affine(form, metadata.spatial_unit), code, update_affine=False)
            return

    if space_code in (0, "unknown"):
        raise ValueError("An output space code must describe a coded spatial transform.")
    code = 2 if space_code is None else space_code
    image.set_sform(affine, code, update_affine=False)
    try:
        image.set_qform(affine, code, strip_shears=False, update_affine=False)
    except HeaderDataError:
        image.set_qform(None, code=0, update_affine=False)


def _clear_slice_metadata(header):
    header.set_dim_info()
    for field in ("slice_code", "slice_start", "slice_end", "slice_duration"):
        header[field] = 0


def quantise_like(values, dtype, slope=1.0, intercept=0.0):
    """Convert physical values to stored values as SPM's file_array assignment does.

    For integer storage, nonfinite values become zero, the intercept is
    removed, the slope is divided out, values are clipped to the type range and
    rounded half away from zero (MATLAB ``round``). Floating storage only casts.
    """
    dtype = np.dtype(dtype)
    values = np.asarray(values)
    if dtype.kind not in "iu":
        return values.astype(dtype)
    info = np.iinfo(dtype)
    scaled = np.where(np.isfinite(values), values, 0).astype(np.float64)
    scaled = (scaled - intercept) / slope
    scaled = np.clip(scaled, info.min, info.max)
    rounded = np.sign(scaled) * np.floor(np.abs(scaled) + 0.5)
    return rounded.astype(dtype)


def save_nifti(path, data, *, affine, like: NiftiVolume | None = None, dtype=np.float32,
               space_code=None, slope=1.0, intercept=0.0):
    """Atomically write 3D or 4D values using a zero-based world-mm affine.

    An input volume supplies compatible metadata, including TR for 4D output.
    Space codes are preserved for matching inputs. For new geometry, use an
    explicit NIfTI space code when known, otherwise aligned (code 2) is used.
    """
    path = Path(path)
    if not path.name.endswith((".nii", ".nii.gz")):
        raise ValueError("NIfTI output must have a .nii or .nii.gz extension.")
    data = np.asanyarray(data)
    _check_volume_shape(data.shape)
    affine = validate_affine(affine)
    image = _output_image(data, affine, like, dtype, space_code, slope, intercept)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".nifti-", dir=path.parent) as directory:
        staged = Path(directory) / path.name
        target_dtype = image.get_data_dtype()
        if path.suffix == ".nii" and space_code == 2 and target_dtype.isnative and target_dtype.kind in "fiu":
            if data.dtype == target_dtype:
                write_uncompressed_nifti(staged, image, data)
            elif data.dtype == np.bool_ and target_dtype == np.uint8:
                write_uncompressed_nifti(staged, image, data.view(np.uint8))
            elif data.dtype == np.float64 and target_dtype == np.float32 and slope == 1.0 and intercept == 0.0:
                write_uncompressed_nifti(staged, image, data.astype(np.float32))
            else:
                nib.save(image, staged)
        else:
            nib.save(image, staged)
        staged.replace(path)
    return path

def _output_image(data, affine, like, dtype, space_code, slope, intercept):
    image_type = type(like._image) if like is not None else nib.Nifti1Image
    header = like.header if like is not None else image_type.header_class()
    if space_code == 2:
        # SPM creates a fresh header for derived volumes. Acquisition order and
        # scanner-specific calibration no longer describe the processed data.
        header = image_type.header_class()
        header.set_data_shape(data.shape)
        header.set_xyzt_units("mm", "sec")
        if data.ndim == 4 and like is not None and like.tr_seconds is not None:
            header["pixdim"][4] = like.tr_seconds
    _, temporal_unit = header.get_xyzt_units()
    header.set_xyzt_units("mm", temporal_unit if data.ndim == 4 else "sec")
    if like is not None and (
        data.shape[:3] != like.shape[:3] or not np.array_equal(affine, like.affine)
    ):
        _clear_slice_metadata(header)
    header.set_data_dtype(dtype)
    image = image_type(data, affine.copy(), header=header)
    _set_output_forms(image, affine, like, space_code)
    image.header.set_slope_inter(float(slope), float(intercept))

    return image


def mapped_output(path, shape, dtype, affine, like, slope, intercept):
    """Stage an uncompressed NIfTI whose data region is filled by the frame loop."""
    _check_volume_shape(shape)
    placeholder = np.broadcast_to(np.zeros((), dtype=dtype), shape)
    image = _output_image(placeholder, validate_affine(affine), like, dtype, 2, slope, intercept)
    with Path(path).open("wb") as stream:
        image.header.write_to(stream)
        offset = stream.tell()
    return np.memmap(path, dtype=image.get_data_dtype(), mode="r+", shape=shape, offset=offset, order="F")
