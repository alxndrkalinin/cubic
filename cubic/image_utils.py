"""Implements utility functions that operate on 3D images."""

import warnings
from types import ModuleType
from typing import Any, Literal
from collections.abc import Callable, Sequence

import numpy as np
import numpy.typing as npt

from .cuda import asnumpy, is_gpu_array, to_same_device, get_array_module
from .scipy import ndimage
from .skimage import measure, exposure, transform

# Thresholds for binomial_split calibration warnings
_FLOAT_NON_INTEGER_FRAC_THRESHOLD = 0.01  # pixel tolerance for integer check
_FLOAT_NON_INTEGER_WARN_FRACTION = 0.1  # warn if >10% of pixels are non-integer
_NEGATIVE_ELECTRON_WARN_FRACTION = 0.05  # warn if >5% of pixels go negative
_CLIPPED_READOUT_WARN_FRACTION = 0.1  # warn if >10% of pixels clipped to 0

# binomial_split noise-model check. VETO-ONLY: it can show that data is not
# independent Poisson counts, never that it is -- an 8-bit render of a count
# image is indistinguishable from counts here -- so it may never be used to
# *select* a split type, only to warn about one the caller asked for.
#
# Two statistical checks were tried here and removed, because both fired on
# valid high-SNR Poisson data, which is exactly what the binomial split is for:
#   - per-axis spectral bandwidth, to catch interpolated input: smooth structure
#     holds nearly all the power, so the band looks narrow (0.54/0.38/0.36 of
#     Nyquist at 20k photons, against 0.20 for a genuinely resampled axis -- too
#     thin a margin to threshold).
#   - variance-vs-mean slope, to catch non-Poisson input: finite differences
#     pick up the signal gradient, which grows like the dose while shot noise
#     grows like its square root, so the slope collapses (0.04 at 20k photons;
#     second differences rescue only the smoothest cases).
# Real stacks passed both (pollen 1.09, astrocyte 1.54) but synthetic fields
# resembling plausible microscopy did not. Interpolation that cubic itself
# performs is still caught exactly by the flag check in
# metrics/spectral/frc.py::fsc_resolution.
_SAMPLE_MAX_VALUES = 2_000_000  # cap the integer test on large volumes


def _sample_values(image: np.ndarray) -> np.ndarray:
    """Return a bounded, spatially spread subsample of *image* as flat float64.

    Strides *every* axis by the same factor rather than only the first. Striding
    the leading axis alone collapses to a single plane whenever one plane holds
    more than the cap -- a (4, 2048, 2048) stack was read as plane 0 only -- so
    the answer depended on whatever that plane happened to contain. Basic slices
    stay views even on a non-contiguous input, so nothing is copied until the
    cast, which is the point: reshaping first copies a cropped view whole
    (114 ms for 108 MB, against 27 ms this way).
    """
    steps = [1] * image.ndim
    if image.size > _SAMPLE_MAX_VALUES:
        factor = int(np.ceil((image.size / _SAMPLE_MAX_VALUES) ** (1.0 / image.ndim)))
        steps = [max(1, min(factor, dim)) for dim in image.shape]
    sub = image[tuple(slice(None, None, step) for step in steps)]
    flat = asnumpy(sub).astype(np.float64).reshape(-1)
    if flat.size > _SAMPLE_MAX_VALUES:
        # Per-axis striding leaves a remainder when the axes are very uneven.
        flat = flat[:: -(-flat.size // _SAMPLE_MAX_VALUES)]
    return flat[np.isfinite(flat)]


def _non_integer_fraction(sample: np.ndarray) -> float:
    """Fraction of *sample* whose distance to the nearest integer exceeds tol.

    One definition for both integer tests. ``_FLOAT_NON_INTEGER_FRAC_THRESHOLD``
    is a *per-pixel* tolerance, so it belongs inside the comparison; comparing a
    mean deviation against it, as the thinning check used to, borrows the
    constant for a different statistic and lets the two drift apart.
    """
    return float(
        np.mean(np.abs(sample - np.rint(sample)) > _FLOAT_NON_INTEGER_FRAC_THRESHOLD)
    )


def _warn_on_noise_model(image: np.ndarray, counts_mode: str) -> None:
    """Warn when ``poisson_thinning`` is handed data that looks like counts.

    Warns rather than raises: the caller may be doing this deliberately, and a
    violated assumption makes the number unreliable, not uncomputable.

    This is a value-domain test rather than a statistical one, so it has no
    false positives on valid input. See the note on the module constants above
    for the inferential checks that were tried and removed, and for why neither
    interpolated nor deconvolved input can be detected from the array alone.
    """
    if counts_mode != "poisson_thinning":
        return

    sample = _sample_values(image)
    if not sample.size or float(np.min(sample)) < 0.0:
        return
    if _non_integer_fraction(sample) > 0.0:
        # Strictly all-integer, not "mostly": sparse float data is largely
        # exact zeros, so any averaged statistic reads as integral and the
        # warning fired on the float input thinning actually exists for.
        return

    warnings.warn(
        "counts_mode='poisson_thinning' on non-negative integer data. Thinning "
        "draws two independent Poisson variates from the same rate, so the "
        "halves share that rate and the FRC keeps a high-frequency correlation "
        "floor (~0.33 measured on simulated counts) that can stop the curve "
        "ever crossing 1/7, returning nan with no explanation. Use "
        "counts_mode='counts' for count data; thinning is the fallback for "
        "float or deconvolved input.",
        UserWarning,
        stacklevel=3,
    )


# image operations assume ZYX channel order
def image_stats(
    img: np.ndarray,
    q: tuple[float, float] = (0.1, 99.9),
) -> dict[str, float]:
    """Compute intensity image statistics (min, max, mean, percentiles)."""
    q_min, q_max = np.percentile(img, q=q)
    return {
        "min": np.min(img),
        "max": np.max(img),
        "mean": np.mean(img),
        "percentile_min": q_min,
        "percentile_max": q_max,
    }


def rescale_xy(
    img: np.ndarray,
    scale: float = 1.0,
    order: int = 3,
    anti_aliasing: bool = True,
    preserve_range: bool = False,
) -> np.ndarray:
    """Rescale 2D image or 3D image in XY."""
    scale_by = scale if img.ndim == 2 else (1.0, scale, scale)
    return_dtype = img.dtype if preserve_range else np.float32
    return transform.rescale(
        img,
        scale_by,
        order=order,
        preserve_range=preserve_range,
        anti_aliasing=anti_aliasing,
    ).astype(return_dtype)


def rescale_isotropic(
    img: np.ndarray,
    voxel_sizes: tuple[int, ...] | tuple[float, ...],
    downscale_xy: bool = False,
    order: int = 3,
    preserve_range: bool = True,
    target_z_size: int | None = None,
    target_z_voxel_size: float | None = None,
) -> np.ndarray:
    """Rescale image to isotropic voxels with arbitary Z (voxel) size."""
    if target_z_voxel_size is not None:
        target_z_size = int(
            round(img.shape[0] * (voxel_sizes[0] / target_z_voxel_size))
        )

    z_size_per_spacing = img.shape[0] * voxel_sizes[0] / np.asarray(voxel_sizes)
    if target_z_size is None:
        target_z_size = (
            img.shape[0] if downscale_xy else np.round(z_size_per_spacing[1])
        )
    factors = target_z_size / z_size_per_spacing
    return transform.rescale(
        img,
        factors,
        order=order,
        preserve_range=preserve_range,
        anti_aliasing=downscale_xy,
    )


def normalize_min_max(
    img: np.ndarray,
    q: tuple[float, float] = (0.1, 99.9),
) -> np.ndarray:
    """Normalize image intensities between percentiles."""
    vmin, vmax = np.percentile(img, q=q)
    return exposure.rescale_intensity(
        img, in_range=(float(vmin), float(vmax)), out_range=np.float32
    )


def _uint64_distance(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return ``|x - y|`` for integers whose larger operand is 8 bytes wide.

    The larger minus the smaller always fits in uint64, and modular uint64
    subtraction gives it exactly whatever the operands' signs.
    """
    larger = np.maximum(x, y).view(np.uint64)
    return np.subtract(larger, np.minimum(x, y).view(np.uint64), out=larger)


def img_mse(
    a: np.ndarray,
    b: np.ndarray,
) -> float:
    """Calculate pixel-wise MSE between two images."""
    if a.shape != b.shape:
        raise ValueError(
            f"Images must have the same shape, got {a.shape} and {b.shape}"
        )
    dtype = np.result_type(a.dtype, b.dtype)
    if dtype.kind in "iu" and dtype.itemsize == 8:
        # Subtract before casting to float so adjacent large integers stay
        # distinct.
        difference = _uint64_distance(a, b).astype(np.float64)
    elif dtype.kind in "biu":
        difference = np.subtract(a, b, dtype=np.float64)
    elif a.dtype.kind in "iu" and b.dtype.kind in "iu":
        # Mixed signed and unsigned integers may promote directly to float64.
        # Keep differences between nonnegative pixels exact before that cast.
        signed, unsigned = (a, b) if a.dtype.kind == "i" else (b, a)
        distance = _uint64_distance(unsigned, signed.astype(np.uint64))
        difference = np.where(
            signed < 0, np.subtract(unsigned, signed, dtype=np.float64), distance
        )
    else:
        difference = a - b
    # Every branch above allocates ``difference``, so square it in place.
    return np.square(difference, out=difference).mean()


def pad_image(
    img: np.ndarray,
    pad_size: int | Sequence[int | tuple[int, int]],
    axes: int | Sequence[int] = 0,
    mode: str = "reflect",
) -> np.ndarray:
    """Pad an image along the requested axes.

    Parameters
    ----------
    img : np.ndarray
        Input array.
    pad_size : int or sequence
        An ``int`` pads every axis in *axes* by that amount both before and
        after. A sequence must have one entry per axis in *axes* and is aligned
        positionally with it (**not** indexed by axis number); each entry is
        either an ``int`` (symmetric) or a ``(before, after)`` pair.
    axes : int or sequence of int
        Axis or axes to pad. Axes not listed are left unpadded.
    mode : str
        Padding mode forwarded to :func:`numpy.pad`.

    Raises
    ------
    ValueError
        If a sequence *pad_size* does not have the same length as *axes*.
    """
    axes = [axes] if isinstance(axes, int) else list(axes)

    if isinstance(pad_size, int | np.integer):
        pad_widths = [(int(pad_size), int(pad_size))] * len(axes)
    else:
        if len(pad_size) != len(axes):
            raise ValueError(
                f"'pad_size' has {len(pad_size)} entries but 'axes' has {len(axes)}; "
                "a sequence 'pad_size' must align positionally with 'axes'."
            )
        pad_widths = [
            (int(p), int(p))
            if isinstance(p, int | np.integer)
            else (int(p[0]), int(p[1]))
            for p in pad_size
        ]

    npad = [(0, 0)] * img.ndim
    for ax, width in zip(axes, pad_widths):
        npad[ax] = width
    return np.pad(img, pad_width=npad, mode=mode)  # type: ignore[call-overload]


def pad_image_to_cube(
    img: np.ndarray,
    cube_size: int | None = None,
    mode: str = "constant",
    axes: Sequence[int] | None = None,
) -> np.ndarray:
    """Pad all image axes up to cubic shape.

    Raises
    ------
    ValueError
        If *cube_size* is smaller than the input along any padded axis —
        padding cannot shrink an image.
    """
    axes = list(range(img.ndim)) if axes is None else axes
    cube_size = int(cube_size if cube_size is not None else np.max(img.shape))

    too_large = [ax for ax in axes if img.shape[ax] > cube_size]
    if too_large:
        raise ValueError(
            f"'cube_size'={cube_size} is smaller than the input shape {img.shape} "
            f"along axes {too_large}; padding cannot shrink an image."
        )

    pad_sizes = [(0, 0)] * img.ndim
    for ax in axes:
        dim = img.shape[ax]
        if dim < cube_size:
            pad_before = (cube_size - dim) // 2
            pad_after = cube_size - dim - pad_before
            pad_sizes[ax] = (pad_before, pad_after)

    return np.pad(img, pad_sizes, mode=mode)  # type: ignore[call-overload]


def pad_image_to_shape(
    img: np.ndarray, new_shape: Sequence[int], mode: str = "constant"
) -> np.ndarray:
    """Pad all image axis up to specified shape.

    Padding is centered to match ``crop_center``'s slicing convention.

    Raises
    ------
    ValueError
        If *new_shape* does not have one entry per image axis, or is smaller
        than the input along any axis — padding cannot shrink an image.
    """
    if len(new_shape) != img.ndim:
        raise ValueError(
            f"'new_shape' has {len(new_shape)} entries but the image is {img.ndim}D."
        )
    too_large = [i for i, dim in enumerate(img.shape) if dim > new_shape[i]]
    if too_large:
        raise ValueError(
            f"'new_shape'={tuple(new_shape)} is smaller than the input shape "
            f"{img.shape} along axes {too_large}; padding cannot shrink an image."
        )

    pad_sizes = [(0, 0)] * img.ndim
    for i, dim in enumerate(img.shape):
        if dim < new_shape[i]:
            pad_before = new_shape[i] // 2 - dim // 2
            pad_after = new_shape[i] - dim - pad_before
            pad_sizes[i] = (pad_before, pad_after)

    return np.pad(img, pad_sizes, mode=mode)  # type: ignore[call-overload]


def pad_to_matching_shape(
    img1: np.ndarray, img2: np.ndarray, mode: str = "constant"
) -> tuple[np.ndarray, np.ndarray]:
    """Apply zero padding to make the size of two Images match."""
    shape = tuple(max(x, y) for x, y in zip(img1.shape, img2.shape))

    if img1.shape != shape:
        img1 = pad_image_to_shape(img1, shape, mode=mode)
    if img2.shape != shape:
        img2 = pad_image_to_shape(img2, shape, mode=mode)

    return img1, img2


def crop_tl(
    img: np.ndarray, crop_size: int | Sequence[int], axes: Sequence[int] | None = None
) -> np.ndarray:
    """Crop from the top-left corner."""
    return crop_corner(img, crop_size, axes, "tl")


def crop_bl(
    img: np.ndarray, crop_size: int | Sequence[int], axes: Sequence[int] | None = None
) -> np.ndarray:
    """Crop from the bottom-left corner."""
    return crop_corner(img, crop_size, axes, "bl")


def crop_tr(
    img: np.ndarray, crop_size: int | Sequence[int], axes: Sequence[int] | None = None
) -> np.ndarray:
    """Crop from the top-right corner."""
    return crop_corner(img, crop_size, axes, "tr")


def crop_br(
    img: np.ndarray, crop_size: int | Sequence[int], axes: Sequence[int] | None = None
) -> np.ndarray:
    """Crop from the bottom-right corner."""
    return crop_corner(img, crop_size, axes, "br")


def crop_corner(
    img: np.ndarray,
    crop_size: int | Sequence[int],
    axes: Sequence[int] | None = None,
    corner: str = "tl",
) -> np.ndarray:
    """Crop a corner from the image.

    The last axis in *axes* is the horizontal one ("l"/"r") and the
    second-to-last the vertical one ("t"/"b"). With a single axis both roles
    collapse onto it, so either "b" or "r" crops from its far edge.

    Raises
    ------
    ValueError
        If *axes* is not strictly ascending (corner selection keys off the last
        two entries), if *crop_size* and *axes* have different lengths, or if an
        axis is out of range for *img*.
    """
    axes = [1, 2] if axes is None else list(axes)
    crop_size = [crop_size] * len(axes) if isinstance(crop_size, int) else crop_size

    if any(a >= b for a, b in zip(axes, axes[1:])):
        raise ValueError(
            f"'axes' must be strictly ascending, got {axes}: corner selection "
            "keys off the last two axes."
        )
    if len(crop_size) != len(axes):
        raise ValueError("Length of 'crop_sizes' must match the length of 'axes'.")

    x_axis = axes[-1]
    y_axis = axes[-2] if len(axes) >= 2 else axes[-1]

    slices = [slice(None)] * img.ndim

    for axis, size in zip(axes, crop_size):
        if axis >= img.ndim:
            raise ValueError("Axis index out of range for the image dimensions.")

        size = min(size, img.shape[axis])
        # "b"/"r" crop from the far edge; everything else (incl. "t"/"l") crops
        # from the near edge.
        crop_from_end = (axis == x_axis and "r" in corner) or (
            axis == y_axis and "b" in corner
        )
        if crop_from_end:
            slices[axis] = slice(img.shape[axis] - size, None)
        else:
            slices[axis] = slice(0, size)

    return img[tuple(slices)]


def crop_center(
    img: np.ndarray,
    crop_size: int | Sequence[int] | None,
    axes: Sequence[int] | None = None,
) -> np.ndarray:
    """Crop from the center of the n-dimensional image."""
    axes = list(range(img.ndim)) if axes is None else axes
    if crop_size is None:
        crop_size = [min(img.shape[axis] for axis in axes)] * len(axes)
    elif isinstance(crop_size, int):
        crop_size = [crop_size] * len(axes)

    if len(axes) != len(crop_size):
        raise ValueError("The length of 'axes' should be the same as 'crop_size'")

    slices = []
    for axis in range(img.ndim):
        idx = axes.index(axis) if axis in axes else None
        if idx is not None and img.shape[axis] > crop_size[idx]:
            center = img.shape[axis] // 2
            half_crop = crop_size[idx] // 2
            start = center - half_crop
            end = center + half_crop + crop_size[idx] % 2
            slices.append(slice(start, end))
        else:
            slices.append(slice(None))

    return img[tuple(slices)]


def get_random_crop_coords(
    height: int,
    width: int,
    crop_height: int,
    crop_width: int,
    h_start: float,
    w_start: float,
) -> tuple[int, int, int, int]:
    """Crop from a random location in the image."""
    y1 = int((height - crop_height) * h_start)
    y2 = y1 + crop_height
    x1 = int((width - crop_width) * w_start)
    x2 = x1 + crop_width
    return x1, y1, x2, y2


def random_crop(
    img: np.ndarray,
    crop_hw: int | tuple[int, int],
    return_coordinates: bool = False,
) -> np.ndarray | tuple[np.ndarray, tuple[int, int, int, int]]:
    """Crop from a random location in the image."""
    crop_h, crop_w = (crop_hw, crop_hw) if isinstance(crop_hw, int) else crop_hw
    height, width = img.shape[-2:]
    h_start, w_start = np.random.uniform(), np.random.uniform()
    x1, y1, x2, y2 = get_random_crop_coords(
        height, width, crop_h, crop_w, h_start, w_start
    )
    # Crop the trailing two axes, whatever the rank: hard-coding axes 1 and 2
    # applied the Y range to axis 1 for 4-D input, silently returning an empty
    # array instead of a crop.
    slices = [slice(None)] * img.ndim
    slices[-2], slices[-1] = slice(y1, y2), slice(x1, x2)
    cropped = img[tuple(slices)]
    if return_coordinates:
        return (cropped, (y1, y2, x1, x2))
    else:
        return cropped


def crop_to_divisor(
    img: np.ndarray,
    divisors: int | Sequence[int],
    axes: Sequence[int] | None = None,
    crop_type: str = "center",
) -> np.ndarray:
    """Crop image to be divisible by the given divisors along specified axes."""
    if axes is None:
        axes = [1, 2]  # default to xy axes in a 3d image

    if isinstance(divisors, int):
        divisors = [divisors] * len(axes)

    if len(axes) != len(divisors):
        raise ValueError("Length of 'axes' and 'divisors' must be the same")

    crop_size = [
        img.shape[axis] - (img.shape[axis] % divisor)
        for axis, divisor in zip(axes, divisors)
    ]

    if crop_type == "center":
        return crop_center(img, crop_size=crop_size, axes=axes)
    elif crop_type == "tl":
        return crop_tl(img, crop_size, axes=axes)
    elif crop_type == "bl":
        return crop_bl(img, crop_size, axes=axes)
    elif crop_type == "tr":
        return crop_tr(img, crop_size, axes=axes)
    elif crop_type == "br":
        return crop_br(img, crop_size, axes=axes)
    else:
        raise ValueError(
            "Invalid crop type specified. Choose from 'center', 'tl', 'bl', 'tr', 'br'."
        )


def rotate_image(
    image: np.ndarray, angle: float, interpolation: str = "nearest"
) -> np.ndarray:
    """Rotate 3D image around the Z axis by ``angle`` degrees."""
    order = 1 if interpolation == "linear" else 0
    return ndimage.rotate(
        image, angle, axes=(1, 2), reshape=False, order=order, mode="constant"
    )


def get_xy_block_coords(
    image_shape: Sequence[int], crop_hw: int | tuple[int, int]
) -> np.ndarray:
    """Compute coordinates of non-overlapping image blocks of specified shape."""
    crop_h, crop_w = (crop_hw, crop_hw) if isinstance(crop_hw, int) else crop_hw
    height, width = image_shape[-2:]

    block_coords = []  # type: list[tuple[int, ...]]
    for y in np.arange(0, height // crop_h) * crop_h:
        block_coords.extend(
            [
                (int(y), int(y + crop_h), int(x), int(x + crop_w))
                for x in np.arange(0, width // crop_w) * crop_w
            ]
        )

    return np.asarray(block_coords).astype(int)


def get_xy_block(img: np.ndarray, patch_coordinates: Sequence[int]) -> np.ndarray:
    """Slice subvolume of 3D image by XY coordinates."""
    return img[
        :,
        patch_coordinates[0] : patch_coordinates[1],
        patch_coordinates[2] : patch_coordinates[3],
    ]


def extract_patches(
    img: np.ndarray, patch_coordinates: Sequence[Sequence[int]]
) -> list[np.ndarray]:
    """Extract 3D patches from image given XY coordinates."""
    return [get_xy_block(img, patch_coords) for patch_coords in patch_coordinates]


def _nd_window(
    data: np.ndarray,
    filter_function: Callable[..., np.ndarray],
    **kwargs: Any,
) -> np.ndarray:
    """Perform on N-dimensional spatial-domain data to mitigate boundary effects in the FFT."""
    result = data.astype(np.float32)  # astype already copies
    for axis, axis_size in enumerate(data.shape):
        # set up shape for numpy broadcasting
        filter_shape = [1] * data.ndim
        filter_shape[axis] = axis_size
        window = filter_function(axis_size, **kwargs).reshape(filter_shape)
        # scale the window intensities to maintain array intensity
        result *= window ** (1.0 / data.ndim)
    return result


def hamming_window(data: np.ndarray) -> np.ndarray:
    """Apply Hamming window to data."""
    xp = get_array_module(data)
    return _nd_window(data, xp.hamming)


def _tukey_window_1d(n: int, alpha: float, xp: ModuleType) -> np.ndarray:
    """Create a float32 1D Tukey window of length ``n`` (matches scipy exactly)."""
    # n <= 1 first: the tapered branch below divides by ``n - 1``.
    if n <= 1 or alpha <= 0:
        return xp.ones(n, dtype=np.float32)
    if alpha >= 1:
        idx = xp.arange(n, dtype=np.float64)
        return (0.5 * (1 - xp.cos(2 * np.pi * idx / (n - 1)))).astype(np.float32)

    width = int(np.floor(alpha * (n - 1) / 2.0))
    n1 = xp.arange(0, width + 1, dtype=np.float64)
    w1 = 0.5 * (1 + xp.cos(np.pi * (-1 + 2.0 * n1 / alpha / (n - 1))))
    n_middle = (n - width - 1) - (width + 1)
    w2 = xp.ones(max(n_middle, 0), dtype=np.float64)
    n3 = xp.arange(n - width - 1, n, dtype=np.float64)
    w3 = 0.5 * (1 + xp.cos(np.pi * (-2.0 / alpha + 1 + 2.0 * n3 / alpha / (n - 1))))
    return xp.concatenate([w1, w2, w3]).astype(np.float32)


def tukey_window(data: np.ndarray, alpha: float = 0.1) -> np.ndarray:
    """Apply separable Tukey window for edge apodization.

    Parameters
    ----------
    data : np.ndarray
        N-dimensional input array (numpy or cupy).
    alpha : float
        Taper fraction (0 = rectangular, 1 = Hann). Default 0.1.

    Returns
    -------
    np.ndarray
        Windowed copy of *data*. Integer and boolean inputs yield
        floating-point output.
    """
    xp = get_array_module(data)
    dtype = data.dtype
    if dtype.kind in "biu":
        dtype = np.result_type(dtype, np.float32)
    result = data.astype(dtype)
    for axis in range(result.ndim):
        w = _tukey_window_1d(result.shape[axis], alpha, xp)
        shape = [1] * result.ndim
        shape[axis] = result.shape[axis]
        w = w.reshape(shape)
        result *= w
    return result


def _checkerboard_split_impl(
    img: np.ndarray,
    disable_3d_sum: bool,
    preserve_range: bool,
    reverse: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Split image using checkerboard pattern.

    Parameters
    ----------
    img : np.ndarray
        Input 2D or 3D image array
    disable_3d_sum : bool
        If True, use full 3D checkerboard without Z-summing.
    preserve_range : bool
        If True, keep the original range of values and data type.
    reverse : bool
        If True, use reverse checkerboard pattern (other diagonal).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Two split images with half the size in each spatial dimension.

    Raises
    ------
    ValueError
        If *img* is not 2D or 3D.
    """
    if img.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D image, got {img.ndim}D")

    # Determine safe dtype and warn if needed
    needs_z_summing = img.ndim == 3 and not disable_3d_sum
    is_integer = np.issubdtype(img.dtype, np.integer)

    if preserve_range:
        safe_dtype = img.dtype
        if needs_z_summing and is_integer:
            warnings.warn(
                f"preserve_range=True with integer dtype {img.dtype} may cause "
                "overflow when summing consecutive Z pairs. Consider using "
                "preserve_range=False to convert to float32 for safe computation.",
                UserWarning,
                stacklevel=3,
            )
    else:
        safe_dtype = np.float32 if is_integer else img.dtype

    # Apply dtype conversion if needed
    img_safe = img if img.dtype == safe_dtype else img.astype(safe_dtype)

    # Define the in-plane (YX) slicing patterns based on the reverse flag.
    # Pattern matches miplib implementation (Koho et al. 2019): in 2D both
    # halves sample from the same diagonal parity, which is what FSC needs.
    if reverse:
        # Reverse pattern: (odd, even) vs (even, odd)
        pattern1_y, pattern1_x = 1, 0
        pattern2_y, pattern2_x = 0, 1
    else:
        # Regular pattern: (odd, odd) vs (even, even) - matches miplib
        pattern1_y, pattern1_x = 1, 1
        pattern2_y, pattern2_x = 0, 0

    # Truncate every axis to an even length so both halves have matching shapes
    img_even = img_safe[tuple(slice(0, s // 2 * 2) for s in img_safe.shape)]

    if img.ndim == 2:
        image1 = img_even[pattern1_y::2, pattern1_x::2]
        image2 = img_even[pattern2_y::2, pattern2_x::2]
    elif disable_3d_sum:
        # Full 3D checkerboard: the Z parity is fixed at 1 vs 0 independently of
        # ``reverse``, which only flips the in-plane diagonal.
        image1 = img_even[1::2, pattern1_y::2, pattern1_x::2]
        image2 = img_even[0::2, pattern2_y::2, pattern2_x::2]
    else:
        # Z-summing: sum consecutive Z pairs, then apply the 2D checkerboard
        z_summed = img_even[0::2] + img_even[1::2]
        image1 = z_summed[:, pattern1_y::2, pattern1_x::2]
        image2 = z_summed[:, pattern2_y::2, pattern2_x::2]

    return image1, image2


def checkerboard_split(
    img: np.ndarray,
    disable_3d_sum: bool = False,
    preserve_range: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Split an image in two using checkerboard pattern.

    Parameters
    ----------
    img : np.ndarray
        Input 2D or 3D image array
    disable_3d_sum : bool, optional
        If True, use full 3D checkerboard without Z-summing.
        Default False uses Koho et al. 2019 strategy.
    preserve_range : bool, optional
        If True, keep the original range of values and data type.
        If False (default), integer types are converted to float32 to avoid
        overflow when summing consecutive Z pairs. Float types are preserved.
        When True with integer types, overflow may occur if the sum exceeds
        the dtype range. Default False.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Two split images with half the size in each spatial dimension.

    Raises
    ------
    ValueError
        If *img* is not 2D or 3D.
    """
    return _checkerboard_split_impl(img, disable_3d_sum, preserve_range, reverse=False)


def reverse_checkerboard_split(
    img: np.ndarray,
    disable_3d_sum: bool = False,
    preserve_range: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Split an image using reverse checkerboard pattern (other diagonal).

    Parameters
    ----------
    img : np.ndarray
        Input 2D or 3D image array
    disable_3d_sum : bool, optional
        If True, use full 3D checkerboard without Z-summing.
        Default False uses Koho et al. 2019 strategy.
    preserve_range : bool, optional
        If True, keep the original range of values and data type.
        If False (default), integer types are converted to float32 to avoid
        overflow when summing consecutive Z pairs. Float types are preserved.
        When True with integer types, overflow may occur if the sum exceeds
        the dtype range. Default False.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Two split images with half the size in each spatial dimension.

    Raises
    ------
    ValueError
        If *img* is not 2D or 3D.
    """
    return _checkerboard_split_impl(img, disable_3d_sum, preserve_range, reverse=True)


def binomial_split(
    image: np.ndarray,
    p: float = 0.5,
    *,
    counts_mode: Literal["counts", "poisson_thinning"] = "counts",
    gain: float = 1.0,
    offset: float = 0.0,
    readout_noise_rms: float = 0.0,
    rng: np.random.Generator | int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Split a single image into two noise-independent halves via binomial sampling.

    Implements the single-image FRC method from Rieger et al. (Optics Express 2024).
    Each pixel's photon count *n* is split into n1 ~ Binomial(n, p) and n2 = n - n1,
    producing two images with preserved Poisson statistics and no spatial subsampling.

    Parameters
    ----------
    image : np.ndarray
        Input 2D or 3D image (NumPy or CuPy).
    p : float
        Split probability. Default 0.5 (equal split).
    counts_mode : {"counts", "poisson_thinning"}
        ``"counts"`` — interpret pixels as photon counts (or convert via gain/offset).
        ``"poisson_thinning"`` — treat pixel values as Poisson rates λ and draw
        n1 ~ Poisson(p·λ), n2 ~ Poisson((1-p)·λ) independently. Does NOT conserve
        exact pixel sums. Useful as a fallback for float / deconvolved images, but
        note that it measures self-consistency, not physical resolution.
    gain : float
        Camera gain (ADU per electron). Used only in counts mode. Default 1.0.
        Conversion: ``electrons = (image - offset) / gain``.
    offset : float
        Camera offset (ADU). Subtracted before gain conversion. Default 0.0.
    readout_noise_rms : float
        Read-noise standard deviation in **electrons**. When > 0 in counts mode,
        applies the Rieger et al. Eq. 29 bias correction: σ² is added to the count
        estimate before splitting, then σ²/2 is subtracted from each half. This
        corrects the high-frequency FRC plateau caused by read noise. If gain/offset
        or readout_noise_rms are wrong, this correction can make results worse.
    rng : Generator, int, or None
        NumPy random number generator, seed, or None for unseeded.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Two float32 images. In counts mode (without readout correction) their sum
        equals the integer count image exactly.

    Notes
    -----
    **Poisson thinning mode** does not split actual photon counts — it samples two
    independent Poisson draws. This is not physically interpretable as resolution on
    deconvolved or heavily processed images; it measures the effective reproducible
    bandwidth of a noise model applied to the data.

    References
    ----------
    Rieger, Droste, Gerritsma, ten Brink, Stallinga. "Single image Fourier ring
    correlation." Optics Express 32(12):21767, 2024.
    """
    if not (0.0 < p < 1.0):
        raise ValueError(f"p must be in (0, 1), got {p}")
    if image.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D image, got {image.ndim}D")
    if gain <= 0:
        raise ValueError(f"gain must be > 0, got {gain}")
    if readout_noise_rms < 0:
        raise ValueError(f"readout_noise_rms must be >= 0, got {readout_noise_rms}")

    _warn_on_noise_model(image, counts_mode)

    # Resolve RNG
    if isinstance(rng, int):
        np_rng = np.random.default_rng(rng)
    elif isinstance(rng, np.random.Generator):
        np_rng = rng
    else:
        np_rng = np.random.default_rng()

    if counts_mode == "counts":
        # --- counts mode ---
        # Warn if float input with default calibration (likely forgot gain/offset)
        if np.issubdtype(image.dtype, np.floating):
            sample = _sample_values(image)
            frac_fraction = _non_integer_fraction(sample)
            if (
                frac_fraction > _FLOAT_NON_INTEGER_WARN_FRACTION
                and gain == 1.0
                and offset == 0.0
            ):
                warnings.warn(
                    f"counts_mode='counts' received float image with "
                    f"{frac_fraction:.0%} non-integer pixels and default "
                    f"gain/offset. Did you forget to set gain/offset?",
                    UserWarning,
                    stacklevel=2,
                )

        # Convert ADU → electrons
        electrons = (image.astype(np.float64) - offset) / gain

        # Warn if large negative region before clipping (offset not removed)
        neg_fraction = float(np.mean(electrons < -0.5))
        if neg_fraction > _NEGATIVE_ELECTRON_WARN_FRACTION:
            warnings.warn(
                f"{neg_fraction:.0%} of pixels are negative after offset "
                f"subtraction — check that offset={offset} is correct.",
                UserWarning,
                stacklevel=2,
            )

        electrons = np.clip(electrons, 0, None)

        # Readout noise bias correction (Rieger Eq. 29): add σ² before splitting
        if readout_noise_rms > 0:
            electrons = electrons + readout_noise_rms**2

        # Round to integer counts
        n = np.rint(electrons).astype(np.int64)

        # Draw binomial split on CPU (transfer if needed)
        n_cpu = asnumpy(n)
        n1_cpu = np_rng.binomial(n_cpu, p)
        n2_cpu = n_cpu - n1_cpu

        img1 = n1_cpu.astype(np.float32)
        img2 = n2_cpu.astype(np.float32)

        # Readout noise bias correction: subtract σ²/2 from each half
        if readout_noise_rms > 0:
            half_var = np.float32(readout_noise_rms**2 / 2.0)
            img1 = np.clip(img1 - half_var, 0, None)
            img2 = np.clip(img2 - half_var, 0, None)
            clipped_fraction = float(np.mean(n1_cpu.astype(np.float32) < half_var))
            if clipped_fraction > _CLIPPED_READOUT_WARN_FRACTION:
                warnings.warn(
                    f"Readout noise correction clipped {clipped_fraction:.0%} of "
                    f"pixels to zero — readout_noise_rms={readout_noise_rms} may "
                    f"be too large for these photon counts.",
                    UserWarning,
                    stacklevel=2,
                )

        # Transfer back to original device if needed
        img1 = to_same_device(img1, image)
        img2 = to_same_device(img2, image)

    elif counts_mode == "poisson_thinning":
        # --- poisson thinning mode ---
        rate = np.clip(image.astype(np.float64), 0, None)

        rate_cpu = asnumpy(rate)
        n1_cpu = np_rng.poisson(p * rate_cpu).astype(np.float32)
        n2_cpu = np_rng.poisson((1.0 - p) * rate_cpu).astype(np.float32)

        img1 = to_same_device(n1_cpu, image)
        img2 = to_same_device(n2_cpu, image)

    else:
        raise ValueError(
            f"counts_mode must be 'counts' or 'poisson_thinning', got {counts_mode!r}"
        )

    return img1, img2


def label(img: npt.ArrayLike, **kwargs: Any) -> np.ndarray:
    """Label image using skimage.measure.label."""
    return measure.label(img, **kwargs)


def select_max_contrast_slices(
    img: np.ndarray, num_slices: int = 128, return_indices: bool = False
) -> np.ndarray | tuple[np.ndarray, slice]:
    """Select num_slices consecutive Z slices with maximum contrast from a 3D volume.

    *num_slices* is clamped to the number of available Z slices, so asking for
    more than the volume holds returns the whole volume.

    Raises
    ------
    ValueError
        If *img* has 2 or fewer dimensions, or *num_slices* is below 1.
    """
    if img.ndim <= 2:
        raise ValueError(f"Image should have more than 2 dimensions, got {img.ndim}D.")
    if num_slices < 1:
        raise ValueError(f"'num_slices' must be >= 1, got {num_slices}.")

    num_slices = min(num_slices, img.shape[0])
    std_devs = asnumpy(img.std(tuple(range(1, img.ndim))))
    # calculate rolling sum of standard deviations for num_slices
    rolling_sum = np.convolve(std_devs, np.ones(num_slices), "valid")
    max_contrast_idx = int(np.argmax(rolling_sum))
    indices = slice(max_contrast_idx, max_contrast_idx + num_slices)
    if return_indices:
        return img[indices], indices
    return img[indices]


def gaussian_filter_like_scipy(
    image: np.ndarray,
    sigma: npt.ArrayLike,
    mode: str = "reflect",
    truncate: float = 4.0,
) -> np.ndarray:
    """Gaussian filter that rounds like ``scipy.ndimage.gaussian_filter`` on GPU too.

    SciPy filters a float32 image one axis at a time, accumulating each pass in
    float64 and storing it as float32. cupyx accumulates float32 input in
    float32, so on GPU each pass runs on a float64 copy to stay on SciPy's
    arithmetic, which makes the result bitwise equal to SciPy's. Axes with
    ``sigma <= 1e-15`` are skipped, as in SciPy.
    """
    sigmas = [float(s) for s in np.broadcast_to(sigma, (image.ndim,))]
    if not is_gpu_array(image):
        return ndimage.gaussian_filter(
            image, sigma=sigmas, mode=mode, truncate=truncate
        )
    out = image
    # float64 for real input, complex128 for complex, as SciPy keeps both parts
    work = np.result_type(image.dtype, np.float64)
    for axis, s in enumerate(sigmas):
        if s > 1e-15:
            out = ndimage.gaussian_filter1d(
                out.astype(work), s, axis=axis, mode=mode, truncate=truncate
            ).astype(image.dtype)
    return out


def distance_transform_edt(
    img: npt.ArrayLike,
    sampling: Sequence[float] | None = None,
    return_distances: bool = True,
    return_indices: bool = False,
    distances: npt.ArrayLike | None = None,
    indices: npt.ArrayLike | None = None,
    block_params: tuple[int, int, int] | None = None,
    float64_distances: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Compute the Euclidean distance transform of a binary image.

    ``block_params`` and ``float64_distances`` are cuCIM-only and are forwarded
    unchanged on the GPU route; passing either for a host input raises
    ``ValueError``.

    Note:
        cuCIM accepts ``float64_distances`` but (as of cucim 25.x) never passes
        it down to its own ``_pba_2d``/``_pba_3d`` kernels, so the returned
        distances are float32 either way. Request float64 precision by running
        on the host instead.

    Raises
    ------
    ValueError
        If a GPU-only argument is supplied for a host input.
    """
    if is_gpu_array(img):
        # cuCIM access interface is different from scipy.ndimage
        from cucim.core.operations.morphology import (
            distance_transform_edt as _cucim_edt,
        )

        return _cucim_edt(
            img,
            sampling=sampling,
            return_distances=return_distances,
            return_indices=return_indices,
            distances=distances,
            indices=indices,
            block_params=block_params,
            float64_distances=float64_distances,
        )

    if block_params is not None or float64_distances:
        raise ValueError(
            "Host array found. 'block_params' and 'float64_distances' can only be used with CuPy arrays."
        )
    from scipy.ndimage import distance_transform_edt as _scipy_edt

    return _scipy_edt(
        img,
        sampling=sampling,
        return_distances=return_distances,
        return_indices=return_indices,
        distances=distances,
        indices=indices,
    )


def clahe(
    img: np.ndarray,
    n_tiles: Sequence[int] | np.ndarray = (2, 3, 5),
    clip_limit: float = 0.01,
    nbins: int = 256,
) -> np.ndarray:
    """Apply CLAHE to the image.

    Parameters
    ----------
    img : np.ndarray
        Input image.
    n_tiles : sequence of int
        Number of contextual tiles per axis, one entry per image axis. The
        scikit-image ``kernel_size`` (the tile *size*) is derived as
        ``img.shape // n_tiles``, so ``n_tiles`` may not exceed the image size
        along any axis.
    clip_limit : float
        Clipping limit, normalized between 0 and 1.
    nbins : int
        Number of gray bins for the histogram.

    Raises
    ------
    ValueError
        If *n_tiles* does not have one entry per image axis, any entry is below
        1, or the requested tiling is finer than the image (``img.shape //
        n_tiles`` below 1 on some axis).

    Notes
    -----
    A grayscale volume whose **trailing axis is 3 or 4** cannot be processed.
    scikit-image decorates ``equalize_adapthist`` with ``@adapt_rgb``, whose
    ``is_rgb_like`` check treats any 3-D array shaped ``(Z, Y, 3)`` or
    ``(Z, Y, 4)`` as an RGB/RGBA image: it converts RGB→HSV and filters only
    the 2-D value channel. The derived ``kernel_size`` still has three entries,
    so skimage rejects it with "Incorrect value of `kernel_size`" — for any
    *n_tiles*, verified for ``(8, 8, 3)``, ``(8, 8, 4)`` and ``(16, 16, 3)``.
    It fails loudly rather than silently returning a value-channel result.

    cubic deliberately does not suppress ``adapt_rgb``, since doing so would
    change behavior for genuine color images. Process such a volume slice by
    slice with 2-element *n_tiles* instead. Only a trailing axis of exactly 3
    or 4 is affected; ``(8, 8, 5)`` works normally.
    """
    if img.ndim != len(n_tiles):
        raise ValueError(
            f"'n_tiles' has {len(n_tiles)} entries but the image is {img.ndim}D."
        )
    if np.any(np.asarray(n_tiles) < 1):
        raise ValueError(f"'n_tiles' entries must be >= 1, got {tuple(n_tiles)}.")

    # Raise in the caller's vocabulary: skimage would otherwise reject the
    # derived ``kernel_size``, naming a parameter cubic does not expose.
    kernel_size = np.asarray(img.shape) // np.asarray(n_tiles)
    if np.any(kernel_size < 1):
        too_fine = [int(ax) for ax in np.flatnonzero(kernel_size < 1)]
        raise ValueError(
            f"'n_tiles'={tuple(int(n) for n in n_tiles)} is finer than the image "
            f"of shape {img.shape}: the per-axis tile size 'img.shape // n_tiles' "
            f"is {tuple(int(k) for k in kernel_size)}, which is below 1 on axes "
            f"{too_fine}. Reduce 'n_tiles' on those axes."
        )

    return exposure.equalize_adapthist(
        img, kernel_size=kernel_size, clip_limit=clip_limit, nbins=nbins
    )
