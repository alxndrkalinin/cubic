"""Tests for median filtering during segmentation preprocessing."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.ndimage import median_filter

from cubic.cuda import CUDAManager, ascupy, asnumpy, get_device
from cubic.segmentation import segment_utils, downscale_and_filter


def _track_rank(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Route rank median through a mock that wraps cuCIM's, when installed."""
    rank_median = Mock(wraps=getattr(segment_utils._cu_rank, "median", None))
    monkeypatch.setattr(segment_utils, "_cu_rank", SimpleNamespace(median=rank_median))
    return rank_median


def _fake_gpu_rank(monkeypatch: pytest.MonkeyPatch, rank: object) -> None:
    """Treat host arrays as GPU arrays and replace the cuCIM rank module."""
    monkeypatch.setattr(segment_utils, "get_device", lambda _: "GPU")
    monkeypatch.setattr(segment_utils, "_cu_rank", rank)


@pytest.mark.parametrize(
    "filter_size,mode,dtype,uses_rank",
    [
        (25, "reflect", np.uint8, True),
        (25, "nearest", np.uint8, False),
        (24, "reflect", np.uint8, False),
        (25, "reflect", np.uint16, False),
    ],
)
def test_gpu_square_median_matches_scipy(
    filter_size: int,
    mode: str,
    dtype: type[np.unsignedinteger],
    uses_rank: bool,
    gpu_available: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use rank median where its dtype and border handling match SciPy."""
    if not gpu_available:
        pytest.skip("GPU not available")
    if uses_rank and segment_utils._cu_rank is None:
        pytest.skip("cuCIM rank filters not installed")
    rank_median = _track_rank(monkeypatch)
    max_value = np.iinfo(dtype).max
    samples = np.random.default_rng(0).integers(
        0, max_value, (256, 600), dtype=dtype, endpoint=True
    )
    image = samples[:, ::2]
    image[:25, :25] = 0
    image[-25:, -25:] = max_value
    expected = median_filter(image, size=filter_size, mode=mode)
    gpu_image = ascupy(samples)[:, ::2]
    assert not gpu_image.flags.c_contiguous

    result = downscale_and_filter(
        gpu_image, downscale_factor=1, filter_size=filter_size, filter_mode=mode
    )

    assert rank_median.called is uses_rank
    assert get_device(result) == "GPU"
    assert result.dtype == expected.dtype
    actual = asnumpy(result)
    assert actual[0, 0] == 0
    assert actual[-1, -1] == max_value
    np.testing.assert_array_equal(actual, expected)


def test_rank_median_largest_window_matches_reflected_median(
    gpu_available: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Match a reflect-padded median where the radius equals the shorter side."""
    if not gpu_available:
        pytest.skip("GPU not available")
    if segment_utils._cu_rank is None:
        pytest.skip("cuCIM rank filters not installed")
    rank_median = _track_rank(monkeypatch)
    rng = np.random.default_rng(1)
    image = rng.integers(0, 255, (256, 300), dtype=np.uint8, endpoint=True)
    size = 2 * min(image.shape) + 1

    result = asnumpy(
        downscale_and_filter(
            ascupy(image), downscale_factor=1, filter_size=size, filter_mode="reflect"
        )
    )

    rank_median.assert_called_once()
    # A full SciPy reference is slow at this size, so check sampled pixels.
    padded = np.pad(image, size // 2, mode="symmetric")
    rows, cols = rng.integers(0, image.shape, (200, 2)).T
    expected = [
        np.median(padded[r : r + size, c : c + size]) for r, c in zip(rows, cols)
    ]
    np.testing.assert_array_equal(result[rows, cols], expected)


def test_rank_median_uses_image_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """Allocate the footprint on the image device and restore the active GPU."""
    cuda = CUDAManager()
    if cuda.get_num_gpus() < 2:
        pytest.skip("requires two GPUs")
    cp = cuda.get_cp()
    assert cp is not None
    if segment_utils._cu_rank is None:
        pytest.skip("cuCIM rank filters not installed")
    rank_median = _track_rank(monkeypatch)
    image = np.zeros((256, 256), dtype=np.uint8)
    image[32:84, 19:97] = 255

    with cp.cuda.Device(1):
        gpu_image = ascupy(image)
    with cp.cuda.Device(0):
        result = downscale_and_filter(
            gpu_image, downscale_factor=1, filter_size=25, filter_mode="reflect"
        )
        assert cp.cuda.runtime.getDevice() == 0

    rank_median.assert_called_once()
    assert rank_median.call_args.args[1].device.id == 1
    assert result.device.id == 1
    np.testing.assert_array_equal(asnumpy(result), median_filter(image, size=25))


@pytest.mark.parametrize(
    "shape,filter_size,uses_rank",
    [
        ((256, 300), 23, False),
        ((255, 256), 25, False),
        ((256, 256, 256), 25, False),
        ((256, 300), 513, True),
        ((256, 300), 515, False),
    ],
)
def test_rank_histogram_eligibility(
    shape: tuple[int, ...],
    filter_size: int,
    uses_rank: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check dispatch at the window and image size boundaries."""
    image = np.broadcast_to(np.uint8(0), shape)
    rank_median = Mock(return_value=image)
    ndimage_median = Mock(return_value=image)
    _fake_gpu_rank(monkeypatch, SimpleNamespace(median=rank_median))
    # Intercept filtering so testing an oversized footprint is inexpensive.
    monkeypatch.setattr(segment_utils._ndimage, "median_filter", ndimage_median)

    result = downscale_and_filter(
        image, downscale_factor=1, filter_size=filter_size, filter_mode="reflect"
    )

    assert result is image
    if uses_rank:
        rank_median.assert_called_once()
        assert rank_median.call_args.kwargs == {"backend": "histogram"}
        ndimage_median.assert_not_called()
    else:
        rank_median.assert_not_called()
        ndimage_median.assert_called_once_with(image, size=filter_size, mode="reflect")


def test_missing_rank_uses_ndimage(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fall back to a real ndimage filter when cuCIM has no rank filters."""
    _fake_gpu_rank(monkeypatch, None)
    image = np.zeros((256, 256), dtype=np.uint8)
    image[32:84, 19:97] = 255

    result = downscale_and_filter(
        image, downscale_factor=1, filter_size=25, filter_mode="reflect"
    )

    expected = median_filter(image, size=25, mode="reflect")
    assert not np.array_equal(expected, image)
    np.testing.assert_array_equal(result, expected)
