"""Tests for median filtering during segmentation preprocessing."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.ndimage import median_filter

from cubic.cuda import CUDAManager, ascupy, asnumpy, get_device
from cubic.segmentation import segment_utils, downscale_and_filter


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
    rank = pytest.importorskip("cucim.skimage.filters.rank")
    rank_median = rank.median
    rank_called = False

    def track_rank_median(image: np.ndarray, footprint: np.ndarray) -> np.ndarray:
        nonlocal rank_called
        rank_called = True
        return rank_median(image, footprint)

    monkeypatch.setattr(rank, "median", track_rank_median)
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

    assert rank_called is uses_rank
    assert get_device(result) == "GPU"
    assert result.dtype == expected.dtype
    actual = asnumpy(result)
    assert actual[0, 0] == 0
    assert actual[-1, -1] == max_value
    np.testing.assert_array_equal(actual, expected)


def test_rank_median_uses_image_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """Allocate the footprint on the image device and restore the active GPU."""
    cuda = CUDAManager()
    if cuda.get_num_gpus() < 2:
        pytest.skip("requires two GPUs")
    cp = cuda.get_cp()
    assert cp is not None
    rank = pytest.importorskip("cucim.skimage.filters.rank")
    rank_median = Mock(wraps=rank.median)
    monkeypatch.setattr(rank, "median", rank_median)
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
    monkeypatch.setattr(segment_utils, "get_device", lambda _: "GPU")
    monkeypatch.setattr(
        segment_utils,
        "import_module",
        Mock(return_value=SimpleNamespace(median=rank_median)),
    )
    # Intercept filtering so testing an oversized footprint is inexpensive.
    monkeypatch.setattr(segment_utils._ndimage, "median_filter", ndimage_median)

    result = downscale_and_filter(
        image, downscale_factor=1, filter_size=filter_size, filter_mode="reflect"
    )

    assert result is image
    if uses_rank:
        rank_median.assert_called_once()
        ndimage_median.assert_not_called()
    else:
        rank_median.assert_not_called()
        ndimage_median.assert_called_once_with(image, size=filter_size, mode="reflect")


@pytest.mark.parametrize("module_name", ["cucim", "cucim.skimage.filters.rank"])
def test_missing_rank_uses_ndimage(
    module_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fall back to a real ndimage filter when the optional rank import fails."""
    import_rank = Mock(side_effect=ModuleNotFoundError(name=module_name))
    monkeypatch.setattr(segment_utils, "get_device", lambda _: "GPU")
    monkeypatch.setattr(segment_utils, "import_module", import_rank)
    image = np.zeros((256, 256), dtype=np.uint8)
    image[32:84, 19:97] = 255

    result = downscale_and_filter(
        image, downscale_factor=1, filter_size=25, filter_mode="reflect"
    )

    import_rank.assert_called_once_with("cucim.skimage.filters.rank")
    expected = median_filter(image, size=25, mode="reflect")
    assert not np.array_equal(expected, image)
    np.testing.assert_array_equal(result, expected)


def test_rank_import_propagates_missing_dependency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Propagate a missing dependency reported from inside the rank import."""
    missing_dependency = ModuleNotFoundError(name="unrelated_dependency")
    import_rank = Mock(side_effect=missing_dependency)
    monkeypatch.setattr(segment_utils, "get_device", lambda _: "GPU")
    monkeypatch.setattr(segment_utils, "import_module", import_rank)
    image = np.zeros((256, 256), dtype=np.uint8)

    with pytest.raises(ModuleNotFoundError) as exc_info:
        downscale_and_filter(
            image, downscale_factor=1, filter_size=25, filter_mode="reflect"
        )

    assert exc_info.value is missing_dependency
    import_rank.assert_called_once_with("cucim.skimage.filters.rank")
