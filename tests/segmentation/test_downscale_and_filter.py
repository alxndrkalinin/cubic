"""Tests for median filtering during segmentation preprocessing."""

import numpy as np
import pytest
from scipy.ndimage import median_filter

from cubic.cuda import ascupy, asnumpy, get_device
from cubic.segmentation import downscale_and_filter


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
    image = np.random.default_rng(0).integers(
        0, np.iinfo(dtype).max, (256, 256), dtype=dtype
    )
    expected = median_filter(image, size=filter_size, mode=mode)

    result = downscale_and_filter(
        ascupy(image), downscale_factor=1, filter_size=filter_size, filter_mode=mode
    )

    assert rank_called is uses_rank
    assert get_device(result) == "GPU"
    assert result.dtype == expected.dtype
    np.testing.assert_array_equal(asnumpy(result), expected)
