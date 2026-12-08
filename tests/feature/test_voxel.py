"""Tests for the voxel feature module."""

import numpy as np
import pytest

from cubic.cuda import CUDAManager, ascupy, asnumpy, get_device
from cubic.feature import voxel


def test_regionprops_extract_features() -> None:
    """Extract simple features and check results."""
    labels = np.array([[0, 1], [1, 1]], dtype=np.int32)
    props = voxel.regionprops_table(labels, properties=["area"])
    assert props["label"].tolist() == [1]
    assert int(props["area"][0]) == 3

    labels_out, feature_values, names = voxel.extract_features(labels, ["area"])
    assert labels_out.tolist() == [1]
    assert feature_values.shape == (1, 1)
    assert feature_values[0, 0] == 3
    assert names == ["area"]


def test_regionprops_multiple_labels() -> None:
    """Extract multiple features from a multi-label image."""
    labels = np.array(
        [
            [0, 1, 1],
            [2, 2, 0],
        ],
        dtype=np.int32,
    )

    props = voxel.regionprops_table(labels, properties=["area", "centroid", "bbox"])
    assert sorted(props["label"].tolist()) == [1, 2]
    assert props["area"].tolist() == [2, 2]
    assert "centroid-0" in props and "centroid-1" in props
    assert "bbox-0" in props and "bbox-3" in props

    labels_out, feats, names = voxel.extract_features(labels, ["area", "centroid"])
    assert labels_out.tolist() == [1, 2]
    assert feats.shape == (2, 3)
    assert names == ["area", "centroid-0", "centroid-1"]


def test_extract_features_returns_expanded_column_names() -> None:
    """Column names are the expanded, alphabetically sorted regionprops names.

    A 3D ``centroid`` becomes three columns, so neither the count nor the order
    of columns follows the requested ``features`` list. Callers must key results
    by the returned names.
    """
    labels = np.zeros((6, 6, 6), dtype=np.int32)
    labels[1:3, 1:3, 1:3] = 1
    labels[3:5, 3:5, 3:5] = 2

    labels_out, feats, names = voxel.extract_features(labels, ["centroid", "area"])

    assert labels_out.tolist() == [1, 2]
    # Requested order is ["centroid", "area"]; output order is alphabetical.
    assert names == ["area", "centroid-0", "centroid-1", "centroid-2"]
    assert feats.shape == (2, 4)
    np.testing.assert_allclose(feats[:, 0], [8, 8])
    np.testing.assert_allclose(feats[0, 1:], [1.5, 1.5, 1.5])


def test_extract_features_range_mismatch_raises() -> None:
    """A missing per-column range raises instead of asserting.

    ``feature_ranges`` must be keyed by expanded column name; passing the base
    property name raises ``ValueError`` (asserts are stripped under ``python -O``).
    """
    labels = np.zeros((6, 6, 6), dtype=np.int32)
    labels[1:3, 1:3, 1:3] = 1

    with pytest.raises(ValueError, match="centroid-0"):
        voxel.extract_features(
            labels, ["centroid", "area"], {"area": (0.0, 10.0), "centroid": (0.0, 6.0)}
        )


def test_norm_features_by_range_integer_zero_range() -> None:
    """An integer zero-width range does not truncate the epsilon to 0.

    ``np.asarray([(0, 0)])`` is int64, so assigning ``np.finfo(np.float32).eps``
    into it used to store 0 and yield infinities.
    """
    out = voxel.norm_features_by_range([[5.0]], ["a"], {"a": (0, 0)})
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out, [[5.0 / np.finfo(np.float32).eps]])
    # Float-typed ranges must give the same answer as integer ones.
    np.testing.assert_allclose(
        out, voxel.norm_features_by_range([[5.0]], ["a"], {"a": (0.0, 0.0)})
    )


@pytest.mark.parametrize("use_gpu", [False, True])
def test_norm_features_by_range_empty_features(
    use_gpu: bool, gpu_available: bool
) -> None:
    """Normalization preserves the number of rows when no features are selected."""
    if use_gpu and not gpu_available:
        pytest.skip("GPU not available")
    values = np.empty((3, 0))
    if use_gpu:
        values = ascupy(values)

    result = voxel.norm_features_by_range(values, [], {})

    assert result.shape == (3, 0)
    assert get_device(result) == get_device(values)


def test_extract_features_normalizes_on_gpu(gpu_available: bool) -> None:
    """Host range bounds normalize a device-resident feature matrix."""
    if not gpu_available:
        pytest.skip("GPU not available")
    labels = np.array([[0, 1, 1], [2, 0, 0]], dtype=np.int32)
    gpu_labels, values, names = voxel.extract_features(
        ascupy(labels),
        ["area", "centroid"],
        {"area": (1, 2), "centroid-0": (0, 1), "centroid-1": (0, 3)},
    )

    assert get_device(values) == "GPU"
    assert names == ["area", "centroid-0", "centroid-1"]
    np.testing.assert_array_equal(asnumpy(gpu_labels), [1, 2])
    np.testing.assert_allclose(asnumpy(values), [[1, 0, 0.5], [0, 1, 0]])


@pytest.mark.parametrize("as_tuple", [False, True])
@pytest.mark.parametrize("use_gpu", [False, True])
def test_extract_features_with_gpu_percentile_ranges(
    use_gpu: bool, as_tuple: bool, gpu_available: bool
) -> None:
    """Bounds computed from a GPU table also normalize host features.

    The bounds may be the percentile array or a tuple of its GPU scalars.
    """
    if not gpu_available:
        pytest.skip("GPU not available")
    labels = np.array([[0, 1, 1], [2, 0, 0]], dtype=np.int32)
    table = voxel.regionprops_table(ascupy(labels), properties=["area"])
    bounds = voxel.calculate_feature_percentiles(
        table, percentiles=(0.0, 1.0), features_include=["area"]
    )
    assert get_device(bounds["area"]) == "GPU"
    np.testing.assert_array_equal(asnumpy(bounds["area"]), [1, 2])
    if as_tuple:
        bounds = {"area": (bounds["area"][0], bounds["area"][1])}

    target = ascupy(labels) if use_gpu else labels
    _, values, _ = voxel.extract_features(target, ["area"], bounds)
    assert get_device(values) == get_device(target)
    np.testing.assert_array_equal(asnumpy(values), [[1], [0]])


@pytest.mark.parametrize("properties", [None, ["area", "centroid"]])
def test_regionprops_table_gpu_lists_present_labels_only(
    properties: list[str] | None, gpu_available: bool
) -> None:
    """Labels absent below the maximum get no row on the GPU, as on the CPU."""
    if not gpu_available:
        pytest.skip("GPU not available")
    labels = np.zeros((20, 20), dtype=np.int32)
    for i, label in enumerate([2, 4, 7, 9]):
        labels[2 + 4 * i : 4 + 4 * i, 2 : 4 + i] = label

    expected = voxel.regionprops_table(labels, properties=properties)
    result = voxel.regionprops_table(ascupy(labels), properties=properties)

    assert result.keys() == expected.keys()
    np.testing.assert_array_equal(asnumpy(result["label"]), [2, 4, 7, 9])
    for name, column in expected.items():
        np.testing.assert_allclose(asnumpy(result[name]), column)


@pytest.mark.parametrize("device_id", [0, 1])
def test_regionprops_table_gpu_filters_object_columns(
    device_id: int, gpu_available: bool
) -> None:
    """Filter image, slice and custom property columns alongside GPU labels."""
    if not gpu_available:
        pytest.skip("GPU not available")
    cuda = CUDAManager()
    if device_id >= cuda.get_num_gpus():
        pytest.skip("needs two GPUs")
    cp = cuda.get_cp()
    assert cp is not None
    labels = np.zeros((10, 9), dtype=np.int32)
    labels[1:3, 2:5] = 2
    labels[6:9, 4:6] = 4

    def mask_orientation(regionmask: np.ndarray) -> str:
        return "W" if regionmask.shape[1] > regionmask.shape[0] else "T"

    properties = ["area", "slice", "image"]
    expected = voxel.regionprops_table(
        labels, properties=properties, extra_properties=(mask_orientation,)
    )
    with cp.cuda.Device(device_id):
        labels_gpu = ascupy(labels)
    with cp.cuda.Device(0):
        result = voxel.regionprops_table(
            labels_gpu, properties=properties, extra_properties=(mask_orientation,)
        )
        assert cp.cuda.Device().id == 0

    assert result.keys() == expected.keys()
    for name in ["label", "area"]:
        assert result[name].device.id == device_id
        np.testing.assert_array_equal(asnumpy(result[name]), expected[name])
    for name in ["slice", "mask_orientation"]:
        assert isinstance(result[name], np.ndarray)
        np.testing.assert_array_equal(result[name], expected[name])
    assert isinstance(result["image"], np.ndarray)
    assert result["image"].shape == (2,)
    for image, expected_image in zip(result["image"], expected["image"]):
        assert image.device.id == device_id
        np.testing.assert_array_equal(asnumpy(image), expected_image)


@pytest.mark.parametrize(("dtype", "background"), [(np.int16, -1), (np.int32, -254)])
def test_regionprops_table_gpu_ignores_negative_background(
    dtype: type[np.signedinteger], background: int, gpu_available: bool
) -> None:
    """Negative pixels are background, even if cuCIM's unsigned dtype wraps them."""
    if not gpu_available:
        pytest.skip("GPU not available")
    labels = np.array(
        [[background, background, 0, 4, 4], [2, background, 2, 0, 4]],
        dtype=dtype,
    )
    gpu_labels = ascupy(labels)
    properties = ["area", "bbox"]

    expected = voxel.regionprops_table(labels, properties=properties)
    result = voxel.regionprops_table(gpu_labels, properties=properties)

    assert result.keys() == expected.keys()
    for name, column in expected.items():
        np.testing.assert_array_equal(asnumpy(result[name]), column)
    np.testing.assert_array_equal(asnumpy(gpu_labels), labels)


def test_regionprops_table_gpu_filters_list_column(
    monkeypatch: pytest.MonkeyPatch, gpu_available: bool
) -> None:
    """List columns can contain ragged GPU arrays that must stay on device."""
    if not gpu_available:
        pytest.skip("GPU not available")
    labels = np.zeros((10, 9), dtype=np.int32)
    labels[1:3, 2:5] = 2
    labels[6:9, 4:6] = 4
    backend = voxel.measure.regionprops_table

    def list_images(
        label_image: np.ndarray, intensity_image: np.ndarray | None, **kwargs
    ) -> dict[str, np.ndarray | list]:
        table = backend(label_image, intensity_image, **kwargs)
        table["image"] = table["image"].tolist()
        return table

    monkeypatch.setattr(voxel.measure, "regionprops_table", list_images)
    result = voxel.regionprops_table(ascupy(labels), properties=["image"])

    np.testing.assert_array_equal(asnumpy(result["label"]), [2, 4])
    assert isinstance(result["image"], list)
    assert [image.shape for image in result["image"]] == [(2, 3), (3, 2)]
    assert all(get_device(image) == "GPU" for image in result["image"])


def test_regionprops_table_gpu_skips_counting_an_empty_table(
    monkeypatch: pytest.MonkeyPatch, gpu_available: bool
) -> None:
    """An all-background image has no region rows to filter."""
    if not gpu_available:
        pytest.skip("GPU not available")

    def unexpected_bincount(*args: object, **kwargs: object) -> None:
        pytest.fail("Counting labels for an empty regionprops table")

    monkeypatch.setattr(voxel.np, "bincount", unexpected_bincount)
    result = voxel.regionprops_table(
        ascupy(np.zeros((3, 5), dtype=np.int32)), properties=["area"]
    )

    assert result["label"].shape == result["area"].shape == (0,)


def test_regionprops_table_default_properties() -> None:
    """``properties=None`` falls through to the regionprops_table default."""
    labels = np.array([[0, 1, 1], [2, 2, 0]], dtype=np.int32)
    out = voxel.regionprops_table(labels)

    assert "label" in out, "an empty table without a label column is unusable"
    assert sorted(out["label"].tolist()) == [1, 2]
    assert "bbox-0" in out  # skimage's default is ("label", "bbox")


def test_regionprops_table_preserves_property_order() -> None:
    """Output columns follow the requested order with a deduped label last."""
    labels = np.array([[0, 1, 1], [2, 2, 0]], dtype=np.int32)
    # Duplicate "area" and omit "label": dedup must keep first occurrence
    # and append "label" once at the end.
    props = ["area", "perimeter", "area", "centroid"]
    out = voxel.regionprops_table(labels, properties=props)
    keys = list(out.keys())

    assert sum(k == "area" for k in keys) == 1
    assert keys.index("area") < keys.index("perimeter")
    assert keys.index("perimeter") < keys.index("centroid-0")
    assert keys.index("centroid-0") < keys.index("label")


def test_regionprops_table_extra_properties() -> None:
    """extra_properties callables are forwarded and keyed by function name."""

    def intensity_range(regionmask: np.ndarray, intensity: np.ndarray) -> float:
        values = intensity[regionmask]
        return float(values.max() - values.min())

    labels = np.array([[0, 1, 1], [2, 2, 0]], dtype=np.int32)
    intensity = np.array([[0, 10, 20], [5, 5, 0]], dtype=np.float32)

    out = voxel.regionprops_table(
        labels,
        intensity_image=intensity,
        properties=["area"],
        extra_properties=(intensity_range,),
    )

    assert "intensity_range" in out
    by_label = dict(zip(out["label"].tolist(), out["intensity_range"].tolist()))
    assert by_label[1] == 10.0  # intensities {10, 20}
    assert by_label[2] == 0.0  # intensities {5, 5}


def test_regionprops_extra_properties() -> None:
    """extra_properties callables are forwarded and exposed as region attributes."""

    def intensity_range(regionmask: np.ndarray, intensity: np.ndarray) -> float:
        values = intensity[regionmask]
        return float(values.max() - values.min())

    labels = np.array([[0, 1, 1], [2, 2, 0]], dtype=np.int32)
    intensity = np.array([[0, 10, 20], [5, 5, 0]], dtype=np.float32)

    regions = voxel.regionprops(
        labels,
        intensity_image=intensity,
        extra_properties=(intensity_range,),
    )

    by_label = {region.label: region.intensity_range for region in regions}
    assert by_label[1] == 10.0  # intensities {10, 20}
    assert by_label[2] == 0.0  # intensities {5, 5}
