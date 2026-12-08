"""Implement extraction of 3D voxel-based morphological features.

Executing regionprops on GPU currently does not provide performance gains, see:
https://github.com/rapidsai/cucim/issues/241
"""

from typing import cast
from itertools import compress
from collections.abc import Mapping

import numpy as np
import numpy.typing as npt

from ..cuda import asnumpy, is_gpu_array, on_device_of, to_same_device
from ..skimage import measure


def regionprops(
    label_image: npt.ArrayLike,
    intensity_image: npt.ArrayLike | None = None,
    spacing: list[float] | None = None,
    extra_properties: tuple | None = None,
) -> list:
    """Extract region-based morphological features.

    Parameters
    ----------
    extra_properties : tuple of callable, optional
        User-defined property functions ``func(regionmask, intensity)``
        forwarded to ``measure.regionprops`` (both skimage and cucim
        accept them).
    """
    # cucim requires spacing as tuple for kernel memoization
    spacing_arg = tuple(spacing) if spacing is not None else None
    return measure.regionprops(
        label_image,
        intensity_image,
        spacing=spacing_arg,
        extra_properties=extra_properties,
    )


def regionprops_table(
    label_image: npt.ArrayLike,
    intensity_image: npt.ArrayLike | None = None,
    properties: list[str] | None = None,
    spacing: list[float] | None = None,
    extra_properties: tuple | None = None,
) -> dict[str, np.ndarray]:
    """Extract region-based morphological features and return in pandas-compatible format.

    Parameters
    ----------
    properties : list of str, optional
        Properties to compute. ``"label"`` is appended when missing so the
        table can always be keyed by label. When ``None``, the underlying
        ``measure.regionprops_table`` default (``("label", "bbox")``) is used.
    extra_properties : tuple of callable, optional
        User-defined property functions ``func(regionmask, intensity)``
        forwarded to ``measure.regionprops_table`` (both skimage and
        cucim accept them).
    """
    # cucim requires spacing as tuple for kernel memoization
    spacing_arg = tuple(spacing) if spacing is not None else None
    # Leaving the argument out lets ``regionprops_table`` apply its own default.
    # Passing an empty list instead returns an empty dict without even a ``label``
    # column, which is not a usable table.
    properties_kwarg: dict[str, list[str]] = {}
    if properties is not None:
        # Order-preserving dedup. A bare ``set()`` iterates in an order that
        # depends on the interpreter hash seed, which differs per spawned
        # process worker, so it would scramble the output column order across
        # multiprocessing workers and misalign the pooled feature matrix.
        properties_kwarg["properties"] = list(dict.fromkeys([*properties, "label"]))
    gpu_labels = cast(np.ndarray, label_image) if is_gpu_array(label_image) else None
    with on_device_of(label_image):
        if (
            gpu_labels is not None
            and gpu_labels.dtype.kind == "i"
            and gpu_labels.size
            and int(gpu_labels.min()) < 0
        ):
            # Interpret negatives as background before cuCIM narrows labels to
            # an unsigned dtype, where they could wrap onto a positive label.
            gpu_labels = np.maximum(gpu_labels, 0)
            label_image = gpu_labels
        table = measure.regionprops_table(
            label_image,
            intensity_image,
            spacing=spacing_arg,
            extra_properties=extra_properties,
            **properties_kwarg,
        )
        if gpu_labels is not None and table["label"].size:
            # cuCIM includes a row for every label up to the maximum. Retain
            # rows for labels present in the image and preserve column types.
            present = np.bincount(gpu_labels.ravel())[table["label"]] > 0
            if not bool(present.all()):
                host_present = None
                for name, column in table.items():
                    if is_gpu_array(column):
                        table[name] = column[present]
                        continue
                    if host_present is None:
                        host_present = asnumpy(present)
                    if isinstance(column, (list, tuple)):
                        table[name] = type(column)(compress(column, host_present))
                    else:
                        table[name] = column[host_present]
    return table


def extract_features(
    label_image: npt.ArrayLike,
    features: list[str],
    feature_ranges: Mapping[str, tuple[float, float] | np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Extract features from a label image using regionprops.

    Returns
    -------
    labels : np.ndarray
        Label of each row, background excluded.
    feature_values : np.ndarray
        ``(n_labels, n_columns)`` feature matrix.
    column_names : list of str
        Name of each column, in column order. ``regionprops_table`` expands
        vector properties into one column per component (3D ``"centroid"``
        becomes ``"centroid-0"``, ``"centroid-1"``, ``"centroid-2"``), and the
        columns are sorted alphabetically, so neither the number of columns nor
        their order matches ``features``. Callers that key results by feature
        must use these names.
    """
    image_props = regionprops_table(label_image, properties=features)
    column_names = sorted(
        [
            feat
            for feat in image_props.keys()
            if feat != "label" and feat.split("-")[0] in features
        ]
    )
    feature_values = np.column_stack([image_props[feat] for feat in column_names])
    if feature_ranges is not None:
        missing = [feat for feat in column_names if feat not in feature_ranges]
        if missing:
            raise ValueError(
                "Mismatch between extracted features and provided ranges; "
                f"no range given for {missing}. Note that vector properties are "
                "expanded into per-component columns, which must be keyed "
                "individually (e.g. 'centroid-0', not 'centroid')."
            )
        feature_values = norm_features_by_range(
            feature_values, column_names, feature_ranges
        )
    labels = image_props["label"]
    return labels, feature_values, column_names


def norm_features_by_range(
    feature_values: npt.ArrayLike,
    features: list[str],
    min_max_ranges: Mapping[str, tuple[float, float] | np.ndarray],
) -> np.ndarray:
    """Normalize features using explicit bounds or arrays of percentiles."""
    # Bounds may be tuples or percentile arrays, of scalars on either device;
    # float() reads each one on the host. The float dtype is required: integer
    # ranges would truncate the zero-range epsilon below back to 0 and produce
    # infinities.
    bounds = np.array(
        [[float(min_max_ranges[f][0]), float(min_max_ranges[f][1])] for f in features]
    ).reshape(-1, 2)
    mins = bounds[:, 0]
    ranges = bounds[:, 1] - mins
    ranges[ranges == 0] = np.finfo(np.float32).eps
    with on_device_of(feature_values):
        mins = to_same_device(mins, feature_values)  # type: ignore[arg-type]
        ranges = to_same_device(ranges, feature_values)  # type: ignore[arg-type]
        return (feature_values - mins) / ranges


def calculate_feature_percentiles(
    regionprops_dict: dict[str, np.ndarray],
    percentiles: tuple[float, ...] = (0.01, 0.99),
    features_include: list[str] | None = None,
    features_exclude: list[str] | None = None,
) -> dict[str, np.ndarray]:
    """Calculate percentiles of features in regionprops.

    ``percentiles`` are fractions in ``[0, 1]`` (they are multiplied by 100
    before being passed to ``np.percentile``), so the 1st and 99th percentiles
    are ``(0.01, 0.99)`` and not ``(1, 99)``.
    """
    percentile_values = np.asarray(percentiles) * 100
    if features_include is not None:
        features = [f for f in features_include if f in regionprops_dict]
    else:
        features = list(regionprops_dict.keys())
    if features_exclude is not None:
        features = [f for f in features if f not in features_exclude]
    return {f: np.percentile(regionprops_dict[f], percentile_values) for f in features}
