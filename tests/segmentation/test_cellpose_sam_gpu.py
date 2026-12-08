"""Tests for the GPU-resident Cellpose-SAM eval path.

Module-level imports stay free of optional deps (cellpose/cupy/torch) so the
suite collects on CPU/no-GPU CI; GPU/cellpose-dependent tests skip cleanly.
"""

from typing import Any
from collections.abc import Callable

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d


def _require_cellpose_v4() -> None:
    pytest.importorskip("cellpose")
    from cellpose import models

    if not hasattr(models, "CellposeModel"):  # pragma: no cover
        pytest.skip("requires cellpose>=4 (SAM)")


@pytest.fixture(scope="module")
def cellpose_model() -> Any:
    """Return a factory caching one ``CellposeModel`` per backbone for the module.

    ``eval`` / ``segment_cellpose`` are read-only inference, so a single instance
    per backbone is shared across the module's tests instead of reloading the
    weights for every test (``cpsam`` alone is used by most parity tests). Lazy:
    nothing is built until a test that cleared its GPU/cellpose guards asks for a
    model, so no-GPU/no-cellpose runs never construct one.
    """
    cache: dict[str, Any] = {}

    def _get(pretrained_model: str) -> Any:
        from cellpose.models import CellposeModel

        if pretrained_model not in cache:
            cache[pretrained_model] = CellposeModel(
                gpu=True, pretrained_model=pretrained_model
            )
        return cache[pretrained_model]

    yield _get

    if cache:  # models were built -> a CUDA GPU + torch are present
        cache.clear()
        import torch

        torch.cuda.empty_cache()


def _disks(h: int = 224, w: int = 224, centers=None, r: int = 15) -> np.ndarray:
    centers = centers or [
        (40, 40),
        (40, 110),
        (40, 180),
        (110, 40),
        (110, 110),
        (110, 180),
        (180, 40),
        (180, 110),
        (180, 180),
    ]
    img = np.zeros((h, w), np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    for cy, cx in centers:
        img[(yy - cy) ** 2 + (xx - cx) ** 2 <= r * r] = 200.0
    return img + np.random.default_rng(0).normal(0, 3, img.shape).astype(np.float32)


def _volume_3d(lz: int = 20, h: int = 80, w: int = 80) -> np.ndarray:
    """Small 3D grayscale volume with a few spherical blobs."""
    vol = np.zeros((lz, h, w), np.float32)
    zz, yy, xx = np.mgrid[0:lz, 0:h, 0:w]
    for cz, cy, cx in [(10, 28, 28), (10, 55, 55), (7, 30, 58)]:
        vol[(zz - cz) ** 2 + (yy - cy) ** 2 + (xx - cx) ** 2 <= 12**2] = 200.0
    return vol + np.random.default_rng(2).normal(0, 3, vol.shape).astype(np.float32)


def _zstack(nz: int = 6) -> np.ndarray:
    """Z-stack of 2D disk images (same objects per plane) for stitching."""
    return np.stack(
        [_disks(centers=[(60, 60), (60, 150), (150, 100)], r=16) for _ in range(nz)]
    )


def test_segmentation_imports_without_optional_deps() -> None:
    """``import cubic.segmentation`` must succeed even without cellpose/cupy/torch."""
    import importlib

    mod = importlib.import_module("cubic.segmentation")
    assert hasattr(mod, "segment_cellpose")
    assert hasattr(mod, "segment_cpsam")  # deprecated alias still exported


def test_deprecated_segment_cpsam_alias_warns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``segment_cpsam`` warns and forwards verbatim to ``segment_cellpose``."""
    from cubic.segmentation import cellpose_sam_gpu as g

    captured: dict[str, Any] = {}

    def _stub(model: Any, x: Any, **kwargs: Any) -> tuple[Any, list, Any]:
        captured["model"], captured["x"], captured["kwargs"] = model, x, kwargs
        return "masks", [None], "styles"

    monkeypatch.setattr(g, "segment_cellpose", _stub)
    sentinel = object()
    with pytest.warns(DeprecationWarning, match="segment_cellpose"):
        out = g.segment_cpsam(sentinel, 123, bsize=384, do_3D=True)

    assert out == ("masks", [None], "styles")
    assert captured["model"] is sentinel and captured["x"] == 123
    assert captured["kwargs"] == {"bsize": 384, "do_3D": True}


def test_resident_requires_cellpose(monkeypatch: pytest.MonkeyPatch) -> None:
    """A clear ImportError is raised when cellpose (v4) is unavailable."""
    from cubic.segmentation import cellpose_sam_gpu as g

    monkeypatch.setattr(g, "_CELLPOSE_AVAILABLE", False)
    with pytest.raises(ImportError):
        g.segment_cellpose(object(), np.zeros((32, 32), np.float32))


def test_resident_rejects_non_cuda_model() -> None:
    """The GPU-only orchestrator rejects a CPU model with a clear RuntimeError."""
    _require_cellpose_v4()
    import torch

    from cubic.segmentation import cellpose_sam_gpu as g

    class _Net:
        dtype = torch.float32

    class _Model:
        backbone = "sam_vitl"
        net = _Net()
        device = torch.device("cpu")

    with pytest.raises(RuntimeError):
        g.segment_cellpose(_Model(), np.zeros((32, 32), np.float32))


def test_sam_model_exposes_v4_api(
    gpu_available: bool, cellpose_model: Callable[[str], Any]
) -> None:
    """Fail loudly on a v3 env: SAM model must expose backbone + net.dtype."""
    if not gpu_available:
        pytest.skip("requires a CUDA GPU")
    _require_cellpose_v4()

    model = cellpose_model("cpsam")
    assert hasattr(model, "backbone")
    assert hasattr(model.net, "dtype")
    assert model.device.type == "cuda"


def test_building_blocks_run_on_cpu() -> None:
    """Device-agnostic leaves run on NumPy (CPU), independent of the orchestrator."""
    _require_cellpose_v4()
    from cubic.segmentation import cellpose_sam_gpu as g

    img = np.random.default_rng(0).random((3, 100, 120)).astype(np.float32)
    IMG, ysub, xsub, Ly, Lx = g.make_tiles(img, bsize=64, augment=False)
    assert isinstance(IMG, np.ndarray)
    assert IMG.shape[1] == 3

    x = (np.random.default_rng(1).random((1, 64, 64, 3)) * 1000).astype(np.float32)
    out = g.normalize_img_gpu(x, **g._NORMALIZE_DEFAULT)
    assert isinstance(out, np.ndarray) and out.shape == x.shape

    # tile-norm and sharpen leaves are device-agnostic too (run on NumPy)
    tiled = g.normalize_img_gpu(
        x.copy(), **{**g._NORMALIZE_DEFAULT, "tile_norm_blocksize": 32}
    )
    assert isinstance(tiled, np.ndarray) and tiled.shape == x.shape

    sharp = g.normalize_img_gpu(
        x.copy(), **{**g._NORMALIZE_DEFAULT, "sharpen_radius": 8, "smooth_radius": 2}
    )
    assert isinstance(sharp, np.ndarray) and sharp.shape == x.shape


@pytest.mark.parametrize("use_gpu", [False, True])
@pytest.mark.parametrize("multichannel", [False, True])
def test_tile_normalization_preserves_2d_shape_and_input(
    use_gpu: bool, multichannel: bool, gpu_available: bool
) -> None:
    """The 2D layout matches the same image with explicit Z and channel axes."""
    from cubic.cuda import ascupy, asnumpy, get_device
    from cubic.segmentation.cellpose_sam_gpu import _normalize99_tile_gpu

    if use_gpu and not gpu_available:
        pytest.skip("GPU not available")
    y, x = np.indices((32, 40), dtype=np.float32)
    if multichannel:
        image = np.stack((y + x / 40, 2 * y + x / 10), axis=-1)
        expanded = image[None]
    else:
        image = y[:, :1]
        expanded = image[None, ..., None]

    source = ascupy(image) if use_gpu else image.copy()
    reference = ascupy(expanded) if use_gpu else expanded.copy()
    result = _normalize99_tile_gpu(source, blocksize=12, norm3D=True)
    expected = _normalize99_tile_gpu(reference, blocksize=12, norm3D=True)

    np.testing.assert_array_equal(asnumpy(source), image)
    assert get_device(result) == ("GPU" if use_gpu else "CPU")
    assert result.shape == image.shape
    assert result.dtype == image.dtype
    result_host = asnumpy(result)
    assert np.isfinite(result_host).all()
    # Tile bounds map local percentiles near 0 and 1, so the median pixel lands
    # near 0.5; the unnormalized ramps have medians of 15 or more.
    assert abs(np.median(result_host) - 0.5) < 0.15
    np.testing.assert_allclose(result_host, asnumpy(expected).reshape(image.shape))


@pytest.mark.parametrize("use_gpu", [False, True])
@pytest.mark.parametrize("norm3d", [False, True], ids=["plane-bounds", "volume-bounds"])
def test_tile_normalization_3d_bounds(
    use_gpu: bool, norm3d: bool, gpu_available: bool
) -> None:
    """A ZYX image uses per-plane or volume-wide bounds as requested."""
    from cubic.cuda import ascupy, asnumpy, get_device
    from cubic.segmentation.cellpose_sam_gpu import _normalize99_tile_gpu

    if use_gpu and not gpu_available:
        pytest.skip("GPU not available")
    ramp = np.arange(80, dtype=np.float32).reshape(8, 10)
    volume = np.stack((ramp, 40 + 2 * ramp, 150 + 3 * ramp))
    source = ascupy(volume) if use_gpu else volume.copy()

    # Each plane fits in one tile. Its percentile bounds are uniform in XY and
    # smoothed along Z. Volume mode then averages these bounds across planes.
    bounds = np.percentile(volume, (1, 99), axis=(1, 2))
    bounds = gaussian_filter1d(bounds, 1, axis=1)
    if norm3d:
        bounds = bounds.mean(axis=1, keepdims=True)
    lower, upper = bounds[..., None, None]
    expected = (volume - lower) / (upper - lower)

    result = _normalize99_tile_gpu(source, blocksize=16, norm3D=norm3d, is3D=True)
    assert get_device(result) == ("GPU" if use_gpu else "CPU")
    assert result.shape == volume.shape
    assert result.dtype == volume.dtype
    np.testing.assert_array_equal(asnumpy(source), volume)
    np.testing.assert_allclose(asnumpy(result), expected, rtol=2e-6, atol=3e-7)


def test_parity_2d_vs_stock(
    gpu_available: bool, cellpose_model: Callable[[str], Any]
) -> None:
    """Resident masks match stock CellposeModel.eval (AP >= 0.95 @ IoU 0.5)."""
    if not gpu_available:
        pytest.skip("requires a CUDA GPU")
    _require_cellpose_v4()
    from cubic.segmentation import segment_cellpose
    from cubic.metrics.average_precision import average_precision

    img = _disks()
    model = cellpose_model("cpsam")
    m_stock, _, _ = model.eval(img, diameter=None, do_3D=False)
    m_gpu, _, _ = segment_cellpose(model, img, do_3D=False, download=True)

    m_stock = m_stock.astype(np.int32)
    m_gpu = np.asarray(m_gpu).astype(np.int32)
    ap, _, _, _ = average_precision(m_stock, m_gpu, [0.5])
    assert ap[0] >= 0.95, (
        f"AP@0.5={ap[0]:.3f} (stock n={m_stock.max()}, gpu n={m_gpu.max()})"
    )


def test_parity_tile_norm_2d_vs_stock(
    gpu_available: bool, cellpose_model: Callable[[str], Any]
) -> None:
    """tile_norm_blocksize>0 (2D) matches stock eval (AP >= 0.95 @ IoU 0.5)."""
    if not gpu_available:
        pytest.skip("requires a CUDA GPU")
    _require_cellpose_v4()
    from cubic.segmentation import segment_cellpose
    from cubic.metrics.average_precision import average_precision

    img = _disks()
    normalize = {"tile_norm_blocksize": 64}
    model = cellpose_model("cpsam")
    m_stock, _, _ = model.eval(img, diameter=None, do_3D=False, normalize=normalize)
    m_gpu, _, _ = segment_cellpose(
        model, img, do_3D=False, normalize=normalize, download=True
    )

    m_stock = m_stock.astype(np.int32)
    m_gpu = np.asarray(m_gpu).astype(np.int32)
    ap, _, _, _ = average_precision(m_stock, m_gpu, [0.5])
    assert ap[0] >= 0.95, (
        f"AP@0.5={ap[0]:.3f} (stock n={m_stock.max()}, gpu n={m_gpu.max()})"
    )


def test_parity_tile_norm_3d_vs_stock(
    gpu_available: bool, cellpose_model: Callable[[str], Any]
) -> None:
    """tile_norm_blocksize>0 (do_3D, norm3D) matches stock eval (AP >= 0.95)."""
    if not gpu_available:
        pytest.skip("requires a CUDA GPU")
    _require_cellpose_v4()
    from cubic.segmentation import segment_cellpose
    from cubic.metrics.average_precision import average_precision

    vol = _volume_3d()
    normalize = {"tile_norm_blocksize": 32}
    model = cellpose_model("cpsam")
    m_stock, _, _ = model.eval(
        vol, z_axis=0, diameter=None, do_3D=True, normalize=normalize
    )
    m_gpu, _, _ = segment_cellpose(
        model, vol, z_axis=0, do_3D=True, normalize=normalize, download=True
    )

    m_stock = np.asarray(m_stock).astype(np.int32)
    m_gpu = np.asarray(m_gpu).astype(np.int32)
    assert m_stock.shape == m_gpu.shape == vol.shape
    ap, _, _, _ = average_precision(m_stock, m_gpu, [0.5])
    assert ap[0] >= 0.95, (
        f"AP@0.5={ap[0]:.3f} (stock n={m_stock.max()}, gpu n={m_gpu.max()})"
    )


def test_parity_sharpen_2d_vs_stock(
    gpu_available: bool, cellpose_model: Callable[[str], Any]
) -> None:
    """sharpen_radius/smooth_radius>0 (2D) matches stock eval (AP >= 0.95)."""
    if not gpu_available:
        pytest.skip("requires a CUDA GPU")
    _require_cellpose_v4()
    from cubic.segmentation import segment_cellpose
    from cubic.metrics.average_precision import average_precision

    img = _disks()
    normalize = {"sharpen_radius": 8, "smooth_radius": 2}
    model = cellpose_model("cpsam")
    m_stock, _, _ = model.eval(img, diameter=None, do_3D=False, normalize=normalize)
    m_gpu, _, _ = segment_cellpose(
        model, img, do_3D=False, normalize=normalize, download=True
    )

    m_stock = m_stock.astype(np.int32)
    m_gpu = np.asarray(m_gpu).astype(np.int32)
    ap, _, _, _ = average_precision(m_stock, m_gpu, [0.5])
    assert ap[0] >= 0.95, (
        f"AP@0.5={ap[0]:.3f} (stock n={m_stock.max()}, gpu n={m_gpu.max()})"
    )


def test_list_input_returns_per_image_lists(
    gpu_available: bool, cellpose_model: Callable[[str], Any]
) -> None:
    """A list of images is processed per-image (mirrors eval) and matches stock."""
    if not gpu_available:
        pytest.skip("requires a CUDA GPU")
    _require_cellpose_v4()
    from cubic.segmentation import segment_cellpose
    from cubic.metrics.average_precision import average_precision

    imgs = [_disks(), _disks(centers=[(60, 60), (160, 160), (60, 160)], r=18)]
    model = cellpose_model("cpsam")
    m_stock, _, _ = model.eval(imgs, diameter=None, do_3D=False)
    m_gpu, flows, styles = segment_cellpose(model, imgs, do_3D=False, download=True)

    assert (
        isinstance(m_gpu, list) and isinstance(flows, list) and isinstance(styles, list)
    )
    assert len(m_gpu) == len(imgs)
    for ms, mg in zip(m_stock, m_gpu):
        ap, _, _, _ = average_precision(
            np.asarray(ms).astype(np.int32), np.asarray(mg).astype(np.int32), [0.5]
        )
        assert ap[0] >= 0.95, f"AP@0.5={ap[0]:.3f}"


def test_parity_3d_vs_stock(
    gpu_available: bool, cellpose_model: Callable[[str], Any]
) -> None:
    """3D (do_3D=True) resident masks match stock eval (AP >= 0.95 @ IoU 0.5)."""
    if not gpu_available:
        pytest.skip("requires a CUDA GPU")
    _require_cellpose_v4()
    from cubic.segmentation import segment_cellpose
    from cubic.metrics.average_precision import average_precision

    vol = _volume_3d()
    model = cellpose_model("cpsam")
    m_stock, _, _ = model.eval(vol, z_axis=0, diameter=None, do_3D=True)
    m_gpu, _, _ = segment_cellpose(model, vol, z_axis=0, do_3D=True, download=True)

    m_stock = np.asarray(m_stock).astype(np.int32)
    m_gpu = np.asarray(m_gpu).astype(np.int32)
    assert m_stock.shape == m_gpu.shape == vol.shape
    ap, _, _, _ = average_precision(m_stock, m_gpu, [0.5])
    assert ap[0] >= 0.95, (
        f"AP@0.5={ap[0]:.3f} (stock n={m_stock.max()}, gpu n={m_gpu.max()})"
    )


def test_parity_stitch_vs_stock(
    gpu_available: bool, cellpose_model: Callable[[str], Any]
) -> None:
    """Stitched 3D masks (stitch_threshold>0) match stock eval (AP >= 0.95)."""
    if not gpu_available:
        pytest.skip("requires a CUDA GPU")
    _require_cellpose_v4()
    from cubic.segmentation import segment_cellpose
    from cubic.metrics.average_precision import average_precision

    stack = _zstack()
    model = cellpose_model("cpsam")
    m_stock, _, _ = model.eval(
        stack, z_axis=0, diameter=None, do_3D=False, stitch_threshold=0.5
    )
    m_gpu, _, _ = segment_cellpose(
        model, stack, z_axis=0, do_3D=False, stitch_threshold=0.5, download=True
    )

    m_stock = np.asarray(m_stock).astype(np.int32)
    m_gpu = np.asarray(m_gpu).astype(np.int32)
    assert m_stock.shape == m_gpu.shape == stack.shape
    ap, _, _, _ = average_precision(m_stock, m_gpu, [0.5])
    assert ap[0] >= 0.95, (
        f"AP@0.5={ap[0]:.3f} (stock n={m_stock.max()}, gpu n={m_gpu.max()})"
    )


def test_fill_holes_fills_interior(gpu_available: bool) -> None:
    """_fill_holes_and_size_filter actually fills interior holes (writes back)."""
    if not gpu_available:
        pytest.skip("requires a CUDA GPU")
    cp = pytest.importorskip("cupy")
    from cubic.segmentation.cellpose_dynamics import _fill_holes_and_size_filter

    lbl = cp.zeros((40, 40), dtype=cp.uint16)
    yy, xx = cp.mgrid[0:40, 0:40]
    r2 = (yy - 20) ** 2 + (xx - 20) ** 2
    lbl[(r2 <= 12**2) & (r2 > 4**2)] = 1  # annulus: solid disk with a hole
    assert int(lbl[20, 20]) == 0  # hole present before filling

    out = _fill_holes_and_size_filter(lbl.copy(), min_size=5)
    assert int(out[20, 20]) == 1  # interior hole filled (slice write-back works)


def test_residency_single_download(
    gpu_available: bool, cellpose_model: Callable[[str], Any]
) -> None:
    """download=False: only the final mask leaves the GPU; flows stay CuPy."""
    if not gpu_available:
        pytest.skip("requires a CUDA GPU")
    _require_cellpose_v4()
    from cubic.cuda import get_device
    from cubic.segmentation import cellpose_sam_gpu as g

    img = _disks()
    model = cellpose_model("cpsam")

    calls = {"n": 0}
    orig = g.asnumpy

    def _spy(arr):
        calls["n"] += 1
        return orig(arr)

    g.asnumpy = _spy
    try:
        masks, flows, _ = g.segment_cellpose(model, img, do_3D=False, download=False)
    finally:
        g.asnumpy = orig

    assert isinstance(masks, np.ndarray)  # mask downloaded
    assert flows[0] is None  # dx_to_circ skipped (CPU-only)
    assert get_device(flows[1]) == "GPU"  # dP stays resident
    assert get_device(flows[2]) == "GPU"  # cellprob stays resident
    assert calls["n"] == 1  # exactly one device->host array transfer


# new Cellpose v4 backbones: cpsam_v2 (SAM-ViTL), cpdino (DINOv3-ViTL),
# cpdino-vitb (DINOv3-ViTB). Each routes through segment_cellpose with the
# backbone-appropriate default tile size (256 for SAM, 384 for DINO).
@pytest.mark.parametrize("pretrained_model", ["cpsam_v2", "cpdino", "cpdino-vitb"])
def test_parity_2d_vs_stock_new_models(
    gpu_available: bool, cellpose_model: Callable[[str], Any], pretrained_model: str
) -> None:
    """Each new v4 model's resident masks match stock eval (AP >= 0.95)."""
    if not gpu_available:
        pytest.skip("requires a CUDA GPU")
    _require_cellpose_v4()
    from cubic.segmentation import segment_cellpose
    from cubic.metrics.average_precision import average_precision

    img = _disks()
    model = cellpose_model(pretrained_model)
    m_stock, _, _ = model.eval(img, diameter=None, do_3D=False)
    m_gpu, _, _ = segment_cellpose(model, img, do_3D=False, download=True)

    m_stock = np.asarray(m_stock).astype(np.int32)
    m_gpu = np.asarray(m_gpu).astype(np.int32)
    ap, _, _, _ = average_precision(m_stock, m_gpu, [0.5])
    assert ap[0] >= 0.95, (
        f"{pretrained_model} AP@0.5={ap[0]:.3f} "
        f"(stock n={m_stock.max()}, gpu n={m_gpu.max()})"
    )


def test_parity_3d_vs_stock_dino(
    gpu_available: bool, cellpose_model: Callable[[str], Any]
) -> None:
    """A DINO backbone (cpdino) matches stock eval in 3D (AP >= 0.95)."""
    if not gpu_available:
        pytest.skip("requires a CUDA GPU")
    _require_cellpose_v4()
    from cubic.segmentation import segment_cellpose
    from cubic.metrics.average_precision import average_precision

    vol = _volume_3d()
    model = cellpose_model("cpdino")
    assert model.backbone == "dino_vitl"
    m_stock, _, _ = model.eval(vol, z_axis=0, diameter=None, do_3D=True)
    m_gpu, _, _ = segment_cellpose(model, vol, z_axis=0, do_3D=True, download=True)

    m_stock = np.asarray(m_stock).astype(np.int32)
    m_gpu = np.asarray(m_gpu).astype(np.int32)
    assert m_stock.shape == m_gpu.shape == vol.shape
    ap, _, _, _ = average_precision(m_stock, m_gpu, [0.5])
    assert ap[0] >= 0.95, (
        f"AP@0.5={ap[0]:.3f} (stock n={m_stock.max()}, gpu n={m_gpu.max()})"
    )


def test_resolve_bsize_defaults_and_guard() -> None:
    """_resolve_bsize is the single backbone->tile-size rule (no GPU/cellpose)."""
    from cubic.segmentation import cellpose_sam_gpu as g

    assert g._resolve_bsize("sam_vitl", None) == 256  # SAM default
    assert g._resolve_bsize("sam_vitl", 256) == 256
    assert g._resolve_bsize("dino_vitl", None) == 384  # DINO default
    assert g._resolve_bsize("dino_vitb", None) == 384
    assert g._resolve_bsize("dino_vitl", 256) == 256  # DINO accepts other sizes
    with pytest.raises(ValueError, match="bsize"):
        g._resolve_bsize("sam_vitl", 128)  # SAM is pinned to 256
    with pytest.raises(ValueError, match="positive"):
        g._resolve_bsize("dino_vitl", 0)  # non-positive tile size rejected
    with pytest.raises(ValueError, match="positive"):
        g._resolve_bsize("dino_vitb", -16)


def test_dino_bsize_override_parity(
    gpu_available: bool, cellpose_model: Callable[[str], Any]
) -> None:
    """A custom bsize threads through for DINO and matches stock eval at bsize."""
    if not gpu_available:
        pytest.skip("requires a CUDA GPU")
    _require_cellpose_v4()
    from cubic.segmentation import segment_cellpose
    from cubic.metrics.average_precision import average_precision

    img = _disks()
    model = cellpose_model("cpdino-vitb")
    assert model.backbone == "dino_vitb"
    m_stock, _, _ = model.eval(img, diameter=None, do_3D=False, bsize=256)
    m_gpu, _, _ = segment_cellpose(model, img, do_3D=False, bsize=256, download=True)

    m_stock = np.asarray(m_stock).astype(np.int32)
    m_gpu = np.asarray(m_gpu).astype(np.int32)
    ap, _, _, _ = average_precision(m_stock, m_gpu, [0.5])
    assert ap[0] >= 0.95, (
        f"AP@0.5={ap[0]:.3f} (stock n={m_stock.max()}, gpu n={m_gpu.max()})"
    )
