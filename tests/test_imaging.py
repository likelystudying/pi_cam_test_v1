import numpy as np
import pytest

from picamtest import imaging
from picamtest.imaging import BBox


def test_luminance_of_gray_is_identity():
    frame = np.full((4, 4, 3), 128, dtype=np.uint8)
    assert np.allclose(imaging.luminance(frame), 128 / 255)


def test_uint8_round_trip():
    f = np.linspace(0, 1, 30).reshape(5, 6)
    assert np.array_equal(imaging.to_uint8(imaging.to_float(imaging.to_uint8(f))), imaging.to_uint8(f))


def test_box_blur_preserves_constant_image():
    img = np.full((10, 12), 0.3)
    assert np.allclose(imaging.box_blur(img, 2), 0.3)


def test_gaussian_blur_reduces_variance():
    rng = np.random.default_rng(0)
    img = rng.random((32, 32))
    assert imaging.gaussian_blur(img, 1.5).var() < img.var() / 4


def test_convolve_rejects_even_kernel():
    with pytest.raises(ValueError):
        imaging.convolve2d(np.zeros((4, 4)), np.ones((2, 2)))


def test_laplacian_variance_drops_with_blur():
    rng = np.random.default_rng(1)
    sharp = rng.random((40, 40))
    blurred = imaging.gaussian_blur(sharp, 2.0)
    assert imaging.laplacian_variance(blurred) < imaging.laplacian_variance(sharp)


def test_median_filter_removes_single_outlier():
    img = np.zeros((9, 9))
    img[4, 4] = 1.0
    assert imaging.median_filter(img, 1)[4, 4] == 0.0


def test_entropy_bounds():
    assert imaging.entropy(np.zeros((8, 8))) == 0.0
    ramp = np.linspace(0, 1, 256 * 4).reshape(32, 32)
    assert imaging.entropy(ramp) > 7.5


def test_downsample_shape_and_mean():
    img = np.arange(64, dtype=float).reshape(8, 8)
    small = imaging.downsample(img, 2)
    assert small.shape == (4, 4)
    assert small.mean() == pytest.approx(img.mean())


def test_bbox_iou():
    a = BBox(0, 0, 10, 10)
    assert a.iou(a) == 1.0
    assert a.iou(BBox(20, 20, 30, 30)) == 0.0
    assert a.iou(BBox(5, 0, 15, 10)) == pytest.approx(50 / 150)


def test_connected_components_counts_regions():
    mask = np.zeros((10, 10), dtype=bool)
    mask[1:3, 1:3] = True
    mask[6:9, 5:9] = True
    mask[1, 8] = True
    labels, n = imaging.connected_components(mask)
    assert n == 3
    boxes = imaging.component_boxes(labels, n, min_area=2)
    assert sorted(b.area for b, _ in boxes) == [4, 12]


def test_connected_components_merges_u_shape():
    mask = np.zeros((5, 5), dtype=bool)
    mask[0:4, 0] = True
    mask[0:4, 4] = True
    mask[3, :] = True
    _, n = imaging.connected_components(mask)
    assert n == 1


def test_otsu_splits_bimodal():
    img = np.concatenate([np.full(100, 0.2), np.full(100, 0.8)]).reshape(10, 20)
    t = imaging.otsu_threshold(img)
    assert 0.2 < t < 0.8
