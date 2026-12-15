import numpy as np
import pytest
from PIL import Image
from app.workers.spacetime_train import config_for_mode
from app.workers.smplx_photometric import _load_target


def test_ultra_has_higher_bounded_resolution_and_point_budget():
    standard, ultra = config_for_mode("native4d"), config_for_mode("native4d_ultra")
    assert ultra.render_size == 2048 > standard.render_size
    assert ultra.max_points == 240000 > standard.max_points
    assert ultra.samples_per_segment > standard.samples_per_segment
    assert ultra.iterations == 6000
    with pytest.raises(ValueError):
        config_for_mode("typo")


def test_ultra_preserves_source_detail_without_inventing_pixels(tmp_path):
    path = tmp_path / "source.png"
    Image.new("RGB", (2560, 1440), "white").save(path)
    matte = np.ones((1440, 2560), dtype=np.float32)
    rgb, *_ = _load_target(path, matte, 2048, crop_to_subject=False)
    assert rgb.shape == (1152, 2048, 3)
    Image.new("RGB", (320, 240), "white").save(path)
    rgb, *_ = _load_target(path, np.ones((240, 320)), 2048, crop_to_subject=False)
    assert rgb.shape == (240, 320, 3)


def test_adaptive_is_opt_in_with_same_ultra_resource_cap():
    baseline, adaptive = config_for_mode("native4d_ultra"), config_for_mode("native4d_adaptive")
    assert not baseline.adaptive and not baseline.temporal_split
    assert adaptive.adaptive and adaptive.temporal_split
    assert adaptive.render_size == baseline.render_size == 2048
    assert adaptive.max_points == baseline.max_points == 240000
    assert adaptive.iterations == baseline.iterations == 6000
    assert adaptive.refine_start == 300 and adaptive.boundary_weight == 0
