import numpy as np
from tools.unity_image_gate import physical_black_rgb, source_domain_rgb, srgb_to_linear, linear_to_srgb


def test_srgb_roundtrip():
    values=np.linspace(0,1,1000)
    np.testing.assert_allclose(linear_to_srgb(srgb_to_linear(values)),values,atol=1e-7)


def test_mr_roundtrip_preserves_measured_coverage():
    alpha=np.array([[0,.01,.2,.5,1]])
    straight=np.array([.12,.4,.8])[None,None,:]
    premultiplied=straight*alpha[...,None]
    rgba=np.concatenate([physical_black_rgb(premultiplied,alpha),alpha[...,None]],axis=-1)
    np.testing.assert_allclose(source_domain_rgb(rgba),premultiplied,atol=1e-7)
    assert np.isfinite(source_domain_rgb(rgba)).all()


def test_opaque_pixels_are_not_recolored():
    rgb=np.array([[[.02,.5,.9]]]);rgba=np.concatenate([rgb,np.ones((1,1,1))],axis=-1)
    np.testing.assert_allclose(source_domain_rgb(rgba),rgb,atol=1e-7)


def test_linear_mr_not_equal_display_premultiplication():
    source=np.full((1,1,3),.25);alpha=np.full((1,1),.5)
    assert np.all(physical_black_rgb(source,alpha)>source)
