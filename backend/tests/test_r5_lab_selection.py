from tools.stage_r5_lab import no_regression


def test_cleanup_gate_does_not_trade_sharpness_for_temporal_or_silhouette_regression():
    base=dict(psnr_db=33,ssim=.93,alpha_spill_per_foreground_pixel=.007,boundary_f1_2px=.98,
              gradient_l1=.005,flow_residual_mae=.008)
    assert no_regression(base,dict(base,psnr_db=34,gradient_l1=.0045))
    assert not no_regression(base,dict(base,psnr_db=36,flow_residual_mae=.02))
    assert not no_regression(base,dict(base,psnr_db=36,alpha_spill_per_foreground_pixel=.01))
    assert not no_regression(base,dict(base,psnr_db=36,boundary_f1_2px=.95))
    assert not no_regression(base,dict(base,psnr_db=36,gradient_l1=.006))
    assert not no_regression(base,{k:v for k,v in base.items() if k!='flow_residual_mae'})
