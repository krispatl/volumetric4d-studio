import math
import numpy as np
import torch

from app.workers.spacetime_model import SpacetimeModel
from app.workers.spacetime_refine import AdaptiveRefiner, image_diagnostics, lineage_color_loss, remap_tracks


def fixture():
    rows = np.zeros((4, 28), np.float32)
    rows[:, 0] = np.arange(4)
    rows[:, 3] = np.arange(4)*.1
    rows[:, 9] = 1
    rows[:, 10:13] = [.02, .01, .002]
    rows[:, 13:16] = .5
    rows[:, 25] = .7
    rows[:, 26] = [.1, .2, .3, .4]
    rows[:, 27] = .15
    scene = SpacetimeModel(rows)
    optimizer = torch.optim.Adam(scene.parameters(), lr=.0001)
    sum(p.square().sum() for p in scene.parameters()).backward()
    optimizer.step(); optimizer.zero_grad()
    return scene, optimizer


def test_split_preserves_motion_priors_and_survivor_optimizer_state():
    scene, optimizer = fixture()
    with torch.no_grad():
        scene.opacity_logits[0] = -8
    old = {name: p.detach().clone() for name, p in scene.named_parameters()}
    old_params = list(scene.parameters())
    moment = optimizer.state[scene.means]["exp_avg"].clone()
    priors = {k: v.clone() for k, v in old.items()}
    refiner = AdaptiveRefiner(4, "cpu", 8)
    refiner.observations.fill_(5); refiner.radius.fill_(20); refiner.gradient[1] = .1
    lineage, tracks, event = refiner.refine(scene, optimizer, priors, torch.arange(4),
        {0: (1, np.array([0, 1, 3]), np.array([[1, 1], [2, 2], [3, 3]]), 100)})
    assert event["split"] == 1 and event["pruned"] == 1
    assert lineage.tolist() == [2, 3, 1, 1]
    assert tracks[0][1].tolist() == [1, 2, 3]
    np.testing.assert_array_equal(tracks[0][2], [[3, 3], [2, 2], [2, 2]])
    for name in ["velocities", "time_centers", "log_time_scales", "colors", "sh_rest"]:
        torch.testing.assert_close(getattr(scene, name), old[name][lineage])
    torch.testing.assert_close(scene.means[2:].mean(0), old["means"][1])
    torch.testing.assert_close(optimizer.state[scene.means]["exp_avg"][:2], moment[[2, 3]])
    assert optimizer.state[scene.means]["exp_avg"][2:].count_nonzero() == 0
    assert not any(p in optimizer.state for p in old_params)
    child_a = scene.opacity_logits[2].sigmoid()*math.exp(-1/6)
    torch.testing.assert_close(1-(1-child_a)**2, old["opacity_logits"][1].sigmoid())
    # An actual Adam step after topology change must remain valid.
    sum(p.square().sum() for p in scene.parameters()).backward(); optimizer.step()
    assert np.isfinite(scene.rows()).all()


def test_refinement_respects_cap_and_temporal_inactivity_is_not_pruned():
    scene, optimizer = fixture()
    refiner = AdaptiveRefiner(4, "cpu", 4)
    refiner.gradient.fill_(1); refiner.radius.fill_(20); refiner.observations.fill_(10)
    prior = {k: v.detach().clone() for k, v in scene.named_parameters()}
    _, _, event = refiner.refine(scene, optimizer, prior, torch.arange(4), {})
    assert event["after"] == 4 and event["split"] == 0
    refiner.reset(4)
    _, _, event = refiner.refine(scene, optimizer, prior, torch.arange(4), {})
    assert event["pruned"] == 0


def test_lineage_regularization_is_invariant_to_identical_children():
    colors = torch.arange(12, dtype=torch.float32).reshape(4, 3)/12
    old = (colors.reshape(2, 2, 3)[1]-colors.reshape(2, 2, 3)[0]).square().mean()
    ids = torch.tensor([0, 0, 1, 2, 3])
    torch.testing.assert_close(lineage_color_loss(colors[ids], ids, 4, 2), old)


def test_halo_and_boundary_metrics_detect_spill():
    target = torch.zeros(1, 20, 20, 1); target[:, 6:14, 6:14] = 1
    exact = image_diagnostics(target, target)
    assert exact["boundary_f1_2px"] == 1 and exact["alpha_spill_per_foreground_pixel"] == 0
    predicted = target.clone(); predicted[:, :3] = .5
    assert image_diagnostics(predicted, target)["alpha_spill_per_foreground_pixel"] > 0


def test_temporal_split_keeps_conditional_trajectory_and_shortens_support():
    scene, optimizer = fixture()
    with torch.no_grad():
        scene.velocities[1] = torch.tensor([1., 0., 0.])
        scene.time_centers[1] = .5
        scene.log_time_scales[1] = math.log(.2)
    positions = {t: scene.at(t)[0][1].detach().clone() for t in [0., .5, 1.]}
    prior = {k: v.detach().clone() for k, v in scene.named_parameters()}
    refiner = AdaptiveRefiner(4, "cpu", 8, temporal_split=True, duration=1.)
    refiner.gradient[1] = 1; refiner.radius.fill_(20); refiner.observations.fill_(10)
    _, _, event = refiner.refine(scene, optimizer, prior, torch.arange(4), {})
    assert event["temporal_split"] == 1
    for t, position in positions.items():
        torch.testing.assert_close(scene.at(t)[0][-2:], position.expand(2, 3))
    torch.testing.assert_close(scene.log_time_scales[-2:].exp(), torch.full((2,), .2*math.sqrt(.75)))


def test_fidelity_short_window_temporal_split_is_not_blocked_by_legacy_threshold():
    scene,optimizer=fixture()
    with torch.no_grad():
        scene.velocities[1]=torch.tensor([2.,0.,0.]);scene.time_centers[1]=.5;scene.log_time_scales[1]=math.log(.075)
    prior={k:v.detach().clone() for k,v in scene.named_parameters()}
    refiner=AdaptiveRefiner(4,'cpu',8,temporal_split=True,duration=1.,min_temporal_scale=1.5/24)
    refiner.gradient[1]=1;refiner.radius.fill_(20);refiner.observations.fill_(10)
    _,_,event=refiner.refine(scene,optimizer,prior,torch.arange(4),{})
    assert event['temporal_split']==1
    assert (scene.log_time_scales[-2:].exp()<.075).all()
