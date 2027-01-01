"""Tests of the code-v16 error aggregation helpers (gut_refinement.near_scale, coverage_mean)."""
import torch

from gut_refinement import coverage_mean, near_scale


def test_near_scale():
    z = torch.tensor([-1., 0., .5, 1., 3.])
    assert torch.allclose(near_scale(z, 1.), torch.tensor([0., 0., .25, 1., 1.]))
    assert torch.allclose(near_scale(z, 2.), torch.tensor([0., 0., .0625, .25, 1.]))


def test_coverage_mean_weights_views_by_pixels():
    # Gaussian 0: bad (score 100) in a view where it covers 400 px, fine in a view with 100 px.
    # Gaussian 1: bad (score 100) only in a view where it covers 10 px, fine over 990 px elsewhere (glare in one view).
    cover = torch.tensor([[400., 100.], [10., 990.]])
    score = torch.tensor([[100., 0.], [100., 0.]])
    mean = coverage_mean((cover * score).sum(1), cover.sum(1))
    assert torch.allclose(mean, torch.tensor([80., 1.]))
    assert float(score.max(1).values[0]) == float(score.max(1).values[1]) == 100.   # the worst-view rule cannot tell them apart


def test_coverage_mean_needs_a_pixel():
    assert coverage_mean(torch.tensor([5., 0.]), torch.tensor([.5, 0.])).tolist() == [0., 0.]
