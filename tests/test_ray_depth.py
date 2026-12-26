# SPDX-License-Identifier: MIT
"""Analytic and independent distribution checks for the mesh guidance channels."""

import pytest
import torch

from gaussian_head_actor.volumetric.ray_depth import features, resolve


def camera():
    W = torch.eye(4, dtype=torch.float64)
    W[2, 3] = 100
    K = W.new_tensor([[100., 0., 1.5], [0., 100., 1.5], [0., 0., 1.]])
    return W, K


def test_tilted_plane_depth_and_within_variance():
    W, K = camera()
    # Depth increases by two units per pixel along one sheet with Var(X) = 4.
    x = W.new_zeros(1, 3)
    C = W.new_tensor([[[4., 0., 8.], [0., 4., 0.], [8., 0., 16.25]]])
    terms = features(x, C, W, K, 1., torch.ones(1))
    alpha = W.new_full((3, 3, 1), .6)
    result = resolve(terms * alpha, alpha, W, K)
    # The pixel aperture attenuates the true slope from 2 to 1.6.
    expected = W.new_tensor([98.4, 100., 101.6]).expand(3, -1)
    torch.testing.assert_close(result.depth, expected)
    torch.testing.assert_close(result.tissue, expected)
    torch.testing.assert_close(result.fraction, torch.ones_like(expected))
    torch.testing.assert_close(result.within_sigma.square(), torch.full_like(expected, 16.25 - 64. / 5.))


def test_two_layers_do_not_blend_tissue_into_the_far_layer():
    W, K = camera()
    x = W.new_tensor([[0., 0., -5.], [0., 0., 7.]])
    C = torch.eye(3, dtype=W.dtype).repeat(2, 1, 1)
    terms = features(x, C, W, K, .09, torch.tensor([1., 0.]))
    # A foreground opacity of 0.5 and then 0.25 of remaining transmittance.
    weights = W.new_tensor([[[.5, .125], [0., .4], [0., 0.]]])
    result = resolve(weights @ terms, weights.sum(-1), W, K)
    torch.testing.assert_close(result.depth, W.new_tensor([[97.4, 107., 0.]]))
    torch.testing.assert_close(result.tissue, W.new_tensor([[95., 0., 0.]]))
    torch.testing.assert_close(result.fraction, W.new_tensor([[.8, 0., 0.]]))
    torch.testing.assert_close(result.within_sigma, W.new_tensor([[1., 1., 0.]]))


def test_full_covariance_oblique_pinhole_agrees_with_conditioning_in_precision_space():
    W, K = camera()
    W[:3, :3] = W.new_tensor([[.8, 0., .6], [0., 1., 0.], [-.6, 0., .8]])
    K[0, 0], K[1, 1] = 73., 89.
    K[0, 2], K[1, 2] = 1.23, 1.8
    W[:2, 3] = W.new_tensor([2., -1.])
    x = W.new_tensor([[.2, -.7, .4]])
    L = W.new_tensor([[1., 0., 0.], [.4, 3., 0.], [-2., .7, .6]])
    C = L @ L.T
    eps = .16
    result = resolve(features(x, C[None], W, K, eps, W.new_tensor([.4])).expand(3, 4, -1),
                     W.new_ones(3, 4), W, K)

    def project(point):
        p = K @ (W[:3, :3] @ point + W[:3, 3])
        return p[:2] / p[2]

    J = torch.autograd.functional.jacobian(project, x[0])
    precision = torch.linalg.inv(C) + J.T @ J / eps
    posterior = torch.linalg.inv(precision)
    for row in range(3):
        for col in range(4):
            pixel = W.new_tensor([col + .5, row + .5])
            delta = torch.linalg.solve(precision, J.T @ (pixel - project(x[0])) / eps)
            z = W[2, :3] @ (x[0] + delta) + W[2, 3]
            torch.testing.assert_close(result.depth[row, col], z)
            torch.testing.assert_close(result.tissue[row, col], z)
    variance = W[2, :3] @ posterior @ W[2, :3]
    torch.testing.assert_close(result.within_sigma.square(), variance.expand(3, 4))


def test_ray_depth_rejects_misaligned_inputs():
    W, K = camera()
    with pytest.raises(ValueError, match="variance"):
        features(W.new_zeros(1, 3), K[None], W, K, 0., W.new_ones(1))
    with pytest.raises(ValueError, match="membership"):
        features(W.new_zeros(1, 3), K[None], W, K, .09, W.new_ones(4))
    with pytest.raises(ValueError, match="alpha"):
        resolve(W.new_zeros(3, 3, 8), W.new_zeros(3, 1), W, K)
