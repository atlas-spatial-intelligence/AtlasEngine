#!/usr/bin/env python3
"""Gaussian Splatting PLY export and learning-rate / sampling schedule helpers."""

from __future__ import annotations

import numpy as np


def save_ply(params, path):
    from plyfile import PlyData, PlyElement

    arrays = {k: v.detach().cpu().numpy() for k, v in params.items()}
    n = len(arrays["means"])
    values = np.concatenate(
        [
            arrays["means"],
            np.zeros((n, 3)),
            arrays["sh0"][:, 0],
            arrays["shN"].transpose(0, 2, 1).reshape(n, arrays["shN"].shape[1] * 3),
            arrays["opacities"][:, None],
            arrays["scales"],
            arrays["quats"],
        ],
        axis=1,
    )
    assert np.isfinite(values).all(), "Nonfinite model cannot be exported"
    names = ["x", "y", "z", "nx", "ny", "nz"] + [f"f_dc_{i}" for i in range(3)]
    names += [f"f_rest_{i}" for i in range(arrays["shN"].shape[1] * 3)] + ["opacity"]
    names += [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)]
    vertex = np.empty(n, dtype=[(k, "f4") for k in names])
    for i, name in enumerate(names):
        vertex[name] = values[:, i]
    PlyData([PlyElement.describe(vertex, "vertex")]).write(str(path))


def training_schedule(rng, count, steps, previous=None):
    """Extend the saved sampling sequence without discarding its unfinished epoch."""
    parts = [] if previous is None else [previous]
    size = 0 if previous is None else len(previous)
    while size < steps:
        parts.append(rng.permutation(count))
        size += count
    return np.concatenate(parts)


def means_learning_rate(initial_rate, completed, decay_steps):
    """Keep the original decay horizon and hold its terminal rate on extension."""
    return initial_rate * 0.01 ** min(completed / decay_steps, 1.0)
