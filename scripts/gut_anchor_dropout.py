"""Opt-in anchor dropout (train_3dgut.py --anchor-dropout RATE), the other half of DropAnSH-GS next to gut_sh_dropout.py.

DropAnSH-GS (arXiv 2602.20933, Sec. 3.2, Eq. 2-3): in every training step a random share of the Gaussians is chosen
as anchors (the sampling rate grows linearly from 0 to RATE over training, paper 0.02) and every anchor is rendered
with zero opacity TOGETHER WITH its k nearest neighbours (centre distance, paper k = 10), so a whole patch disappears
and the rest of the scene has to be right without it. Up to RATE * (k + 1) = 22% of the Gaussians are dropped at the
end. Training renders only, no rescaling of the remaining opacities.

Why here: forward/sideways multi-camera rigs rarely observe every wall from both sides,
back, and views turned by 180 degrees show blotches that are there without any SH term: layers of semi-transparent
Gaussians that only add up to the right colour along the training rays. Dropping whole patches removes the incentive
for such layers to rely on each other.

Differences from the paper, forced by this trainer:
- Neighbours: the paper searches them on the GPU every step. Here the k-NN index is rebuilt whenever the set of
  Gaussians changes (every refinement, every late prune) and otherwise every --anchor-dropout-refresh steps.
- The trainer densifies by render error (detail the photo has and the render lacks) and supervises depth. A dropped
  patch is not an error of the model: the trainer renders the complete model a second time without gradient, takes
  the error statistics from that render, and skips the depth samples whose rendered depth the dropout changed by
  more than 2%. The photometric loss sees the holes, as in the paper. (A first version masked every pixel that a
  dropped Gaussian covers; that is 60-100% of the image and switched densification and depth supervision off.)
- With --optimizer selective the dropped Gaussians are not updated in that step.
"""
import numpy as np
import torch

DEPTH_TOLERANCE = .02  # relative change of the rendered depth that marks a sample as changed by the dropout


def sampling_rate(step, steps, final, start=0):
    """Share of the Gaussians chosen as anchors at `step`: linear from 0 at `start` to `final` at the last step."""
    if not final or step < start:
        return 0.
    return final * (step - start) / max(1, steps - 1 - start)


def check_anchor_dropout(rate, k, start, refresh, steps):
    """Message describing what is wrong with the anchor dropout settings, or None."""
    if not rate:
        return None
    if not 0 < rate <= .2:
        return '--anchor-dropout must be within [0, 0.2]'
    if not 1 <= k <= 64:
        return '--anchor-dropout-k must be within 1..64'
    if not 0 <= start < steps - 1:
        return '--anchor-dropout-start must lie within [0, --steps - 1)'
    if refresh < 1:
        return '--anchor-dropout-refresh must be positive'
    return None


def resume_matches(saved, new, step):
    """saved / new = (rate, k, start). The dropout applied before a checkpoint's `step` must be what the resumed run
    would have applied; a run without dropout before `step` can branch into one that starts it at or after `step`."""
    applied = lambda c: bool(c[0]) and c[2] < step
    if not applied(saved) and not applied(new):
        return True
    return tuple(saved) == tuple(new)


def neighbour_index(means, k):
    """[N, k] indices of the k nearest other Gaussians of every Gaussian (centre distance)."""
    from scipy.spatial import cKDTree
    xyz = means.detach().cpu().numpy()
    k = min(k, len(xyz) - 1)
    if k < 1:
        return torch.empty(len(xyz), 0, dtype=torch.long, device=means.device)
    index = cKDTree(xyz).query(xyz, k=k + 1, workers=-1)[1]
    # The nearest hit is the point itself, except among exact duplicates: drop the own index wherever it is.
    own = index == np.arange(len(xyz))[:, None]
    own[~own.any(1), 0] = True
    return torch.from_numpy(index[~own].reshape(len(xyz), k).astype(np.int64)).to(means.device)


def drop_mask(index, rate, generator):
    """Boolean [N]: anchors drawn with probability `rate`, plus their neighbours."""
    anchors = torch.rand(len(index), device=generator.device, generator=generator) < rate
    dropped = anchors.clone()
    dropped[index[anchors].reshape(-1)] = True
    return dropped


def depth_unchanged(depth, whole_depth):
    """Boolean mask of the depth samples the dropout left alone: rendered depth of the dropped render within
    DEPTH_TOLERANCE (relative) of the depth of the complete model."""
    return (depth.clamp_min(1e-6).log() - whole_depth.clamp_min(1e-6).log()).abs() <= DEPTH_TOLERANCE
