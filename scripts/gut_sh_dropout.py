"""Opt-in spherical-harmonics dropout (train_3dgut.py --sh-dropout P).

DropAnSH-GS (arXiv 2602.20933, Sec. 3.3, Eq. 5): in every training step a random subset of the Gaussians (probability
P, redrawn each step) is rendered with all SH bands above a maximum retained degree set to zero, so the lower bands
have to carry the base appearance and the higher ones remain an optional refinement. The maximum retained degree is
scheduled; the paper sets it to 0 / 1 / 2 at iterations 2000 / 4000 / 6000 of 10000, which is the default here as
20 / 40 / 60 % of --steps (--sh-dropout-schedule "STEP:DEGREE,..." overrides it). No dropout before the first entry
and never in evaluation renders. The paper's other half, anchor dropout of opacities, is not implemented.

Expectation on dense captures: small. The paper only evaluates 3-12 input views. On dense multi-view indoor captures (4000+ images,
2026-11-23; projects/3dgs-training/sparse-init-3dgs/analysis/densify-ablation, sh_gap.py) the extra error of held-out views is
already there with the DC colour alone (MSE 1.86e-4 of 2.25e-4) and every SH band lowers the held-out error by 94-98%
of what it lowers the training error, i.e. the bands do not overfit the training views there.
"""
import torch

PAPER_SCHEDULE = ((.2, 0), (.4, 1), (.6, 2))  # (fraction of training, maximum retained degree)


def parse_schedule(text):
    """'27180:0,54360:1,81540:2' -> ((27180, 0), (54360, 1), (81540, 2))."""
    pairs = []
    for item in str(text).split(','):
        if not item.strip():
            continue
        step, _, degree = item.partition(':')
        pairs.append((int(step), int(degree)))
    return tuple(pairs)


def default_schedule(steps, sh_degree):
    """The paper's schedule scaled to the training length; entries that would not remove any band are left out."""
    return tuple((round(steps * fraction), degree) for fraction, degree in PAPER_SCHEDULE if degree < sh_degree)


def check_sh_dropout(probability, schedule, steps, sh_degree):
    """Message describing what is wrong with the SH dropout settings, or None."""
    if not probability:
        return '--sh-dropout-schedule needs --sh-dropout' if schedule else None
    if not 0 < probability < 1:
        return '--sh-dropout must be within [0, 1)'
    if not schedule:
        return '--sh-dropout needs --sh-degree >= 1 (there is no band to drop)'
    stops = [step for step, _ in schedule]
    if stops != sorted(set(stops)) or stops[0] < 0 or stops[-1] >= steps:
        return '--sh-dropout-schedule steps must be strictly increasing within [0, --steps)'
    if any(not 0 <= degree < sh_degree for _, degree in schedule):
        return '--sh-dropout-schedule degrees must be within 0..--sh-degree - 1'
    return None


def max_retained_degree(schedule, step):
    """Highest SH degree the dropped Gaussians keep at `step`; None before the first entry (no dropout)."""
    degree = None
    for start, value in schedule:
        if step >= start:
            degree = value
    return degree


def resume_matches(saved_probability, saved_schedule, probability, schedule, step):
    """The dropout applied before a checkpoint's `step` must be what the resumed run would have applied; entries at
    or after `step` may differ, so one checkpoint can branch into arms with and without dropout."""
    done = lambda items: [tuple(p) for p in items or () if p[0] < step]
    before, now = done(saved_schedule), done(schedule)
    return before == now and (not now or saved_probability == probability)


def keep_mask(count, coefficients, probability, degree, generator):
    """Multiplier [count, coefficients, 1] for shN (the bands above the DC term): zero for the coefficients of bands
    above `degree` of the Gaussians drawn with `probability`, one elsewhere."""
    device = generator.device
    dropped = torch.rand(count, device=device, generator=generator) < probability
    high = torch.arange(coefficients, device=device) >= (degree + 1) ** 2 - 1
    return (~(dropped[:, None] & high[None])).float()[..., None]
