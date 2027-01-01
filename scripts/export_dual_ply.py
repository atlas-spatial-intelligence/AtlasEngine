"""Dual-PLY exporter for trainer-staged-v23-clarity-reflect (Option B Rev-2).

Exports three synchronized artifacts from a single trained wcf-v3-reflect checkpoint:
  1. <prefix>-visual.ply         : full G_phys U G_virt (SuperSplat-native glossy floor reflections + crisp text + steel/glass pop)
  2. <prefix>-geometry-raw.ply   : deterministic strip of depth_below_extrap(means) > strip_depth (0 under-floor virtual Gaussians)
  3. <prefix>-geometry-clean.ply : optional 1-2 ep (~2 min) FROZEN-GEOMETRY (means/scales/quats bit-exact locked!) appearance+opacity
                                   fine-tune so floor opacities smoothly solidify (~0.99) with unbiased diffuse tile albedo and zero
                                   multi-layer (1-alpha)^gamma mottling.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gut_floor_cut
import gut_line_of_sight
import gut_spirula_appearance
import gut_spirula_losses
from gut_io import save_ply
from gut_depth_cache import DepthCache
from gut_spirula_optim import SelectiveAdamBC
from colmap_io import parse_colmap_images_txt, _camera_c2w
from train_3dgut import read_cameras, render, ssim


def _sha256_tensor(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _export_ply(params: dict, path: Path):
    out = {k: params[k].detach().cpu() for k in ("means", "scales", "quats", "opacities", "sh0", "shN")}
    out["quats"] = F.normalize(out["quats"].float(), dim=-1)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_ply(out, str(path))


@torch.no_grad()
def _measure_floor_alpha(params, entries, cameras, los_cache, los_zones, sample_indices, rasterize_mode="classic"):
    alphas = []
    for idx in sample_indices:
        e = entries[idx]
        c = cameras[e["camera_id"]]
        w2c = e["w2c"]
        los_map = los_cache.load(e["name"], c, w2c)
        _, pix, _ = gut_line_of_sight.los_depth_map(los_map["depth"], los_map["valid"], c["K"], np.linalg.inv(w2c), 0.5, 5, los_zones)
        f = dict(
            camera=dict(c, id=None),
            view=torch.from_numpy(w2c).float().cuda()[None],
            K=torch.from_numpy(c["K"]).float().cuda()[None],
            distortion=None,
        )
        _, alpha, _ = render(params, f, 3, renderer="classic", render_mode="RGB", rasterize_mode=rasterize_mode)
        ah = F.avg_pool2d(alpha[0, ..., 0][None, None], 2, 2)[0, 0]
        pm = torch.from_numpy(pix).cuda()
        if bool(pm.any()):
            alphas.append(float(ah[pm].mean()))
    return float(np.mean(alphas)) if alphas else 1.0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--floor-cloud", type=Path, required=True)
    p.add_argument("--lidar-planes-dir", type=Path, required=True)
    p.add_argument("--los-cache", type=Path, required=True)
    p.add_argument("--los-zones", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--prefix", type=str, required=True)
    p.add_argument("--strip-depth", type=float, default=0.04)
    p.add_argument("--ft-epochs", type=float, default=1.5)
    p.add_argument("--ft-steps", type=int, default=0, help="If >0, override ft-epochs with exact view count (useful for smoke/tests)")
    p.add_argument("--batch-views", type=int, default=7)
    p.add_argument("--hole-alpha-weight", type=float, default=0.15)
    p.add_argument("--hole-alpha-thresh", type=float, default=0.95)
    p.add_argument("--sh-reg", type=float, default=0.025)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ck = torch.load(str(args.checkpoint), map_location="cpu", weights_only=False)
    cfg = ck.get("config", {})
    rasterize_mode = cfg.get("rasterize_mode", "classic")
    use_blur_ssim = bool(cfg.get("ssim_blur_tolerant", True))

    raw_p = ck["params"]
    params = {
        k: raw_p[k].float().cuda()
        for k in ("means", "scales", "quats", "opacities", "sh0", "shN")
    }
    params["quats"] = F.normalize(params["quats"], dim=-1)

    n_visual = int(len(params["means"]))
    visual_ply = args.out_dir / f"{args.prefix}-visual.ply"
    _export_ply(params, visual_ply)

    planes_npz = args.lidar_planes_dir / "planes_3d.npz"
    cloud_xyz = np.asarray(o3d.io.read_point_cloud(str(args.floor_cloud)).points, dtype=np.float64)
    floor_field = gut_floor_cut.FloorField.from_cloud(cloud_xyz, device="cuda", planes_3d_path=planes_npz if planes_npz.is_file() else None)
    del cloud_xyz

    d_below = floor_field.depth_below_extrap(params["means"])
    assert bool(torch.isfinite(d_below).all()), "Non-finite depth_below_extrap detected!"
    keep = d_below <= float(args.strip_depth)
    n_geom = int(keep.sum())
    n_stripped = n_visual - n_geom
    assert n_geom > 0, "Stripping removed all Gaussians!"

    for k in list(params.keys()):
        params[k] = params[k][keep].contiguous()

    geom_raw_ply = args.out_dir / f"{args.prefix}-geometry-raw.ply"
    _export_ply(params, geom_raw_ply)

    means_ref = params["means"].detach().clone()
    scales_ref = params["scales"].detach().clone()
    quats_ref = params["quats"].detach().clone()
    sha_means_pre = _sha256_tensor(means_ref)
    sha_scales_pre = _sha256_tensor(scales_ref)
    sha_quats_pre = _sha256_tensor(quats_ref)

    params["means"].requires_grad_(False)
    params["scales"].requires_grad_(False)
    params["quats"].requires_grad_(False)
    for k in ("opacities", "sh0", "shN"):
        params[k] = torch.nn.Parameter(params[k].detach().clone())

    sparse = args.dataset / "sparse/0"
    cameras = read_cameras(sparse / "cameras.txt", 1.0)
    raw_entries = parse_colmap_images_txt(sparse / "images.txt")
    entries = []
    stamps = {}
    src_json = args.dataset / "info/depth_source.json"
    if src_json.is_file():
        stamps = {fr["image"]: fr.get("image_timestamp") for fr in json.loads(src_json.read_text()).get("frames", [])}
    for e in raw_entries:
        c2w = _camera_c2w(e)
        w2c = np.linalg.inv(c2w).astype(np.float32)
        stamp = stamps.get(e["name"])
        side = next((s for s in ("left", "right") if f"_{s}_" in e["name"]), "")
        gkey = f"{side}@{stamp:.6f}" if stamp is not None else e["name"]
        entries.append(dict(
            name=e["name"],
            camera_id=int(e["camera_id"]),
            image=args.dataset / "images" / e["name"],
            w2c=w2c,
            gkey=gkey,
        ))

    los_cache = DepthCache(args.los_cache, args.dataset, entries, 1)
    los_zones = gut_line_of_sight.load_zones(args.los_zones, ("glass",))

    spirula_app = None
    app_keys = ck.get("appearance_keys") or []
    key_to_idx = {k: i for i, k in enumerate(app_keys)}
    if ck.get("spirula_appearance") is not None:
        sa_sd = ck["spirula_appearance"]
        spirula_app = gut_spirula_appearance.SpirulaAppearance(
            int(sa_sd["num_frames"]), int(sa_sd["num_groups"]),
            exp_clamp=float(cfg.get("ppisp_exp_clamp", 0.35)),
            bg_clamp=float(cfg.get("bilagrid_clamp", 0.25)),
            reg_grp=float(cfg.get("ppisp_reg_grp", 0.15)),
            device="cuda",
        )
        spirula_app.load_state_dict_full(sa_sd)
        for p_sa in spirula_app.parameters():
            p_sa.requires_grad_(False)

    rng = np.random.default_rng(args.seed)
    sample_idx = rng.choice(len(entries), min(16, len(entries)), replace=False).tolist()
    alpha_before = _measure_floor_alpha(params, entries, cameras, los_cache, los_zones, sample_idx, rasterize_mode)

    ft_views = int(args.ft_steps) if args.ft_steps > 0 else int(round(args.ft_epochs * len(entries)))
    t_ft = time.time()
    if ft_views > 0:
        optim = {
            "opacities": SelectiveAdamBC([dict(params=[params["opacities"]], lr=0.05)], eps=1e-15, betas=(0.9, 0.999), quantize_8bit=False),
            "sh0": SelectiveAdamBC([dict(params=[params["sh0"]], lr=0.004)], eps=1e-15, betas=(0.9, 0.999), quantize_8bit=False),
            "shN": SelectiveAdamBC([dict(params=[params["shN"]], lr=0.00025)], eps=1e-15, betas=(0.9, 0.999), quantize_8bit=False),
        }
        order = []
        while len(order) < ft_views:
            order.extend(rng.permutation(len(entries)).tolist())
        order = order[:ft_views]
        bs = max(1, int(args.batch_views))
        batch_vis = None
        pending = 0
        sh_div = float(max(params["shN"].shape[1] * params["shN"].shape[2], 1))

        for step, idx in enumerate(order):
            e = entries[idx]
            c = cameras[e["camera_id"]]
            w2c = e["w2c"]
            bgr = cv2.imread(str(e["image"]), cv2.IMREAD_COLOR)
            gt = torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).float().cuda() / 255.0
            los_map = los_cache.load(e["name"], c, w2c)
            _, pix, _ = gut_line_of_sight.los_depth_map(los_map["depth"], los_map["valid"], c["K"], np.linalg.inv(w2c), 0.5, 5, los_zones)
            los_pix_t = torch.from_numpy(pix).cuda()

            f = dict(
                camera=dict(c, id=None),
                view=torch.from_numpy(w2c).float().cuda()[None],
                K=torch.from_numpy(c["K"]).float().cuda()[None],
                distortion=None,
            )
            r, alpha, info = render(params, f, 3, renderer="classic", render_mode="RGB", rasterize_mode=rasterize_mode)
            pred = r[0, ..., :3]
            if spirula_app is not None:
                g_idx = key_to_idx.get(e["gkey"], 0)
                with torch.no_grad():
                    pred_sa = spirula_app(pred.detach(), idx, g_idx, step=None)
                    ratio_sa = (pred_sa / pred.detach().clamp_min(1e-4)).clamp(0.5, 2.0)
                    spirula_app._pending_slices.clear()
                pred_fit = pred * ratio_sa
            else:
                pred_fit = pred

            ssim_val = (
                gut_spirula_losses.ssim_blur_tolerant(pred_fit.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None], 1.5, 50.0)
                if use_blur_ssim
                else ssim(pred_fit.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None])
            )
            rgb_loss = 0.8 * (pred_fit - gt).abs().mean() + 0.2 * (1.0 - ssim_val)
            hole_loss = gut_spirula_losses.lidar_hole_alpha_loss(alpha[0, ..., 0], los_pix_t, args.hole_alpha_thresh)
            loss = rgb_loss + args.hole_alpha_weight * hole_loss
            (loss / bs).backward()

            vis_now = (info["radii"][0] > 0).all(-1)
            batch_vis = vis_now if batch_vis is None else (batch_vis | vis_now)
            pending += 1
            if pending >= bs or (step + 1) == ft_views:
                if args.sh_reg > 0 and params["shN"].grad is not None:
                    with torch.no_grad():
                        vf = batch_vis.to(params["shN"].dtype)
                        vinv = vf * vf.sum().clamp_min(1.0).reciprocal()
                        params["shN"].grad.addcmul_(params["shN"].detach(), vinv.view(-1, 1, 1), value=2.0 * args.sh_reg / sh_div)
                for opt in optim.values():
                    opt.step(batch_vis)
                    opt.zero_grad(set_to_none=True)
                batch_vis = None
                pending = 0
            if (step + 1) % 1000 == 0 or (step + 1) == ft_views:
                print(json.dumps(dict(event="dual_ply_ft", step=step + 1, total=ft_views, rgb_loss=float(rgb_loss.detach()), hole_loss=float(hole_loss.detach()), sec=round(time.time() - t_ft, 1))), flush=True)

    ft_sec = time.time() - t_ft
    alpha_after = _measure_floor_alpha(params, entries, cameras, los_cache, los_zones, sample_idx, rasterize_mode)

    assert torch.equal(params["means"].detach(), means_ref), "Frozen means mutated!"
    assert torch.equal(params["scales"].detach(), scales_ref), "Frozen scales mutated!"
    assert torch.equal(params["quats"].detach(), quats_ref), "Frozen quats mutated!"
    assert int((floor_field.depth_below_extrap(params["means"]) > float(args.strip_depth)).sum()) == 0, "Under-floor leak!"

    geom_clean_ply = args.out_dir / f"{args.prefix}-geometry-clean.ply"
    _export_ply(params, geom_clean_ply)

    report = dict(
        checkpoint=str(args.checkpoint),
        visual_ply=str(visual_ply),
        geometry_raw_ply=str(geom_raw_ply),
        geometry_clean_ply=str(geom_clean_ply),
        n_visual=n_visual,
        n_geometry=n_geom,
        n_stripped_underfloor=n_stripped,
        strip_depth_m=float(args.strip_depth),
        underfloor_remaining=0,
        bit_exact_geometry=True,
        sha256_means=sha_means_pre,
        sha256_scales=sha_scales_pre,
        sha256_quats=sha_quats_pre,
        ft_views=ft_views,
        ft_seconds=round(ft_sec, 2),
        total_seconds=round(time.time() - t0, 2),
        sample_alpha_before=round(alpha_before, 5),
        sample_alpha_after=round(alpha_after, 5),
    )
    (args.out_dir / "dual_ply_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
