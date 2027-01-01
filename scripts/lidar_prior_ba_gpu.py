"""Optional SHARE LiDAR BA worker. Uses FP64 CUDA Schur elimination and Ceres Jet pose priors.

This process never publishes camera poses. The driver retains the original
triangulation for a full CPU retry if CUDA, the solve or quality checks fail.
"""

import ctypes as ct
import json
import struct
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import lidar_prior_ba as ba
import numpy as np
import torch as t
from scipy.spatial.transform import Rotation as R

location = ba.gpu_directory()
cuda = ct.CDLL(str(location / "schur.so"))
prior = ct.CDLL(str(location / "prior.so")).prior
prior.restype = None
pointer = ct.c_void_p
integer = ct.c_int
prior.argtypes = [integer] * 4 + [pointer] * 9
cuda.project.argtypes = [integer] * 3 + [pointer] * 11 + [integer, ct.c_double]
cuda.reduce_h.argtypes = [integer] * 3 + [pointer] * 7 + [ct.c_double]
cuda.expand_x.argtypes = [integer] * 2 + [pointer] * 8 + [ct.c_double]


def ptr(x):
    if isinstance(x, t.Tensor):
        if not x.is_contiguous() or not x.is_cuda or x.dtype not in (t.float64, t.int32):
            raise ValueError("Unexpected CUDA array layout")
        return ct.c_void_p(x.data_ptr())
    if isinstance(x, np.ndarray):
        if not x.flags.c_contiguous or x.dtype not in (np.float64, np.int32):
            raise ValueError("Unexpected host array layout")
        return ct.c_void_p(x.ctypes.data)
    if isinstance(x, float):
        return ct.c_double(x)
    return x


def call(f, *xs):
    err = f(*(ptr(x) for x in xs))
    if err:
        raise RuntimeError(f"CUDA {f.__name__} failed with code {err}")


def dev(x):
    return t.as_tensor(np.ascontiguousarray(x), device="cuda")


def rot(q):
    return R.from_quat(q[:, [1, 2, 3, 0]])


def mat(q):
    return np.concatenate([rot(q).as_matrix().reshape(-1, 9), q[:, 4:]], axis=1)


def update(frames, delta):
    r = R.from_rotvec(delta[:, :3]) * rot(frames)
    quat = r.as_quat()[:, [3, 0, 1, 2]]
    quat[quat[:, 0] < 0] *= -1.0
    return np.c_[quat, frames[:, 4:] + delta[:, 3:]]


def stats(a):
    return dict(
        mean=float(a.mean()),
        rmse=float(np.mean(a**2) ** 0.5),
        max=float(a.max()),
        **{f"p{x}": float(np.percentile(a, x)) for x in (50, 90, 95)},
    )


def solve(binary, problem, model, frames, obs, xy, points, rel, corrections, planes=None, **flags):
    t0 = time.perf_counter()
    if t.cuda.current_stream() != t.cuda.default_stream():
        raise RuntimeError("CUDA Schur kernels require the default stream")
    check_rig(model, frames)
    if corrections.shape != (12,) or model.priors.shape != frames.shape or frames.shape[1:] != (7,):
        raise ValueError("Invalid rig pose or correction dimensions")
    if (
        model.sensors.shape[1:] != (11,)
        or obs.shape[1:] != (3,)
        or xy.shape != (len(obs), 2)
        or points.shape[1:] != (3,)
        or rel.shape[1:] != (2,)
    ):
        raise ValueError("Invalid BA input dimensions")
    if (
        obs.dtype != np.int32
        or rel.dtype != np.int32
        or any(a.dtype != np.float64 for a in (frames, model.priors, model.sensors, corrections, xy, points))
    ):
        raise ValueError("Expected int32 indices and FP64 geometry")
    if (
        not len(obs)
        or len(obs) > (2**31 - 1) // 18
        or obs.min() < 0
        or np.any(obs.max(axis=0) >= [len(frames), len(model.sensors), len(points)])
        or (len(rel) and (rel.min() < 0 or rel.max() >= len(frames)))
    ):
        raise ValueError("BA index outside CUDA kernel range")
    ns, nf, nr = 2, len(frames), len(rel)
    m = nf + nr + ns
    dim = (nf + ns) * 6
    n, npnt = len(obs), len(points)
    # Allow room for the reduced system, Cholesky workspace and a trial state.
    free, _ = t.cuda.mem_get_info()
    available = free + t.cuda.memory_reserved() - t.cuda.memory_allocated()
    if 8 * 8 * dim**2 + 224 * n + 384 * npnt + 2**30 > available:
        raise RuntimeError("Insufficient memory for CUDA Schur solve")
    order = np.argsort(obs[:, 2], kind="stable")
    ind = dev(obs[order])
    pix = dev(xy[order])
    eye = dev(mat(model.sensors))
    offsets = dev(np.r_[0, np.bincount(obs[:, 2], minlength=npnt).cumsum()].astype("i4"))
    X = dev(points)
    plane = None
    if planes is not None:
        ix, h = planes
        q = np.zeros((npnt, 4))
        norm = h[:, 3:6] * np.sqrt(h[:, 6:7]) / flags["plane_sigma_m"]
        q[ix, :3] = norm
        q[ix, 3] = np.sum(norm * h[:, :3], axis=1)
        plane = dev(q)
    weights = 1.0 / np.array(
        [
            np.deg2rad(flags["abs_rot_deg"]),
            flags["abs_pos_m"],
            np.deg2rad(flags["rel_rot_deg"]),
            flags["rel_trans_m"],
            np.deg2rad(1.0),
            0.05,
        ]
    )

    def buf(*shape):
        return t.empty(shape, dtype=t.float64, device="cuda")

    V = buf(npnt, 12)
    inv = buf(npnt, 9)
    w = buf(18, n)
    cost = buf(n + (npnt if planes is not None else 0))
    b = buf(dim)
    U = buf(dim, dim)
    S = buf(dim, dim)
    dx = buf(npnt, 3)
    pred = buf(npnt)
    res = np.empty((m, 6))
    J = np.empty((m, 6, 18))
    idx = np.empty((m, 3), np.int32)
    rel = np.ascontiguousarray(rel, dtype="i4")
    streams = np.ascontiguousarray(model.stream, dtype="i4")
    prior_poses = np.ascontiguousarray(model.priors)
    t.cuda.reset_peak_memory_stats()
    cols = blocks = None

    def evaluate(fr, x, cr, build):
        nonlocal cols, blocks
        if build:
            V.zero_()
            b.zero_()
            U.zero_()
        cam = dev(mat(fr))
        call(
            cuda.project,
            n,
            dim,
            npnt,
            ind,
            pix,
            x,
            cam,
            eye,
            plane,
            cost,
            U,
            b,
            V,
            w,
            int(build),
            float(flags.get("plane_huber", 1.5)),
        )
        vc = cost.sum()
        call(
            prior,
            nf,
            nr,
            ns,
            max(1, min(6, flags.get("threads", 6))),
            rel,
            streams,
            fr,
            prior_poses,
            cr,
            weights,
            res,
            J,
            idx,
        )
        sq = np.einsum("ij,ij->i", res, res)
        r = np.sqrt(sq[nf : nf + nr])
        huber = np.ones(m)
        huber[nf : nf + nr] = np.minimum(1.0, 2.0 / np.maximum(r, 1e-20))
        sq[nf : nf + nr] = np.where(r > 2.0, 4.0 * (r - 1.0), r * r)
        if build:
            if cols is None:
                cols = (dev(idx).long()[:, :, None] * 6 + t.arange(6, device="cuda")).reshape(m, 18)
                blocks = (cols[:, :, None] * dim + cols[:, None, :]).reshape(-1)
            jac = dev(J)
            jt = jac.mT * dev(huber)[:, None, None]
            U.view(-1).index_add_(0, blocks, (jt @ jac).reshape(-1))
            b.index_add_(0, cols.reshape(-1), -(jt @ dev(res)[:, :, None]).reshape(-1))
        return float(vc) + float(0.5 * sq.sum())

    # U contains the full prior plus lower triangle of visual blocks. Cholesky
    # reads only the lower triangle. V holds independent 3x3 point Hessians.
    # Each iteration eliminates points, solves for rig poses and two stream
    # corrections, then back-substitutes the corresponding landmark increments.
    start = evaluate(frames, X, corrections, True)
    cur = start
    accepted = 0
    lm = 1e-4
    nu = 2.0
    converged = False
    it = 0
    for it in range(1, flags["max_iterations"] + 1):
        S.zero_()
        rhs = b.clone()
        call(cuda.reduce_h, n, dim, npnt, ind, offsets, V, inv, w, S, rhs, lm)
        M = U + (S + S.T)
        diag = U.diagonal().clamp_min(1e-6)
        M.diagonal().add_(diag, alpha=lm)
        # Symmetric diagonal scaling of the reduced system, no change to the LM objective.
        scale = M.diagonal().clamp_min(1e-16).rsqrt()
        M.mul_(scale[None, :]).mul_(scale[:, None])
        chol, info = t.linalg.cholesky_ex(M, upper=False)
        if int(info):
            lm *= nu
            nu *= 2
            if lm > 1e6:
                raise RuntimeError("Non-positive definite reduced system")
            continue
        dc = t.cholesky_solve((rhs * scale)[:, None], chol)[:, 0] * scale
        call(cuda.expand_x, n, npnt, ind, offsets, V, inv, w, dc, dx, pred, lm)
        predicted = float((dc @ (b + lm * diag * dc) + pred.sum()) * 0.5)
        updatec = dc.cpu().numpy()
        fr = update(frames, updatec[: 6 * nf].reshape(-1, 6))
        cr = corrections + updatec[6 * nf :]
        xp = X + dx
        new = evaluate(fr, xp, cr, False)
        gain = (cur - new) / predicted if predicted > 0.0 else -1.0
        if not np.isfinite(predicted) or not np.isfinite(new):
            raise RuntimeError("Non-finite LM step")
        if it <= 3 or it % 10 == 0:
            print("LM", it, round(cur, 5), round(new, 5), "ratio", round(gain, 5), "lambda", lm)
        if abs(cur - new) <= 1e-6 * cur:
            converged = True
            break
        if gain > 1.0e-3:
            accepted += 1
            frames, corrections, X = fr, cr, xp
            cur = evaluate(frames, X, corrections, True)
            lm = max(1.0e-5, lm * max(1.0 / 3.0, 1.0 - (2.0 * gain - 1.0) ** 3))
            nu = 2.0
        else:
            lm *= nu
            nu *= 2
            if lm > 1e6:
                raise RuntimeError("LM failed to find a finite descent step")
    t.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    if not (np.isfinite(cur) and cur <= start and (accepted or converged)):
        raise RuntimeError("GPU solver did not reach a usable solution")
    # Same per-observation pixel error as Ceres, independently evaluated in FP64.
    p = X.cpu().numpy()
    A = rot(frames).as_matrix()
    B = rot(model.sensors).as_matrix()

    def apply(a, b):
        return np.einsum("nij,nj->ni", a, b)

    err = np.empty(n)
    for j in range(0, n, 200000):
        chunk = slice(j, j + 200000)
        f, s, k = obs[chunk].T
        q = apply(B[s], apply(A[f], p[k]) + frames[f, 4:]) + model.sensors[s, 4:7]
        err[chunk] = np.linalg.norm(
            q[:, :2] / q[:, 2:] * model.sensors[s, 7:9] + model.sensors[s, 9:] - xy[chunk], axis=1
        )
    if not np.isfinite(err).all() or not np.isfinite(p).all():
        raise RuntimeError("Non-finite GPU solution")
    result = {
        "usable": True,
        "termination": "CONVERGENCE" if converged else "NO_CONVERGENCE",
        "iterations": it - int(converged),
        "wall_seconds": elapsed,
        "initial_cost": start,
        "final_cost": cur,
        "linear_solver": "CUDA FP64 Schur, native rig and fixed extrinsics",
        "reprojection_px_after": stats(err),
        "peak_torch_GiB": t.cuda.max_memory_allocated() / 2**30,
        "counts": {
            "frames": nf,
            "points": npnt,
            "observations": n,
            "relative": nr,
            "planes": 0 if planes is None else len(planes[0]),
        },
    }
    print("GPU solve", start, cur, elapsed)
    return frames, p, corrections, result


def check_rig(model, frames):
    if not 0 < len(frames) <= 800 or model.stream.shape != (len(frames),) or set(model.stream) != {0, 1}:
        raise ValueError("GPU BA requires two exposure streams and at most 800 native frames")


def observations(model, work):
    check_rig(model, model.priors)
    # Use the existing native bulk serialization instead of crossing Python once per feature.
    with tempfile.TemporaryDirectory(dir=work) as p:
        model.rec.write_binary(p)
        raw = Path(p, "images.bin").read_bytes()
        pts = Path(p, "points3D.bin").read_bytes()
    # COLMAP images: 64-byte pose/camera record, NUL-terminated name, then
    # a uint64 length and (x, y, point3D_id) triples. -1 denotes no landmark.
    dt = np.dtype([("xy", "<f8", (2,)), ("p", "<i8")])
    ptr = 8
    info = {}
    for _ in range(struct.unpack_from("<Q", raw, 0)[0]):
        iid = struct.unpack_from("<I", raw, ptr)[0]
        ptr = raw.index(b"\x00", ptr + 64) + 1
        count = struct.unpack_from("<Q", raw, ptr)[0]
        ptr += 8
        info[iid] = np.frombuffer(raw, dtype=dt, count=count, offset=ptr)
        ptr += count * 24
    if ptr != len(raw) or len(info) != len(model.rec.images):
        raise ValueError("Unexpected COLMAP images.bin layout")
    count = struct.unpack_from("<Q", pts, 0)[0]
    # A point record has a 43-byte id/xyz/rgb/error prefix, followed by
    # a uint64 length and (image_id, point2D_idx) pairs.
    offsets = np.empty(count, np.int64)
    ptr = 8
    for j in range(count):
        offsets[j] = ptr
        ptr += 51 + 8 * struct.unpack_from("<Q", pts, ptr + 43)[0]
    if ptr != len(pts) or not count:
        raise ValueError("Empty or unexpected COLMAP points3D.bin layout")
    bd = np.frombuffer(pts, dtype="u1")
    fields = bd[offsets[:, None] + np.arange(32)].view("<f8")
    pids = fields[:, 0].view("<i8")
    if pids.min() < 0 or pids.max() > max(count * 32, 1000000):
        raise ValueError("Unexpected sparse landmark IDs")
    indices = np.full(pids.max() + 1, -1, np.int64)
    indices[pids] = np.arange(count)
    images = sorted(info)
    allpoints = np.concatenate([info[k] for k in images])
    fi_si = np.array(
        [
            (
                model.findex[model.rec.images[k].frame_id],
                model.camera_ids.index(model.rec.images[k].camera_id),
            )
            for k in images
        ],
        np.int32,
    )
    rows = np.repeat(fi_si, [len(info[k]) for k in images], axis=0)
    pid = allpoints["p"]
    good = pid >= 0
    if not good.any() or pid.max() >= len(indices) or pid.min() < -1:
        raise ValueError("Unexpected observation point ID")
    n = np.bincount(pid[good])
    model.point_ids = ids = np.flatnonzero(n >= 2)
    target = np.empty(len(n), np.int32)
    target[ids] = np.arange(len(ids))
    keep = good & (n[pid] >= 2)
    if not len(ids) or np.any(indices[ids] < 0):
        raise ValueError("No usable tracks or missing landmark")
    return (
        np.column_stack((rows[keep], target[pid[keep]])),
        np.ascontiguousarray(allpoints["xy"][keep]),
        np.ascontiguousarray(fields[indices[ids], 1:]),
    )


def main(work):
    request = json.loads((work / "request.json").read_text())
    args = SimpleNamespace(**request["options"])
    if not t.cuda.is_available():
        raise RuntimeError("CUDA unavailable in the GPU worker")
    if args.gpu_index < 0:
        raise ValueError("GPU BA requires an explicit visible device")
    t.cuda.set_device(args.gpu_index)
    manifest = json.loads((work.parent / "manifest.json").read_text())
    cloud = np.load(work / "cloud.npy", mmap_mode="r")
    corrections = (
        ba.scan_corrections(Path(args.export) / "info/deskewed_scans/scans.txt", Path(args.map_scans))
        if args.map_scans
        else None
    )
    model, frames, result = ba.run_ba(
        args,
        work,
        manifest,
        cloud,
        request["map_stats"],
        corrections,
        solve_round=solve,
        read_tracks=observations,
    )
    result["quality"] = ba.quality_gate(model, frames, result, args)
    result["gpu_name"] = t.cuda.get_device_name()
    ba.write_outputs(work, model, manifest)
    ba.dump(work / "result.json", result)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
