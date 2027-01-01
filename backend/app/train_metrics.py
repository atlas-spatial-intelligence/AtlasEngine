"""从训练日志与 PLY 汇总 3DGS 数量与训练视角质量指标。"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .store import job_dir, resolve_ply

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_EVAL_RE = re.compile(
    r"\[ITER\s+(\d+)\],\s*#(\d+)\s+gaussians,\s*Evaluating\s+(train|test):\s*"
    r"L1=([0-9.eE+-]+),\s*PSNR=([0-9.eE+-]+),\s*SSIM=([0-9.eE+-]+),\s*LPIPS_splat=([0-9.eE+-]+)"
)


def count_ply_vertices(ply_path: Path) -> int | None:
    """读取 PLY header 中的 element vertex 数量。"""
    try:
        with ply_path.open("rb") as f:
            for _ in range(200):
                line = f.readline()
                if not line:
                    break
                text = line.decode("ascii", errors="ignore").strip()
                if text.startswith("element vertex"):
                    return int(text.split()[-1])
                if text == "end_header":
                    break
    except OSError:
        return None
    return None


def parse_train_log(log_path: Path) -> dict[str, Any]:
    """解析 train.log，取最后一次 train / test 评估结果。"""
    if not log_path.is_file():
        return {}
    raw = log_path.read_bytes()
    text = _ANSI_RE.sub("", raw.decode("utf-8", errors="ignore")).replace("\r", "\n")
    last: dict[str, dict[str, Any]] = {}
    for m in _EVAL_RE.finditer(text):
        split = m.group(3)
        last[split] = {
            "iteration": int(m.group(1)),
            "gaussians_logged": int(m.group(2)),
            "l1": float(m.group(4)),
            "psnr": float(m.group(5)),
            "ssim": float(m.group(6)),
            "lpips": float(m.group(7)),
        }
    return last


def collect_train_metrics(job_id: str) -> dict[str, Any] | None:
    """汇总高斯点数 + 训练视角 PSNR/SSIM/LPIPS（来自 EDGS 训练中评估）。"""
    root = job_dir(job_id)
    ply = resolve_ply(job_id)
    gaussian_count = count_ply_vertices(ply) if ply is not None else None

    parsed = parse_train_log(root / "train.log")
    train = parsed.get("train")
    test = parsed.get("test")

    if gaussian_count is None and train is not None:
        gaussian_count = train.get("gaussians_logged")
    if gaussian_count is None and test is not None:
        gaussian_count = test.get("gaussians_logged")

    if gaussian_count is None and train is None and test is None:
        return None

    out: dict[str, Any] = {
        "gaussian_count": gaussian_count,
        "source": "edgs_train_eval",
    }
    if ply is not None:
        out["ply_path"] = str(ply.relative_to(root)) if ply.is_relative_to(root) else str(ply)

    if train is not None:
        out["train"] = {
            "iteration": train["iteration"],
            "l1": train["l1"],
            "psnr": train["psnr"],
            "ssim": train["ssim"],
            "lpips": train["lpips"],
        }
    if test is not None:
        out["test"] = {
            "iteration": test["iteration"],
            "l1": test["l1"],
            "psnr": test["psnr"],
            "ssim": test["ssim"],
            "lpips": test["lpips"],
        }
    return out


def persist_train_metrics(job_id: str) -> dict[str, Any] | None:
    """采集指标，写入 model/metrics.json，并返回。"""
    metrics = collect_train_metrics(job_id)
    if metrics is None:
        return None
    out_path = job_dir(job_id) / "model" / "metrics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
