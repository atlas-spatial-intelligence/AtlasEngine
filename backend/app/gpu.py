"""通过 nvidia-smi 查询 GPU 利用率与显存。"""

from __future__ import annotations

import logging
import shutil
import subprocess
from typing import Any

from .config import settings

log = logging.getLogger("scanner.gpu")


def query_gpus() -> dict[str, Any]:
    """返回本机 GPU 列表及训练配置卡号。

    字段单位：
      - utilization_gpu: 百分比 0–100
      - memory_used_mb / memory_total_mb: MiB
      - temperature_c: °C（可能为 None）
      - power_w: W（可能为 None）
    """
    configured = int(settings.cuda_device)
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return {
            "ok": False,
            "error": "未找到 nvidia-smi",
            "configured_device": configured,
            "gpus": [],
        }

    query = (
        "index,name,utilization.gpu,memory.used,memory.total,"
        "temperature.gpu,power.draw"
    )
    try:
        proc = subprocess.run(
            [
                smi,
                f"--query-gpu={query}",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except subprocess.CalledProcessError as exc:
        err = (exc.stderr or exc.stdout or str(exc)).strip()
        log.warning("nvidia-smi failed: %s", err)
        return {
            "ok": False,
            "error": err or "nvidia-smi 调用失败",
            "configured_device": configured,
            "gpus": [],
        }
    except (subprocess.TimeoutExpired, OSError) as exc:
        log.warning("nvidia-smi failed: %s", exc)
        return {
            "ok": False,
            "error": str(exc).strip() or "nvidia-smi 调用失败",
            "configured_device": configured,
            "gpus": [],
        }

    gpus: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue

        def _num(raw: str) -> float | None:
            raw = raw.strip()
            if not raw or raw.upper() in {"N/A", "[N/A]", "NA"}:
                return None
            try:
                return float(raw)
            except ValueError:
                return None

        idx = int(float(parts[0]))
        mem_used = _num(parts[3])
        mem_total = _num(parts[4])
        util = _num(parts[2])
        temp = _num(parts[5]) if len(parts) > 5 else None
        power = _num(parts[6]) if len(parts) > 6 else None
        mem_pct = None
        if mem_used is not None and mem_total and mem_total > 0:
            mem_pct = round(100.0 * mem_used / mem_total, 1)

        gpus.append(
            {
                "index": idx,
                "name": parts[1],
                "utilization_gpu": util,
                "memory_used_mb": mem_used,
                "memory_total_mb": mem_total,
                "memory_percent": mem_pct,
                "temperature_c": temp,
                "power_w": power,
                "is_training_device": idx == configured,
            }
        )

    return {
        "ok": True,
        "error": None,
        "configured_device": configured,
        "gpus": gpus,
    }
