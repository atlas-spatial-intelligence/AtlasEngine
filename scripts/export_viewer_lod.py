#!/usr/bin/env python3
"""Streamed level-of-detail bundle for the browser viewer (PlayCanvas SOG LOD format).

Builds coarser copies of the trained Gaussians with ``splat-transform --decimate-adaptive``,
tags them as LOD levels, adds the optional far-field environment layer as LOD -1, and writes
``<output>/lod-meta.json`` plus SOG chunks. The SuperSplat viewer streams the chunks by
distance and screen budget instead of downloading the full PLY before the first frame.

splat-transform is pinned in ``frontend/package.json`` (devDependency) and needs WebGPU for
SOG compression (``--gpu``).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TOOL = ROOT / 'frontend/node_modules/.bin/splat-transform'


def run(tool: Path, args: list[str]) -> None:
    # The CLI is a node script; the project's conda env provides node next to python.
    env = dict(os.environ, PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ.get('PATH', ''))
    if shutil.which('node', path=env['PATH']) is None:
        raise FileNotFoundError('node is required for splat-transform')
    subprocess.run([str(tool), '--no-tty', '-q', '-w', *args], check=True, env=env)


def export_lod(model: Path, output: Path, *, environment: Path | None = None, levels=(.4, .15),
               chunk_k: int = 256, gpu: str = '0', tool: Path = DEFAULT_TOOL) -> dict:
    if not tool.is_file():
        raise FileNotFoundError(f'splat-transform not installed: {tool} (npm install in frontend/)')
    if not all(0 < f < 1 for f in levels) or list(levels) != sorted(levels, reverse=True):
        raise ValueError('LOD fractions must be decreasing values in (0, 1)')
    started = time.perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='lod-', dir=output.parent) as tmp:
        tmp = Path(tmp)
        # The SuperSplat viewer rotates splats 180 deg about Z (COLMAP y-down convention). Our
        # models are +Y up, so pre-rotate: on screen the scene is upright and viewer world
        # coordinates equal model coordinates (camera presets need no conversion).
        flip = ['-r', '0,0,180']
        inputs = [str(model), *flip, '-l', '0']
        for i, fraction in enumerate(levels, 1):
            level = tmp / f'lod{i}.ply'
            run(tool, [str(model), '--decimate-adaptive', f'{fraction * 100:g}%', str(level)])
            inputs += [str(level), *flip, '-l', str(i)]
        if environment is not None:
            inputs += [str(environment), *flip, '-l', '-1']
        staged = tmp / 'bundle'
        staged.mkdir()
        run(tool, ['-g', gpu, *inputs, str(staged / 'lod-meta.json'), '--lod-chunk-count', str(chunk_k)])
        for old in output.iterdir():
            if old.is_file():
                old.unlink()
            else:
                shutil.rmtree(old)
        for item in staged.iterdir():
            shutil.move(str(item), output / item.name)
    files = sorted(p for p in output.rglob('*') if p.is_file())
    report = dict(schema='scanner_viewer_lod_v1', viewer_frame='pre-rotated 180 deg about Z; viewer world = model frame (+Y up)', model=str(model), environment=str(environment) if environment else None,
                  levels=[1.0, *levels], chunk_k=chunk_k, files=len(files),
                  bytes=sum(p.stat().st_size for p in files), model_bytes=model.stat().st_size,
                  seconds=round(time.perf_counter() - started, 1))
    (output / 'export.json').write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--environment', type=Path)
    parser.add_argument('--levels', default='0.4,0.15', help='Fractions of Gaussians kept by the coarser levels')
    parser.add_argument('--chunk-k', type=int, default=256)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--tool', type=Path, default=DEFAULT_TOOL)
    a = parser.parse_args()
    print(json.dumps(export_lod(a.model.resolve(), a.output.resolve(), environment=a.environment,
                                levels=tuple(float(x) for x in a.levels.split(',')), chunk_k=a.chunk_k,
                                gpu=a.gpu, tool=a.tool), indent=2))


if __name__ == '__main__':
    main()
