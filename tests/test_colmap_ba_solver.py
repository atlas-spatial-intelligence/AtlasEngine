"""CUDA selection must reflect executed Ceres work and preserve CPU retry input."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import colmap_ba_solver as solver


def summary(linear='SPARSE_SCHUR', sparse='CUDA_SPARSE', dense='CUDA'):
    return SimpleNamespace(
        linear_solver_type_used=SimpleNamespace(name=linear),
        sparse_linear_algebra_library_type=SimpleNamespace(name=sparse),
        dense_linear_algebra_library_type=SimpleNamespace(name=dense),
        total_time_in_seconds=.2, linear_solver_time_in_seconds=.1,
        initial_cost=2., final_cost=1., termination_type=SimpleNamespace(name='NO_CONVERGENCE'),
        message='iteration limit', IsSolutionUsable=lambda: True)


class Model:
    def __init__(self, source=None, images=600):
        self.value = source.value if source else 'original LIO initialization'
        self.images = source.images if source else images

    def num_reg_images(self):
        return self.images


@pytest.mark.parametrize('linear,sparse,dense,expected', [
    ('SPARSE_SCHUR', 'CUDA_SPARSE', 'EIGEN', True),
    ('SPARSE_SCHUR', 'SUITE_SPARSE', 'CUDA', False),
    ('DENSE_SCHUR', 'SUITE_SPARSE', 'CUDA', True),
    ('ITERATIVE_SCHUR', 'CUDA_SPARSE', 'CUDA', False),
])
def test_actual_gpu_detection_excludes_ignored_library_fields(linear, sparse, dense, expected):
    assert solver.cuda_backend_used(summary(linear, sparse, dense)) == expected


@pytest.mark.parametrize('failure', ['exception', 'silent_cpu_fallback'])
def test_auto_cpu_retry_uses_unmodified_input(monkeypatch, failure):
    original = Model()
    monkeypatch.setattr(solver.pc, 'has_cuda', True)
    monkeypatch.setattr(solver.pc, 'Reconstruction', Model)
    calls = []
    def solve(model, use_gpu, gpu_index, iterations):
        calls.append(use_gpu)
        assert model.value == 'original LIO initialization'
        model.value = 'partially optimized'
        if use_gpu:
            if failure == 'exception': raise RuntimeError('cuDSS unavailable')
            return summary(sparse='SUITE_SPARSE')
        return summary(sparse='SUITE_SPARSE', dense='EIGEN')
    monkeypatch.setattr(solver, '_solve', solve)
    result, report = solver.solve_round(original, device='auto', gpu_index=1)
    assert calls == [True, False] and result is original
    assert report['actual'] == 'cpu' and report['fallback_reason']


def test_strict_cuda_rejects_silent_cpu_fallback(monkeypatch):
    monkeypatch.setattr(solver.pc, 'has_cuda', True)
    monkeypatch.setattr(solver.pc, 'Reconstruction', Model)
    monkeypatch.setattr(solver, '_solve', lambda *a: summary(sparse='SUITE_SPARSE'))
    with pytest.raises(RuntimeError, match='selected a CPU'):
        solver.solve_round(Model(), device='cuda')


def test_small_auto_problem_selects_cpu_but_strict_cuda_attempts_gpu(monkeypatch):
    monkeypatch.setattr(solver.pc, 'has_cuda', True)
    monkeypatch.setattr(solver.pc, 'Reconstruction', Model)
    calls = []
    def solve(model, gpu, *args):
        calls.append(gpu)
        return summary() if gpu else summary(sparse='SUITE_SPARSE', dense='EIGEN')
    monkeypatch.setattr(solver, '_solve', solve)
    _, cpu = solver.solve_round(Model(images=20), device='auto')
    _, gpu = solver.solve_round(Model(images=20), device='cuda')
    assert calls == [False, True]
    assert cpu['fallback_reason'] == 'fewer_than_50_images' and gpu['actual'] == 'cuda'


def test_cuda_unavailable_auto_cpu_and_strict_error(monkeypatch):
    monkeypatch.setattr(solver.pc, 'has_cuda', False)
    monkeypatch.setattr(solver, '_solve', lambda *a: summary(sparse='SUITE_SPARSE', dense='EIGEN'))
    _, report = solver.solve_round(Model(), device='auto')
    assert report['actual'] == 'cpu' and report['fallback_reason'] == 'pycolmap_without_cuda'
    with pytest.raises(RuntimeError, match='CUDA-enabled'):
        solver.solve_round(Model(), device='cuda')


@pytest.mark.parametrize('use_gpu', [False, True])
def test_large_virtual_rig_keeps_direct_cpu_sparse_solver(use_gpu):
    options = solver.solver_options(use_gpu, 0, 2520)
    assert options.max_num_images_direct_sparse_cpu_solver >= 2520
    assert solver.solver_options(use_gpu, 0, 300).max_num_images_direct_sparse_cpu_solver == 1000


def test_large_virtual_rig_does_not_silently_switch_to_cpu_iterative_solver():
    options = solver.solver_options(True, 1, 5660)
    assert options.max_num_images_direct_sparse_gpu_solver >= 5660
    assert options.gpu_index == '1' and options.use_gpu
    assert not options.refine_sensor_from_rig and not options.refine_focal_length
