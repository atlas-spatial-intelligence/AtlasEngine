"""Auditable CUDA/Ceres BA with CPU retry from an unmodified reconstruction."""
import time

import pycolmap as pc


def cuda_backend_used(summary):
    """A CUDA library field alone is insufficient for an iterative CPU solver."""
    linear = summary.linear_solver_type_used.name
    if linear in ('SPARSE_SCHUR', 'SPARSE_NORMAL_CHOLESKY'):
        return summary.sparse_linear_algebra_library_type.name == 'CUDA_SPARSE'
    if linear in ('DENSE_SCHUR', 'DENSE_QR', 'DENSE_NORMAL_CHOLESKY'):
        return summary.dense_linear_algebra_library_type.name == 'CUDA'
    return False


def solver_options(use_gpu, gpu_index, num_images, max_iterations=100):
    options = pc.BundleAdjustmentOptions(
        refine_focal_length=False, refine_principal_point=False,
        refine_extra_params=False, refine_sensor_from_rig=False,
        loss_function_type=pc.LossFunctionType.CAUCHY, loss_function_scale=2.,
        use_gpu=use_gpu, gpu_index=str(gpu_index))
    options.solver_options.num_threads = 8
    options.solver_options.max_num_iterations = max_iterations
    # COLMAP counts virtual images, but the rig's reduced camera system has only one pose per native
    # frame (e.g., 2500+ virtual images / 500+ frames). Above its default 1000-image CPU threshold it
    # switches to ITERATIVE_SCHUR, measured 791 s + 1015 s vs 182 s + 51 s for direct SPARSE_SCHUR
    # (CHOLMOD), similar final cost. This also covers a GPU request that Ceres serves on the CPU.
    options.max_num_images_direct_sparse_cpu_solver = max(1000, num_images)
    if use_gpu:
        # Thousands of virtual images may represent far fewer native frames.
        # Keep direct cuDSS Schur instead of silently selecting ITERATIVE_SCHUR
        # (CPU) above COLMAP's default 4000-image sparse solver threshold.
        options.max_num_images_direct_sparse_gpu_solver = max(4000, num_images)
        options.min_num_images_gpu_solver = 0
    return options


def _solve(reconstruction, use_gpu, gpu_index, max_iterations):
    # Match COLMAP's bundle_adjustment controller, but retain SolverSummary so
    # the report describes the solver actually used, not just requested flags.
    pc.ObservationManager(reconstruction).filter_observations_with_negative_depth()
    config = pc.BundleAdjustmentConfig()
    for image_id in reconstruction.reg_image_ids():
        config.add_image(image_id)
    config.fix_gauge(pc.BundleAdjustmentGauge.TWO_CAMS_FROM_WORLD)
    options = solver_options(use_gpu, gpu_index, reconstruction.num_reg_images(), max_iterations)
    adjuster = pc.create_default_bundle_adjuster(options, config, reconstruction)
    summary = adjuster.solve()
    if not summary.IsSolutionUsable():
        raise RuntimeError('Ceres BA solution unusable: ' + summary.BriefReport())
    reconstruction.update_point_3d_errors()
    return summary


def solve_round(reconstruction, device='auto', gpu_index=0, max_iterations=100):
    if device not in ('auto', 'cpu', 'cuda'):
        raise ValueError('BA device must be auto, cpu or cuda')
    start = time.perf_counter()
    reason = None
    use_gpu = device != 'cpu'
    if device == 'auto' and reconstruction.num_reg_images() < 50:
        use_gpu, reason = False, 'fewer_than_50_images'
    if use_gpu and not pc.has_cuda:
        if device == 'cuda':
            raise RuntimeError('Strict CUDA BA requires a CUDA-enabled pycolmap')
        use_gpu, reason = False, 'pycolmap_without_cuda'
    # Isolate GPU mutations. A failed CUDA solve must not seed the CPU retry.
    candidate = pc.Reconstruction(reconstruction) if use_gpu else reconstruction
    try:
        summary = _solve(candidate, use_gpu, gpu_index, max_iterations)
        if use_gpu and not cuda_backend_used(summary):
            raise RuntimeError('Requested CUDA but Ceres selected a CPU linear solver')
    except (RuntimeError, ValueError) as exc:
        if not use_gpu or device == 'cuda':
            raise
        reason = str(exc)
        candidate = reconstruction
        summary = _solve(candidate, False, gpu_index, max_iterations)
    return candidate, dict(
        requested=device, actual='cuda' if cuda_backend_used(summary) else 'cpu',
        fallback_reason=reason, gpu_index=str(gpu_index),
        wall_seconds=time.perf_counter() - start,
        solver_seconds=summary.total_time_in_seconds,
        linear_solver_seconds=summary.linear_solver_time_in_seconds,
        linear_solver=summary.linear_solver_type_used.name,
        dense_library=summary.dense_linear_algebra_library_type.name,
        sparse_library=summary.sparse_linear_algebra_library_type.name,
        initial_cost=summary.initial_cost, final_cost=summary.final_cost,
        termination=summary.termination_type.name, message=summary.message,
        usable=summary.IsSolutionUsable())
