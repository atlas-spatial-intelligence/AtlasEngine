"""Fixed-intrinsics, fixed same-exposure multi-camera rig bundle adjustment.

Left/right native exposures are separate rigs. This is visual BA initialized by
LIO, with post-alignment quality gates in refine_camera_rig_colmap.py; it does
not introduce IMU/LiDAR residuals or update the SLAM map.
"""
import os
from pathlib import Path
import site
import subprocess
import json
import time

import numpy as np
import pycolmap as pc
from scipy.spatial.transform import Rotation


def similarity(source, target, scale=True):
    a, b = source.mean(0), target.mean(0)
    x, y = source-a, target-b
    if len(source) < 3 or not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError('Invalid Sim(3) correspondences')
    if np.linalg.svd(x, compute_uv=False)[1] < 1e-6:
        raise ValueError('Degenerate camera path for Sim(3) alignment')
    u, singular, vt = np.linalg.svd(y.T @ x / len(x))
    signs = np.ones(3)
    signs[-1] = np.linalg.det(u@vt)
    rot = (u*signs) @ vt
    factor = float(np.sum(singular*signs)/np.mean(np.sum(x*x,axis=1))) if scale else 1.
    return factor, rot, b-factor*rot@a


def metrics(values):
    v = np.asarray(values)
    return dict(mean=float(v.mean()),median=float(np.median(v)),p95=float(np.quantile(v,.95)),
                maximum=float(v.max()),rmse=float(np.sqrt(np.mean(v*v))))


def colmap_env(binary):
    env = os.environ.copy()
    prefix = binary.parent.parent.parent
    libs = prefix/'deps/usr/lib/x86_64-linux-gnu'
    paths = [libs, libs/'blas', libs/'lapack']
    paths += [p for folder in site.getsitepackages() for p in Path(folder).glob('nvidia/*/lib')]
    env['LD_LIBRARY_PATH'] = ':'.join(map(str,paths))+(':'+env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
    return env


def write_poses(path, rows):
    lines = ['# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME']
    for row in rows:
        transform = np.array(row['w2c'])
        q = Rotation.from_matrix(transform[:3,:3]).as_quat()[[3,0,1,2]]
        lines += [f"{row['id']} "+' '.join(f'{v:.14g}' for v in np.r_[q,transform[:3,3]])+
                  f" {row['camera_id']} {row['name']}",'']
    path.write_text('\n'.join(lines)+'\n')


def native_graph_components(reconstruction):
    """Reject separately floating visual components, even if every eye has tracks."""
    parent = {frame_id: frame_id for frame_id in reconstruction.frames}

    def find(frame_id):
        while parent[frame_id] != frame_id:
            parent[frame_id] = parent[parent[frame_id]]
            frame_id = parent[frame_id]
        return frame_id

    for point in reconstruction.points3D.values():
        frames = [reconstruction.images[e.image_id].frame_id for e in point.track.elements]
        for frame_id in frames[1:]:
            parent[find(frame_id)] = find(frames[0])
    return len({find(frame_id) for frame_id in parent})


def sfm(args,manifest,rig):
    started = time.perf_counter()
    stage = {}
    mark = [started]
    def lap(name):
        now = time.perf_counter(); stage[name] = round(now - mark[0], 2); mark[0] = now
    # Speed/stability knobs; defaults reproduce the 2026-11-03 validated solver.
    tri_refinements = int(getattr(args, 'triangulation_refinements', 5))
    point_colors = bool(getattr(args, 'point_colors', True))
    prefilter = bool(getattr(args, 'ba_prefilter', False))
    ba_rounds = [int(x) for x in getattr(args, 'ba_rounds', (100, 100))]
    root = args.output
    database = root/'database.db'
    rows = manifest['rows']
    gpu_index = str(getattr(args, 'gpu_index', 0))
    for cid,camera in rig['cameras'].items():
        cid = int(cid)
        names = [r['sfm_name'] for r in rows if r['camera_id']==cid]
        reader = pc.ImageReaderOptions(camera_model='PINHOLE',camera_params=','.join(map(str,camera['intrinsics'])))
        extraction = pc.FeatureExtractionOptions(max_image_size=getattr(args, 'max_image_size', 1600),num_threads=8,gpu_index=gpu_index)
        extraction.sift.max_num_features = 4096
        pc.extract_features(str(database),str(root/'sfm-images'),image_names=names,camera_mode=pc.CameraMode.SINGLE,
                            camera_model='PINHOLE',reader_options=reader,extraction_options=extraction,device=pc.Device.cuda)
    lap('feature_extraction')
    db = pc.Database.open(str(database))
    db_images = {im.name:im for im in db.read_all_images()}
    cameras = {}
    for row in rows:
        im = db_images[row['sfm_name']]
        cameras[row['camera_id']] = db.read_camera(im.camera_id)
    initial = root/'initial'
    initial.mkdir(exist_ok=True)
    camera_lines = []
    for cid,camera in cameras.items():
        camera_lines.append(f'{camera.camera_id} PINHOLE {camera.width} {camera.height} '+
                            ' '.join(map(str,camera.params)))
    (initial/'cameras.txt').write_text('\n'.join(camera_lines)+'\n')
    (initial/'points3D.txt').write_text('')
    initial_rows = [{**r,'id':db_images[r['sfm_name']].image_id,'name':r['sfm_name'],
                     'camera_id':cameras[r['camera_id']].camera_id} for r in rows]
    write_poses(initial/'images.txt',initial_rows)
    reconstruction = pc.Reconstruction(str(initial))
    configs = []
    for side in ('left','right'):
        config = pc.RigConfig()
        config_cameras = []
        ref_id = next(int(cid) for cid,c in rig['cameras'].items() if c['side']==side and c['view']=='front')
        native = np.array(manifest['virtual'][str(ref_id)])
        for cid,camera in rig['cameras'].items():
            cid = int(cid)
            if camera['side']!=side:
                continue
            transform = np.array(manifest['virtual'][str(cid)]) @ np.linalg.inv(native)
            config_cameras.append(pc.RigConfigCamera(ref_sensor=cid==ref_id,
                                  image_prefix=f"{side}_{camera['view']}/",camera=cameras[cid],
                                  cam_from_rig=pc.Rigid3d(pc.Rotation3d(transform[:3,:3]),transform[:3,3])))
        config.cameras = config_cameras
        configs.append(config)
    pc.apply_rig_config(configs,db,reconstruction)
    print('Rig configured:',reconstruction.summary(),flush=True)
    db.close()
    # Match neighboring selected captures and spatial loop candidates. Same-camera
    # image pairs have genuine temporal baselines; cross-view pairs connect coverage.
    centers = np.array([-np.array(r['w2c'])[:3,:3].T @ np.array(r['w2c'])[:3,3] for r in rows])
    axes = np.array([np.array(r['w2c'])[:3,:3].T[:,2] for r in rows])
    pairs = set()
    groups = np.array([r['group'] for r in rows])
    for i,row in enumerate(rows):
        candidate = abs(groups-row['group'])<=2
        distance = np.linalg.norm(centers-centers[i],axis=1)
        near = np.argsort(distance+np.where(abs(groups-row['group'])<=2,1e6,0))[:30]
        candidate[near] = True
        candidate &= axes@axes[i] > np.cos(np.deg2rad(100))
        for j in np.flatnonzero(candidate):
            if j<=i or (row['side']==rows[j]['side'] and row['timestamp']==rows[j]['timestamp']):
                continue
            pairs.add((row['sfm_name'],rows[j]['sfm_name']))
    pair_file = root/'pairs.txt'
    pair_file.write_text(''.join(a+' '+b+'\n' for a,b in sorted(pairs)))
    command = [str(args.colmap),'matches_importer','--database_path',str(database),
               '--match_list_path',str(pair_file),'--match_type','pairs',
               '--FeatureMatching.gpu_index',gpu_index,'--FeatureMatching.num_threads','8',
               '--FeatureMatching.guided_matching','1','--TwoViewGeometry.max_error','2',
               '--TwoViewGeometry.min_num_inliers','20']
    subprocess.run(command,env=colmap_env(args.colmap),check=True)
    lap('matching')
    options = pc.IncrementalPipelineOptions(num_threads=8,ba_refine_focal_length=False,
                                          ba_refine_extra_params=False,ba_refine_sensor_from_rig=False)
    options.triangulation.ignore_two_view_tracks = False
    options.triangulation.create_max_angle_error = 2.
    options.triangulation.continue_max_angle_error = 2.
    # Poses stay fixed here; these loops refine points only and the explicit BA below refines all.
    options.ba_global_max_refinements = tri_refinements
    # Point colors are written to the model only; nothing downstream reads them. An empty image
    # directory skips decoding every full-resolution image (COLMAP logs one warning per image).
    color_dir = root/'sfm-images'
    if not point_colors:
        color_dir = root/'no-color-images'; color_dir.mkdir(exist_ok=True)
    pc.triangulate_points(reconstruction,str(database),str(color_dir),str(root/'triangulated'),
                          options=options,refine_intrinsics=False)
    lap('triangulation')
    before = reconstruction.compute_mean_reprojection_error()
    if getattr(args, 'triangulate_only', False):
        # Features, matches and the LIO-pose triangulation only (root/'triangulated'); the caller runs its own BA
        # (scripts/lidar_prior_ba.py). Nothing is aligned or published.
        return None, dict(points=reconstruction.num_points3D(), reprojection_error_px=before,
                          native_exposures=len(reconstruction.frames), triangulation_refinements=tri_refinements,
                          stage_seconds=stage, sfm_seconds=time.perf_counter() - started,
                          pycolmap_version=pc.__version__)
    prefilter_report = None
    if prefilter:
        # Near-zero-parallax and high-error tracks make the reduced camera system indefinite
        # (Ceres 'linear solver failure'); production applied this filter only after round 1.
        points_before = reconstruction.num_points3D()
        pc.ObservationManager(reconstruction).filter_all_points3D(3.,1.)
        prefilter_report = dict(points_before=points_before, points_after=reconstruction.num_points3D(),
                                reprojection_after=reconstruction.compute_mean_reprojection_error())
    from colmap_ba_solver import solve_round
    ba_reports = []
    for iterations in ba_rounds:
        reconstruction, solver_report = solve_round(
            reconstruction, device=getattr(args, 'ba_device', 'auto'), gpu_index=gpu_index,
            max_iterations=iterations)
        ba_reports.append(solver_report)
        manager = pc.ObservationManager(reconstruction)
        manager.filter_all_points3D(3.,1.)
    lap('bundle_adjustment')
    (root/'colmap-model').mkdir(exist_ok=True)
    reconstruction.write(str(root/'colmap-model'))
    for im in reconstruction.images.values():
        if not im.has_pose:
            raise RuntimeError('BA lost a camera pose')
    raw = []
    for row in rows:
        im = reconstruction.images[db_images[row['sfm_name']].image_id]
        transform = np.eye(4)
        transform[:3] = im.cam_from_world().matrix()
        raw.append({**row,'w2c':transform.tolist(),'observations':int(im.num_points3D)})
    raw_c2w = np.array([np.linalg.inv(r['w2c']) for r in raw])
    base_c2w = np.array([np.linalg.inv(r['w2c']) for r in rows])
    factor,rot,translation = similarity(raw_c2w[:,:3,3],base_c2w[:,:3,3])
    aligned = []
    records = []
    for row,c2w,base in zip(raw,raw_c2w,base_c2w):
        pose = np.eye(4)
        pose[:3,:3] = rot @ c2w[:3,:3]
        pose[:3,3] = factor*rot @ c2w[:3,3]+translation
        aligned.append({**row,'w2c':np.linalg.inv(pose).tolist()})
        records.append(dict(name=row['name'],group=row['group'],camera_id=row['camera_id'],test=row['test'],
                            timestamp=row['timestamp'],observations=row['observations'],
                            position_m=float(np.linalg.norm(pose[:3,3]-base[:3,3])),
                            rotation_deg=float(np.rad2deg(Rotation.from_matrix(pose[:3,:3]@base[:3,:3].T).magnitude()))))
    write_poses(root/'poses/colmap_ba.txt',aligned)
    (root/'aligned-rows.json').write_text(json.dumps(aligned,indent=2))
    report = dict(method='COLMAP visual BA initialized by FAST-LIVO; calibrated intrinsics and same-native-image virtual rigs fixed',
                  pure_independent_sfm=False,images=len(rows),native_exposures=len(reconstruction.frames),
                  points=reconstruction.num_points3D(),reprojection_error_before_px=before,
                  reprojection_error_after_px=reconstruction.compute_mean_reprojection_error(),
                  alignment=dict(scale=factor,rotation=rot.tolist(),translation=translation.tolist()),
                  position_m=metrics([r['position_m'] for r in records]),
                  rotation_deg=metrics([r['rotation_deg'] for r in records]),per_view=records,
                  calibration_sha256=manifest['calibration_sha256'],
                  rig_sha256=manifest.get('rig_sha256'),
                  native_graph_components=native_graph_components(reconstruction),
                  ba_solver=dict(requested=getattr(args, 'ba_device', 'auto'), rounds=ba_reports,
                                 round_max_iterations=ba_rounds, prefilter=prefilter_report,
                                 triangulation_refinements=tri_refinements, point_colors=point_colors,
                                 wall_seconds=sum(r['wall_seconds'] for r in ba_reports),
                                 triangulation_ba_device='cpu', ceres_version=pc.__ceres_version__),
                  sfm_seconds=time.perf_counter() - started, stage_seconds=stage,
                  pycolmap_version=pc.__version__)
    (root/'pose-comparison.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='per_view'},indent=2),flush=True)
    return aligned, report


