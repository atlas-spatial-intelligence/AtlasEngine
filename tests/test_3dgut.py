"""Camera/depth contracts, including independent renderer-depth verification on GPU."""
from pathlib import Path
import sys
import numpy as np
import pytest
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from train_3dgut import read_cameras, project_lidar, render, ssim


def camera(model='pinhole'):
    return dict(w=64, h=64, K=np.array([[40., 0, 32], [0, 40., 32], [0, 0, 1]], np.float32),
                model=model, distortion=np.zeros(4, np.float32) if model=='fisheye' else None)


@pytest.mark.parametrize('model', ['pinhole', 'fisheye'])
def test_nearest_z_not_range_and_invalid_returns(model):
    c = camera(model)
    points = np.array([[1., 0, 2], [2., 0, 4], [0., 0, -1], [np.nan, 0, 2]])
    ids, z = project_lidar(points, np.eye(4), np.eye(4), c)
    x = round(32+40*(np.arctan(.5) if model=='fisheye' else .5))
    np.testing.assert_array_equal(ids, [32*64+x]); np.testing.assert_allclose(z, [2.])
    ids, z = project_lidar(np.empty((0, 3)), np.eye(4), np.eye(4), c)
    assert len(ids) == len(z) == 0


def test_lidar_camera_extrinsics():
    lidar = np.eye(4); lidar[0, 3] = 1
    view = np.eye(4); view[0, 3] = -2
    ids, z = project_lidar(np.array([[1., 0, 2]]), lidar, view, camera())
    np.testing.assert_array_equal(ids, [32*64+32]); np.testing.assert_allclose(z, [2.])


def test_distortion_and_actual_resize_preserved(tmp_path):
    path=tmp_path/'cameras.txt';path.write_text('1 OPENCV_FISHEYE 101 79 50 48 50 39 .1 -.02 .003 -.0004\n')
    c=read_cameras(path,.5)[1]
    assert (c['w'], c['h'])==(50,40)
    np.testing.assert_allclose(c['K'][0,0],50*50/101)
    np.testing.assert_allclose(c['distortion'],[.1,-.02,.003,-.0004])
    path.write_text('1 OPENCV 64 64 40 40 32 32 0 0 0 0\n')
    with pytest.raises(ValueError):read_cameras(path)


def test_ssim_identity():
    x=torch.rand(1,3,32,32)
    assert float(ssim(x,x))==pytest.approx(1.,abs=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('model', ['pinhole', 'fisheye'])
@pytest.mark.parametrize('degree', [0, 3])
def test_actual_3dgut_forward_backward_camera_z(model, degree):
    c=camera(model)
    p=torch.nn.ParameterDict({k:torch.nn.Parameter(torch.tensor(v,dtype=torch.float32,device='cuda')) for k,v in dict(
        means=[[.6,0,2]],quats=[[1,0,0,0]],scales=[[np.log(.1)]*3],opacities=[2.],sh0=[[[1.,1.,1.]]],shN=np.zeros((1,(degree+1)**2-1,3))).items()})
    f=dict(camera=c,view=torch.eye(4,device='cuda')[None],K=torch.tensor(c['K'],device='cuda')[None],
           distortion=torch.tensor(c['distortion'],device='cuda')[None] if c['distortion'] is not None else None)
    r,a,_=render(p,f,0)
    mask=a[0,...,0]>.1
    assert mask.any()
    # Off-axis center range is sqrt(4+.36), while expected camera Z is exactly 2.
    torch.testing.assert_close(r[0,...,3][mask],torch.full_like(r[0,...,3][mask],2),atol=1e-4,rtol=1e-4)
    r[0,...,:3].sum().backward()
    assert p['means'].grad is not None and torch.isfinite(p['means'].grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('degree', [0, 3])
def test_mcmc_relocates_dead_gaussian_and_grows(degree):
    from train_3dgut import configure_runtime
    configure_runtime()
    from gsplat.strategy import MCMCStrategy
    torch.manual_seed(7)
    n=20
    p=torch.nn.ParameterDict({k:torch.nn.Parameter(torch.tensor(v,dtype=torch.float32,device='cuda')) for k,v in dict(
        means=np.zeros((n,3)), quats=np.tile([1.,0,0,0],(n,1)),scales=np.full((n,3),-3.),
        opacities=np.zeros(n),sh0=np.zeros((n,1,3)),shN=np.zeros((n,(degree+1)**2-1,3))).items()})
    with torch.no_grad():
        p['means'][0]=100
        p['opacities'][0]=-20
    opt={k:torch.optim.Adam([v],lr=.001) for k,v in p.items()}
    strategy=MCMCStrategy(cap_max=21,noise_lr=0,refine_start_iter=0,refine_stop_iter=3,refine_every=1)
    state=strategy.initialize_state()
    strategy.check_sanity(p,opt)
    strategy.step_post_backward(p,opt,state,1,{},lr=.001)
    assert len(p['means'])==21
    assert p['means'][0].abs().max()<1
    assert all(torch.isfinite(v).all() for v in p.values())
    assert all(opt[k].param_groups[0]['params'][0] is v for k,v in p.items())


def test_mcmc_noise_is_invariant_to_world_unit_scaling():
    from train_3dgut import world_noise_lr
    covariance=np.diag([.01,.02,.03])
    noise=np.array([.3,-.2,.1])
    lr=.00016;strength=5e5
    normalized_displacement=covariance@noise*lr*strength
    for scale in [.1,1.,6.707,100.]:
        actual=(covariance*scale**2)@noise*(lr*scale)*world_noise_lr(strength,scale)
        np.testing.assert_allclose(actual,normalized_displacement*scale)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('model', ['pinhole', 'fisheye'])
def test_eval3d_screen_gradient_matches_finite_difference(model):
    from train_3dgut import configure_runtime
    configure_runtime()
    from gut_densification import pixel_to_world_tangents, GutDefaultStrategy
    c=camera(model)
    if model=='fisheye': c['distortion']=np.array([.1,-.02,.003,-.0004],np.float32)
    p=torch.nn.ParameterDict({k:torch.nn.Parameter(torch.tensor(v,dtype=torch.float32,device='cuda')) for k,v in dict(
        means=[[.4,.2,2]],quats=[[1,0,0,0]],scales=[[-2.]*3],opacities=[2.],sh0=[[[1.,.5,.2]]],shN=np.zeros((1,15,3))).items()})
    f=dict(camera=c,view=torch.eye(4,device='cuda')[None],K=torch.tensor(c['K'],device='cuda')[None],
           distortion=torch.tensor(c['distortion'],device='cuda')[None] if c['distortion'] is not None else None)
    # Check calibrated inverse Jacobian separately, including distortion.
    tangent=pixel_to_world_tangents(p['means'],f)
    xyz=p['means'].detach().cpu().numpy().astype(np.float64)
    def project(x):
        if model=='fisheye':
            import cv2
            return cv2.fisheye.projectPoints(x[None],np.zeros(3),np.zeros(3),c['K'].astype(float),c['distortion'].astype(float))[0].reshape(-1,2)
        uv=x@c['K'].T
        return uv[:,:2]/uv[:,2:]
    for axis in range(2):
        shift=tangent[0,:,axis].cpu().numpy()[None]*.01
        derivative=(project(xyz+shift)-project(xyz-shift))/.02
        np.testing.assert_allclose(derivative[0],np.eye(2)[axis],atol=1e-4)
    weight=torch.linspace(.2,1.,64,device='cuda')[None,:,None]
    def loss():
        r,_,info=render(p,f,0)
        return (r[0,...,:3]*weight).square().sum(),info
    l,info=loss(); l.backward()
    strategy=GutDefaultStrategy(); strategy.capture_gradient(p,f,info)
    analytic=info['means2d'].grad[0,0].clone()
    original=p['means'].detach().clone()
    for axis in range(2):
        delta=tangent[0,:,axis]*.02
        with torch.no_grad():
            p['means'].copy_(original+delta); plus=loss()[0]
            p['means'].copy_(original-delta); minus=loss()[0]
            p['means'].copy_(original)
        torch.testing.assert_close(analytic[axis],(plus-minus)/.04,atol=.03,rtol=.03)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_default_clone_split_prune_cap_and_optimizer_state():
    from train_3dgut import configure_runtime
    configure_runtime()
    from gut_densification import GutDefaultStrategy
    p=torch.nn.ParameterDict({k:torch.nn.Parameter(torch.tensor(v,dtype=torch.float32,device='cuda')) for k,v in dict(
        means=[[0,0,2],[.2,0,2],[.4,0,2]],quats=[[1,0,0,0]]*3,
        scales=[[-6.]*3,[-2.]*3,[-6.]*3],opacities=[0.,0.,-20.],
        sh0=np.zeros((3,1,3)),shN=np.zeros((3,15,3))).items()})
    opt={k:torch.optim.Adam([v],lr=.001) for k,v in p.items()}
    sum(v.square().sum() for v in p.values()).backward()
    for o in opt.values():o.step();o.zero_grad()
    strategy=GutDefaultStrategy(cap_max=5,refine_start_iter=0,refine_stop_iter=10,refine_every=1)
    state=strategy.initialize_state(scene_scale=1.)
    proxy=torch.zeros((1,3,2),device='cuda',requires_grad=True);proxy.grad=torch.ones_like(proxy);proxy.grad[:,2]=0
    info=dict(width=64,height=64,n_cameras=1,radii=torch.ones((1,3,2),device='cuda'),gaussian_ids=None,means2d=proxy)
    strategy.step_post_backward(p,opt,state,1,info)
    assert len(p['means'])==4 # clone + binary split - dead original
    assert all(opt[k].param_groups[0]['params'][0] is v for k,v in p.items())
    assert all(opt[k].state[v]['exp_avg'].shape==v.shape for k,v in p.items())
    state['grad2d'].fill_(1);state['count'].fill_(1)
    strategy._grow_gs(p,opt,state,2)
    assert len(p['means'])==5
    strategy._grow_gs(p,opt,state,3)
    assert len(p['means'])==5


@pytest.mark.parametrize('degree', [0, 1, 2, 3])
def test_ply_preserves_actual_sh_capacity(tmp_path, degree):
    from gut_io import save_ply
    from plyfile import PlyData
    p = {k: torch.tensor(v, dtype=torch.float32) for k,v in dict(
        means=[[1.,2.,3.]], quats=[[1.,0.,0.,0.]], scales=[[-2.,-3.,-4.]],
        opacities=[.7], sh0=[[[.1,.2,.3]]],
        shN=np.arange(((degree+1)**2-1)*3).reshape(1,(degree+1)**2-1,3)).items()}
    save_ply(p, tmp_path/'model.ply')
    v=PlyData.read(tmp_path/'model.ply')['vertex'].data
    rest=[n for n in v.dtype.names if n.startswith('f_rest_')]
    assert len(rest)==3*((degree+1)**2-1)
    np.testing.assert_array_equal([v[n][0] for n in rest],p['shN'].numpy().transpose(0,2,1).ravel())
    np.testing.assert_allclose(v['opacity'],p['opacities'])
    np.testing.assert_allclose(v['scale_2'],p['scales'][:,2])
