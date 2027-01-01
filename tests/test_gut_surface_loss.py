from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from gut_surface_loss import plane_penalties,SurfaceConstraint


def terms(z=0.,sigma=(.02,.02,.005),quat=(1.,0.,0.,0.)):
    means=torch.tensor([[0.,0.,z]],requires_grad=True)
    scales=torch.tensor(np.log([sigma]),dtype=torch.float32,requires_grad=True)
    q=torch.tensor([quat],requires_grad=True)
    loss=plane_penalties(means,scales,q,torch.zeros(1,3),torch.tensor([[0.,0.,1.]]),torch.ones(1))
    return loss,means,scales,q

def test_plane_loss_moves_center_toward_surface():
    loss,means,_,_=terms(z=.1);loss[0].backward();assert means.grad[0,2]>0
    assert loss[1]==0 and loss[2]==0

def test_thickness_band_pushes_both_directions():
    for thick,sign in [(.0001,-1),(.05,1)]:
        loss,_,scale,_=terms(sigma=(.2,.2,thick));loss[2].backward()
        assert scale.grad[0,2]*sign>0

def test_normal_sign_and_quaternion_sign_invariance():
    a=terms(quat=(.9238795,.3826834,0.,0.))[0]
    b=terms(quat=(-.9238795,-.3826834,0.,0.))[0]
    for x,y in zip(a,b):torch.testing.assert_close(x,y)
    assert a[1]>.4

def test_no_trusted_points_yields_zero():
    m=torch.zeros(2,3,requires_grad=True);s=torch.zeros(2,3,requires_grad=True);q=torch.tensor([[1.,0,0,0]]*2,requires_grad=True)
    losses=plane_penalties(m,s,q,m.detach(),torch.tensor([[0.,0,1.]]*2),torch.zeros(2))
    sum(losses).backward();assert all(float(x)==0 for x in losses)
    assert torch.isfinite(m.grad).all() and torch.isfinite(s.grad).all()

def test_training_plane_estimation_rejects_line_and_accepts_plane(tmp_path):
    from plyfile import PlyData,PlyElement
    x,y=np.meshgrid(np.linspace(-.3,.3,21),np.linspace(-.3,.3,21));xyz=np.c_[x.ravel(),y.ravel(),np.zeros(x.size)]
    v=np.empty(len(xyz),dtype=[('x','f4'),('y','f4'),('z','f4')])
    for i,k in enumerate('xyz'):v[k]=xyz[:,i]
    path=tmp_path/'plane.ply';PlyData([PlyElement.describe(v,'vertex')]).write(path)
    c=SurfaceConstraint(path);assert c.valid.mean()>.9
    assert np.abs(c.normals[:,2]).mean()>.999
    v['y']=0;PlyData([PlyElement.describe(v,'vertex')]).write(path)
    c=SurfaceConstraint(path);assert not c.valid.any()

def test_normal_thickness_band_does_not_imply_short_axis_floor():
    # A tilted nearly-flat ellipsoid can satisfy the normal-variance band.
    # This documents why the band must not be claimed to bound aspect ratios.
    theta=np.deg2rad(19.)/2
    loss,_,_,_=terms(sigma=(.02,.02,1e-7),quat=(float(np.cos(theta)),float(np.sin(theta)),0.,0.))
    assert float(loss[2].detach())==0
    assert float(loss[1].detach())>0
