"""Opt-in train-only local surface constraints; no share geometry is used."""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree


def rotation(q):
    w,x,y,z=F.normalize(q,dim=-1).unbind(-1)
    return torch.stack((1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)),-1).reshape(-1,3,3)


def plane_penalties(means,scales,quats,anchors,normals,weights,tmin=.001,tmax=.01):
    weights=weights.detach();den=weights.sum().clamp_min(1e-8)
    distance=((means-anchors)*normals).sum(-1)/.05
    surface=(weights*F.smooth_l1_loss(distance,torch.zeros_like(distance),reduction='none',beta=1.)).sum()/den
    rot=rotation(quats);sigma=scales.exp()
    shortest=sigma.argmin(-1)
    axis=rot.gather(2,shortest[:,None,None].expand(-1,3,1)).squeeze(-1)
    normal=(weights*(1-(axis*normals).sum(-1).square()).clamp_min(0)).sum()/den
    projected=torch.einsum('ni,nij->nj',normals,rot)
    thickness=(projected.square()*sigma.square()).sum(-1).clamp_min(1e-16).sqrt()
    band=F.relu(torch.log(thickness/tmax)).square()+F.relu(torch.log(tmin/thickness)).square()
    thick=(weights*band).sum()/den
    return surface,normal,thick


class SurfaceConstraint:
    def __init__(self,path):
        from plyfile import PlyData
        v=PlyData.read(path)['vertex'].data
        self.xyz=np.column_stack([v[k] for k in 'xyz']).astype(np.float64)
        self.tree=cKDTree(self.xyz)
        normals=[];valid=[]
        for start in range(0,len(self.xyz),8192):
            dist,idx=self.tree.query(self.xyz[start:start+8192],k=24,workers=4)
            p=self.xyz[idx];p=p-p.mean(1,keepdims=True)
            cov=np.einsum('nki,nkj->nij',p,p)/24
            eig,vec=np.linalg.eigh(cov)
            normals.append(vec[:,:,0]);valid.append((dist[:,-1]<.25)&(eig[:,0]<.08*eig[:,1])&(eig[:,1]>.15*eig[:,2]))
        self.normals=np.concatenate(normals);self.valid=np.concatenate(valid)

    def __call__(self,params,info,step):
        radii=info['radii'].detach()
        visible=(radii>0).reshape(-1,len(params['means']),2).any(-1).any(0) if radii.numel()==2*len(params['means']) else (radii.reshape(-1,len(params['means']))>0).any(0)
        ids=visible.nonzero(as_tuple=True)[0]
        if len(ids)>4096:
            rng=np.random.default_rng(104729+step);ids=ids[torch.as_tensor(rng.choice(len(ids),4096,replace=False),device=ids.device)]
        if not len(ids):return [params['means'].sum()*0]*3,0
        xyz=params['means'][ids].detach().cpu().numpy();dist,near=self.tree.query(xyz,workers=4)
        keep=self.valid[near]&(dist<.12)
        ids=ids[torch.as_tensor(keep,device=ids.device)];near=near[keep]
        if not len(ids):return [params['means'].sum()*0]*3,0
        cast=lambda x:torch.as_tensor(x,device=ids.device,dtype=params['means'].dtype)
        weights=params['opacities'][ids].detach().sigmoid()
        return plane_penalties(params['means'][ids],params['scales'][ids],params['quats'][ids],cast(self.xyz[near]),cast(self.normals[near]),weights),len(ids)


class ContributionConstraint:
    """Track actual radiance weights only after densification ends."""
    def __init__(self):self.maximum=None;self.opportunities=None
    def observe(self,params,frame):
        from gsplat import rasterization
        n=len(params['means']);device=params['means'].device
        if self.maximum is None:self.maximum=torch.zeros(n,device=device);self.opportunities=torch.zeros(n,device=device)
        assert len(self.maximum)==n,'Contribution tracking requires frozen topology'
        colors=torch.ones(n,3,device=device,requires_grad=True);c=frame['camera']
        r,_,info=rasterization(params['means'].detach(),F.normalize(params['quats'].detach(),dim=-1),params['scales'].detach().exp(),params['opacities'].detach().sigmoid(),colors,frame['view'],frame['K'],c['w'],c['h'],sh_degree=None,packed=False,with_ut=True,with_eval3d=True,global_z_order=True,render_mode='RGB',near_plane=.1,far_plane=80)
        weight=torch.autograd.grad(r.sum(),colors)[0].mean(-1).detach()
        self.maximum=torch.maximum(self.maximum,weight)
        radii=info['radii'];visible=(radii>0).reshape(-1,n,2).any(-1).any(0) if radii.numel()==2*n else (radii.reshape(-1,n)>0).any(0)
        self.opportunities+=visible.float()
    def loss(self,params):
        if self.maximum is None:return params['opacities'].sum()*0
        mask=self.opportunities>=3
        return (mask*torch.exp(-self.maximum/.5)*params['opacities'].sigmoid()).mean()
