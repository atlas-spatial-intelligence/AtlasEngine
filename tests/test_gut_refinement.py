from pathlib import Path
import sys
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from train_3dgut import configure_runtime
configure_runtime()
from gut_densification import GutDefaultStrategy
from gut_refinement import AuditedGutStrategy


def scene():
 p=torch.nn.ParameterDict({k:torch.nn.Parameter(torch.tensor(v,dtype=torch.float32)) for k,v in dict(means=[[0,0,2],[.1,0,2],[.2,0,2]],scales=[[-6.]*3,[-2.]*3,[-6.]*3],quats=[[1.,0,0,0]]*3,opacities=[0.,0.,-20.]).items()})
 return p,{k:torch.optim.Adam([v],lr=.001) for k,v in p.items()}
def info(n):
 proxy=torch.zeros(1,n,2,requires_grad=True);proxy.grad=torch.ones_like(proxy)
 return dict(width=64,height=64,n_cameras=1,radii=torch.ones(1,n,2),gaussian_ids=None,means2d=proxy)

def test_audit_preserves_legacy_policy_and_rng(tmp_path):
 results=[]
 for cls in [GutDefaultStrategy,AuditedGutStrategy]:
  torch.manual_seed(11);p,opt=scene();s=cls(cap_max=16,refine_start_iter=0,refine_stop_iter=6,refine_every=1,reset_every=3,**({'audit_path':tmp_path/'events.jsonl'} if cls is AuditedGutStrategy else {}));state=s.initialize_state(1.)
  for step in range(7):s.step_post_backward(p,opt,state,step,info(len(p['means'])))
  results.append(({k:v.detach().clone() for k,v in p.items()},torch.get_rng_state()))
 for k in results[0][0]:torch.testing.assert_close(results[0][0][k],results[1][0][k],rtol=0,atol=0)
 assert torch.equal(results[0][1],results[1][1])

def test_reset_stop_retains_growth_and_stops_reset():
 p,opt=scene();s=AuditedGutStrategy(cap_max=10,refine_start_iter=0,refine_stop_iter=10,refine_every=1,reset_every=2,reset_stop=3);state=s.initialize_state(1.)
 s.step_post_backward(p,opt,state,2,info(len(p['means'])))
 assert float(p['opacities'].sigmoid().max())<=.010001
 with torch.no_grad():p['opacities'].fill_(0)
 n=len(p['means']);s.step_post_backward(p,opt,state,4,info(n));assert len(p['means'])>n
 assert float(p['opacities'].sigmoid().max())>.1
 assert s.reset_every==2

@pytest.mark.parametrize('degree', [0, 3])
def test_detail_forces_split_instead_of_clone_and_state_resizes(degree):
 p,opt=scene()
 p['shN']=torch.nn.Parameter(torch.zeros(3,(degree+1)**2-1,3))
 opt['shN']=torch.optim.Adam([p['shN']],lr=.001)
 p['shN'].sum().backward();opt['shN'].step();opt['shN'].zero_grad()
 s=AuditedGutStrategy(cap_max=4,detail_radius=12,detail_residual=.04);state=s.initialize_state(1.);state.update(grad2d=torch.tensor([.0001,0,0]),count=torch.ones(3),detail_sum=torch.tensor([.3,0,0]),detail_count=torch.tensor([3.,0,0]),detail_maxradius=torch.tensor([20.,0,0]))
 nd,ns=s._grow_gs(p,opt,state,1000);assert (nd,ns)==(0,1);assert len(p['means'])==4
 assert p['shN'].shape==(4,(degree+1)**2-1,3)
 assert opt['shN'].state[p['shN']]['exp_avg'].shape==p['shN'].shape
 for key in ['detail_sum','detail_count','detail_maxradius']:assert len(state[key])==4
 assert all(opt[k].param_groups[0]['params'][0] is v for k,v in p.items())

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
def test_native_radiance_gradient_and_inactive_cutoff():
 import numpy as np
 from gsplat import rasterization
 device='cuda';means=torch.tensor([[0.,0,2],[.1,0,2]],device=device);quats=torch.tensor([[1.,0,0,0]]*2,device=device);scales=torch.full((2,3),.2,device=device);opacity=torch.tensor([1/255-1e-5,.8],device=device);colors=torch.ones(2,3,device=device,requires_grad=True)
 view=torch.eye(4,device=device)[None];K=torch.tensor([[[40.,0,32],[0,40.,32],[0,0,1]]],device=device)
 def draw(mask):return rasterization(means[mask],quats[mask],scales[mask],opacity[mask],colors[mask],view,K,64,64,packed=False,with_ut=True,with_eval3d=True,global_z_order=True,render_mode='RGB+ED',near_plane=.1,far_plane=80)
 both=torch.tensor([True,True],device=device);keep=torch.tensor([False,True],device=device)
 image,alpha,_=draw(both);image[0,...,:3].sum().backward();weights=colors.grad.mean(-1)
 assert float(weights[0])==0
 torch.testing.assert_close(weights.sum(),alpha.sum(),atol=1e-4,rtol=1e-5)
 compact,compact_alpha,_=draw(keep)
 torch.testing.assert_close(image,compact,rtol=0,atol=1e-6);torch.testing.assert_close(alpha,compact_alpha,rtol=0,atol=1e-6)

def test_final_inactive_prune_preserves_optimizer_and_strategy_shapes():
 from gut_refinement import prune_inactive_gaussians
 p,opt=scene();sum(v.square().sum() for v in p.values()).backward()
 for o in opt.values():o.step();o.zero_grad()
 state=dict(count=torch.ones(3),grad2d=torch.zeros(3),scene_scale=1.,radii=None)
 n=prune_inactive_gaussians(p,opt,state);assert n==1 and len(p['means'])==2
 assert len(state['count'])==len(state['grad2d'])==2
 for key,v in p.items():
  assert opt[key].param_groups[0]['params'][0] is v
  assert opt[key].state[v]['exp_avg'].shape==v.shape
