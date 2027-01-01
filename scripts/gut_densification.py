"""Gradient densification for eval3d, whose projected means are non-differentiable.

Use dL/d(pixel displacement) at fixed camera Z, derived from the actual world
position gradient and the inverse calibrated projection Jacobian. This includes
all loss paths (RGB, SH direction, depth), unlike EWA's isolated 2D-mean gradient.
It is a tangent gradient for clone/split selection, not a renderer replacement.
"""
import torch
import torch.nn.functional as F
from gsplat.strategy import DefaultStrategy
from gsplat.strategy.ops import _update_param_with_optimizer, duplicate, remove, split
from gsplat.utils import normalized_quat_to_rotmat


@torch.no_grad()
def long_axis_split(params, optimizers, state, mask, offset=.45, opacity_scale=.6, scene=None):
    """ImprovedGS Long-Axis Split (arXiv 2508.12313, Eq. 9): the two children sit at +-d = offset*L0 along the
    parent's longest axis (L0 = largest scale), with long semi-axis L0-d and the other semi-axes scaled by
    sqrt(1-d^2/L0^2), so both stay inside the parent ellipsoid; opacity is opacity_scale x the parent's. Unlike
    gsplat's split (children sampled from N(mean, Sigma), i.e. also along the thinnest/normal axis, full opacity),
    a surface-aligned parent keeps its children on its surface. Bookkeeping identical to gsplat split: children
    appended after the kept rows, zero Adam moments, strategy-state rows copied from the parent."""
    if not 0 < offset <= .5 or not 0 < opacity_scale <= 1:
        raise ValueError('long_axis_split needs 0 < offset <= 0.5 (paper bound) and 0 < opacity_scale <= 1')
    device=mask.device;sel=torch.where(mask)[0];rest=torch.where(~mask)[0]
    scales=torch.exp(params['scales'][sel])
    rot=normalized_quat_to_rotmat(F.normalize(params['quats'][sel],dim=-1))  # world = R @ local; columns = axes
    longest=scales.argmax(-1)
    L0=scales.gather(1,longest[:,None])[:,0]
    axis=rot.gather(2,longest[:,None,None].expand(-1,3,1))[...,0]
    shift=axis*(offset*L0)[:,None]
    child=scales*(1-offset**2)**.5
    child.scatter_(1,longest[:,None],((1-offset)*L0)[:,None])
    opacity=torch.logit((torch.sigmoid(params['opacities'][sel])*opacity_scale).clamp(1e-6,1-1e-6))

    def param_fn(name,p):
        if name=='means':p_split=torch.cat((p[sel]+shift,p[sel]-shift))
        elif name=='scales':p_split=torch.log(child).repeat(2,1)
        elif name=='opacities':p_split=opacity.repeat(2)
        else:p_split=p[sel].repeat([2]+[1]*(p.dim()-1))
        return torch.nn.Parameter(torch.cat([p[rest],p_split]),requires_grad=p.requires_grad)

    def optimizer_fn(key,v):
        return torch.cat([v[rest],torch.zeros((2*len(sel),*v.shape[1:]),device=device)])

    _update_param_with_optimizer(param_fn,optimizer_fn,params,optimizers)
    for k,v in state.items():
        if isinstance(v,torch.Tensor):
            state[k]=torch.cat((v[rest],v[sel].repeat([2]+[1]*(v.dim()-1))))
    if scene is not None:
        scene.on_split(sel,rest)


@torch.no_grad()
def plane_round_split(params, optimizers, state, mask, normals, centroids, inplane=True, revised_opacity=True,
                      snap_k=0., scene=None):
    """trainer-staged-v4 3DGS split of near-round Gaussians on a LiDAR plane (2026-12-02, P6 -> P9). As gsplat `split`
    (two children drawn from N(mean, Sigma), all axes / 1.6) but: `inplane` removes the normal component of the draws
    (normals = the rows' LiDAR plane normals, zero rows = no plane: unchanged), so children keep the parent's distance
    to the plane instead of landing up to one sigma in front of / behind it; `revised_opacity` gives each child
    1 - sqrt(1 - a) (arXiv 2404.06109; gsplat's default keeps the parent's a in both); `snap_k` > 0 moves the children
    of parents whose ellipsoid reaches the plane (|d| <= snap_k x extent along the normal) onto the plane. Deep parents
    (e.g. floor reflections below the floor) are not snapped. Bookkeeping identical to gsplat split. Returns the
    number of snapped parents."""
    device=mask.device;sel=torch.where(mask)[0];rest=torch.where(~mask)[0]
    scales=torch.exp(params['scales'][sel])
    rot=normalized_quat_to_rotmat(F.normalize(params['quats'][sel],dim=-1))
    samples=torch.einsum('nij,nj,bnj->bni',rot,scales,torch.randn(2,len(sel),3,device=device))  # [2, N, 3]
    n=normals.to(samples.dtype)
    if inplane:
        samples=samples-(samples*n).sum(-1,keepdim=True)*n
    base=params['means'][sel].detach()
    snapped=torch.zeros(len(sel),dtype=torch.bool,device=device)
    if snap_k>0:
        d=((base-centroids)*n).sum(-1)
        extent=((torch.einsum('ni,nij->nj',n,rot)*scales)**2).sum(-1).sqrt()
        snapped=(n.abs().sum(-1)>0)&(d.abs()<=snap_k*extent)
        base=base-torch.where(snapped,d,torch.zeros_like(d))[:,None]*n
    opacity=params['opacities'][sel]
    if revised_opacity:
        opacity=torch.logit((1-torch.sqrt(1-torch.sigmoid(opacity))).clamp(1e-6,1-1e-6))

    def param_fn(name,p):
        if name=='means':p_split=(base[None]+samples).reshape(-1,3)
        elif name=='scales':p_split=torch.log(scales/1.6).repeat(2,1)
        elif name=='opacities':p_split=opacity.repeat(2)
        else:p_split=p[sel].repeat([2]+[1]*(p.dim()-1))
        return torch.nn.Parameter(torch.cat([p[rest],p_split]),requires_grad=p.requires_grad)

    def optimizer_fn(key,v):
        return torch.cat([v[rest],torch.zeros((2*len(sel),*v.shape[1:]),device=device)])

    _update_param_with_optimizer(param_fn,optimizer_fn,params,optimizers)
    for k,v in state.items():
        if isinstance(v,torch.Tensor):
            state[k]=torch.cat((v[rest],v[sel].repeat([2]+[1]*(v.dim()-1))))
    if scene is not None:
        scene.on_split(sel,rest)
    return int(snapped.sum())


@torch.no_grad()
def pixel_to_world_tangents(means, frame, jacobian_only=False):
    """Return [N,3,2] d(world position)/d(u,v), holding camera Z fixed.

    Supports calibrated PINHOLE and forward-hemisphere OPENCV_FISHEYE. Invalid
    or singular projections get zero tangents and cannot trigger growth.
    """
    view = frame['view'][0]
    xyz = means @ view[:3,:3].T + view[:3,3]
    x,y,z = xyz.unbind(-1)
    valid = torch.isfinite(xyz).all(-1) & (z > .1) & (z < 80)
    z = z.clamp_min(.1)
    c = frame['camera']; K=frame['K'][0]
    if c['model'] == 'pinhole':
        j00=K[0,0]/z; j11=K[1,1]/z
        j01=j10=torch.zeros_like(z)
    else:
        r2=x*x+y*y; r=r2.clamp_min(1e-12).sqrt()
        theta=torch.atan2(r,z); t2=theta.square()
        k=frame['distortion'][0]
        poly=1+k[0]*t2+k[1]*t2**2+k[2]*t2**3+k[3]*t2**4
        td=theta*poly
        derivative=(1+3*k[0]*t2+5*k[1]*t2**2+7*k[2]*t2**3+9*k[3]*t2**4)*z/(z*z+r2)
        a=td/r; b=(derivative*r-td)/(r**3)
        a=torch.where(r2<1e-10,1/z,a); b=torch.where(r2<1e-10,torch.zeros_like(b),b)
        j00=K[0,0]*(a+b*x*x); j01=K[0,0]*b*x*y
        j10=K[1,1]*b*x*y; j11=K[1,1]*(a+b*y*y)
    det=j00*j11-j01*j10
    valid &= torch.isfinite(det) & (det.abs()>1e-10)
    if jacobian_only:
        # code-v13: split_footprint needs only |det J| (pixels^2 per m^2): det(T^T T) = 1/det(J)^2.
        return torch.where(valid,det.abs(),torch.zeros_like(det))
    safe=torch.where(valid,det,torch.ones_like(det))
    inverse=torch.stack((j11,-j01,-j10,j00),-1).reshape(-1,2,2)/safe[:,None,None]
    # code-v13: R^T [J^-1; 0] by broadcasting. The former einsum('ij,njk->nik') ran as a batched GEMM of 1.5M tiny
    # matrices (cutlass sgemm, ~3.7 ms per call on RTX 5090); same values up to float rounding.
    rt=view[:2,:3].T  # R^T restricted to the camera x, y columns: rt[i, j] = R[j, i]
    world_basis=rt[None,:,0,None]*inverse[:,None,0,:]+rt[None,:,1,None]*inverse[:,None,1,:]
    return torch.where(valid[:,None,None],world_basis,torch.zeros_like(world_basis))


class GutDefaultStrategy(DefaultStrategy):
    scene_box = None  # (lo, hi) arrays set by train_3dgut.py --scene-box; checked at every refinement prune
    # (first step, longest-axis limit in m) set by train_3dgut.py --size-prune-start: from that step every refinement
    # prune also removes larger Gaussians (gsplat's own rule: prune_scale3d x scene_scale, only after the first reset).
    world_prune = None
    # (gut_floor_cut.FloorField, depth m) set by train_3dgut.py --floor-cut (trainer-staged-v15): every refinement prune
    # also removes the Gaussians whose centre is more than that depth below the floor.
    floor_cut = None
    # (gut_free_space.FreeSpace, opacity) set by --free-space-faint (trainer-staged-v16): every refinement prune removes
    # the Gaussians whose centre is in LiDAR free space AND whose opacity is below the limit; growth never picks them.
    faint_free = None
    faint_free_guard = None  # optional dict(erode_radius, floor_field, floor_margin, zones_gpu, zone_margin)
    underfloor_prune = None  # optional (floor_field, hard_max_scale_m, xz_pad_m)

    def faint_free_mask(self, params):
        if self.faint_free is None:
            return None
        fs, opa_thr = self.faint_free
        if self.faint_free_guard is not None:
            m = fs.inside_guarded(params['means'], **self.faint_free_guard)
        else:
            m = fs.inside(params['means'])
        return m & (params['opacities'].detach().view(-1).sigmoid() < opa_thr)
    # 'footprint': with split_footprint > 0 a chosen Gaussian is cloned iff its footprint is at most that many pixels.
    # 'scene' / 'mixed': the 3DGS rule (longest axis <= grow_scale3d x scene_scale -> clone) while footprints are still
    # tracked; 'mixed' (staged growth only) keeps the footprint rule for the Gaussians chosen by the error score.
    split_size_rule = 'footprint'
    async_update = False
    # trainer-staged-v2: accumulate the AbsGS homodirectional gradient (grad2d_abs) without letting it drive the
    # gradient rule (absgs_grad2d does both); read by StagedGutStrategy --large-split absgs.
    collect_absgrad = False

    @torch.no_grad()
    def _prune_gs(self, params, optimizers, state, step, scene=None):
        """DefaultStrategy prune plus, with a scene box, every Gaussian whose centre left the box (gut_bounds.py)."""
        removed = 0
        if self.scene_box is not None:
            from gut_bounds import outside_torch
            out = outside_torch(params['means'], self.scene_box)
            if bool(out.any()) and not bool(out.all()):
                removed = int(out.sum())
                remove(params=params, optimizers=optimizers, state=state, mask=out, scene=scene)
                self.box_removed = getattr(self, 'box_removed', 0) + removed
        if self.floor_cut is not None:
            deep = self.floor_cut[0].below(params['means'], self.floor_cut[1], extrap=True)
            if bool(deep.any()) and not bool(deep.all()):
                k = int(deep.sum())
                remove(params=params, optimizers=optimizers, state=state, mask=deep, scene=scene)
                removed += k
                self.floor_removed = getattr(self, 'floor_removed', 0) + k
                if getattr(self, 'events', None) is not None:
                    self.events.append(dict(event='floor_cut', step=step, removed=k, depth_m=float(self.floor_cut[1])))
        if self.underfloor_prune is not None:
            ff_u, max_s_u, pad_u = self.underfloor_prune
            d_u = ff_u.depth_below_extrap(params['means'])
            is_u = d_u > 0.04
            bad_u = is_u & ((params['scales'].detach().exp().amax(-1) > max_s_u) | (~ff_u.in_corridor_xz(params['means'], pad_m=pad_u)))
            if bool(bad_u.any()) and not bool(bad_u.all()):
                k = int(bad_u.sum())
                remove(params=params, optimizers=optimizers, state=state, mask=bad_u, scene=scene)
                removed += k
                if getattr(self, 'events', None) is not None:
                    self.events.append(dict(event='underfloor_prune', step=step, removed=k))
        if self.faint_free is not None:
            faint = self.faint_free_mask(params)
            if bool(faint.any()) and not bool(faint.all()):
                k = int(faint.sum())
                remove(params=params, optimizers=optimizers, state=state, mask=faint, scene=scene)
                removed += k
                self.faint_free_removed = getattr(self, 'faint_free_removed', 0) + k
        if self.world_prune is not None and step >= self.world_prune[0]:
            big = params['scales'].exp().amax(-1) > self.world_prune[1]
            if bool(big.any()) and not bool(big.all()):
                k = int(big.sum())
                remove(params=params, optimizers=optimizers, state=state, mask=big, scene=scene)
                removed += k
                self.world_removed = getattr(self, 'world_removed', 0) + k
                if getattr(self, 'events', None) is not None:
                    self.events.append(dict(event='world_prune', step=step, removed=k, limit_m=float(self.world_prune[1])))
        return removed + super()._prune_gs(params, optimizers, state, step, scene=scene)

    """Standard clone/split/prune policy with a calibrated eval3d gradient bridge.

    At cap, choose the largest accumulated screen gradients; cloning and binary
    splitting each add one net Gaussian. No MCMC relocation/noise is called.

    split_footprint > 0 replaces the scene-relative clone/split size test
    (max scale <= grow_scale3d*scene_scale) with a sampling-rate test: a chosen
    Gaussian is cloned only if its largest standard deviation, projected into
    its best-resolved training view since the last refinement, is at most this
    many pixels; otherwise it is split. 0 keeps the legacy rule.

    gradient='world' (3DGUT eval3d) uses the world-gradient bridge above. gradient='means2d' (classic EWA
    rasterization) uses gsplat's own differentiable projected means. absgs_grad2d > 0 (needs 'means2d' and a
    rasterization(absgrad=True) render) applies the official AbsGS rule (arXiv 2404.10484, TY424/AbsGS
    densify_and_prune): a small Gaussian is cloned when its mean view-space gradient exceeds grow_grad2d, a
    large one is split when its mean homodirectional gradient (per-pixel |contributions| summed before the
    norm, so opposite pulls across an edge add instead of cancelling) exceeds absgs_grad2d.

    ImprovedGS components (arXiv 2508.12313), all opt-in:
      split_mode='long_axis'   long_axis_split instead of gsplat's random split (split_offset, split_opacity).
      recovery_prune_steps     Recovery-Aware Pruning: at these steps (paper: 3300, 6300, i.e. 300 steps after the
                               opacity resets at 3000/6000) remove the recovery_prune_frac (0.2) lowest-opacity
                               Gaussians; ones that have not regained opacity are mostly overfit or floating.
      growth_curve='sqrt'      Growth Control (Eq. 10): the cap at step I is n0 + (cap_max - n0) * sqrt(progress of
                               I through refine_start..refine_stop), n0 = count at the first refinement (the paper
                               writes cap_max * sqrt(progress) from a sparse SfM start; our dense LiDAR start would
                               block growth for the first 15% of the window).

    refine_pause (steps, opt-in): after the start and after every opacity reset, no refinement (growth or pruning)
    for this many steps, and the refinement statistics gathered meanwhile are discarded at its end, so the first
    decisions are made on a recovered model from views seen afterwards (e.g. one epoch = the number of training
    images, so every view has been rendered once after the reset). The first refinement is the next refine_every
    multiple at least refine_every steps after the pause (gsplat pause_refine_after_reset = refine_pause +
    refine_every), so it always has a full window of fresh statistics.

    grow_limit (opt-in): at most this many new Gaussians per refinement, all growth sources together (a clone or a
    binary split each add one). 0 = only cap_max limits growth.
    grow_fraction (opt-in, code-v14, 2026-11-27): at most this fraction of the current count per refinement (e.g. 0.05 =
    +5% as 3DGS-MCMC adds per step), together with grow_limit and cap_max (the smallest wins). 0 = off.
    """
    def __init__(self, *, cap_max=1_000_000, split_footprint=0., gradient='world', absgs_grad2d=0.,
                 split_mode='random', split_offset=.45, split_opacity=.6, recovery_prune_steps=(),
                 recovery_prune_frac=0., growth_curve='none', refine_pause=0, grow_limit=0, grow_fraction=0., **kwargs):
        super().__init__(**kwargs)
        if grow_limit<0:raise ValueError('grow_limit must be nonnegative')
        self.grow_limit=int(grow_limit)
        if not 0<=grow_fraction<1:raise ValueError('grow_fraction must be within [0, 1)')
        self.grow_fraction=float(grow_fraction)
        if refine_pause<0 or (refine_pause and (self.pause_refine_after_reset or refine_pause+self.refine_every>=self.reset_every)):
            raise ValueError('refine_pause must be >= 0, replaces pause_refine_after_reset, and needs refine_pause + refine_every < reset_every')
        self.refine_pause=int(refine_pause)
        if self.refine_pause:self.pause_refine_after_reset=self.refine_pause+self.refine_every
        if not split_footprint >= 0:
            raise ValueError('split_footprint must be nonnegative')
        if gradient not in ('world','means2d'):
            raise ValueError("gradient must be 'world' (3DGUT bridge) or 'means2d' (classic rasterization)")
        if not absgs_grad2d >= 0 or (absgs_grad2d and gradient!='means2d') or (absgs_grad2d and self.absgrad):
            raise ValueError("absgs_grad2d needs gradient='means2d' and replaces gsplat's absgrad switch")
        if split_mode not in ('random','long_axis','structure') or not 0<split_offset<=.5 or not 0<split_opacity<=1:
            raise ValueError("split_mode must be 'random', 'long_axis' or 'structure' with 0 < split_offset <= 0.5, 0 < split_opacity <= 1")
        if not 0<=recovery_prune_frac<1 or bool(recovery_prune_frac)!=bool(len(recovery_prune_steps)):
            raise ValueError('recovery pruning needs both steps and a fraction in (0, 1)')
        if growth_curve not in ('none','sqrt'):
            raise ValueError("growth_curve must be 'none' or 'sqrt'")
        self.cap_max=cap_max
        self.split_footprint=float(split_footprint)
        self.gradient=gradient
        self.absgs_grad2d=float(absgs_grad2d)
        self.split_mode=split_mode;self.split_offset=float(split_offset);self.split_opacity=float(split_opacity)
        # trainer-staged-v7 --split-mode structure (gut_structure.py): per-axis child counts from state['sad_eta']
        self.structure_max_k=4;self.structure_power=1.
        # trainer-staged-v9: --structure-normal-single (structure_plane: xyz -> (normals, centroids, has)) / --structure-opacity
        self.structure_normal_single=False;self.structure_opacity='parent';self.structure_plane=None
        self.recovery_prune_steps=tuple(int(s) for s in recovery_prune_steps)
        self.recovery_prune_frac=float(recovery_prune_frac)
        self.growth_curve=growth_curve

    @torch.no_grad()
    def structure_normal_axes(self,params):
        """--structure-normal-single: the local axis along the surface normal of every row, else None."""
        if not self.structure_normal_single:return None
        from gut_structure import normal_axes
        means=params['means'].detach();n=len(means)
        if self.structure_plane is not None:normals,_,has=self.structure_plane(means)
        else:normals,has=means.new_zeros((n,3)),torch.zeros(n,dtype=torch.bool,device=means.device)
        return normal_axes(params['scales'].detach(),params['quats'].detach(),normals,has)

    def structure_counts(self,params,state,raw=False):
        """--split-mode structure: per-axis child counts [N, 3] of every row (gut_structure.split_counts; raw: before
        the fallback)."""
        from gut_structure import split_counts,counts_before_fallback
        n=len(params['means'])
        eta=state.get('sad_eta')
        if eta is None or len(eta)!=n:eta=params['means'].new_zeros((n,3))
        axes=self.structure_normal_axes(params)
        if getattr(self,'sad_per_axis',False):
            # trainer-staged-v12 --sad-per-axis: only the axes whose share of high-eta active views exceeds the split
            # ratio get more than one child (eta of the others counts as 0)
            total,high=state.get('sad_ntotal'),state.get('sad_nhigh3')
            if total is not None and high is not None and len(high)==n:
                eta=torch.where(high/total.clamp_min(1)[:,None]>self.sad_split_ratio,eta,torch.zeros_like(eta))
        if raw:return counts_before_fallback(eta,self.structure_max_k,axes)
        return split_counts(eta,params['scales'].detach(),self.structure_max_k,axes)

    def _split(self,params,optimizers,state,mask,scene=None):
        if self.split_mode=='structure':
            from gut_structure import structure_split
            ks=self.structure_counts(params,state)[mask]
            structure_split(params,optimizers,state,mask,ks,self.structure_power,scene=scene,opacity=self.structure_opacity)
        elif self.split_mode=='long_axis':
            long_axis_split(params,optimizers,state,mask,self.split_offset,self.split_opacity,scene=scene)
        else:
            split(params=params,optimizers=optimizers,state=state,mask=mask,revised_opacity=self.revised_opacity,scene=scene)

    def _budget(self,state,step,n):
        """New Gaussians allowed in this refinement: room below the cap, at most grow_limit."""
        budget=max(0,self._cap(state,step,n)-n)
        if self.grow_fraction:budget=min(budget,max(1,int(self.grow_fraction*n)))
        return min(budget,self.grow_limit) if self.grow_limit else budget

    def _cap(self,state,step,n):
        """Current Gaussian cap: cap_max, or the Growth Control curve."""
        if self.growth_curve=='none':return self.cap_max
        if state.get('growth_n0') is None:state['growth_n0']=int(n)  # plain int: not a per-Gaussian row
        n0=min(state['growth_n0'],self.cap_max)
        progress=min(1.,max(0.,(step-self.refine_start_iter)/max(1,self.refine_stop_iter-self.refine_start_iter)))
        return int(n0+(self.cap_max-n0)*progress**.5)

    @torch.no_grad()
    def _recovery_prune(self,params,optimizers,state,step,scene=None):
        n=len(params['means']);k=int(self.recovery_prune_frac*n)
        if not k:return 0
        mask=torch.zeros(n,dtype=torch.bool,device=params['means'].device)
        mask[torch.topk(params['opacities'].detach(),k,largest=False).indices]=True
        remove(params=params,optimizers=optimizers,state=state,mask=mask,scene=scene)
        return k

    @torch.no_grad()
    def _clear_round_statistics(self,state,step):
        """Discard what a refinement round would consume (gsplat grad2d/count/radii, footprint, AbsGS)."""
        for key in ('grad2d','count','radii','footprint','grad2d_abs'):
            if isinstance(state.get(key),torch.Tensor):state[key].zero_()

    def step_post_backward(self,params,optimizers,state,step,info,packed=False,scene=None):
        if self.refine_pause and 0<step<self.refine_stop_iter and step%self.reset_every==self.refine_pause:
            self._clear_round_statistics(state,step)
        super().step_post_backward(params,optimizers,state,step,info,packed=packed,scene=scene)
        if step in self.recovery_prune_steps:
            self._recovery_prune(params,optimizers,state,step,scene=scene)

    def step_pre_backward(self, params, optimizers, state, step, info):
        # eval3d means2d is a projection used for culling, not a loss input.
        if self.gradient=='means2d':
            super().step_pre_backward(params, optimizers, state, step, info)

    @torch.no_grad()
    def capture_gradient(self, params, frame, info):
        if self.gradient=='means2d':
            means2d=info[self.key_for_gradient]
            if means2d.grad is None or ((self.absgs_grad2d or self.collect_absgrad) and getattr(means2d,'absgrad',None) is None):
                raise RuntimeError('Classic means2d gradient missing: call step_pre_backward and render with absgrad for AbsGS')
        if params['means'].grad is None:
            raise RuntimeError('3DGUT world position gradient missing')
        if self.gradient=='world':
            tangent=pixel_to_world_tangents(params['means'].detach(),frame)
            grad=(params['means'].grad[:,:,None]*tangent).sum(1)[None]  # code-v13: was einsum('ni,nij->nj')
            if not torch.isfinite(grad).all():
                raise RuntimeError('Nonfinite 3DGUT densification gradient')
            proxy=torch.zeros_like(grad,requires_grad=True)
            proxy.grad=grad
            info[self.key_for_gradient]=proxy
        if self.split_footprint:
            # |det(tangent^T tangent)| = 1/det(J)^2, so this is the geometric-mean
            # pixels per metre of the calibrated projection; invalid views give 0.
            # code-v13: = sqrt(|det J|) directly (was the Gram determinant of the tangents via einsum + linalg.det).
            sigma=params['scales'].detach().exp().amax(-1)
            if isinstance(frame, (list, tuple)):
                best_fp=torch.zeros_like(sigma)
                means_det=params['means'].detach()
                for ci, fr in enumerate(frame):
                    ppm=pixel_to_world_tangents(means_det,fr,jacobian_only=True).sqrt()
                    vis_c=(info['radii'][ci]>0).all(-1)
                    torch.maximum(best_fp, torch.where(vis_c, sigma*ppm, torch.zeros_like(ppm)), out=best_fp)
                info['split_footprint']=best_fp
            else:
                ppm=pixel_to_world_tangents(params['means'].detach(),frame,jacobian_only=True).sqrt()
                visible=(info['radii'][0]>0).all(-1)
                info['split_footprint']=torch.where(visible,sigma*ppm,torch.zeros_like(ppm))

    @torch.no_grad()
    def _update_state(self,params,state,info,packed=False):
        if self.async_update and not packed:
            for key in ('width','height','n_cameras','radii',self.key_for_gradient):
                assert key in info, f'{key} is required but missing.'
            n_gaussian=len(params['means'])
            device=info['radii'].device
            if state.get('grad2d') is None:
                state['grad2d']=torch.zeros(n_gaussian,device=device)
            if state.get('count') is None:
                state['count']=torch.zeros(n_gaussian,device=device)
            if self.refine_scale2d_stop_iter>0 and state.get('radii') is None:
                state['radii']=torch.zeros(n_gaussian,device=device)
            sx=info['width']/2.0*info['n_cameras']
            sy=info['height']/2.0*info['n_cameras']
            if info['radii'].shape[0]==1:
                sel=(info['radii'][0]>0.0).all(dim=-1)
                vf=sel.to(torch.float32)
                zero=vf.new_zeros(())
                g_src=info[self.key_for_gradient].absgrad[0] if self.absgrad else info[self.key_for_gradient].grad[0]
                state['grad2d'].add_(torch.where(sel,torch.hypot(g_src[:,0]*sx,g_src[:,1]*sy),zero))
                state['count'].add_(vf)
                if self.refine_scale2d_stop_iter>0:
                    rad=info['radii'][0].amax(dim=-1).float()/float(max(info['width'],info['height']))
                    torch.maximum(state['radii'],torch.where(sel,rad,zero),out=state['radii'])
                if self.absgs_grad2d or self.collect_absgrad:
                    if state.get('grad2d_abs') is None:
                        state['grad2d_abs']=torch.zeros(n_gaussian,device=device)
                    ag=info[self.key_for_gradient].absgrad[0]
                    state['grad2d_abs'].add_(torch.where(sel,torch.hypot(ag[:,0]*sx,ag[:,1]*sy),zero))
            else:
                sel=(info['radii']>0.0).all(dim=-1)  # [C, N]
                vf=sel.to(torch.float32)
                g_src=info[self.key_for_gradient].absgrad if self.absgrad else info[self.key_for_gradient].grad  # [C, N, 2]
                state['grad2d'].add_((torch.hypot(g_src[...,0]*sx,g_src[...,1]*sy)*vf).sum(dim=0))
                state['count'].add_(vf.sum(dim=0))
                if self.refine_scale2d_stop_iter>0:
                    rad=(info['radii'].amax(dim=-1).float()/float(max(info['width'],info['height'])))*vf
                    torch.maximum(state['radii'],rad.amax(dim=0),out=state['radii'])
                if self.absgs_grad2d or self.collect_absgrad:
                    if state.get('grad2d_abs') is None:
                        state['grad2d_abs']=torch.zeros(n_gaussian,device=device)
                    ag=info[self.key_for_gradient].absgrad  # [C, N, 2]
                    state['grad2d_abs'].add_((torch.hypot(ag[...,0]*sx,ag[...,1]*sy)*vf).sum(dim=0))
        else:
            super()._update_state(params,state,info,packed)
            if self.absgs_grad2d or self.collect_absgrad:
                # Same normalization and visibility as DefaultStrategy's grad2d, from the homodirectional gradient.
                if packed:raise ValueError('AbsGS accumulation supports packed=False only')
                grads=info[self.key_for_gradient].absgrad.clone()
                grads[...,0]*=info['width']/2.*info['n_cameras'];grads[...,1]*=info['height']/2.*info['n_cameras']
                sel=(info['radii']>0).all(-1)
                if state.get('grad2d_abs') is None:
                    state['grad2d_abs']=torch.zeros(len(params['means']),device=grads.device)
                state['grad2d_abs'].index_add_(0,torch.where(sel)[1],grads[sel].norm(dim=-1))
        if self.split_footprint:
            if 'split_footprint' not in info:
                raise RuntimeError('split_footprint requires capture_gradient before step_post_backward')
            if state.get('footprint') is None:
                state['footprint']=torch.zeros(len(params['means']),device=params['means'].device)
            torch.maximum(state['footprint'],info['split_footprint'],out=state['footprint'])

    @torch.no_grad()
    def _small_mask(self,params,state):
        """Gaussians that are cloned (not split) when chosen for growth."""
        if self.split_footprint and self.split_size_rule=='footprint':
            return state['footprint']<=self.split_footprint
        return params['scales'].exp().amax(-1)<=self.grow_scale3d*state['scene_scale']

    @torch.no_grad()
    def _growth_gradient(self,state,small):
        """Mean view-space gradient compared with grow_grad2d. With AbsGS, large (split) Gaussians use their
        homodirectional gradient rescaled by grow_grad2d/absgs_grad2d, so one threshold and one priority serve
        both rules: clone iff grad > grow_grad2d, split iff absgrad > absgs_grad2d."""
        grads=state['grad2d']/state['count'].clamp_min(1)
        if not self.absgs_grad2d:return grads
        if state.get('grad2d_abs') is None:raise RuntimeError('AbsGS needs capture_gradient before step_post_backward')
        absolute=state['grad2d_abs']/state['count'].clamp_min(1)
        return torch.where(small,grads,absolute*(self.grow_grad2d/self.absgs_grad2d))

    @torch.no_grad()
    def _reset_footprint(self,state):
        if self.split_footprint and state.get('footprint') is not None:
            state['footprint'].zero_()
        if (self.absgs_grad2d or self.collect_absgrad) and state.get('grad2d_abs') is not None:
            state['grad2d_abs'].zero_()  # cleared with grad2d/count after every refinement

    @torch.no_grad()
    def _grow_gs(self,params,optimizers,state,step,scene=None):
        small=self._small_mask(params,state)
        grads=self._growth_gradient(state,small)
        eligible=grads>self.grow_grad2d
        if step<self.refine_scale2d_stop_iter:
            eligible |= state['radii']>self.grow_scale2d
        ids=eligible.nonzero(as_tuple=True)[0]
        budget=self._budget(state,step,len(grads))
        if len(ids)>budget:
            ids=ids[torch.topk(grads[ids],budget).indices]
        chosen=torch.zeros_like(eligible);chosen[ids]=True
        dup=chosen & small; spl=chosen & ~small
        ndup=int(dup.sum());nsplit=int(spl.sum())
        if ndup:
            duplicate(params=params,optimizers=optimizers,state=state,mask=dup,scene=scene)
        if nsplit:
            spl=torch.cat((spl,torch.zeros(ndup,device=spl.device,dtype=torch.bool)))
            self._split(params,optimizers,state,spl,scene=scene)
        self._reset_footprint(state)
        return ndup,nsplit
