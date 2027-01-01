"""Opt-in, audited 3DGUT refinement experiments; legacy policy stays unchanged."""
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from gsplat.strategy.ops import duplicate, split, remove
from gut_densification import GutDefaultStrategy


@torch.no_grad()
def prune_inactive_gaussians(params, optimizers, state):
    """Remove points below the native renderer's per-ray alpha cutoff.

    The 3DGUT response exp(-squared_distance/2) is at most one. Leave a
    float32 guard below 1/255 and retain one point for empty-scene API safety.
    This does not apply to renderers with a smaller alpha cutoff.
    """
    alpha = params['opacities'].sigmoid()
    mask = alpha < (1 / 255 - 1e-7)
    if mask.all():
        mask[alpha.argmax()] = False
    count = int(mask.sum())
    if count:
        remove(params=params, optimizers=optimizers, state=state, mask=mask)
    return count


@torch.no_grad()
def opacity_summary(params):
    a=params['opacities'].sigmoid()
    q=torch.quantile(a,torch.tensor([.01,.1,.5,.9,.99],device=a.device))
    return dict(n=len(a),mean=float(a.mean()),quantiles=q.tolist(),
                below={str(t):int((a<t).sum()) for t in [.005,.01,.05,.1,.5]})


def gaussian_blur(image, sigma):
    """Separable Gaussian blur of an [H,W,C] image, reflect-padded, truncated at 3 sigma."""
    radius=max(1,int(3*sigma+.5))
    x=torch.arange(-radius,radius+1,device=image.device,dtype=image.dtype)
    k=torch.exp(-.5*(x/sigma)**2);k=k/k.sum()
    c=image.shape[-1];img=image.permute(2,0,1)[None]
    img=F.conv2d(F.pad(img,(radius,radius,0,0),mode='reflect'),k.view(1,1,1,-1).repeat(c,1,1,1),groups=c)
    img=F.conv2d(F.pad(img,(0,0,radius,radius),mode='reflect'),k.view(1,1,-1,1).repeat(c,1,1,1),groups=c)
    return img[0].permute(1,2,0)


def detail_deficit(pred, target, sigma):
    """Per-pixel difference of local high-pass RMS in the target and the render."""
    def energy(image):
        detail = image - gaussian_blur(image, sigma)
        return gaussian_blur(detail.square().mean(-1, keepdim=True), sigma / 2)[..., 0].clamp_min(0).sqrt()

    return energy(target) - energy(pred)


def accumulate_error_pair(state, score, view_index=None):
    """Retain the two strongest per-image observations in the current window."""
    for key in ('error_s1', 'error_s2'):
        if state.get(key) is None:
            state[key] = torch.zeros_like(score)
    first, second = state['error_s1'], state['error_s2']
    next_second = torch.maximum(second, torch.minimum(first, score))
    if view_index is not None:
        if 'staged_top_view' not in state:
            state['staged_top_view'] = torch.full_like(score, -1, dtype=torch.int32)
        top_view = state['staged_top_view']
        # Only the maximum's identity is needed. A larger score from another
        # view always moves that old maximum to second place.
        next_second = torch.where(top_view != view_index, next_second, second)
        top_view.masked_fill_(score > first, view_index)
    second.copy_(next_second)
    torch.maximum(first, score, out=first)


def near_scale(z, near):
    """Pixel-GS depth scaling of a view's growth score: (z / near)^2 clipped to [0, 1], z = camera depth (m)."""
    return (z/near).clamp(0,1).square()


def coverage_mean(num, den, min_coverage=1.):
    """Pixel-GS averaging over the views of a refinement window: sum_k c_k s_k / sum_k c_k (num / den), c_k = pixels
    the Gaussian covers in view k (summed blend weight); 0 where it covered less than min_coverage pixels in total."""
    return torch.where(den>=min_coverage,num/den.clamp_min(min_coverage),torch.zeros_like(num))


class AuditedGutStrategy(GutDefaultStrategy):
    """error_select='topk' (legacy): each refinement grows the error_densify Gaussians with the largest
    worst-view error score above error_min; error_floor is a fixed per-pixel threshold.
    code-v16 (user 2026-11-30: combine Revising Densification and Pixel-GS), topk only:
      error_aggregate='coverage'  the window score is the coverage-weighted mean of the per-view scores
                                  (coverage_mean) instead of the worst view: the error-driven score, threshold and
                                  growth budget of Revising Densification with Pixel-GS's averaging, so a view that
                                  sees the Gaussian over many pixels counts more and one odd view (glare, a
                                  reflection, exposure flicker) cannot trigger growth by itself.
      error_near (m)              each view's score is scaled by near_scale(camera depth): Pixel-GS's suppression
                                  of growth right in front of a camera, with the distance given in metres (its
                                  0.37 x scene radius would cover a whole corridor).

    error_select='fixable': grow every Gaussian whose error looks fixable by more resolution, so the
    number grown per refinement comes from the data and falls to zero once only unfixable error is left.
    error_densify is then only a safety limit per refinement; error_floor, error_min and error_score are
    unused. The per-pixel error is the detail deficit: local RMS of the photo's high-pass (sigma =
    error_highpass px, energy window sigma/2) minus the render's, so sub-pixel misalignment (energy moved,
    not missing), exposure drift (removed by the high-pass) and spurious render detail do not count. Each
    view keeps only robust outliers: deficit above median + NOISE_K x 1.4826 MAD over the image (mostly
    converged pixels). A Gaussian is grown when all hold:
      significant  in at least two views of the window its line score mass/sqrt(coverage) (~ deficit-edge
                   width x excess, independent of Gaussian size) exceeds max(mean robust sigma, VISIBLE),
                   i.e. at least a 1 px-wide edge that is both 1 sigma and two 8-bit grey levels (a
                   just-noticeable step) above the floor. Statistical significance alone is not enough: flat
                   pixels make the MAD tiny (~0.0015), and sub-grey-level deficits are invisible.
                   Single-view error (noise, transients, exposure flicker, reflections) does not qualify.
      resolvable   its largest standard deviation projects to more than NYQUIST_PX in its best view of
                   the window (split_footprint state); a pixel-sized Gaussian cannot gain resolution.
      observed     at least OBSERVE_WINDOWS refinements passed since its lineage was last grown (children
                   inherit the age through gsplat's state copy), so children are judged once converged.
      not blocked  a lineage whose score did not drop below the score it was last grown at is blocked at
                   the resolution limit (footprint <= split_footprint: growing would clone, not add
                   resolution), or once error_strikes consecutive growths of it brought no progress (counter
                   inherited by children). A thin edge (e.g. 2-3 px grout) only becomes representable after
                   several splits of a typical ~10 px chosen Gaussian (10 -> 6.25 -> 3.9 -> 2.4 px: the first
                   growth plus error_strikes=2 without progress), and the earlier splits do not lower its
                   size-independent score. v1 blocked after one window without progress (80% of candidates
                   blocked, the near grout line vanished); without the strike limit the per-round count kept
                   rising (66k -> 93k by step 3000 in the smoke test) instead of falling.
      stalled      its score did not fall since the previous window in which it was scored: error that
                   plain optimization is still removing (e.g. the whole scene early in training) waits.
    """
    NOISE_K=3.
    NYQUIST_PX=1.
    VISIBLE=2/255
    OBSERVE_WINDOWS=3

    def __init__(self, *, reset_stop=None, detail_radius=0., detail_residual=.04,
                 error_densify=0, error_floor=.05, error_min=10., error_highpass=0., error_score='mass',
                 error_select='topk', error_strikes=2, error_noise_k=3., error_aggregate='max', error_near=0.,
                 random_split=0, random_split_seed=0, random_split_every=0, random_split_weight='uniform-large',
                 random_split_reset=False, audit_path=None, grad_densify=0, **kwargs):
        super().__init__(**kwargs)
        if error_densify<0 or not 0<=error_floor<1 or not error_min>0 or not error_highpass>=0 or error_score not in ('mass','line'):
            raise ValueError('Invalid error densification settings')
        if error_select not in ('topk','fixable'):raise ValueError('error_select must be topk or fixable')
        if error_select=='fixable' and not (error_densify and self.split_footprint and error_highpass):
            raise ValueError('fixable error selection needs error_densify>0 (safety limit), split_footprint>0 and error_highpass>0')
        if error_strikes<0:raise ValueError('error_strikes must be nonnegative')
        if error_aggregate not in ('max','coverage') or not error_near>=0:
            raise ValueError("error_aggregate must be 'max' or 'coverage' and error_near >= 0")
        if (error_aggregate!='max' or error_near) and (error_select!='topk' or not error_densify):
            raise ValueError('error_aggregate / error_near need error_densify with error_select=topk')
        self.error_aggregate=error_aggregate;self.error_near=float(error_near)
        # trainer-v27: extra growth slots per refinement for the screen-gradient candidates the error rule did not pick
        # (AbsGS homodirectional gradient with --absgs-grad2d). Why: with the fixable error score nearly all growth goes to
        # high-contrast edges (r11a: 949k of 982k grown), low-contrast texture (floor tiles, marble veins) never qualifies.
        if grad_densify<0:raise ValueError('grad_densify must be >= 0')
        self.grad_densify=int(grad_densify)
        self.error_select=error_select;self.error_strikes=int(error_strikes)
        if not error_noise_k>0:raise ValueError('error_noise_k must be positive')
        self.NOISE_K=float(error_noise_k)  # per-view outlier threshold in robust sigmas (class default 3)
        self.noise_sum=0.;self.noise_n=0
        if random_split<0:raise ValueError('random_split must be nonnegative')
        # Random Splitting (Blur Trap, arXiv 2607.17965): split N random large Gaussians each
        # refinement regardless of gradient, so occluded/transmittance-attenuated primitives
        # that never pass the gate still get refined. Own generator: legacy RNG stream unchanged.
        # Official ExploreGS 'split_only': every training step (random_split_every=1) between
        # refine_start and refine_stop, scale-weighted multinomial over all Gaussians, and
        # densification_postfix clears gradient statistics (random_split_reset=True).
        if random_split_every<0 or random_split_weight not in ('uniform-large','scale'):
            raise ValueError('Invalid random split schedule')
        self.random_split=int(random_split)
        self.random_split_every=int(random_split_every)
        self.random_split_weight=random_split_weight
        self.random_split_reset=bool(random_split_reset)
        self.random_generator=torch.Generator().manual_seed(int(random_split_seed)) if random_split else None
        self.error_highpass=float(error_highpass)
        self.error_score=error_score
        self.reset_stop=reset_stop
        self.error_densify=int(error_densify)
        self.error_floor=float(error_floor)
        self.error_min=float(error_min)
        self.detail_radius=detail_radius
        self.detail_residual=detail_residual
        self.audit_path=Path(audit_path) if audit_path else None
        self.events=[]

    @torch.no_grad()
    def capture_residual(self, params, frame, info, pred, target):
        if not self.detail_radius:
            return
        if frame['camera']['model']!='pinhole':
            raise ValueError('Residual-guided refinement currently requires pinhole cameras')
        # Pool error over a local 9x9 neighborhood; sample only visible projected centers.
        residual=F.avg_pool2d((pred.detach().clamp(0,1)-target).abs().mean(-1)[None,None],9,1,4)
        view=frame['view'][0];p=params['means'].detach()@view[:3,:3].T+view[:3,3]
        uv=p@frame['K'][0].T;uv=uv[:,:2]/p[:,2:].clamp_min(.1)
        h,w=pred.shape[:2]
        grid=torch.stack((2*(uv[:,0]+.5)/w-1,2*(uv[:,1]+.5)/h-1),-1)[None,None]
        error=F.grid_sample(residual,grid,align_corners=False)[0,0,0]
        radius=info['radii'][0].amax(-1).float()
        visible=(info['radii'][0]>0).all(-1)&(p[:,2]>.1)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
        info['detail_error']=torch.where(visible,error,torch.zeros_like(error))
        info['detail_radius']=torch.where(visible,radius,torch.zeros_like(radius))
        info['detail_visible']=visible.float()

    def capture_error(self, params, frame, info, pred, target, render_features):
        """Blend-weighted photometric error per Gaussian for one view.

        Renders a constant 3-channel feature with detached geometry; the gradient of
        sum_p E(p)*F0(p) + F1(p) w.r.t. the features is sum_p w_i(p)E(p) and
        sum_p w_i(p), the exact eval3d blending weights. E = max(0, mean|RGB
        residual| - error_floor), so sensor noise and small exposure drift do not
        accumulate over large footprints. Unsigned: opposite residuals across a
        seam add instead of cancelling, unlike the position gradient.
        """
        if not self.error_densify:
            return
        if self.error_select!='fixable':  # code-v13: the fixable score never used the residual (one blur saved)
            residual=pred.detach()-target
            if self.error_highpass:
                residual=residual-gaussian_blur(residual,self.error_highpass)
        if self.error_select=='fixable':
            # Detail deficit: local high-frequency energy the photo has and the render lacks. Sub-pixel pose
            # misalignment moves energy without removing it, exposure/colour drift is removed by the high-pass,
            # and spurious render detail (negative deficit) is not fixed by splitting, so none of these count.
            deficit=detail_deficit(pred.detach(),target,self.error_highpass)
            # Robust per-view floor: most pixels are converged, so median/MAD describe noise; keep 3-sigma outliers.
            centre=deficit.median();info['error_sigma']=1.4826*(deficit-centre).abs().median()
            error=(deficit-centre-self.NOISE_K*info['error_sigma']).clamp_min(0)
        else:
            error=(residual.abs().mean(-1)-self.error_floor).clamp_min(0)
        features=torch.zeros(len(params['means']),3,device=error.device)
        features[:,:2]=1
        features.requires_grad_(True)
        with torch.enable_grad():
            image=render_features({k:v.detach() for k,v in params.items()},frame,features)
            (image[0,...,0]*error+image[0,...,1]).sum().backward()
        info['error_mass']=features.grad[:,0].detach()
        info['error_weight']=features.grad[:,1].detach()
        # 'line': mass/sqrt(coverage). A thin edge of contrast E and width w crossing
        # a footprint of area A gives mass ~ sqrt(A)*w*E, so the score ~ w*E is
        # independent of Gaussian size; split children keep competing with parents.
        if self.error_select=='fixable':  # line score; a view counts only with >= 1 px of blend weight
            w=info['error_weight']
            info['error_score']=torch.where(w>=1,info['error_mass']/w.clamp_min(1).sqrt(),torch.zeros_like(w))
            return
        info['error_score']=(info['error_mass'] if self.error_score=='mass'
                             else info['error_mass']/info['error_weight'].clamp_min(1).sqrt())
        if self.error_near:
            view=frame['view'][0]
            info['error_score']=info['error_score']*near_scale(params['means'].detach()@view[2,:3]+view[2,3],self.error_near)

    @torch.no_grad()
    def _update_state(self,params,state,info,packed=False):
        super()._update_state(params,state,info,packed)
        if self.error_densify and self.error_select=='fixable':
            if 'error_score' not in info or 'error_sigma' not in info:
                raise RuntimeError('error_densify requires capture_error before step_post_backward')
            n,device=len(params['means']),params['means'].device
            for key in ('error_lineage','error_prev'):
                if state.get(key) is None:state[key]=torch.full((n,),float('inf'),device=device)
            if state.get('error_age') is None:state['error_age']=torch.full((n,),float(self.OBSERVE_WINDOWS),device=device)
            if state.get('error_strikes') is None:state['error_strikes']=torch.zeros(n,device=device)
            accumulate_error_pair(state,info['error_score'])
            self.noise_sum=self.noise_sum+info['error_sigma'];self.noise_n+=1
        elif self.error_densify:
            if 'error_score' not in info:
                raise RuntimeError('error_densify requires capture_error before step_post_backward')
            for key in ('error_max','error_weight_at_max'):
                if state.get(key) is None:state[key]=torch.zeros(len(params['means']),device=params['means'].device)
            better=info['error_score']>state['error_max']
            state['error_max'].copy_(torch.where(better,info['error_score'],state['error_max']))
            state['error_weight_at_max'].copy_(torch.where(better,info['error_weight'],state['error_weight_at_max']))
            if self.error_aggregate=='coverage':
                for key in ('error_num','error_den'):
                    if state.get(key) is None:state[key]=torch.zeros(len(params['means']),device=params['means'].device)
                state['error_num'].add_(info['error_weight']*info['error_score']);state['error_den'].add_(info['error_weight'])
        if self.detail_radius:
            for key,source in [('detail_sum','detail_error'),('detail_count','detail_visible'),('detail_maxradius','detail_radius')]:
                if key not in state:state[key]=torch.zeros(len(params['means']),device=params['means'].device)
                if key=='detail_maxradius':state[key].copy_(torch.maximum(state[key],info[source]))
                else:state[key].add_(info[source])

    @torch.no_grad()
    def _grow_gs(self,params,optimizers,state,step,scene=None):
        n=len(params['means']);small=self._small_mask(params,state)
        grads=self._growth_gradient(state,small)  # AbsGS: split candidates use the rescaled homodirectional gradient
        eligible=grads>self.grow_grad2d
        absgs_event=dict(absgs_clone_candidates=int((eligible&small).sum()),absgs_split_candidates=int((eligible&~small).sum()),
                         plain_split_candidates=int((~small&(state['grad2d']/state['count'].clamp_min(1)>self.grow_grad2d)).sum())) if self.absgs_grad2d else {}
        detail=torch.zeros_like(eligible)
        if self.detail_radius:
            error=state['detail_sum']/state['detail_count'].clamp_min(1)
            detail=(state['detail_count']>=3)&(state['detail_maxradius']>=self.detail_radius)&(error>=self.detail_residual)&(grads>self.grow_grad2d*.25)
            eligible|=detail
        error_chosen=torch.zeros_like(eligible);fixable_event={}
        if self.error_densify and self.error_select=='fixable':
            mass=state['error_s2']
            sigma=float(self.noise_sum/max(self.noise_n,1))
            significant=mass>max(sigma,self.VISIBLE)
            resolvable=state['footprint']>self.NYQUIST_PX
            observed=state['error_age']>=self.OBSERVE_WINDOWS
            no_progress=mass>=state['error_lineage']
            blocked=no_progress&((state['footprint']<=self.split_footprint)|(state['error_strikes']>=self.error_strikes))
            stalled=mass>=state['error_prev']
            candidate=significant&resolvable&observed
            above=(candidate&~blocked&stalled).nonzero(as_tuple=True)[0]
            fixable_event=dict(noise_sigma=sigma,significant=int(significant.sum()),
                               blocked_resolution=int((significant&~resolvable).sum()),
                               observing=int((significant&resolvable&~observed).sum()),
                               blocked_no_progress=int((candidate&blocked).sum()),
                               no_progress_still_splitting=int((candidate&~blocked&no_progress).sum()),
                               blocked_still_improving=int((candidate&~blocked&~stalled).sum()),
                               fixable=len(above),safety_limited=len(above)>self.error_densify)
            if len(above)>self.error_densify:above=above[torch.topk(mass[above],self.error_densify).indices]
            error_chosen[above]=True
            eligible|=error_chosen
        elif self.error_densify:
            # Top-K Gaussians by worst-view error score (mass or line-normalized), above error_min.
            mass=coverage_mean(state['error_num'],state['error_den']) if self.error_aggregate=='coverage' else state['error_max']
            above=(mass>=self.error_min).nonzero(as_tuple=True)[0]
            if len(above)>self.error_densify:above=above[torch.topk(mass[above],self.error_densify).indices]
            error_chosen[above]=True
            eligible|=error_chosen
        if step<self.refine_scale2d_stop_iter:eligible|=state['radii']>self.grow_scale2d
        budget=self._budget(state,step,n)
        random_chosen=torch.zeros_like(eligible)
        if self.random_split and not self.random_split_every:
            # Large = would be split under the legacy scene-scale rule. Reserved budget comes first.
            large=(params['scales'].exp().amax(-1)>self.grow_scale3d*state['scene_scale']).nonzero(as_tuple=True)[0].cpu()
            k=min(self.random_split,budget,len(large))
            if k:random_chosen[large[torch.randperm(len(large),generator=self.random_generator)[:k]].to(eligible.device)]=True
            eligible&=~random_chosen;budget-=int(random_chosen.sum())
        ids=eligible.nonzero(as_tuple=True)[0];candidates=len(ids)
        if len(ids)>budget:
            # Error-selected first (by mass), then the remaining budget by screen gradient.
            priority=grads[ids]+torch.where(error_chosen[ids],mass[ids]+grads.max()+1,torch.zeros_like(grads[ids])) if self.error_densify else grads[ids]
            ids=ids[torch.topk(priority,budget).indices]
        chosen=torch.zeros_like(eligible);chosen[ids]=True
        grad_extra=0
        if self.grad_densify:
            room=max(0,self._cap(state,step,n)-n-len(ids))
            k=min(self.grad_densify,room)
            extra_ids=((grads>self.grow_grad2d)&~chosen).nonzero(as_tuple=True)[0]
            if len(extra_ids)>k:extra_ids=extra_ids[torch.topk(grads[extra_ids],k).indices] if k else extra_ids[:0]
            chosen[extra_ids]=True;grad_extra=len(extra_ids)
        dup=chosen&small&~detail;spl=chosen&(~small|detail)|random_chosen;chosen|=random_chosen
        nd,ns=int(dup.sum()),int(spl.sum())
        event=dict(event='grow',step=step,before=n,candidates=candidates,budget=budget,cap_hit=candidates>budget,duplicates=nd,splits=ns,grad_extra=grad_extra,detail_splits=int((chosen&detail).sum()),random_splits=int(random_chosen.sum()),**absgs_event)
        if self.error_densify:
            actual=chosen&error_chosen
            grad_eligible=grads>self.grow_grad2d
            m=mass[actual]
            event.update(error_selected=int(error_chosen.sum()),error_preselected=int(error_chosen.sum()),
                         error_executed=len(m),error_only=int((actual&~grad_eligible).sum()),
                         error_and_grad=int((actual&grad_eligible).sum()),grad_only=int((chosen&~error_chosen&grad_eligible).sum()),
                         error_candidates=fixable_event.get('fixable',int((mass>=self.error_min).sum())),
                         error_mass_q=torch.quantile(mass[mass>0],torch.tensor([.5,.9,.99,.999],device=m.device)).tolist() if bool((mass>0).any()) else None,
                         chosen_error_mass=torch.quantile(m,torch.tensor([.1,.5,.9],device=m.device)).tolist() if len(m) else None,
                         **fixable_event)
            if self.error_select=='fixable':
                # Remember this window's score where the Gaussian was scored in >= 2 views; grown ones record
                # the score they were grown at and restart observation (children inherit both rows).
                grown=chosen&error_chosen
                state['error_prev'].copy_(torch.where(mass>0,mass,state['error_prev']))
                state['error_strikes'][grown]=torch.where(mass[grown]>=state['error_lineage'][grown],state['error_strikes'][grown]+1,torch.zeros_like(mass[grown]))
                state['error_lineage'][grown]=mass[grown];state['error_prev'][grown]=float('inf')
                state['error_age'].add_(1);state['error_age'][grown]=0
        if self.split_footprint:
            fp=state['footprint'][chosen]
            event.update(footprint_split=int((chosen&~small).sum()),
                         chosen_footprint_px=torch.quantile(fp,torch.tensor([.1,.5,.9],device=fp.device)).tolist() if len(fp) else None)
        self.events.append(event)
        if nd:duplicate(params=params,optimizers=optimizers,state=state,mask=dup,scene=scene)
        if ns:
            spl=torch.cat((spl,torch.zeros(nd,device=spl.device,dtype=torch.bool)))
            self._split(params,optimizers,state,spl,scene=scene)
        self._reset_footprint(state)
        if self.error_densify and self.error_select=='fixable':
            state['error_s1'].zero_();state['error_s2'].zero_();self.noise_sum=0.;self.noise_n=0
        elif self.error_densify:
            state['error_max'].zero_();state['error_weight_at_max'].zero_()
            if self.error_aggregate=='coverage':state['error_num'].zero_();state['error_den'].zero_()
        return nd,ns

    @torch.no_grad()
    def _recovery_prune(self,params,optimizers,state,step,scene=None):
        before=opacity_summary(params) if self.audit_path else None
        n=len(params['means']);alpha=params['opacities'].detach().sigmoid()
        k=int(self.recovery_prune_frac*n)
        cutoff=float(alpha.kthvalue(k).values) if k else None
        removed=super()._recovery_prune(params,optimizers,state,step,scene=scene)
        self.events.append(dict(event='recovery_prune',step=step,before=n,removed=removed,alpha_cutoff=cutoff,
                                alpha_before=before,alpha_after=opacity_summary(params) if self.audit_path else None))
        return removed

    @torch.no_grad()
    def _prune_gs(self,params,optimizers,state,step,scene=None):
        before=opacity_summary(params) if self.audit_path else None
        n=super()._prune_gs(params,optimizers,state,step,scene=scene)
        self.events.append(dict(event='prune',step=step,removed=n,before=before,after=opacity_summary(params) if self.audit_path else None))
        if self.detail_radius:
            for key in ['detail_sum','detail_count','detail_maxradius']:state[key].zero_()
        return n

    @torch.no_grad()
    def _random_split_step(self,params,optimizers,state,step,scene=None):
        n=len(params['means']);k=min(self.random_split,max(0,self.cap_max-n))
        if not k:return 0
        if self.random_split_weight=='scale':
            w=params['scales'].exp().mean(-1).clamp_min(1e-8)
            ids=torch.multinomial(w,k,replacement=False)
        else:
            large=(params['scales'].exp().amax(-1)>self.grow_scale3d*state['scene_scale']).nonzero(as_tuple=True)[0]
            if not len(large):return 0
            ids=large[torch.randperm(len(large),device=large.device)[:k]]
        mask=torch.zeros(n,dtype=torch.bool,device=params['means'].device);mask[ids]=True
        split(params=params,optimizers=optimizers,state=state,mask=mask,revised_opacity=self.revised_opacity,scene=scene)
        if self.random_split_reset:
            for key in ('grad2d','count'):
                if state.get(key) is not None:state[key].zero_()
        return len(ids)

    @torch.no_grad()
    def _clear_round_statistics(self,state,step):
        """Also the error-densification window (fixable s1/s2 and noise, top-k max) and detail residuals; the
        fixable lineage (error_age/strikes/lineage/prev) is per-Gaussian history and is kept."""
        super()._clear_round_statistics(state,step)
        for key in ('error_s1','error_s2','error_max','error_weight_at_max','error_num','error_den','detail_sum','detail_count','detail_maxradius'):
            if isinstance(state.get(key),torch.Tensor):state[key].zero_()
        self.noise_sum=0.;self.noise_n=0
        self.events.append(dict(event='pause_end',step=step,n=len(state['grad2d']) if isinstance(state.get('grad2d'),torch.Tensor) else None))

    @torch.no_grad()
    def step_post_backward(self,params,optimizers,state,step,info,packed=False,scene=None):
        self._step_post_backward(params,optimizers,state,step,info,packed,scene)
        if (self.random_split and self.random_split_every and self.refine_start_iter<step<self.refine_stop_iter
                and step%self.random_split_every==0):
            k=self._random_split_step(params,optimizers,state,step,scene)
            if self.audit_path and step%100==0:self.events.append(dict(event='random_split',step=step,splits=k,n=len(params['means'])))

    def _step_post_backward(self,params,optimizers,state,step,info,packed=False,scene=None):
        reset=step>0 and step<self.refine_stop_iter and step%self.reset_every==0 and (self.reset_stop is None or step<self.reset_stop)
        if reset and self.audit_path:self.events.append(dict(event='before_reset',step=step,alpha=opacity_summary(params)))
        interval=self.reset_every
        # Upstream uses reset_every for both reset and pause. Default pause is zero;
        # forbid unsupported combinations instead of silently changing semantics.
        if self.reset_stop is not None and step>=self.reset_stop:
            if self.pause_refine_after_reset:raise ValueError('reset_stop requires pause_refine_after_reset=0 (and refine_pause=0)')
            self.reset_every=max(self.refine_stop_iter+1,step+1)
        try:super().step_post_backward(params,optimizers,state,step,info,packed=packed,scene=scene)
        finally:self.reset_every=interval
        if reset and self.audit_path:self.events.append(dict(event='after_reset',step=step,alpha=opacity_summary(params)))
        if self.audit_path and (step%1000==0 or step==self.refine_stop_iter):self.events.append(dict(event='snapshot',step=step,alpha=opacity_summary(params)))
        if self.audit_path and self.events:
            with self.audit_path.open('a') as f:
                for event in self.events:f.write(json.dumps(event)+'\n')
        self.events.clear()
