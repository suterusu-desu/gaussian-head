"""GaussianAvatars (CVPR 2024) binding-inherited adaptive densification for gsplat 1.5.3 (absgrad)."""
import torch
from ..volumetric.base_rig import PART_HAIR, PART_CORNEA

class BindingDensifier:
    """
    Clean triangle-binding-inherited split/clone/prune strategy:
    - Uses gsplat absgrad (grow_grad2d = 0.0008)
    - Samples split jitter in triangle-local coordinates using local scales (NOT world scales!)
    - Enforces binding_counter[f] >= 1 on every face so no mesh triangle ever develops a hole
    - Preserves static volumetric hair & outer cornea topology cleanly
    """

    def __init__(self, model, grow_grad2d=0.0008, grow_scale_local=0.55, prune_opa=0.005,
                 prune_scale_local=2.8, max_splats=580_000):
        self.model = model
        self.grow_grad2d = grow_grad2d
        self.grow_scale_local = grow_scale_local
        self.prune_opa = prune_opa
        self.prune_scale_local = prune_scale_local
        self.max_splats = max_splats
        self.reset_accum()

    def reset_accum(self):
        n = len(self.model.binding)
        dev = self.model.binding.device
        self.grad2d_sum = torch.zeros(n, dtype=torch.float32, device=dev)
        self.grad2d_cnt = torch.zeros(n, dtype=torch.float32, device=dev)

    @torch.no_grad()
    def accumulate(self, meta: dict, res: int, grad_scale: float = 4.0):
        """Call after loss.backward() when means2d has absgrad. grad_scale undoes 4-view loss averaging."""
        m2d = meta.get('means2d', None)
        if m2d is None:
            return
        g = getattr(m2d, 'absgrad', None)
        if g is None:
            g = m2d.grad
        if g is None:
            return
        g_norm = g[0].norm(dim=-1) * (res * 0.5 * grad_scale)
        radii = meta['radii'][0]
        vis = (radii.max(dim=-1).values > 0) if radii.ndim == 2 else (radii > 0)
        if len(g_norm) != len(self.grad2d_sum):
            self.reset_accum()
        self.grad2d_sum[vis] += g_norm[vis]
        self.grad2d_cnt[vis] += 1.0

    @torch.no_grad()
    def _update_param_and_opt(self, optimizer, param_name: str, new_tensor: torch.Tensor,
                              keep_idx: torch.Tensor = None, cat_tensor: torch.Tensor = None):
        old_p = getattr(self.model, param_name)
        new_p = torch.nn.Parameter(new_tensor.detach().clone())
        setattr(self.model, param_name, new_p)
        for group in optimizer.param_groups:
            for i, p in enumerate(group['params']):
                if p is old_p:
                    group['params'][i] = new_p
                    state = optimizer.state.pop(old_p, None)
                    if state is not None:
                        new_state = {}
                        for k, v in state.items():
                            if torch.is_tensor(v) and v.ndim >= 1 and v.shape[0] == old_p.shape[0]:
                                if keep_idx is not None:
                                    v = v[keep_idx]
                                if cat_tensor is not None:
                                    zeros = torch.zeros((cat_tensor.shape[0], *v.shape[1:]), dtype=v.dtype, device=v.device)
                                    v = torch.cat([v, zeros], dim=0)
                            new_state[k] = v
                        optimizer.state[new_p] = new_state
                    return

    @torch.no_grad()
    def step(self, optimizer) -> dict:
        """Run binding-inherited clone, split, and guarded prune."""
        m = self.model
        n = len(m.binding)
        dev = m.binding.device
        avg_grad = self.grad2d_sum / self.grad2d_cnt.clamp_min(1.0)
        s_loc = m.log_s_local.exp().max(dim=-1).values

        # Only densify dynamic facial/organ parts (keep static hair wisps & cornea shell clean)
        eligible = (m.part_id != PART_HAIR) & (m.part_id != PART_CORNEA) & (self.grad2d_cnt >= 3)
        high_grad = eligible & (avg_grad > self.grow_grad2d)

        is_dup = high_grad & (s_loc <= self.grow_scale_local)
        is_split = high_grad & (s_loc > self.grow_scale_local)

        # Cap growth cleanly to budget
        budget = max(0, self.max_splats - n)
        dup_idx = torch.nonzero(is_dup, as_tuple=False).reshape(-1)
        split_idx = torch.nonzero(is_split, as_tuple=False).reshape(-1)
        if len(dup_idx) + len(split_idx) > budget:
            if budget == 0:
                dup_idx = dup_idx[:0]
                split_idx = split_idx[:0]
            else:
                # Prioritize highest gradient splats
                all_g = torch.cat([dup_idx, split_idx])
                top = all_g[avg_grad[all_g].argsort(descending=True)[:budget]]
                dup_set = is_dup[top]
                dup_idx = top[dup_set]
                split_idx = top[~dup_set]

        n_dup, n_split = len(dup_idx), len(split_idx)

        # Prepare new children (clones + local-space splits)
        if n_dup + n_split > 0:
            # Shrink split parents by 1.6 in local space and jitter both parent & child along local planar scale
            cat_mu, cat_q, cat_ls, cat_op, cat_sh0, cat_shN, cat_b, cat_p, cat_v = [], [], [], [], [], [], [], [], []
            if n_dup > 0:
                cat_mu.append(m.mu_local[dup_idx])
                cat_q.append(m.q_local[dup_idx])
                cat_ls.append(m.log_s_local[dup_idx])
                cat_op.append(m.op_logit[dup_idx])
                cat_sh0.append(m.sh0[dup_idx])
                cat_shN.append(m.shN[dup_idx])
                cat_b.append(m.binding[dup_idx])
                cat_p.append(m.part_id[dup_idx])
                cat_v.append(m.vis_ema[dup_idx])
            if n_split > 0:
                s_parent = m.log_s_local[split_idx].exp()
                jitter = torch.randn(n_split, 3, device=dev) * torch.cat([s_parent * 0.5, s_parent[:, :1] * 0.05], dim=-1)
                new_ls = m.log_s_local[split_idx] - 0.4700036  # -ln(1.6)
                m.mu_local.data[split_idx] += jitter
                m.log_s_local.data[split_idx] = new_ls
                cat_mu.append(m.mu_local[split_idx] - 2.0 * jitter)
                cat_q.append(m.q_local[split_idx])
                cat_ls.append(new_ls)
                cat_op.append(m.op_logit[split_idx])
                cat_sh0.append(m.sh0[split_idx])
                cat_shN.append(m.shN[split_idx])
                cat_b.append(m.binding[split_idx])
                cat_p.append(m.part_id[split_idx])
                cat_v.append(m.vis_ema[split_idx])

            c_mu = torch.cat(cat_mu, 0)
            c_q = torch.cat(cat_q, 0)
            c_ls = torch.cat(cat_ls, 0)
            c_op = torch.cat(cat_op, 0)
            c_sh0 = torch.cat(cat_sh0, 0)
            c_shN = torch.cat(cat_shN, 0)
            c_b = torch.cat(cat_b, 0)
            c_p = torch.cat(cat_p, 0)
            c_v = torch.cat(cat_v, 0)

            for name, ct in [('mu_local', c_mu), ('q_local', c_q), ('log_s_local', c_ls),
                             ('op_logit', c_op), ('sh0', c_sh0), ('shN', c_shN)]:
                old_p = getattr(m, name)
                self._update_param_and_opt(optimizer, name, torch.cat([old_p.data, ct], 0), cat_tensor=ct)
            m.binding = torch.cat([m.binding, c_b], 0)
            m.part_id = torch.cat([m.part_id, c_p], 0)
            m.vis_ema = torch.cat([m.vis_ema, c_v], 0)
            if hasattr(m, 'mu_init') and len(m.mu_init) == n:
                m.mu_init = torch.cat([m.mu_init, c_mu.detach()], 0)
                m.ls_init = torch.cat([m.ls_init, c_ls.detach()], 0)
                m.sh0_init = torch.cat([m.sh0_init, c_sh0.detach()], 0)

        op_now = m.op_logit.sigmoid()
        s_now = m.log_s_local.exp().max(dim=-1).values
        prune_cand = (m.part_id != PART_HAIR) & (m.part_id != PART_CORNEA) & (
            (op_now < self.prune_opa) | (s_now > self.prune_scale_local)
        )
        n_pruned = 0
        if prune_cand.any():
            num_faces = len(m.rig.F_np)
            keep_mask = ~prune_cand
            # Ensure every face that currently has >=1 splat retains at least 1 highest-opacity splat
            face_tot = torch.bincount(m.binding, minlength=num_faces)
            face_keep = torch.bincount(m.binding[keep_mask], minlength=num_faces)
            endangered = (face_tot > 0) & (face_keep == 0)
            if endangered.any():
                # Rescue highest-opacity splat per endangered face
                end_splats = torch.nonzero(endangered[m.binding], as_tuple=False).reshape(-1)
                order = op_now[end_splats].argsort(descending=True)
                seen = set()
                for idx_i in end_splats[order].tolist():
                    fi = int(m.binding[idx_i])
                    if fi not in seen:
                        seen.add(fi)
                        keep_mask[idx_i] = True
            keep_idx = torch.nonzero(keep_mask, as_tuple=False).reshape(-1)
            n_pruned = len(m.binding) - len(keep_idx)
            if n_pruned > 0:
                for name in ('mu_local', 'q_local', 'log_s_local', 'op_logit', 'sh0', 'shN'):
                    old_p = getattr(m, name)
                    self._update_param_and_opt(optimizer, name, old_p.data[keep_idx], keep_idx=keep_idx)
                m.binding = m.binding[keep_idx]
                m.part_id = m.part_id[keep_idx]
                m.vis_ema = m.vis_ema[keep_idx]
                if hasattr(m, 'mu_init') and len(m.mu_init) == len(keep_mask):
                    m.mu_init = m.mu_init[keep_idx]
                    m.ls_init = m.ls_init[keep_idx]
                    m.sh0_init = m.sh0_init[keep_idx]

        if (n_dup + n_split + n_pruned) > 0 and hasattr(m, 'rebuild_index_buffers'):
            m.rebuild_index_buffers()
        self.reset_accum()
        return dict(n_total=len(m.binding), n_dup=n_dup, n_split=n_split, n_pruned=n_pruned)
