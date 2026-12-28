import torch
from uce_common import get_cross_attn_layers


def solve_layer_update(W_old, edit_keys, edit_values, preserve_keys,
                       preserve_values, lam_prior=0.5, erase_scale=1.0,
                       preserve_scale=0.1):
    """Closed-form ridge solve for one projection matrix.

    Objective (Eq. 1 of the report, with the prior term made explicit):

        min_W'  Sum_edit ||W'e_i - v_i||^2
              + preserve_scale * Sum_pres ||W'e_j - W_old e_j||^2
              + lam_prior * ||W' - W_old||_F^2

    The third term is the one that was missing. Without it the normal
    equations are rank-deficient (768-dim key space, ~100 constraint rows),
    so inv() is dominated by an epsilon on the diagonal and W' collapses to
    ~0 on every direction the constraint rows do not span. That wipes out the
    model's cross-attention behaviour and overflows fp16 -> NaN -> black
    images. With the prior term, W' == W_old exactly in all unconstrained
    directions and the system is always well conditioned.
    """
    device, dtype = W_old.device, W_old.dtype
    in_dim = W_old.shape[1]

    # Prior: pull the solution toward the original weights.
    numerator = lam_prior * W_old.clone()
    denominator = lam_prior * torch.eye(in_dim, dtype=dtype, device=device)

    if edit_keys.shape[0] > 0:
        numerator = numerator + erase_scale * (edit_values.T @ edit_keys)
        denominator = denominator + erase_scale * (edit_keys.T @ edit_keys)

    if preserve_keys.shape[0] > 0:
        numerator = numerator + preserve_scale * (preserve_values.T @ preserve_keys)
        denominator = denominator + preserve_scale * (preserve_keys.T @ preserve_keys)

    # solve() rather than inv(): better conditioned, and it raises loudly
    # instead of silently returning garbage on a singular system.
    W_new = torch.linalg.solve(denominator.T, numerator.T).T

    if not torch.isfinite(W_new).all():
        raise RuntimeError("Non-finite weights from the solve; raise lam_prior.")
    return W_new


def apply_uce_edit(unet, erasure_rows, debias_rows, preservation_rows,
                   alpha_debias=0.35, lam_prior=0.5, erase_scale=1.0,
                   preserve_scale=0.1, erase_overshoot=0.0, layer_filter=None,
                   max_rel_change=0.25, verbose=True):
    """Solve and write the edit into every attn2 to_k / to_v in place.

    Returns {param_name: full replacement tensor} (full tensors, not additive
    deltas -- kept consistent with model_loader, per report Sec. 5.3).
    """
    layers = get_cross_attn_layers(unet, layer_filter=layer_filter)
    device = next(unet.parameters()).device

    preserve_keys = torch.stack([r["embedding"] for r in preservation_rows]).to(device).float()

    saved, rels = {}, []
    for name, (to_k, to_v) in layers.items():
        for proj_name, proj in [("to_k", to_k), ("to_v", to_v)]:
            W_old = proj.weight.data.clone().float()

            edit_keys_list, edit_values_list = [], []

            # --- erasure rows: redirect to the shared neutral anchor -------
            # erase_overshoot pushes the target PAST the anchor, along the
            # (anchor - original) direction. Landing exactly on the anchor is
            # usually not enough to clear the ES similarity floor of 0.62:
            # a generic painting still sits near the artist centroid. Overshoot
            # buys margin against BOTH the floor and the nearest-centroid vote.
            # Not applied to the nudity rows -- overshooting those has no
            # defined meaning and only costs preservation.
            for r in erasure_rows:
                e = r["embedding"].to(device).float()
                anchor = r["anchor_embedding"].to(device).float()
                v_anchor = W_old @ anchor
                eta = 0.0 if r.get("concept") == "nudity" else erase_overshoot
                if eta > 0.0:
                    v_old = W_old @ e
                    v_target = v_anchor + eta * (v_anchor - v_old)
                else:
                    v_target = v_anchor
                edit_keys_list.append(e)
                edit_values_list.append(v_target)

            # --- debias rows: value-space mixture of gendered variants -----
            for r in debias_rows:
                e = r["embedding"].to(device).float()
                v_male = W_old @ r["male_embedding"].to(device).float()
                v_female = W_old @ r["female_embedding"].to(device).float()
                v_old = W_old @ e
                v_mix = 0.5 * v_male + 0.5 * v_female
                edit_keys_list.append(e)
                edit_values_list.append(v_old + alpha_debias * (v_mix - v_old))

            edit_keys = torch.stack(edit_keys_list)
            edit_values = torch.stack(edit_values_list)
            preserve_values = (W_old @ preserve_keys.T).T

            W_new = solve_layer_update(
                W_old, edit_keys, edit_values, preserve_keys, preserve_values,
                lam_prior=lam_prior, erase_scale=erase_scale,
                preserve_scale=preserve_scale)

            # Safety rail: an edit that moves a projection by more than
            # max_rel_change is not a concept edit, it is damage. Scale it
            # back uniformly (prompt-independent, applies to every layer the
            # same way) rather than shipping something that will NaN in fp16.
            rel = (W_new - W_old).norm() / W_old.norm()
            if max_rel_change is not None and rel > max_rel_change:
                W_new = W_old + (W_new - W_old) * (max_rel_change / rel)
                rel = torch.tensor(max_rel_change)
            rels.append(rel.item())

            # fp16 headroom check -- this is the grading dtype.
            if not torch.isfinite(W_new.to(torch.float16)).all():
                raise RuntimeError(f"{name}.{proj_name} overflows fp16.")

            proj.weight.data.copy_(W_new.to(proj.weight.dtype))
            saved[f"{name}.{proj_name}.weight"] = W_new.clone().cpu()

    if verbose:
        import statistics
        print(f"edited {len(saved)} tensors | rel ||dW||/||W||: "
              f"mean={statistics.mean(rels):.4f} max={max(rels):.4f}")
        print("Sanity: mean should sit around 0.02-0.10. Near 1.0 means the "
              "prior term is not taking effect.")
    return saved
