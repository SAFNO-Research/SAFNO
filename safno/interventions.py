"""Fixed-checkpoint path diagnostics at 144 steps per day.

The context, normalization and learned parameters remain fixed. Any gates
downstream of a switch are evaluated again on the modified signal.
"""

import math

import torch
import torch.nn.functional as F
from .model import _preprocess

SWITCHES = ("side", "affine", "boundary", "kalman", "box", "shrink", "consensus", "extreme")
CONFIGS = {
    "full": (),
    "M1_side_taps_off": ("side",),
    "M1_affine_off": ("affine",),
    "M3_boundary_off": ("boundary",),
    "M3_spectral_residual_off": ("kalman",),
    "M3_box_detail_off": ("box",),
    "M4_shrinkage_off": ("shrink",),
    "M4_consensus_reversion_off": ("consensus",),
    "M4_extreme_guards_off": ("extreme",),
    "M4_all_off": ("shrink", "consensus", "extreme"),
    "M3_boundary_and_M4_off": ("boundary", "shrink", "consensus", "extreme"),
}


def limiter(d, g, c):
    return torch.where(d < 0.0, d / (1.0 + g * ((-d).relu() / c).square()), d)


def _forward(P, Q, time_grid, b, c, h, k1, rank, off=(), stats=None):
    (
        mu0,
        sd0,
        dc,
        wave_naive,
        w_mean,
        u_edge,
        rec_diff,
        curve,
        snr,
        trend_proj,
        level_last,
        ctx_in,
        eb_base,
        m_sust,
        g_rou,
        sb_X_re,
        sb_X_im,
        fno_feat,
        w_amp_tpl,
        z_ph_re,
        z_ph_im,
        Zk_hi_re,
        Zk_hi_im,
        S0,
        S1,
        num_re,
        num_im,
        P_k,
        dk_re,
        dk_im,
        wav_mu,
        wav_var,
        wav_s,
        u2_raw,
        u_inst,
        g_tr,
        s_burst,
        w_rev,
        z_old4,
        z_last,
        w_carry,
        w_d5,
        d5_dir,
        d5_lvl_z,
        on_w_time,
        on_dir,
        on_lvl_z,
    ) = P
    (
        cheb_k1_t,
        ctx_w1,
        ctx_b1,
        ctx_w2,
        ctx_b2,
        lvl_day_logits,
        sb_re_k1,
        sb_im_k1,
        fno_u_w,
        fno_v_w,
        bnd_w1,
        bnd_w2,
        eb_w1,
        eb_b1,
        eb_w2,
        eb_b2,
        aff_basis,
        pf_basis,
        w01_t,
        tau_k,
        r_max,
        g_ar,
        g_in,
        lams,
        alphas,
        c_fno,
        c_u,
        c_lag,
        fade_ac,
        fade_dc,
    ) = Q
    assert h // 2 == k1 and set(off) <= set(SWITCHES)
    n = b * c
    sd2 = sd0.square()
    c_gate = sd2 / (sd2 + 0.05)
    c_all = F.linear(F.silu(F.linear(ctx_in, ctx_w1, ctx_b1)), ctx_w2, ctx_b2)
    l_ctx = c_all[:, 0:8]
    sb_c = c_all[:, 8:14]
    aff_c = c_all[:, 14:20]
    f_end = 20 + rank + 2
    f_out = c_all[:, 20:f_end]
    bnd_g = c_all[:, f_end : f_end + 7]
    ka = c_all[:, f_end + 7 : f_end + 8]
    ki = c_all[:, f_end + 8 : f_end + 9]
    kw = c_all[:, f_end + 9 : f_end + 10]
    wg_raw = c_all[:, f_end + 10 : f_end + 11]
    dw_l = torch.softmax(lvl_day_logits + l_ctx[:, 3:8], dim=1)
    dc_eq = (dc * dw_l).sum(dim=1, keepdim=True)
    w_edge = 0.65 * torch.sigmoid(l_ctx[:, 0:1])
    w_rec = 0.25 * torch.sigmoid(l_ctx[:, 1:2] - 0.5)
    pred_dc = (
        (1.0 - w_edge - w_rec) * dc_eq
        + w_edge * u_edge
        + w_rec * rec_diff
        + 0.18 * torch.tanh(l_ctx[:, 2:3]) * trend_proj
    )
    if "side" in off:  # keep the central tap and its envelope only
        keep = torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0], device=sb_re_k1.device)
        sb_re_k1 = sb_re_k1 * keep
        sb_im_k1 = sb_im_k1 * keep
    sb_env = 1.0 + 0.35 * torch.tanh(sb_c @ cheb_k1_t)
    y_sb_re = sb_env * (sb_X_re * sb_re_k1 - sb_X_im * sb_im_k1).sum(dim=-1) * math.sqrt(5.0)
    y_sb_im = sb_env * (sb_X_re * sb_im_k1 + sb_X_im * sb_re_k1).sum(dim=-1) * math.sqrt(5.0)
    den = S0 + tau_k
    a1_re = num_re / den
    a1_im = num_im / den
    sc = r_max / (r_max + (a1_re.square() + a1_im.square() + 1e-8).sqrt())
    a1_re = a1_re * sc
    a1_im = a1_im * sc
    R_k = 0.25 * (
        S1 + (a1_re.square() + a1_im.square()) * S0 - 2.0 * (a1_re * num_re + a1_im * num_im)
    ).clamp_min(0.0)
    K_k = P_k / (P_k + R_k + 0.1 * tau_k)
    c_ar = torch.sigmoid(ka) * g_ar
    c_in = torch.sigmoid(ki) * g_in * K_k
    kal_sc = (0.35 / math.sqrt(float(h))) * torch.sigmoid(kw)
    kz_re = kal_sc * (c_ar * (a1_re * dk_re - a1_im * dk_im) + c_in * dk_re)
    kz_im = kal_sc * (c_ar * (a1_re * dk_im + a1_im * dk_re) + c_in * dk_im)
    if "kalman" in off:
        kz_re = torch.zeros_like(kz_re)
        kz_im = torch.zeros_like(kz_im)
    z_r = F.linear(fno_feat, fno_u_w)
    g_self = f_out[:, :rank]
    wiener = (sd2 / (sd2 + 0.12)) * torch.sigmoid(f_out[:, rank : rank + 1] + 1.0)
    calm_att = 0.42 + 0.58 * (1.0 - snr) * torch.sigmoid(f_out[:, rank + 1 : rank + 2] + 0.5)
    y_ri = (wiener * calm_att * math.sqrt(5.0)) * F.linear(
        (1.0 + 0.5 * torch.tanh(g_self)) * z_r, fno_v_w
    )
    zd = torch.zeros((n, 1), dtype=y_sb_re.dtype, device=y_sb_re.device)

    def cat(t):
        return torch.cat([zd, t], dim=-1)

    spec = torch.complex(
        torch.stack([cat(y_sb_re + kz_re), cat(y_ri[:, :k1]), cat(z_ph_re)], dim=0),
        torch.stack([cat(y_sb_im + kz_im), cat(y_ri[:, k1:]), cat(z_ph_im)], dim=0),
    )
    waves = torch.fft.irfft(spec, n=h, dim=-1, norm="ortho")
    aff = c_gate * (
        ((0.45 * torch.tanh(aff_c[:, :3])) @ aff_basis) * w_amp_tpl
        + ((0.45 * torch.tanh(aff_c[:, 3:6])) @ aff_basis) * waves[2]
    )
    if "affine" in off:
        aff = torch.zeros_like(aff)
    pred = waves[0] + limiter(waves[1], g_rou, c_fno) + pred_dc + aff
    if "boundary" not in off:
        u2 = limiter(u2_raw, g_rou, c_u)
        hb = torch.cat([u2 @ w01_t, dc, u_inst], dim=1)
        bc = (
            (sd2 / (sd2 + 0.06))
            * (2.0 * torch.sigmoid(bnd_g))
            * F.linear(F.silu(F.linear(hb, bnd_w1)), bnd_w2)
        )
        pred = pred + limiter(bc[:, :6] @ pf_basis + 0.30 * bc[:, 6:7], g_rou, c_lag)
    if "box" not in off:
        wav = (alphas * (wav_s / (wav_s + lams * wav_var + 1e-4) - 1.0) * wav_mu).sum(dim=1)
        wav = wav - wav.mean(dim=1, keepdim=True)
        pred = pred + torch.sigmoid(wg_raw) * wav
    if "shrink" not in off:
        eb_in = torch.cat([eb_base[:, :8], pred.mean(dim=1, keepdim=True), eb_base[:, 8:]], dim=1)
        eb = F.linear(F.silu(F.linear(eb_in, eb_w1, eb_b1)), eb_w2, eb_b2)
        rate = 3.0 + 8.0 * torch.sigmoid(eb[:, 2:3])
        near = (rec_diff - level_last) * torch.exp(-rate * time_grid)
        tpl_w = torch.sigmoid(eb[:, 3:4] + 1.5 * snr)
        other = tpl_w * w_mean + 0.4 * level_last + near
        rel = (1.0 - snr).square() * torch.sigmoid(eb[:, 0:1] + 0.4)
        diff = other - pred
        dc_tgt = (1.0 - s_burst) * other.mean(dim=1, keepdim=True)
        rel_dc = torch.maximum(rel * torch.sigmoid(eb[:, 1:2] + 0.5), 0.75 * s_burst)
        pred = (
            pred
            + fade_ac * rel * (diff - diff.mean(dim=1, keepdim=True))
            + fade_dc * rel_dc * g_tr * (dc_tgt - pred.mean(dim=1, keepdim=True))
        )
        if stats is not None:
            stats["shrinkage_reliability>0"] = rel > 0
            stats["burst_weight>0"] = s_burst > 0
    if "consensus" not in off:
        risk = (pred - w_mean).square().mean(dim=1, keepdim=True) / (1.04 - curve + 0.01 / (sd2 + 1e-5))
        odds = risk.square() / (1.0 + risk.square())
        ug = ((odds.view(b, c).mean(dim=1, keepdim=True) - 0.28) / 0.20).clamp(0.0, 1.0)
        common = (0.82 * ug * ug * (3.0 - 2.0 * ug)).expand(-1, c).reshape(-1, 1) * (1.0 - m_sust)
        pred = (1.0 - common) * pred + common * (w_mean + 0.12 * level_last)
        if c > 1:
            pred = pred + w_rev * (z_old4 - pred)
        if stats is not None:
            stats["consensus_weight>0"] = common > 0
            stats["reversion_weight>0"] = w_rev.amax(dim=1, keepdim=True) > 0
    if "extreme" not in off:
        pred = pred + w_carry * (z_last - pred)
        gap5 = d5_lvl_z - pred.mean(dim=1, keepdim=True)
        a5 = w_d5 * (d5_dir * (d5_dir * gap5).relu())
        pred = pred + a5
        gapo = on_lvl_z - pred.mean(dim=1, keepdim=True)
        ao = on_w_time * (on_dir * (on_dir * gapo).relu())
        pred = pred + ao
        if stats is not None:
            stats["carry_weight>0"] = w_carry > 0
            stats["day5_weight>0"] = w_d5 > 0
            stats["day5_correction_nonzero"] = a5 != 0
            stats["onset_weight>0"] = on_w_time[:, :1] > 0
            stats["onset_correction_nonzero"] = ao[:, :1] != 0
    if stats is not None:
        stats["sustained_mask_m_sust>0"] = m_sust > 0
        stats["limiter_gate_g_rou>0"] = g_rou > 0
    return (pred * sd0 + mu0).reshape(b, c, h).transpose(1, 2)


@torch.no_grad()
def intervene(model, x, configuration="full", stats=None):
    """Evaluate one named path intervention on a full model in evaluation mode."""
    if (
        model.training
        or model.h != 144
        or not all((model.use_sideband, model.use_fno, model.use_laguerre, model.use_eb))
    ):
        raise ValueError("expected the full evaluation model at H=144")
    if x.ndim != 3 or x.shape[1] != 720 or x.dtype != torch.float32:
        raise ValueError("expected float32 [B,720,C]")
    if configuration not in CONFIGS:
        raise ValueError(f"unknown configuration {configuration}")
    p = _preprocess(
        x,
        model.lin,
        model.time,
        model.om_k,
        model.u_edge_mat,
        model.m_cv,
        144,
        72,
        model.k5,
        False,
        True,
        True,
        True,
        True,
    )[:-1]
    return _forward(
        p,
        model._get_eval_cache(72),
        model.time,
        len(x),
        x.shape[2],
        144,
        72,
        model.rank,
        CONFIGS[configuration],
        stats,
    )
