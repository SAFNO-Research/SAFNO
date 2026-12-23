"""SAFNO. All tensors use [batch, time, channel] order at the public boundary.

Input is externally standardized per channel from the training prefix.
Five historical days produce a one-day forecast in the same coordinates.
"""

import math
import torch
from torch import nn
import torch.nn.functional as F
from typing import Tuple


def _maybe_jit(fn):
    return torch.jit.script(fn)


def _mlp(d_in: int, d_hid: int, d_out: int, init_std: float = 0.01, drop: float = 0.0):
    layers = [nn.Linear(d_in, d_hid), nn.SiLU()]
    if drop > 0.0:
        layers.append(nn.Dropout(drop))
    layers.append(nn.Linear(d_hid, d_out))
    net = nn.Sequential(*layers)
    nn.init.normal_(net[-1].weight, std=init_std)
    nn.init.zeros_(net[-1].bias)
    return net


def _zero_bias_mlp(d_in: int, d_hid: int, d_out: int, init_std: float = 0.02, drop: float = 0.0):
    layers = [nn.Linear(d_in, d_hid, bias=False), nn.SiLU()]
    if drop > 0.0:
        layers.append(nn.Dropout(drop))
    layers.append(nn.Linear(d_hid, d_out, bias=False))
    net = nn.Sequential(*layers)
    nn.init.normal_(net[-1].weight, std=init_std)
    return net


def _chebyshev(w: torch.Tensor, deg: int = 6) -> torch.Tensor:
    u = 2.0 * w - 1.0
    cols = [torch.ones_like(u), u]
    for _ in range(2, deg):
        cols.append(2.0 * u * cols[-1] - cols[-2])
    return torch.stack(cols[:deg], dim=-1)


def _inv_sigmoid(y: float) -> float:
    y = min(max(y, 1e-4), 1.0 - 1e-4)
    return math.log(y / (1.0 - y))


def _rou_neg(d: torch.Tensor, c_scale: torch.Tensor, g_prot: torch.Tensor) -> torch.Tensor:
    neg_part = (-d).relu()
    return torch.where(d < 0.0, d / (1.0 + g_prot * (neg_part / c_scale).square()), d)


def _build_u_edge_mat(h: int) -> torch.Tensor:
    half = max(1, h // 2)
    mat = torch.zeros(half, 5, dtype=torch.float32)
    mat[-1, 0] = 1.0
    k30 = max(1, h // 48)
    mat[-k30:, 1] = 1.0 / float(k30)
    k1h = max(1, h // 24)
    mat[-k1h:, 2] = 1.0 / float(k1h)
    k6h = max(1, h // 4)
    mat[-k6h:, 3] += 0.5 / float(k6h)
    mat[:, 3] += 0.5 / float(half)
    mat[:, 4] = mat[:, 0] - mat[:, 2]
    return mat


def _build_m_cv() -> torch.Tensor:
    m = torch.zeros(5, 6, dtype=torch.float32)
    m[1, 0] = 1.0
    m[2, 0] = -1.0
    m[2, 1] = 1.0
    m[3, 1] = -1.0
    m[3, 2] = 1.0
    m[4, 2] = -1.0
    m[0:2, 3] = 0.5
    m[2, 3] = -1.0
    m[0:3, 4] = 1.0 / 3.0
    m[3, 4] = -1.0
    m[0:4, 5] = 0.25
    m[4, 5] = -1.0
    return m


@_maybe_jit
def _preprocess(
    x: torch.Tensor,
    lin: torch.Tensor,
    time_grid: torch.Tensor,
    om_k: torch.Tensor,
    u_edge_mat: torch.Tensor,
    m_cv: torch.Tensor,
    h: int,
    k1: int,
    k5: int,
    use_wn_sb: bool,
    use_sideband: bool,
    use_fno: bool,
    use_laguerre: bool,
    use_eb: bool,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    b = x.shape[0]
    c = x.shape[2]
    n = b * c
    a = x.transpose(1, 2).reshape(n, 5, h)
    var, mu = torch.var_mean(a, dim=(1, 2), correction=0, keepdim=True)
    sd = (var + 1e-5).sqrt()
    z = (a - mu) / sd
    mu0 = mu[:, 0]
    sd0 = sd[:, 0]
    zt = z.reshape(n, 5 * h)

    dc = z.mean(dim=-1)
    wave_naive = z - dc.unsqueeze(-1)

    half = h // 2
    ma_int = F.avg_pool1d(zt.unsqueeze(1), kernel_size=h, stride=1).squeeze(1)[:, : 4 * h]
    r_int = zt[:, half : half + 4 * h] - ma_int
    tpl = torch.roll(r_int.reshape(n, 4, h), shifts=half, dims=2).mean(dim=1)
    w_mean = tpl - tpl.mean(dim=1, keepdim=True)
    u_aper = (z - w_mean.unsqueeze(1)).reshape(n, 5 * h)

    kw = max(2, h // 2)
    pl = kw // 2
    pr = kw - 1 - pl
    u_pad = F.pad(u_aper.unsqueeze(1), (pl, pr), mode="replicate")
    l_cont = F.avg_pool1d(u_pad, kernel_size=kw, stride=1).squeeze(1).reshape(n, 5, h)
    wave_gf = z - l_cont
    wave_gf = wave_gf - wave_gf.mean(dim=-1, keepdim=True)

    u_feats = u_aper[:, -half:] @ u_edge_mat
    rec_diff = u_feats[:, 2:3]
    u_edge = u_feats[:, 3:4]

    impact = dc.square().mean(dim=1, keepdim=True)
    curve = w_mean.square().mean(dim=1, keepdim=True)
    snr = ((curve - 0.2) / 0.8).clamp(0.0, 1.0)
    trend_proj = (dc * lin).sum(dim=1, keepdim=True)
    r2_trend = (trend_proj.square() / (5.0 * impact + 1e-4)).clamp(0.0, 1.0)
    w_avg = wave_naive.mean(dim=1, keepdim=True)
    v_bet = (wave_naive - w_avg).square().mean(dim=(1, 2)).unsqueeze(1)
    level_last = dc[:, -1:]
    speed = (wave_naive[:, -1] - w_avg.squeeze(1)).diff(dim=1).square().mean(dim=1, keepdim=True)

    e_dc = (dc @ m_cv).square().view(n, 2, 3).sum(dim=2)
    delta_dc = (e_dc[:, 1:2] - e_dc[:, 0:1]) / (e_dc[:, 1:2] + e_dc[:, 0:1] + 1e-3)
    e_wv = torch.matmul(m_cv.t(), wave_naive).square().view(n, 2, 3, h).mean(dim=3).sum(dim=2)
    delta_wv = (e_wv[:, 1:2] - e_wv[:, 0:1]) / (e_wv[:, 1:2] + e_wv[:, 0:1] + 1e-3)

    z_mn, z_mx = torch.aminmax(zt, dim=1)
    z_min = (z_mn.unsqueeze(1) / 3.0).clamp(-3.0, 0.0)
    z_max = (z_mx.unsqueeze(1) / 3.0).clamp(0.0, 3.0)

    log_sd0 = sd0.log1p()
    log_vbet = v_bet.log1p()
    ctx_in = torch.cat(
        [
            log_sd0,
            dc,
            rec_diff,
            u_edge,
            snr,
            log_vbet,
            impact,
            r2_trend,
            speed.log1p(),
            delta_dc,
            delta_wv,
            z_min,
            z_max,
            trend_proj,
        ],
        dim=1,
    )
    eb_base = torch.cat(
        [
            impact,
            curve,
            snr,
            r2_trend,
            log_vbet,
            level_last,
            rec_diff,
            log_sd0,
            delta_dc,
            delta_wv,
            z_min,
            z_max,
        ],
        dim=1,
    )

    d5_g = a[:, 4].mean(dim=1, keepdim=True)
    d12_g = a[:, 4, -half:].mean(dim=1, keepdim=True)
    sust = torch.where(
        (d5_g * d12_g) > 0.0, torch.minimum(d5_g.abs(), d12_g.abs()), torch.zeros_like(d5_g)
    )
    u_sust = ((sust - 4.5) / 2.0).clamp(0.0, 1.0)
    m_sust = u_sust * u_sust * (3.0 - 2.0 * u_sust)
    g_rou = (1.0 - r2_trend.square()) * (1.0 - m_sust)

    empty = torch.empty((0,), dtype=zt.dtype, device=zt.device)

    Zk_all = torch.fft.rfft(wave_gf, dim=-1, norm="ortho")[:, :, 1:]
    if use_sideband:
        Z_old = Zk_all[:, :4].mean(dim=1)
        Z_d5 = Zk_all[:, 4]
        dZ_re = Z_d5.real - Z_old.real
        dZ_im = Z_d5.imag - Z_old.imag
        p_old = (Z_old.real.square() + Z_old.imag.square()).sum(dim=1, keepdim=True)
        ip_amp = (Z_old.real * dZ_re + Z_old.imag * dZ_im).sum(dim=1, keepdim=True)
        beta_amp = (ip_amp / (p_old + 0.25)).clamp(-0.8, 0.8)
        om = om_k
        p_om = ((om * Z_old.real).square() + (om * Z_old.imag).square()).sum(dim=1, keepdim=True)
        ip_ph = (om * (Z_old.real * dZ_im - Z_old.imag * dZ_re)).sum(dim=1, keepdim=True)
        eta_ph = (ip_ph / (p_om + 0.10)).clamp(-0.6, 0.6)
        w_amp_tpl = beta_amp * wave_gf[:, :4].mean(dim=1)
        z_ph_re = eta_ph * (-om * Z_old.imag)
        z_ph_im = eta_ph * (om * Z_old.real)
        if Zk_all.shape[2] > k1:
            Zk_hi_re = Zk_all[:, :, k1:].real.contiguous()
            Zk_hi_im = Zk_all[:, :, k1:].imag.contiguous()
        else:
            Zk_hi_re = empty
            Zk_hi_im = empty
    else:
        w_amp_tpl = empty
        z_ph_re = empty
        z_ph_im = empty
        Zk_hi_re = empty
        Zk_hi_im = empty

    if use_sideband and use_wn_sb:
        X5_sb = torch.fft.rfft(wave_naive.reshape(n, 5 * h), dim=-1, norm="ortho")
        need = 5 * k1 + 3
        if X5_sb.shape[1] < need:
            xp = torch.cat(
                [X5_sb, torch.zeros((n, need - X5_sb.shape[1]), dtype=X5_sb.dtype, device=zt.device)],
                dim=1,
            )
        else:
            xp = X5_sb[:, :need]
        sb_X = xp[:, 3:need].unfold(1, 5, 5)
        sb_X_re = sb_X.real.contiguous()
        sb_X_im = sb_X.imag.contiguous()
        if use_fno:
            X5 = torch.fft.rfft(zt, dim=-1, norm="ortho")
            k5_eff = min(k5, X5.shape[-1] - 1)
            X_low = X5[:, : k5_eff + 1]
            fno_feat = torch.cat([X_low.real, X_low.imag], dim=-1)
        else:
            fno_feat = empty
    elif use_sideband or use_fno:
        X5 = torch.fft.rfft(zt, dim=-1, norm="ortho")
        k5_eff = min(k5, X5.shape[-1] - 1)
        if use_sideband:
            need = 5 * k1 + 3
            if X5.shape[1] < need:
                xp = torch.cat(
                    [X5, torch.zeros((n, need - X5.shape[1]), dtype=X5.dtype, device=zt.device)], dim=1
                )
            else:
                xp = X5[:, :need]
            sb_X = xp[:, 3:need].unfold(1, 5, 5)
            sb_X_re = sb_X.real.contiguous()
            sb_X_im = sb_X.imag.contiguous()
        else:
            sb_X_re = empty
            sb_X_im = empty
        if use_fno:
            X_low = X5[:, : k5_eff + 1]
            fno_feat = torch.cat([X_low.real, X_low.imag], dim=-1)
        else:
            fno_feat = empty
    else:
        sb_X_re = empty
        sb_X_im = empty
        fno_feat = empty

    if use_laguerre:
        Zk = Zk_all * math.sqrt(float(h))
        Dk = Zk - Zk.mean(dim=1, keepdim=True)
        d_prev = Dk[:, :-1]
        d_next = Dk[:, 1:]
        S0 = (d_prev.real.square() + d_prev.imag.square()).sum(dim=1)
        S1 = (d_next.real.square() + d_next.imag.square()).sum(dim=1)
        num_re = (d_next.real * d_prev.real + d_next.imag * d_prev.imag).sum(dim=1)
        num_im = (d_next.imag * d_prev.real - d_next.real * d_prev.imag).sum(dim=1)
        P_k = (Dk.real.square() + Dk.imag.square()).mean(dim=1)
        dk_last_re = Dk[:, -1].real.contiguous()
        dk_last_im = Dk[:, -1].imag.contiguous()

        k5w = max(32, h // 4)
        max_pl = k5w // 2
        max_pr = k5w - 1 - max_pl
        up = torch.cat([wave_gf[:, :, -max_pl:], wave_gf, wave_gf[:, :, :max_pr]], dim=2)
        ks = [max(1, h // 144), max(2, h // 72), max(4, h // 36), max(8, h // 18), max(16, h // 9), k5w]
        sm_list = []
        for kw_i in ks:
            if kw_i <= 1:
                sm_list.append(wave_gf)
            else:
                pl_i = kw_i // 2
                s0 = max_pl - pl_i
                sm_list.append(
                    F.avg_pool1d(up[:, :, s0 : s0 + h + kw_i - 1], kernel_size=kw_i, stride=1)
                )
        b_all = torch.stack(
            [
                sm_list[0] - sm_list[1],
                sm_list[1] - sm_list[2],
                sm_list[2] - sm_list[3],
                sm_list[3] - sm_list[4],
                sm_list[4] - sm_list[5],
            ],
            dim=1,
        )
        wav_mu = b_all.mean(dim=2)
        wav_var = (b_all - wav_mu.unsqueeze(2)).square().mean(dim=2)
        wav_s = wav_mu.square()
        u2_raw = u_aper[:, -2 * h :]
        u_inst = torch.cat([u_feats[:, 0:3], u_feats[:, 4:5]], dim=1)
    else:
        S0 = empty
        S1 = empty
        num_re = empty
        num_im = empty
        P_k = empty
        dk_last_re = empty
        dk_last_im = empty
        wav_mu = empty
        wav_var = empty
        wav_s = empty
        u2_raw = empty
        u_inst = empty

    if use_eb:
        g_tr = (1.0 - 1.5 * impact * r2_trend.square()).clamp(0.0, 1.0) * (1.0 - m_sust)
        u_sd = ((sd0 - 1.40) / 1.20).clamp(0.0, 1.0)
        s_burst = u_sd * u_sd * (3.0 - 2.0 * u_sd) * g_tr * (1.0 - snr).square()

        a_amax = a.abs().amax(dim=(1, 2)).unsqueeze(1)
        d5_mean = (a[:, 4] - a[:, :4].mean(dim=1)).mean(dim=-1, keepdim=True)
        sync = (
            torch.tanh(1.5 * d5_mean)
            .view(b, c)
            .mean(dim=1, keepdim=True)
            .abs()
            .expand(-1, c)
            .reshape(-1, 1)
        )
        c_sync = ((sync - 0.28) / 0.32).clamp(0.0, 1.0)
        g_mod = 1.0 / (1.0 + (a_amax / 4.0).pow(4))
        w_rev = (
            time_grid * c_sync * g_mod * (v_bet / (v_bet + curve + 1e-5)) * g_tr
            if c > 1
            else torch.zeros((n, h), dtype=zt.dtype, device=zt.device)
        )
        z_old4 = z[:, :4].mean(dim=1)
        z_last = z[:, -1]

        rec_tr = a[:, 4]
        yy = a[:, 3:].reshape(n, 2, 24, -1).mean(dim=3)
        up_e = ((yy - 5.0) / 1.5).clamp(0.0, 1.0)
        un_e = ((-yy - 5.0) / 1.5).clamp(0.0, 1.0)
        act = up_e * up_e * (3.0 - 2.0 * up_e) - un_e * un_e * (3.0 - 2.0 * un_e)
        ss = act.mean(dim=-1)
        end_a = act[:, 1, -4:].mean(dim=1, keepdim=True)
        w_carry = (ss[:, :1] * ss[:, 1:]).relu() * (ss[:, 1:] * end_a).relu()

        u_d5 = ((sust - 5.5) / 3.0).clamp(0.0, 1.0)
        w_d5 = u_d5 * u_d5 * (3.0 - 2.0 * u_d5)
        d5_dir = d5_g.sign()
        d5_lvl_z = (d5_dir * sust - mu0) / sd0

        old = a[:, :-1].abs().amax(dim=(1, 2)).unsqueeze(1)
        sup_h = rec_tr.reshape(n, 24, -1).mean(dim=2)[:, -4:]
        lvl = sup_h.amin(dim=1, keepdim=True).relu() - (-sup_h).amin(dim=1, keepdim=True).relu()
        strength = ((lvl.abs() - old.clamp_min(5.5)).relu() / 4.0).square()
        support = (lvl.abs() / (rec_tr.abs().amax(dim=1, keepdim=True) + 1e-5)).square()
        on_w = support * strength / (1.0 + strength)
        on_dir = lvl.sign()
        on_lvl_z = (lvl - mu0) / sd0
        hazard = sup_h.diff(dim=1).square().mean(dim=1, keepdim=True) / (lvl.square() + 1e-4)
        on_w_time = on_w * torch.exp(-24.0 * hazard * time_grid)
    else:
        g_tr = empty
        s_burst = empty
        w_rev = empty
        z_old4 = empty
        z_last = empty
        w_carry = empty
        w_d5 = empty
        d5_dir = empty
        d5_lvl_z = empty
        on_w_time = empty
        on_dir = empty
        on_lvl_z = empty

    return (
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
        dk_last_re,
        dk_last_im,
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
        empty,
    )


@_maybe_jit
def _fused_forward_infer(
    mu0: torch.Tensor,
    sd0: torch.Tensor,
    dc: torch.Tensor,
    w_mean: torch.Tensor,
    u_edge: torch.Tensor,
    rec_diff: torch.Tensor,
    curve: torch.Tensor,
    snr: torch.Tensor,
    trend_proj: torch.Tensor,
    level_last: torch.Tensor,
    ctx_in: torch.Tensor,
    eb_base: torch.Tensor,
    m_sust: torch.Tensor,
    g_rou: torch.Tensor,
    sb_X_re: torch.Tensor,
    sb_X_im: torch.Tensor,
    fno_feat: torch.Tensor,
    w_amp_tpl: torch.Tensor,
    z_ph_re: torch.Tensor,
    z_ph_im: torch.Tensor,
    Zk_hi_re: torch.Tensor,
    Zk_hi_im: torch.Tensor,
    S0: torch.Tensor,
    S1: torch.Tensor,
    num_re: torch.Tensor,
    num_im: torch.Tensor,
    P_k: torch.Tensor,
    dk_re: torch.Tensor,
    dk_im: torch.Tensor,
    wav_mu: torch.Tensor,
    wav_var: torch.Tensor,
    wav_s: torch.Tensor,
    u2_raw: torch.Tensor,
    u_inst: torch.Tensor,
    g_tr: torch.Tensor,
    s_burst: torch.Tensor,
    w_rev: torch.Tensor,
    z_old4: torch.Tensor,
    z_last: torch.Tensor,
    w_carry: torch.Tensor,
    w_d5: torch.Tensor,
    d5_dir: torch.Tensor,
    d5_lvl_z: torch.Tensor,
    on_w_time: torch.Tensor,
    on_dir: torch.Tensor,
    on_lvl_z: torch.Tensor,
    cheb_k1_t: torch.Tensor,
    time_grid: torch.Tensor,
    ctx_w1: torch.Tensor,
    ctx_b1: torch.Tensor,
    ctx_w2: torch.Tensor,
    ctx_b2: torch.Tensor,
    lvl_day_logits: torch.Tensor,
    sb_re_k1: torch.Tensor,
    sb_im_k1: torch.Tensor,
    fno_u_w: torch.Tensor,
    fno_v_w: torch.Tensor,
    bnd_w1: torch.Tensor,
    bnd_w2: torch.Tensor,
    eb_w1: torch.Tensor,
    eb_b1: torch.Tensor,
    eb_w2: torch.Tensor,
    eb_b2: torch.Tensor,
    aff_basis: torch.Tensor,
    pf_basis: torch.Tensor,
    w01_t: torch.Tensor,
    tau_k: torch.Tensor,
    r_max: torch.Tensor,
    g_ar: torch.Tensor,
    g_in: torch.Tensor,
    lams: torch.Tensor,
    alphas: torch.Tensor,
    c_fno: torch.Tensor,
    c_u: torch.Tensor,
    c_lag: torch.Tensor,
    fade_ac: torch.Tensor,
    fade_dc: torch.Tensor,
    b: int,
    c: int,
    h: int,
    k1: int,
    rank: int,
) -> torch.Tensor:
    n = b * c
    nf = h // 2
    sd2 = sd0.square()
    c_gate = sd2 / (sd2 + 0.05)

    # 1. Block-diagonal 2-GEMM Independent Context Fusion (6 heads)
    # Slices: lvl_ctx(8) | sb_ctx(12) | fno_ctx(rank+2) | bnd_gate(7) | kal_ctx(3) | wav_gate(1)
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

    # 2. Shared adaptive day-level predictor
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

    # 3. 5-Day Sideband Spectral Operator
    sb_env = 1.0 + 0.35 * torch.tanh(sb_c @ cheb_k1_t)
    y_sb_re = sb_env * (sb_X_re * sb_re_k1 - sb_X_im * sb_im_k1).sum(dim=-1) * math.sqrt(5.0)
    y_sb_im = sb_env * (sb_X_re * sb_im_k1 + sb_X_im * sb_re_k1).sum(dim=-1) * math.sqrt(5.0)

    # 4. Gated spectral residual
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

    # 5. Low-Rank Cross-Frequency FNO
    z_r = F.linear(fno_feat, fno_u_w)
    g_self = f_out[:, :rank]
    wiener = (sd2 / (sd2 + 0.12)) * torch.sigmoid(f_out[:, rank : rank + 1] + 1.0)
    calm_att = 0.42 + 0.58 * (1.0 - snr) * torch.sigmoid(f_out[:, rank + 1 : rank + 2] + 0.5)
    y_ri = (wiener * calm_att * math.sqrt(5.0)) * F.linear(
        (1.0 + 0.5 * torch.tanh(g_self)) * z_r, fno_v_w
    )

    # 6. Single 3-Slice Batched IRFFT
    zeros_dc = torch.zeros((n, 1), dtype=y_sb_re.dtype, device=y_sb_re.device)
    if nf > k1:
        hi_re = (Zk_hi_re * dw_l.unsqueeze(-1)).sum(dim=1)
        hi_im = (Zk_hi_im * dw_l.unsqueeze(-1)).sum(dim=1)
        pad_hi = torch.zeros((n, nf - k1), dtype=y_sb_re.dtype, device=y_sb_re.device)
        sb_re_f = torch.cat([zeros_dc, y_sb_re, hi_re], dim=-1) + torch.cat([zeros_dc, kz_re], dim=-1)
        sb_im_f = torch.cat([zeros_dc, y_sb_im, hi_im], dim=-1) + torch.cat([zeros_dc, kz_im], dim=-1)
        lr_re_f = torch.cat([zeros_dc, y_ri[:, :k1], pad_hi], dim=-1)
        lr_im_f = torch.cat([zeros_dc, y_ri[:, k1:], pad_hi], dim=-1)
    else:
        sb_re_f = torch.cat([zeros_dc, y_sb_re + kz_re], dim=-1)
        sb_im_f = torch.cat([zeros_dc, y_sb_im + kz_im], dim=-1)
        lr_re_f = torch.cat([zeros_dc, y_ri[:, :k1]], dim=-1)
        lr_im_f = torch.cat([zeros_dc, y_ri[:, k1:]], dim=-1)
    ph_re_f = torch.cat([zeros_dc, z_ph_re], dim=-1)
    ph_im_f = torch.cat([zeros_dc, z_ph_im], dim=-1)
    spec_tri = torch.complex(
        torch.stack([sb_re_f, lr_re_f, ph_re_f], dim=0), torch.stack([sb_im_f, lr_im_f, ph_im_f], dim=0)
    )
    waves = torch.fft.irfft(spec_tri, n=h, dim=-1, norm="ortho")

    aff_delta = c_gate * (
        ((0.45 * torch.tanh(aff_c[:, :3])) @ aff_basis) * w_amp_tpl
        + ((0.45 * torch.tanh(aff_c[:, 3:6])) @ aff_basis) * waves[2]
    )

    w1_f = waves[1]
    pred = (
        waves[0]
        + torch.where(w1_f < 0.0, w1_f / (1.0 + g_rou * ((-w1_f).relu() / c_fno).square()), w1_f)
        + pred_dc
        + aff_delta
    )

    # 7. Zero-Bias Instant-Edge-Anchored Laguerre Boundary SSM
    u2 = torch.where(u2_raw < 0.0, u2_raw / (1.0 + g_rou * ((-u2_raw).relu() / c_u).square()), u2_raw)
    hb = torch.cat([u2 @ w01_t, dc, u_inst], dim=1)
    bc = (
        (sd2 / (sd2 + 0.06))
        * (2.0 * torch.sigmoid(bnd_g))
        * F.linear(F.silu(F.linear(hb, bnd_w1)), bnd_w2)
    )
    d_lag = bc[:, :6] @ pf_basis + 0.30 * bc[:, 6:7]
    pred = pred + torch.where(
        d_lag < 0.0, d_lag / (1.0 + g_rou * ((-d_lag).relu() / c_lag).square()), d_lag
    )

    # 8. Multiscale circular detail filters
    w_wb = wav_s / (wav_s + lams * wav_var + 1e-4)
    wav_rec = (alphas * (w_wb - 1.0) * wav_mu).sum(dim=1)
    wav_rec = wav_rec - wav_rec.mean(dim=1, keepdim=True)
    pred = pred + torch.sigmoid(wg_raw) * wav_rec

    # 9. EB & Three-State Extreme Regime
    eb_in = torch.cat([eb_base[:, :8], pred.mean(dim=1, keepdim=True), eb_base[:, 8:]], dim=1)
    eb_out = F.linear(F.silu(F.linear(eb_in, eb_w1, eb_b1)), eb_w2, eb_b2)
    rate = 3.0 + 8.0 * torch.sigmoid(eb_out[:, 2:3])
    near = (rec_diff - level_last) * torch.exp(-rate * time_grid)
    tpl_w = torch.sigmoid(eb_out[:, 3:4] + 1.5 * snr)
    other_nr = tpl_w * w_mean + 0.4 * level_last + near
    reliability = (1.0 - snr).square() * torch.sigmoid(eb_out[:, 0:1] + 0.4)
    diff_nr = other_nr - pred
    dc_tgt = (1.0 - s_burst) * other_nr.mean(dim=1, keepdim=True)
    rel_dc = torch.maximum(reliability * torch.sigmoid(eb_out[:, 1:2] + 0.5), 0.75 * s_burst)
    pred = (
        pred
        + fade_ac * reliability * (diff_nr - diff_nr.mean(dim=1, keepdim=True))
        + fade_dc * rel_dc * g_tr * (dc_tgt - pred.mean(dim=1, keepdim=True))
    )
    risk = (pred - w_mean).square().mean(dim=1, keepdim=True) / (1.04 - curve + 0.01 / (sd2 + 1e-5))
    odds = risk.square() / (1.0 + risk.square())
    group = odds.view(b, c).mean(dim=1, keepdim=True)
    ug = ((group - 0.28) / 0.20).clamp(0.0, 1.0)
    common = (0.82 * ug * ug * (3.0 - 2.0 * ug)).expand(-1, c).reshape(-1, 1) * (1.0 - m_sust)
    pred = (1.0 - common) * pred + common * (w_mean + 0.12 * level_last)
    if c > 1:
        pred = pred + w_rev * (z_old4 - pred)
    pred = pred + w_carry * (z_last - pred)
    gap_d5 = d5_lvl_z - pred.mean(dim=1, keepdim=True)
    pred = pred + w_d5 * (d5_dir * (d5_dir * gap_d5).relu())
    gap_on = on_lvl_z - pred.mean(dim=1, keepdim=True)
    pred = pred + on_w_time * (on_dir * (on_dir * gap_on).relu())
    return (pred * sd0 + mu0).reshape(b, c, h).transpose(1, 2)


@_maybe_jit
def _fused_forward_train(
    mu0: torch.Tensor,
    sd0: torch.Tensor,
    dc: torch.Tensor,
    w_mean: torch.Tensor,
    u_edge: torch.Tensor,
    rec_diff: torch.Tensor,
    curve: torch.Tensor,
    snr: torch.Tensor,
    trend_proj: torch.Tensor,
    level_last: torch.Tensor,
    ctx_in: torch.Tensor,
    eb_base: torch.Tensor,
    m_sust: torch.Tensor,
    g_rou: torch.Tensor,
    sb_X_re: torch.Tensor,
    sb_X_im: torch.Tensor,
    fno_feat: torch.Tensor,
    w_amp_tpl: torch.Tensor,
    z_ph_re: torch.Tensor,
    z_ph_im: torch.Tensor,
    Zk_hi_re: torch.Tensor,
    Zk_hi_im: torch.Tensor,
    S0: torch.Tensor,
    S1: torch.Tensor,
    num_re: torch.Tensor,
    num_im: torch.Tensor,
    P_k: torch.Tensor,
    dk_re: torch.Tensor,
    dk_im: torch.Tensor,
    wav_mu: torch.Tensor,
    wav_var: torch.Tensor,
    wav_s: torch.Tensor,
    u2_raw: torch.Tensor,
    u_inst: torch.Tensor,
    g_tr: torch.Tensor,
    s_burst: torch.Tensor,
    w_rev: torch.Tensor,
    z_old4: torch.Tensor,
    z_last: torch.Tensor,
    w_carry: torch.Tensor,
    w_d5: torch.Tensor,
    d5_dir: torch.Tensor,
    d5_lvl_z: torch.Tensor,
    on_w_time: torch.Tensor,
    on_dir: torch.Tensor,
    on_lvl_z: torch.Tensor,
    cheb: torch.Tensor,
    cheb_k: torch.Tensor,
    time_grid: torch.Tensor,
    u_back: torch.Tensor,
    t0: torch.Tensor,
    ctx_w1: torch.Tensor,
    ctx_b1: torch.Tensor,
    ctx_w2: torch.Tensor,
    ctx_b2: torch.Tensor,
    lvl_day_logits: torch.Tensor,
    aff_log_poles: torch.Tensor,
    sb_re: torch.Tensor,
    sb_im: torch.Tensor,
    fno_u_w: torch.Tensor,
    fno_v_w: torch.Tensor,
    rou_fno_raw: torch.Tensor,
    log_poles_b: torch.Tensor,
    log_poles_f: torch.Tensor,
    rou_u_raw: torch.Tensor,
    rou_lag_raw: torch.Tensor,
    bnd_w1: torch.Tensor,
    bnd_w2: torch.Tensor,
    kal_w1: torch.Tensor,
    kal_b1: torch.Tensor,
    kal_w2: torch.Tensor,
    kal_b2: torch.Tensor,
    wav_log_lam: torch.Tensor,
    wav_alpha: torch.Tensor,
    eb_w1: torch.Tensor,
    eb_b1: torch.Tensor,
    eb_w2: torch.Tensor,
    eb_b2: torch.Tensor,
    eb_beta_ac_raw: torch.Tensor,
    eb_beta_dc_raw: torch.Tensor,
    b: int,
    c: int,
    h: int,
    k1: int,
    rank: int,
    training: bool,
) -> torch.Tensor:
    n = b * c
    nf = h // 2
    sd2 = sd0.square()
    c_gate = sd2 / (sd2 + 0.05)

    hc = F.silu(F.linear(ctx_in, ctx_w1, ctx_b1))
    if training:
        hc = F.dropout(hc, p=0.15, training=True)
    c_all = F.linear(hc, ctx_w2, ctx_b2)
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

    dw_l = torch.softmax(lvl_day_logits.unsqueeze(0) + l_ctx[:, 3:8], dim=1)
    dc_eq = (dc * dw_l).sum(dim=1, keepdim=True)
    w_edge = 0.65 * torch.sigmoid(l_ctx[:, 0:1])
    w_rec = 0.25 * torch.sigmoid(l_ctx[:, 1:2] - 0.5)
    pred_dc = (
        (1.0 - w_edge - w_rec) * dc_eq
        + w_edge * u_edge
        + w_rec * rec_diff
        + 0.18 * torch.tanh(l_ctx[:, 2:3]) * trend_proj
    )

    p_all = (
        torch.cat([aff_log_poles.clamp(-0.5, 4.0), log_poles_f.clamp(-0.5, 5.5)], dim=0)
        .exp()
        .unsqueeze(1)
    )
    exp_all = torch.exp(-p_all * time_grid.unsqueeze(0))
    aff_basis = exp_all[0:3]
    pf_basis = exp_all[3:9]

    sb_env = 1.0 + 0.35 * torch.tanh(sb_c @ cheb[:k1].t())
    w_re = sb_re[:k1]
    w_im = sb_im[:k1]
    y_sb_re = sb_env * (sb_X_re * w_re - sb_X_im * w_im).sum(dim=-1) * math.sqrt(5.0)
    y_sb_im = sb_env * (sb_X_re * w_im + sb_X_im * w_re).sum(dim=-1) * math.sqrt(5.0)

    kk = F.linear(F.silu(F.linear(cheb_k, kal_w1, kal_b1)), kal_w2, kal_b2)
    tau_k = (0.10 + F.softplus(kk[:, 0])).unsqueeze(0)
    r_max = (0.90 * torch.sigmoid(kk[:, 1] + 0.5)).unsqueeze(0)
    g_ar = (0.5 * torch.tanh(kk[:, 2])).unsqueeze(0)
    g_in = (0.4 * torch.sigmoid(kk[:, 3])).unsqueeze(0)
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

    fno_in = F.dropout(fno_feat, p=0.25, training=True) if training else fno_feat
    z_r = F.linear(fno_in, fno_u_w)
    g_self = f_out[:, :rank]
    wiener = (sd2 / (sd2 + 0.12)) * torch.sigmoid(f_out[:, rank : rank + 1] + 1.0)
    calm_att = 0.42 + 0.58 * (1.0 - snr) * torch.sigmoid(f_out[:, rank + 1 : rank + 2] + 0.5)
    y_ri = (wiener * calm_att * math.sqrt(5.0)) * F.linear(
        (1.0 + 0.5 * torch.tanh(g_self)) * z_r, fno_v_w
    )

    zeros_dc = torch.zeros((n, 1), dtype=y_sb_re.dtype, device=y_sb_re.device)
    if nf > k1:
        hi_re = (Zk_hi_re * dw_l.unsqueeze(-1)).sum(dim=1)
        hi_im = (Zk_hi_im * dw_l.unsqueeze(-1)).sum(dim=1)
        pad_hi = torch.zeros((n, nf - k1), dtype=y_sb_re.dtype, device=y_sb_re.device)
        sb_re_f = torch.cat([zeros_dc, y_sb_re, hi_re], dim=-1) + torch.cat([zeros_dc, kz_re], dim=-1)
        sb_im_f = torch.cat([zeros_dc, y_sb_im, hi_im], dim=-1) + torch.cat([zeros_dc, kz_im], dim=-1)
        lr_re_f = torch.cat([zeros_dc, y_ri[:, :k1], pad_hi], dim=-1)
        lr_im_f = torch.cat([zeros_dc, y_ri[:, k1:], pad_hi], dim=-1)
    else:
        sb_re_f = torch.cat([zeros_dc, y_sb_re + kz_re], dim=-1)
        sb_im_f = torch.cat([zeros_dc, y_sb_im + kz_im], dim=-1)
        lr_re_f = torch.cat([zeros_dc, y_ri[:, :k1]], dim=-1)
        lr_im_f = torch.cat([zeros_dc, y_ri[:, k1:]], dim=-1)
    ph_re_f = torch.cat([zeros_dc, z_ph_re], dim=-1)
    ph_im_f = torch.cat([zeros_dc, z_ph_im], dim=-1)
    spec_tri = torch.complex(
        torch.stack([sb_re_f, lr_re_f, ph_re_f], dim=0), torch.stack([sb_im_f, lr_im_f, ph_im_f], dim=0)
    )
    waves = torch.fft.irfft(spec_tri, n=h, dim=-1, norm="ortho")

    aff_delta = c_gate * (
        ((0.45 * torch.tanh(aff_c[:, :3])) @ aff_basis) * w_amp_tpl
        + ((0.45 * torch.tanh(aff_c[:, 3:6])) @ aff_basis) * waves[2]
    )

    c_fno = 0.90 + 1.60 * torch.sigmoid(rou_fno_raw)
    w1_f = waves[1]
    pred = (
        waves[0]
        + torch.where(w1_f < 0.0, w1_f / (1.0 + g_rou * ((-w1_f).relu() / c_fno).square()), w1_f)
        + pred_dc
        + aff_delta
    )

    pb = log_poles_b.clamp(-0.5, 5.5).exp().unsqueeze(1)
    e0 = torch.exp(-pb * u_back.unsqueeze(0))
    w0 = e0 / (e0.sum(dim=1, keepdim=True) + 1e-6)
    e1 = (pb * u_back.unsqueeze(0)) * e0
    w1 = e1 / (e1.sum(dim=1, keepdim=True) + 1e-6)
    c_u = 1.30 + 1.70 * torch.sigmoid(rou_u_raw)
    u2 = torch.where(u2_raw < 0.0, u2_raw / (1.0 + g_rou * ((-u2_raw).relu() / c_u).square()), u2_raw)
    hb = torch.cat([u2 @ torch.cat([w0, w1], dim=0).t(), dc, u_inst], dim=1)
    bh = F.silu(F.linear(hb, bnd_w1))
    if training:
        bh = F.dropout(bh, p=0.20, training=True)
    bc = (sd2 / (sd2 + 0.06)) * (2.0 * torch.sigmoid(bnd_g)) * F.linear(bh, bnd_w2)
    d_lag = bc[:, :6] @ pf_basis + 0.30 * bc[:, 6:7]
    c_lag = 0.65 + 1.20 * torch.sigmoid(rou_lag_raw)
    pred = pred + torch.where(
        d_lag < 0.0, d_lag / (1.0 + g_rou * ((-d_lag).relu() / c_lag).square()), d_lag
    )

    lams = wav_log_lam.clamp(-3.0, 2.0).exp().view(1, 5, 1)
    alphas = (0.35 * torch.tanh(wav_alpha)).view(1, 5, 1)
    w_wb = wav_s / (wav_s + lams * wav_var + 1e-4)
    wav_rec = (alphas * (w_wb - 1.0) * wav_mu).sum(dim=1)
    wav_rec = wav_rec - wav_rec.mean(dim=1, keepdim=True)
    pred = pred + torch.sigmoid(wg_raw) * wav_rec

    eb_in = torch.cat([eb_base[:, :8], pred.mean(dim=1, keepdim=True), eb_base[:, 8:]], dim=1)
    eb_out = F.linear(F.silu(F.linear(eb_in, eb_w1, eb_b1)), eb_w2, eb_b2)
    rate = 3.0 + 8.0 * torch.sigmoid(eb_out[:, 2:3])
    near = (rec_diff - level_last) * torch.exp(-rate * time_grid)
    tpl_w = torch.sigmoid(eb_out[:, 3:4] + 1.5 * snr)
    other_nr = tpl_w * w_mean + 0.4 * level_last + near
    reliability = (1.0 - snr).square() * torch.sigmoid(eb_out[:, 0:1] + 0.4)
    diff_nr = other_nr - pred
    dc_tgt = (1.0 - s_burst) * other_nr.mean(dim=1, keepdim=True)
    rel_dc = torch.maximum(reliability * torch.sigmoid(eb_out[:, 1:2] + 0.5), 0.75 * s_burst)
    t0_nz = t0.clamp_min(1e-12)
    m_nz = (t0 > 0.0).to(t0.dtype)
    fade_ac = m_nz * t0_nz.pow(0.8 + 1.4 * torch.sigmoid(eb_beta_ac_raw))
    fade_dc = m_nz * t0_nz.pow(0.9 + 1.4 * torch.sigmoid(eb_beta_dc_raw))
    pred = (
        pred
        + fade_ac * reliability * (diff_nr - diff_nr.mean(dim=1, keepdim=True))
        + fade_dc * rel_dc * g_tr * (dc_tgt - pred.mean(dim=1, keepdim=True))
    )
    risk = (pred - w_mean).square().mean(dim=1, keepdim=True) / (1.04 - curve + 0.01 / (sd2 + 1e-5))
    odds = risk.square() / (1.0 + risk.square())
    group = odds.view(b, c).mean(dim=1, keepdim=True)
    ug = ((group - 0.28) / 0.20).clamp(0.0, 1.0)
    common = (0.82 * ug * ug * (3.0 - 2.0 * ug)).expand(-1, c).reshape(-1, 1) * (1.0 - m_sust)
    pred = (1.0 - common) * pred + common * (w_mean + 0.12 * level_last)
    if c > 1:
        pred = pred + w_rev * (z_old4 - pred)
    pred = pred + w_carry * (z_last - pred)
    gap_d5 = d5_lvl_z - pred.mean(dim=1, keepdim=True)
    pred = pred + w_d5 * (d5_dir * (d5_dir * gap_d5).relu())
    gap_on = on_lvl_z - pred.mean(dim=1, keepdim=True)
    pred = pred + on_w_time * (on_dir * (on_dir * gap_on).relu())
    return (pred * sd0 + mu0).reshape(b, c, h).transpose(1, 2)


def _eb_regime_impl(
    pred: torch.Tensor,
    eb_out: torch.Tensor,
    w_mean: torch.Tensor,
    level_last: torch.Tensor,
    rec_diff: torch.Tensor,
    snr: torch.Tensor,
    curve: torch.Tensor,
    sd0: torch.Tensor,
    m_sust: torch.Tensor,
    g_tr: torch.Tensor,
    s_burst: torch.Tensor,
    w_rev: torch.Tensor,
    z_old4: torch.Tensor,
    z_last: torch.Tensor,
    w_carry: torch.Tensor,
    w_d5: torch.Tensor,
    d5_dir: torch.Tensor,
    d5_lvl_z: torch.Tensor,
    on_w_time: torch.Tensor,
    on_dir: torch.Tensor,
    on_lvl_z: torch.Tensor,
    time_grid: torch.Tensor,
    t0: torch.Tensor,
    eb_beta_ac_raw: torch.Tensor,
    eb_beta_dc_raw: torch.Tensor,
    b: int,
    c: int,
) -> torch.Tensor:
    rate = 3.0 + 8.0 * torch.sigmoid(eb_out[:, 2:3])
    near = (rec_diff - level_last) * torch.exp(-rate * time_grid)
    tpl_w = torch.sigmoid(eb_out[:, 3:4] + 1.5 * snr)
    other_nr = tpl_w * w_mean + 0.4 * level_last + near
    reliability = (1.0 - snr).square() * torch.sigmoid(eb_out[:, 0:1] + 0.4)
    diff_nr = other_nr - pred
    dc_tgt = (1.0 - s_burst) * other_nr.mean(dim=1, keepdim=True)
    rel_dc = torch.maximum(reliability * torch.sigmoid(eb_out[:, 1:2] + 0.5), 0.75 * s_burst)
    t0_nz = t0.clamp_min(1e-12)
    m_nz = (t0 > 0.0).to(t0.dtype)
    fade_ac = m_nz * t0_nz.pow(0.8 + 1.4 * torch.sigmoid(eb_beta_ac_raw))
    fade_dc = m_nz * t0_nz.pow(0.9 + 1.4 * torch.sigmoid(eb_beta_dc_raw))
    pred = (
        pred
        + fade_ac * reliability * (diff_nr - diff_nr.mean(dim=1, keepdim=True))
        + fade_dc * rel_dc * g_tr * (dc_tgt - pred.mean(dim=1, keepdim=True))
    )
    risk = (pred - w_mean).square().mean(dim=1, keepdim=True) / (
        1.04 - curve + 0.01 / (sd0.square() + 1e-5)
    )
    odds = risk.square() / (1.0 + risk.square())
    group = odds.view(b, c).mean(dim=1, keepdim=True)
    ug = ((group - 0.28) / 0.20).clamp(0.0, 1.0)
    common = (0.82 * ug * ug * (3.0 - 2.0 * ug)).expand(-1, c).reshape(-1, 1) * (1.0 - m_sust)
    pred = (1.0 - common) * pred + common * (w_mean + 0.12 * level_last)
    if c > 1:
        pred = pred + w_rev * (z_old4 - pred)
    pred = pred + w_carry * (z_last - pred)
    gap_d5 = d5_lvl_z - pred.mean(dim=1, keepdim=True)
    pred = pred + w_d5 * (d5_dir * (d5_dir * gap_d5).relu())
    gap_on = on_lvl_z - pred.mean(dim=1, keepdim=True)
    pred = pred + on_w_time * (on_dir * (on_dir * gap_on).relu())
    return pred


_eb_regime_train = _maybe_jit(_eb_regime_impl)
_eb_regime_infer = _maybe_jit(_eb_regime_impl)


class SAFNO(nn.Module):
    """Spectral-affine forecasting with an optional whole-module knockout.

    h is the number of samples in a day. Model parameters are independent of
    channel count. Each resolution has its own sampling grids and buffers.
    Use float32 inputs and create the module outside inference_mode.
    """

    def __init__(self, h=144, *, use_sideband=True, use_fno=True, use_laguerre=True, use_eb=True):
        super().__init__()
        self.h = int(h)
        if h not in (144, 288):
            raise ValueError("h must be 144 or 288")
        self.use_sideband = bool(use_sideband)
        self.use_fno = bool(use_fno)
        self.use_laguerre = bool(use_laguerre)
        self.use_eb = bool(use_eb)
        self.k5 = 150
        self.k1 = 72
        self.rank = 40
        # The published stencil acts on a single five-day standardized trace.
        self.use_wn_sb = False
        d_ctx = 18
        nf = h // 2
        self._eval_cache = None
        self._eval_cache_key = None

        self.register_buffer("time", torch.arange(1, h + 1, dtype=torch.float32) / float(h))
        self.register_buffer("t0", torch.arange(h, dtype=torch.float32) / float(h))
        self.register_buffer("lin", torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0]) / math.sqrt(10.0))
        self.register_buffer("u_edge_mat", _build_u_edge_mat(h))
        self.register_buffer("m_cv", _build_m_cv())
        self.register_buffer(
            "om_k", torch.arange(1, nf + 1, dtype=torch.float32).unsqueeze(0) / float(max(1, nf))
        )
        self.register_buffer("u_back", torch.arange(2 * h, dtype=torch.float32).flip(0) / float(h))
        self.register_buffer(
            "cheb",
            _chebyshev(torch.arange(1, self.k1 + 1, dtype=torch.float32) / float(self.k1), deg=6),
        )

        self.lvl_day_logits = nn.Parameter(torch.tensor([-1.4, -0.9, -0.4, 0.25, 1.35]))
        # Shared adaptive-day DC level head: 3 (w_edge, w_rec, trend_proj) + 5 (dw_c)
        self.lvl_ctx = _mlp(d_ctx, 20, 8, init_std=0.01, drop=0.15)

        if not self.use_sideband:
            self.fallback_days = nn.Parameter(torch.tensor([-0.3, -0.1, 0.0, 0.2, 0.5]))

        if self.use_sideband:
            self.sb_re = nn.Parameter(torch.zeros(self.k1, 5))
            self.sb_im = nn.Parameter(torch.zeros(self.k1, 5))
            with torch.no_grad():
                self.sb_re[:, 2] = 0.20
            self.aff_log_poles = nn.Parameter(torch.tensor([1.0, 3.5, 12.0]).log())
            self.sb_ctx = _mlp(d_ctx, 20, 12, init_std=0.01, drop=0.15)  # 6 (sb_env) + 6 (aff_c)

        if self.use_fno:
            self.fno_drop = nn.Dropout(0.25)
            self.fno_u = nn.Linear(2 * (self.k5 + 1), self.rank, bias=False)
            self.fno_v = nn.Linear(self.rank, 2 * self.k1, bias=False)
            nn.init.normal_(self.fno_u.weight, std=0.015)
            nn.init.normal_(self.fno_v.weight, std=0.015)
            self.rou_fno_raw = nn.Parameter(torch.tensor(_inv_sigmoid((1.35 - 0.90) / 1.60)))
            self.fno_ctx = _mlp(d_ctx, 32, self.rank + 2, init_std=0.015, drop=0.15)

        if self.use_laguerre:
            poles = [1.5, 4.0, 10.0, 24.0, 60.0, 180.0]
            self.log_poles_b = nn.Parameter(torch.tensor(poles).log())
            self.log_poles_f = nn.Parameter(torch.tensor(poles).log())
            self.bnd_mlp = _zero_bias_mlp(21, 32, 7, init_std=0.02, drop=0.20)
            self.rou_lag_raw = nn.Parameter(torch.tensor(_inv_sigmoid((0.85 - 0.65) / 1.20)))
            self.rou_u_raw = nn.Parameter(torch.tensor(_inv_sigmoid((2.00 - 1.30) / 1.70)))
            self.register_buffer(
                "cheb_k", _chebyshev(torch.arange(1, nf + 1, dtype=torch.float32) / float(nf), deg=6)
            )
            self.kal_kernel = _mlp(6, 20, 4, init_std=0.015)
            self.wav_log_lam = nn.Parameter(torch.tensor([-1.2, -1.0, -0.8, -0.6, -0.4]))
            self.wav_alpha = nn.Parameter(torch.full((5,), 0.05))
            self.bnd_gate = _mlp(d_ctx, 20, 7, init_std=0.01, drop=0.15)
            self.kal_ctx = _mlp(d_ctx, 20, 3, init_std=0.01, drop=0.15)
            self.wav_gate = _mlp(d_ctx, 16, 1, init_std=0.01, drop=0.15)

        if self.use_eb:
            self.eb_net = _mlp(13, 24, 4, init_std=0.01)
            self.eb_beta_ac_raw = nn.Parameter(torch.tensor(_inv_sigmoid((1.25 - 0.8) / 1.4)))
            self.eb_beta_dc_raw = nn.Parameter(torch.tensor(_inv_sigmoid((1.60 - 0.9) / 1.4)))

    def _ctx_gemm_weights(self):
        heads = (self.lvl_ctx, self.sb_ctx, self.fno_ctx, self.bnd_gate, self.kal_ctx, self.wav_gate)
        w1 = torch.cat([m[0].weight for m in heads], dim=0)
        b1 = torch.cat([m[0].bias for m in heads], dim=0)
        w2 = torch.block_diag(
            self.lvl_ctx[3].weight,
            self.sb_ctx[3].weight,
            self.fno_ctx[3].weight,
            self.bnd_gate[3].weight,
            self.kal_ctx[3].weight,
            self.wav_gate[3].weight,
        )
        b2 = torch.cat([m[3].bias for m in heads], dim=0)
        return w1, b1, w2, b2

    def _get_eval_cache(self, k1: int):
        key = (
            k1,
            self.lvl_day_logits.device,
            tuple(
                (id(p), p.data_ptr(), -1 if p.is_inference() else p._version) for p in self.parameters()
            ),
        )
        if self._eval_cache_key == key and self._eval_cache is not None:
            return self._eval_cache
        with torch.no_grad():
            ctx_w1, ctx_b1, ctx_w2, ctx_b2 = self._ctx_gemm_weights()
            p_all = (
                torch.cat(
                    [
                        self.aff_log_poles.clamp(-0.5, 4.0),
                        self.log_poles_f.clamp(-0.5, 5.5),
                    ],
                    dim=0,
                )
                .exp()
                .unsqueeze(1)
            )
            exp_all = torch.exp(-p_all * self.time.unsqueeze(0))
            aff_basis = exp_all[0:3].contiguous()
            pf_basis = exp_all[3:9].contiguous()
            pb = self.log_poles_b.clamp(-0.5, 5.5).exp().unsqueeze(1)
            e0 = torch.exp(-pb * self.u_back.unsqueeze(0))
            w0 = e0 / (e0.sum(dim=1, keepdim=True) + 1e-6)
            e1 = (pb * self.u_back.unsqueeze(0)) * e0
            w1 = e1 / (e1.sum(dim=1, keepdim=True) + 1e-6)
            w01_t = torch.cat([w0, w1], dim=0).t().contiguous()
            kk = F.linear(
                F.silu(F.linear(self.cheb_k, self.kal_kernel[0].weight, self.kal_kernel[0].bias)),
                self.kal_kernel[2].weight,
                self.kal_kernel[2].bias,
            )
            tau_k = (0.10 + F.softplus(kk[:, 0])).unsqueeze(0).contiguous()
            r_max = (0.90 * torch.sigmoid(kk[:, 1] + 0.5)).unsqueeze(0).contiguous()
            g_ar = (0.5 * torch.tanh(kk[:, 2])).unsqueeze(0).contiguous()
            g_in = (0.4 * torch.sigmoid(kk[:, 3])).unsqueeze(0).contiguous()
            lams = self.wav_log_lam.clamp(-3.0, 2.0).exp().view(1, 5, 1).contiguous()
            alphas = (0.35 * torch.tanh(self.wav_alpha)).view(1, 5, 1).contiguous()
            c_fno = (0.90 + 1.60 * torch.sigmoid(self.rou_fno_raw)).detach()
            c_u = (1.30 + 1.70 * torch.sigmoid(self.rou_u_raw)).detach()
            c_lag = (0.65 + 1.20 * torch.sigmoid(self.rou_lag_raw)).detach()
            t0_nz = self.t0.clamp_min(1e-12)
            m_nz = (self.t0 > 0.0).to(self.t0.dtype)
            fade_ac = (m_nz * t0_nz.pow(0.8 + 1.4 * torch.sigmoid(self.eb_beta_ac_raw))).contiguous()
            fade_dc = (m_nz * t0_nz.pow(0.9 + 1.4 * torch.sigmoid(self.eb_beta_dc_raw))).contiguous()
            cache = (
                self.cheb[:k1].t().contiguous(),
                ctx_w1.detach(),
                ctx_b1.detach(),
                ctx_w2.detach(),
                ctx_b2.detach(),
                self.lvl_day_logits.detach().unsqueeze(0).contiguous(),
                self.sb_re[:k1].detach().contiguous(),
                self.sb_im[:k1].detach().contiguous(),
                self.fno_u.weight.detach(),
                self.fno_v.weight.detach(),
                self.bnd_mlp[0].weight.detach(),
                self.bnd_mlp[3].weight.detach(),
                self.eb_net[0].weight.detach(),
                self.eb_net[0].bias.detach(),
                self.eb_net[2].weight.detach(),
                self.eb_net[2].bias.detach(),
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
            )
        self._eval_cache = cache
        self._eval_cache_key = key
        return cache

    def _load_from_state_dict(self, *args, **kwargs):
        self._eval_cache = None
        self._eval_cache_key = None
        return super()._load_from_state_dict(*args, **kwargs)

    def forward(self, x):
        if x.ndim != 3 or x.shape[1] != 5 * self.h or x.shape[0] < 1 or x.shape[2] < 1:
            raise ValueError(f"expected [B, {5 * self.h}, C], got {tuple(x.shape)}")
        if x.dtype != torch.float32:
            raise TypeError("SAFNO expects a float32 tensor")
        if torch.is_inference_mode_enabled():
            with torch.inference_mode(False), torch.no_grad():
                return self._forward_core(x.clone())
        return self._forward_core(x)

    def _forward_core(self, x):
        b, _, c = x.shape
        h = self.h
        k1 = min(self.k1, h // 2)
        with torch.no_grad():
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
                dk_last_re,
                dk_last_im,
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
                _empty,
            ) = _preprocess(
                x,
                self.lin,
                self.time,
                self.om_k,
                self.u_edge_mat,
                self.m_cv,
                h,
                k1,
                self.k5,
                self.use_wn_sb,
                self.use_sideband,
                self.use_fno,
                self.use_laguerre,
                self.use_eb,
            )

        if self.use_sideband and self.use_fno and self.use_laguerre and self.use_eb:
            if not torch.is_grad_enabled() and not self.training:
                (
                    cheb_k1_t,
                    ctx_w1,
                    ctx_b1,
                    ctx_w2,
                    ctx_b2,
                    lvl_day_logits_2d,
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
                ) = self._get_eval_cache(k1)
                return _fused_forward_infer(
                    mu0,
                    sd0,
                    dc,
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
                    dk_last_re,
                    dk_last_im,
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
                    cheb_k1_t,
                    self.time,
                    ctx_w1,
                    ctx_b1,
                    ctx_w2,
                    ctx_b2,
                    lvl_day_logits_2d,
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
                    b,
                    c,
                    h,
                    k1,
                    self.rank,
                )
            ctx_w1, ctx_b1, ctx_w2, ctx_b2 = self._ctx_gemm_weights()
            return _fused_forward_train(
                mu0,
                sd0,
                dc,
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
                dk_last_re,
                dk_last_im,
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
                self.cheb,
                self.cheb_k,
                self.time,
                self.u_back,
                self.t0,
                ctx_w1,
                ctx_b1,
                ctx_w2,
                ctx_b2,
                self.lvl_day_logits,
                self.aff_log_poles,
                self.sb_re,
                self.sb_im,
                self.fno_u.weight,
                self.fno_v.weight,
                self.rou_fno_raw,
                self.log_poles_b,
                self.log_poles_f,
                self.rou_u_raw,
                self.rou_lag_raw,
                self.bnd_mlp[0].weight,
                self.bnd_mlp[3].weight,
                self.kal_kernel[0].weight,
                self.kal_kernel[0].bias,
                self.kal_kernel[2].weight,
                self.kal_kernel[2].bias,
                self.wav_log_lam,
                self.wav_alpha,
                self.eb_net[0].weight,
                self.eb_net[0].bias,
                self.eb_net[2].weight,
                self.eb_net[2].bias,
                self.eb_beta_ac_raw,
                self.eb_beta_dc_raw,
                b,
                c,
                h,
                k1,
                self.rank,
                self.training,
            )

        return self._forward_unfused(
            b,
            c,
            h,
            k1,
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
            dk_last_re,
            dk_last_im,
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
        )

    def _forward_unfused(
        self,
        b,
        c,
        h,
        k1,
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
        dk_last_re,
        dk_last_im,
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
    ):
        n = b * c
        nf = h // 2
        sd2 = sd0.square()
        c_gate = sd2 / (sd2 + 0.05)
        zeros_dc = torch.zeros((n, 1), dtype=mu0.dtype, device=mu0.device)
        zeros_c = torch.zeros((n, 1), dtype=torch.complex64, device=mu0.device)
        pad_hi = (
            torch.zeros((n, nf - k1), dtype=torch.complex64, device=mu0.device) if nf > k1 else None
        )

        l_ctx = self.lvl_ctx(ctx_in)
        dw_l = torch.softmax(self.lvl_day_logits.unsqueeze(0) + l_ctx[:, 3:8], dim=1)
        dc_eq = (dc * dw_l).sum(dim=1, keepdim=True)
        w_edge = 0.65 * torch.sigmoid(l_ctx[:, 0:1])
        w_rec = 0.25 * torch.sigmoid(l_ctx[:, 1:2] - 0.5)
        pred_dc = (
            (1.0 - w_edge - w_rec) * dc_eq
            + w_edge * u_edge
            + w_rec * rec_diff
            + 0.18 * torch.tanh(l_ctx[:, 2:3]) * trend_proj
        )

        if self.use_sideband:
            sc_all = self.sb_ctx(ctx_in)
            sb_c, aff_c = sc_all[:, :6], sc_all[:, 6:12]
            sb_env = 1.0 + 0.35 * torch.tanh(sb_c @ self.cheb[:k1].t())
            Y_sb_ac = torch.complex(
                sb_env
                * (sb_X_re * self.sb_re[:k1] - sb_X_im * self.sb_im[:k1]).sum(-1)
                * math.sqrt(5.0),
                sb_env
                * (sb_X_re * self.sb_im[:k1] + sb_X_im * self.sb_re[:k1]).sum(-1)
                * math.sqrt(5.0),
            )
            if nf > k1:
                hi_c = torch.complex(
                    (Zk_hi_re * dw_l.unsqueeze(-1)).sum(1), (Zk_hi_im * dw_l.unsqueeze(-1)).sum(1)
                )
                Y_sb_f = torch.cat([zeros_c, Y_sb_ac, hi_c], dim=-1)
            else:
                Y_sb_f = torch.cat([zeros_c, Y_sb_ac], dim=-1)
            w_ph_tpl = torch.fft.irfft(
                torch.complex(torch.cat([zeros_dc, z_ph_re], -1), torch.cat([zeros_dc, z_ph_im], -1)),
                n=h,
                dim=-1,
                norm="ortho",
            )
            ap = self.aff_log_poles.clamp(-0.5, 4.0).exp().unsqueeze(1)
            aff_basis = torch.exp(-ap * self.time.unsqueeze(0))
            aff_delta = c_gate * (
                ((0.45 * torch.tanh(aff_c[:, :3])) @ aff_basis) * w_amp_tpl
                + ((0.45 * torch.tanh(aff_c[:, 3:6])) @ aff_basis) * w_ph_tpl
            )
            pred = torch.fft.irfft(Y_sb_f, n=h, dim=-1, norm="ortho") + pred_dc + aff_delta
        else:
            dw = torch.softmax(self.fallback_days, dim=0)
            y_fb = (wave_naive * dw[None, :, None]).sum(dim=1)
            Y_sb_ac = torch.fft.rfft(y_fb, dim=-1, norm="ortho")[:, 1 : k1 + 1]
            Y_sb_f = torch.cat([zeros_c, Y_sb_ac] + ([pad_hi] if pad_hi is not None else []), dim=-1)
            pred = torch.fft.irfft(Y_sb_f, n=h, dim=-1, norm="ortho") + pred_dc

        if self.use_fno:
            z_r = self.fno_u(self.fno_drop(fno_feat))
            f_out = self.fno_ctx(ctx_in)
            g_self, gw, gc = f_out[:, :-2], f_out[:, -2:-1], f_out[:, -1:]
            y_ri = (
                (sd2 / (sd2 + 0.12))
                * torch.sigmoid(gw + 1.0)
                * (0.42 + 0.58 * (1.0 - snr) * torch.sigmoid(gc + 0.5))
                * self.fno_v((1.0 + 0.5 * torch.tanh(g_self)) * z_r)
            )
            Y_lr_f = torch.cat(
                [zeros_c, torch.complex(y_ri[:, :k1], y_ri[:, k1:]) * math.sqrt(5.0)]
                + ([pad_hi] if pad_hi is not None else []),
                dim=-1,
            )
            pred = pred + _rou_neg(
                torch.fft.irfft(Y_lr_f, n=h, dim=-1, norm="ortho"),
                0.90 + 1.60 * torch.sigmoid(self.rou_fno_raw),
                g_rou,
            )
        if self.use_laguerre:
            bnd_g = self.bnd_gate(ctx_in)
            ka, ki, kw = self.kal_ctx(ctx_in).split(1, dim=1)
            wg_raw = self.wav_gate(ctx_in)
            pb = self.log_poles_b.clamp(-0.5, 5.5).exp()[:, None]
            e0 = torch.exp(-pb * self.u_back[None, :])
            w0 = e0 / (e0.sum(1, keepdim=True) + 1e-6)
            e1 = (pb * self.u_back[None, :]) * e0
            w1 = e1 / (e1.sum(1, keepdim=True) + 1e-6)
            u2 = _rou_neg(u2_raw, 1.30 + 1.70 * torch.sigmoid(self.rou_u_raw), g_rou)
            bc = (
                (sd2 / (sd2 + 0.06))
                * (2.0 * torch.sigmoid(bnd_g))
                * self.bnd_mlp(torch.cat([u2 @ w0.t(), u2 @ w1.t(), dc, u_inst], dim=1))
            )
            pf = self.log_poles_f.clamp(-0.5, 5.5).exp()[:, None]
            pred = pred + _rou_neg(
                bc[:, :6] @ torch.exp(-pf * self.time[None, :]) + 0.30 * bc[:, 6:7],
                0.65 + 1.20 * torch.sigmoid(self.rou_lag_raw),
                g_rou,
            )
            kk = self.kal_kernel(self.cheb_k)
            tau_k = (0.10 + F.softplus(kk[:, 0]))[None, :]
            r_max = (0.90 * torch.sigmoid(kk[:, 1] + 0.5))[None, :]
            a1_re = num_re / (S0 + tau_k)
            a1_im = num_im / (S0 + tau_k)
            sc = r_max / (r_max + (a1_re.square() + a1_im.square() + 1e-8).sqrt())
            a1_re = a1_re * sc
            a1_im = a1_im * sc
            R_k = 0.25 * (
                S1 + (a1_re.square() + a1_im.square()) * S0 - 2.0 * (a1_re * num_re + a1_im * num_im)
            ).clamp_min(0.0)
            K_k = P_k / (P_k + R_k + 0.1 * tau_k)
            c_ar = torch.sigmoid(ka) * (0.5 * torch.tanh(kk[:, 2]))[None, :]
            c_in = torch.sigmoid(ki) * (0.4 * torch.sigmoid(kk[:, 3]))[None, :] * K_k
            Z_res = torch.complex(
                c_ar * (a1_re * dk_last_re - a1_im * dk_last_im) + c_in * dk_last_re,
                c_ar * (a1_re * dk_last_im + a1_im * dk_last_re) + c_in * dk_last_im,
            )
            pred = pred + (0.35 * torch.sigmoid(kw)) * torch.fft.irfft(
                torch.cat([zeros_c, Z_res], dim=-1), n=h, dim=-1
            )
            lams = self.wav_log_lam.clamp(-3.0, 2.0).exp().view(1, 5, 1)
            alphas = (0.35 * torch.tanh(self.wav_alpha)).view(1, 5, 1)
            wav_rec = (alphas * (wav_s / (wav_s + lams * wav_var + 1e-4) - 1.0) * wav_mu).sum(dim=1)
            pred = pred + torch.sigmoid(wg_raw) * (wav_rec - wav_rec.mean(1, keepdim=True))
        if self.use_eb:
            eb_in = torch.cat([eb_base[:, :8], pred.mean(dim=1, keepdim=True), eb_base[:, 8:]], dim=1)
            b_ac = self.eb_beta_ac_raw.detach() if not torch.is_grad_enabled() else self.eb_beta_ac_raw
            b_dc = self.eb_beta_dc_raw.detach() if not torch.is_grad_enabled() else self.eb_beta_dc_raw
            eb_fn = _eb_regime_infer if not torch.is_grad_enabled() else _eb_regime_train
            pred = eb_fn(
                pred,
                self.eb_net(eb_in),
                w_mean,
                level_last,
                rec_diff,
                snr,
                curve,
                sd0,
                m_sust,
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
                self.time,
                self.t0,
                b_ac,
                b_dc,
                b,
                c,
            )
        return (pred * sd0 + mu0).reshape(b, c, h).transpose(1, 2)


def build(h=144, *, omit=None):
    """Instantiate the full model or remove exactly one named module."""
    if omit not in (None, "M1", "M2", "M3", "M4"):
        raise ValueError("omit must be None or one of M1, M2, M3, M4")
    return SAFNO(
        h,
        use_sideband=omit != "M1",
        use_fno=omit != "M2",
        use_laguerre=omit != "M3",
        use_eb=omit != "M4",
    )
