"""DEV-only diagnostics for a fitted SAFNO model."""

import time
import numpy as np
import torch

from .interventions import CONFIGS, intervene
from .model import _preprocess
from .protocol import windows


@torch.no_grad()
def switches(model, series, batch):
    """Accumulate over every origin, lead and channel before averaging."""
    model.eval()
    totals = {k: torch.zeros(144, device=series.device, dtype=torch.float64) for k in CONFIGS}
    w = windows(series, 144)
    b, c = len(w), w.shape[-1]
    gates = {}
    error = 0.0
    for xy in w.split(batch):
        x = xy[:, :720].contiguous()
        target = xy[:, 720:].double()
        ref = model(x)
        for key in totals:
            stats = {} if key == "full" else None
            p = intervene(model, x, key, stats)
            if not torch.isfinite(p).all():
                raise FloatingPointError(key)
            if stats is not None:
                error = max(error, (ref - p).abs().max().item())
                for name, active in stats.items():
                    if active.numel() != len(x) * c:
                        raise ValueError("invalid gate dimensions")
                    gates[name] = gates.get(name, 0) + int(active.sum())
            totals[key] += (p.double() - target).square().sum((0, 2))
    by_lead = {k: (sums / (b * c)).tolist() for k, sums in totals.items()}
    return dict(
        origins=b,
        max_all_on_error=error,
        gate_frequency={k: v / (b * c) for k, v in gates.items()},
        mse_by_lead=by_lead,
    )


@torch.no_grad()
def paths(model, series):
    """Run interleaved latency blocks on resident inputs, with one reference graph."""
    model.eval()

    def run(path, x):
        x = x.clone()
        if path == "unfused":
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
            return model._forward_unfused(len(x), x.shape[-1], 144, 72, *p)
        if path == "fused_uncached":
            model._eval_cache = model._eval_cache_key = None
        return model._forward_core(x)

    def sync():
        if series.is_cuda:
            torch.cuda.synchronize(series.device)

    w = windows(series, 144)[:, :720]
    names = ["unfused", "fused_uncached", "fused_cached"]
    error = {k: [0.0, 0.0] for k in names[:-1]}
    for g in w.split(16 if w.shape[-1] > 1000 else 32):
        x = g.contiguous()
        ref = run(names[-1], x)
        if not torch.isfinite(ref).all():
            raise FloatingPointError("invalid reference output")
        for name, v in error.items():
            diff = (run(name, x) - ref).abs()
            if not torch.isfinite(diff).all():
                raise FloatingPointError(name)
            v[0] = max(v[0], diff.max().item())
            v[1] = max(v[1], (diff / (1 + ref.abs())).max().item())
    timings = {}
    for b in (1, 32):
        if len(w) < b:
            raise ValueError("not enough development windows")
        x = w[:b].contiguous()
        for name in names:
            for _ in range(20):
                run(name, x)
        sync()
        samples = {k: [] for k in names}
        for block in range(30):
            order = names[block % 3 :] + names[: block % 3]
            if block % 2:
                order.reverse()
            for name in order:
                for _ in range(3):
                    run(name, x)
                sync()
                ms = []
                for _ in range(10):
                    start = time.perf_counter_ns()
                    run(name, x)
                    sync()
                    ms.append((time.perf_counter_ns() - start) / 1e6)
                samples[name].append(ms)
        timings[str(b)] = {
            k: dict(blocks_ms=v, p50_p95_ms=np.percentile(v, [50, 95]).tolist())
            for k, v in samples.items()
        }
    return dict(max_absolute_and_scaled_errors=error, latency=timings)
