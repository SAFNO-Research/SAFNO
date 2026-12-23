"""CPU regression checks. These constructed inputs carry no benchmark claims."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from safno import SAFNO, build
from safno.data import TRACES, Trace, read_bytedance, select_materna
from safno.protocol import windows, fit, evaluate, rates


class ForecastTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20)
        torch.set_num_threads(2)

    def test_models_shapes_and_updates(self):
        for h in (144, 288):
            x = torch.randn(2, 5 * h, 3)
            for omit, size in [
                (None, 24616),
                ("M1", 23266),
                ("M2", 4781),
                ("M3", 22181),
                ("M4", 24178),
            ]:
                model = build(h, omit=omit)
                self.assertEqual(sum(p.numel() for p in model.parameters()), size)
                prediction = model(x)
                self.assertEqual(prediction.shape, (2, h, 3))
                optim = torch.optim.Adam(model.parameters(), lr=0.001)
                before = [p.detach().clone() for p in model.parameters()]
                prediction.square().mean().backward()
                for name, p in model.named_parameters():
                    self.assertIsNotNone(p.grad, name)
                    self.assertTrue(torch.isfinite(p.grad).all().item(), name)
                optim.step()
                self.assertTrue(any(not torch.equal(q, p) for q, p in zip(before, model.parameters())))
                with torch.inference_mode():
                    pred = model.eval()(x)
                self.assertTrue(torch.isfinite(pred).all().item())

    def test_fused_cache_and_equivariance(self):
        for h in (144, 288):
            x = torch.randn(2, 5 * h, 5)
            order = [4, 0, 3, 1, 2]
            model = SAFNO(h).eval()
            # Enabling gradients selects the uncached evaluation graph.
            expected = model(x).detach()
            with torch.no_grad():
                actual = model(x)
                torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-5)
                torch.testing.assert_close(
                    model(x[:, :, order]), actual[:, :, order], rtol=2e-5, atol=1e-5
                )
                torch.testing.assert_close(model(x), actual, rtol=0, atol=0)
                model.lvl_day_logits[0].add_(3.0)
                changed = model(x)
                self.assertFalse(torch.equal(actual, changed))
                other = build(h).eval()
                other.load_state_dict(model.state_dict(), strict=True)
                torch.testing.assert_close(changed, other(x))
                constant = model(torch.zeros_like(x))
                self.assertTrue(torch.isfinite(constant).all().item())

    def test_fixed_weight_paths(self):
        from safno.diagnostics import switches
        from safno.interventions import CONFIGS

        net = build().eval()
        x = torch.randn(870, 5)
        result = switches(net, x, 4)
        self.assertEqual(result["origins"], 7)
        self.assertEqual(set(result["mse_by_lead"]), set(CONFIGS))
        self.assertLess(result["max_all_on_error"], 1e-5)
        self.assertTrue(all(0 <= p <= 1 for p in result["gate_frequency"].values()))
        self.assertNotEqual(result["mse_by_lead"]["full"], result["mse_by_lead"]["M3_boundary_off"])

    def test_invalid_calls(self):
        with self.assertRaises(ValueError):
            build(143)
        with self.assertRaises(ValueError):
            build(144, omit="M5")
        with self.assertRaises(ValueError):
            build()(torch.ones(2, 719, 3))
        with self.assertRaises(TypeError):
            build()(torch.ones(2, 720, 3, dtype=torch.float64))

    def test_windows_and_splits(self):
        expected = [
            (1555, 203, 549),
            (750, 88, 318),
            (4579, 635, 1413),
            (3773, 520, 1182),
            (4118, 549, 1384),
            (4522, 606, 1499),
            (5530, 750, 1787),
        ]
        for spec, counts in zip(TRACES.values(), expected):
            x = torch.arange(spec.slots).view(-1, 1)
            h, (tr, tv) = spec.horizon, spec.boundaries
            for lo, hi, n in zip([5 * h, tr, tv], [tr, tv, spec.slots], counts):
                w = windows(x[lo - 5 * h : hi], h)
                self.assertEqual(len(w), n)
                self.assertEqual(w[0, 5 * h, 0].item(), lo)
                self.assertEqual(w[-1, -1, 0].item(), hi - 1)
                self.assertTrue(torch.all(w[:, 5 * h, 0] == w[:, 5 * h - 1, 0] + 1))

    def test_prefix_only_selection(self):
        a = np.ones((120, 4))
        a[0, 0] = np.nan
        a[10:13, 1] = np.nan
        a[10:12, 2] = np.nan
        a[99, 3] = 42.0
        a[100:, 3] = np.nan
        values, observed, keep = select_materna(a, 100)
        self.assertEqual(keep.tolist(), [False, False, True, True])
        self.assertTrue((values[100:, 1] == 42.0).all())
        self.assertFalse(observed[100:, 1].any())
        self.assertFalse(observed[10, 0])

    def test_csv_alignment(self):
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "sample.csv"
            text = "date,data,cols\n" + "".join(
                f"2025-01-01 00:{10 * t}:00,{i + t},{i}\n" for i in (7, 4) for t in (1, 2, 3)
            )
            file.write_text(text)
            spec = Trace(3, 2, 144, 0, 0)
            x, mask, ids = read_bytedance(file, spec)
            self.assertEqual(ids.tolist(), ["7", "4"])
            self.assertEqual(x[0].tolist(), [8.0, 5.0])
            self.assertTrue(mask.all())
            file.write_text(text.replace("00:20:00,6", "00:21:00,6"))
            with self.assertRaises(ValueError):
                read_bytedance(file, spec)

    def test_metric_denominators_and_partial_batch(self):
        class Zero(torch.nn.Module):
            def forward(self, x):
                return torch.zeros_like(x[:, :144])

        n, c, cut = 144 + 32, 3, 720
        x = np.zeros((cut + n, c))
        x[cut:, 0] = 6.0
        x[cut:, 2] = -2.0
        valid = np.ones_like(x, dtype=bool)
        valid[cut:, 2] = False
        rec = evaluate(
            Zero(), "SAFNO", x, valid, np.zeros(c), np.array([3.0, 1.0, 2.0]), cut, 144, "cpu"
        )
        self.assertEqual(rec["origins"], 33)
        self.assertEqual(rec["all"]["elements"], 33 * 144 * c)
        self.assertEqual(rec["observed"]["elements"], 33 * 144 * 2)
        self.assertAlmostEqual(rec["all"]["mse"], 5 / 3)
        self.assertAlmostEqual(rec["all"]["mae"], 1.0)
        self.assertAlmostEqual(rec["all"]["smape"], 400 / 3)
        self.assertAlmostEqual(rec["observed"]["smape"], 100.0)
        self.assertEqual(rec["mse_by_channel"], [4.0, 0.0, 1.0])
        np.testing.assert_array_equal(rates(np.array([-1.0, 0.0, 0.099, 2.0]), 1), [0, 0, 1, 40])

    def test_small_fit_and_reload(self):
        rng = np.random.default_rng(42)
        tr = 6 * 144 + 2
        x = rng.normal(size=(tr + 144 + 1, 3))
        mask = np.ones_like(x, dtype=bool)
        mu, sd = x[:tr].mean(0), x[:tr].std(0)
        state, history = fit(build(), "SAFNO", x, mask, mu, sd, tr, 144, "cpu", 42, epochs=2)
        self.assertEqual(state["epoch"], min(history, key=lambda r: r["dev_mse"])["epoch"])
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "checkpoint.pt"
            torch.save(state, file)
            net = build()
            net.load_state_dict(
                torch.load(file, map_location="cpu", weights_only=True)["weights"], strict=True
            )
            score = evaluate(net, "SAFNO", x, mask, mu, sd, tr, 144, "cpu", dev=True)
            self.assertAlmostEqual(score["all"]["mse"], min(r["dev_mse"] for r in history), places=6)


if __name__ == "__main__":
    unittest.main()
