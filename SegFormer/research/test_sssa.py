"""Synthetic local tests and server Smoke assertions for S-SSA."""
from collections import Counter
from contextlib import ExitStack
import unittest

import torch
from torch import nn

from sssa_stem import MODES, SSSAStem


def verify_gradients(stem):
    modules = (stem.rgb, stem.msi.spectral[:3], stem.msi.spectral[3], stem.msi.project,
               stem.thermal, *stem.fusion)
    for module in modules:
        parameters = list(module.parameters())
        assert all(p.grad is not None and p.grad.isfinite().all() for p in parameters), type(module)
        assert any(torch.count_nonzero(p.grad) for p in parameters), type(module)
    for attention in (stem.msi.spectral[3], *(block[1] for block in stem.fusion)):
        for part in (attention.channel, attention.spatial):
            assert any(torch.count_nonzero(p.grad) for p in part.parameters()), type(part)


@torch.inference_mode()
def verify_modes(model, x):
    model.eval()
    stem = model if isinstance(model, SSSAStem) else model.segformer.encoder.patch_embeddings[0].proj
    expected_shape = (len(x), 32, x.shape[-2] // 4, x.shape[-1] // 4)
    before = {name: p.clone() for name, p in model.state_dict().items()}
    implicit = model(x) if model is stem else model(x).logits
    for mode, active in MODES.items():
        calls = Counter()
        captured = []
        with ExitStack() as stack:
            for name in MODES["full"]:
                def hook(_module, _inputs, output, key=name):
                    assert output.shape == expected_shape
                    calls[key] += 1
                h = getattr(stem, name).register_forward_hook(hook)
                stack.callback(h.remove)
            h = stem.fusion.register_forward_pre_hook(lambda _module, args: captured.append(args[0]))
            stack.callback(h.remove)
            output = stem(x, mode=mode) if model is stem else model.ablated_logits(x, mode)
        assert calls == Counter(active)
        assert len(captured) == 1
        feats = captured[0].split(32, dim=1)
        assert all(t.shape == expected_shape and t.dtype == feats[0].dtype and t.device == x.device for t in feats)
        assert all(not torch.count_nonzero(t) for name, t in zip(MODES["full"], feats) if name not in active)
        assert output.shape == implicit.shape and output.isfinite().all()
        if model is stem:
            assert output.shape == expected_shape
        if mode == "full":
            torch.testing.assert_close(output, implicit, rtol=0, atol=0)
    again = model(x) if model is stem else model(x).logits
    torch.testing.assert_close(again, implicit, rtol=0, atol=0)
    assert all(torch.equal(before[name], p) for name, p in model.state_dict().items())


class StemTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_modes_and_state(self):
        verify_modes(SSSAStem(), torch.randn(2, 19, 32, 48))

    def test_full_resolution_geometry(self):
        # Meta tensors verify dimensions at the real resolution without allocating full MSI activations.
        model = SSSAStem().to("meta").eval()
        with torch.inference_mode():
            for mode in MODES:
                output = model(torch.empty(2, 19, 512, 768, device="meta"), mode=mode)
                self.assertEqual(tuple(output.shape), (2, 32, 128, 192))

    def test_gradients_and_optimizer(self):
        from losses import segmentation_terms
        torch.manual_seed(42)
        model = nn.Sequential(SSSAStem(), nn.Conv2d(32, 2, 1))
        optimizer = torch.optim.AdamW(model.parameters(), lr=6e-5, weight_decay=.01)
        self.assertEqual({id(p) for p in model.parameters()}, {id(p) for g in optimizer.param_groups for p in g["params"]})
        logits = model(torch.randn(2, 19, 32, 48))
        gt = torch.rand(2, 8, 12) > .7
        loss = segmentation_terms(logits, gt, "focal-dice", gamma=2)[0]
        self.assertTrue(loss.isfinite())
        loss.backward()
        verify_gradients(model[0])

    def test_reject_training_ablation(self):
        x = torch.randn(2, 19, 32, 32)
        with self.assertRaises(ValueError):
            SSSAStem().eval()(x, mode="no_msi")
        with torch.inference_mode(), self.assertRaises(ValueError):
            SSSAStem()(x, mode="rgb_only")

    def test_transfer_rejects_changed_shared_tensors(self):
        from sssa_experiment import PROJECTION, verify_transfer
        source = {PROJECTION: torch.ones(1), PROJECTION.replace("weight", "bias"): torch.ones(1),
                  "shared.weight": torch.zeros(1)}
        target = {"shared.weight": torch.zeros(1), PROJECTION.replace("weight", "rgb.0.weight"): torch.ones(1)}
        verify_transfer(source, target)
        target["shared.weight"] += 1
        with self.assertRaises(ValueError):
            verify_transfer(source, target)


if __name__ == "__main__":
    unittest.main()
