"""CPU smoke checks for the published modules. All inputs and weights are synthetic."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from importlib.util import find_spec
if find_spec("torch") is None or find_spec("numpy") is None:
    raise unittest.SkipTest("optional CPU examples require PyTorch and NumPy")

import torch
from torch import nn

from apprentice.adapter import attach, detach, trainables, read_adapter
from apprentice.common import Data
from apprentice.fit import Cache, objective, train
from apprentice.state import TOOLS, State, pick
from reward.learn import loss


class MockModel(nn.Module):
    """One block with the projection shapes used in the adapter count check."""
    def __init__(self):
        super().__init__()
        block = nn.Module()
        block.q_proj = nn.Linear(1024, 2048, bias=False)
        block.v_proj = nn.Linear(1024, 1024, bias=False)
        self.layers = nn.ModuleList([block])
        self.tool_head = nn.Linear(1024, 8, bias=False)
        self.requires_grad_(False)

    def prefix(self, batch):
        return torch.nn.functional.one_hot(batch, num_classes=1024).float()

    def tail(self, hidden, lengths):
        x = hidden[torch.arange(len(lengths)), lengths - 1]
        block = self.layers[-1]
        return block.q_proj(x)[:, :1024] + block.v_proj(x)


class Core(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)

    def test_adapters_start_at_zero_and_keep_backbone_frozen(self):
        model = MockModel()
        x = torch.randn(2, 1024)
        before = model.tool_head(x)
        attach(model, "qvh")
        self.assertTrue(torch.equal(before, model.tool_head(x)))
        self.assertEqual(sum(t.numel() for t in trainables(model).values()), 49216)
        self.assertEqual(len(trainables(model)), 6)
        detach(model)
        self.assertFalse(trainables(model))

    def test_mask_and_objective(self):
        choices = ("ASK", "SCAN")
        self.assertEqual(pick([1, 0, 0, 0, 9, 0, 0, 1], choices), "SCAN")
        with self.assertRaises(ValueError):
            pick([0]*8, ())
        q = torch.zeros((1, 8), requires_grad=True)
        mask = torch.tensor([[t in choices for t in TOOLS]])
        value = objective(q, mask, torch.tensor([0]))
        self.assertAlmostEqual(float(value.detach()), .7*torch.log(torch.tensor(2.)).item()
                               + .3*torch.log(torch.tensor(8.)).item(), places=6)
        value.backward()
        self.assertTrue(torch.isfinite(q.grad).all())

    def test_one_cpu_update_and_checkpoint(self):
        sample = lambda s: State(s, ("SCAN", "ASK"), (), "start")
        model = MockModel()
        tok = SimpleNamespace(encode=lambda s: [int(i) for i in s], pad_id=0)
        def cache(a, b, name):
            rows = Data([sample(a), sample(b)], [0, 7], [name+"-0", name+"-1"],
                        [0, 7], [False, False])
            return Cache(model, tok, rows, "cpu")
        tr, va = cache("23","1","train"), cache("4","56","val")
        with TemporaryDirectory() as root:
            result = train(model, tr, va, "qvh", 9, Path(root), dict(tools=list(TOOLS)), epochs=1)
            saved = read_adapter(Path(root)/"qvh-9.pt")
            self.assertEqual(result["params"], 49216)
            self.assertTrue(any(v.abs().sum() > 0 for k,v in saved["delta"].items()
                                if k.endswith(".right")))
            self.assertFalse(trainables(model))

    def test_first_action_gradient(self):
        logits = torch.zeros(1, 4, requires_grad=True)
        rewards = torch.tensor([[1., 0., 0., 0.]])
        exact,_ = loss(logits, logits.detach(), rewards, "exact")
        exact.backward()
        self.assertTrue(torch.allclose(logits.grad, torch.tensor([[-3.,1.,1.,1.]])/16))
        logits.grad = None
        sampled,_ = loss(logits, logits.detach(), rewards, "sampled",
                         baseline=.5, generator=torch.Generator().manual_seed(19))
        sampled.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertAlmostEqual(float(logits.grad.sum()), 0., places=6)


if __name__ == "__main__":
    unittest.main()
