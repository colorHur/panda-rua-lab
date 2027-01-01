"""CPU-only boundary tests. No base weights, simulator or GPU are needed."""
from concurrent.futures import ThreadPoolExecutor
import threading
from time import monotonic_ns
from types import SimpleNamespace
import unittest

from importlib.util import find_spec
if find_spec("torch") is None or find_spec("numpy") is None:
    raise unittest.SkipTest("optional CPU examples require PyTorch and NumPy")

import torch

from apprentice.state import State, TOOLS
from service import Closed, Expired
from .benchmark import GAP_NS, schedule, summarize
from .scorer import GraphScorer


class Tokenizer:
    @staticmethod
    def encode(text):
        return [int(x) for x in text]


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("slope", torch.arange(8, dtype=torch.float32))
        self.owners = set()
        self.release = threading.Event()
        self.started = threading.Event()

    def forward(self, ids, lengths):
        self.owners.add(threading.get_ident())
        if ids[0, 0] == 9:
            self.started.set()
            if not self.release.wait(3):
                raise TimeoutError("test gate")
        return ids.sum(dim=1, keepdim=True) * self.slope + lengths[:, None]


class GraphBoundaryTests(unittest.TestCase):
    def test_cpu_fallback_is_serial_and_only_reads_text(self):
        m = Tiny()
        prompts = [str(i) for i in range(1, 90) if str(i)[0] != "9"]
        with GraphScorer(m, Tokenizer(), "cpu", capacity=8) as score, ThreadPoolExecutor(6) as pool:
            jobs = [pool.submit(score, SimpleNamespace(text=t)) for t in prompts]
            outputs = [j.result(timeout=3) for j in jobs]
            self.assertEqual(len(m.owners), 1)
            self.assertNotIn(threading.get_ident(), m.owners)
            for t, out in zip(prompts, outputs, strict=True):
                self.assertEqual(out, [sum(map(int, t)) * i + len(t) for i in range(8)])
            self.assertEqual(score.stats(), dict(lengths=[], eager=len(prompts), replays=0))

    def test_expired_work_cannot_answer_next_call(self):
        m = Tiny()
        with GraphScorer(m, Tokenizer(), "cpu") as score, ThreadPoolExecutor(2) as pool:
            late = pool.submit(score, SimpleNamespace(text="99"),
                               deadline_ns=monotonic_ns()+150_000_000)
            self.assertTrue(m.started.wait(1))
            with self.assertRaises(Expired):
                late.result(timeout=1)
            nxt = pool.submit(score, SimpleNamespace(text="31"))
            m.release.set()
            self.assertEqual(nxt.result(timeout=2), [4*i+2 for i in range(8)])

    def test_signature_and_bad_input(self):
        m = Tiny()
        with GraphScorer(m, Tokenizer(), "cpu") as score:
            with self.assertRaises(ValueError):
                score(SimpleNamespace(text=""))
            with self.assertRaises(ValueError):
                score(SimpleNamespace(text="0"*257))
            m.slope.add_(1)
            with self.assertRaises(Closed):
                score(SimpleNamespace(text="1"))

    def test_audit_detects_even_signed_zero_disagreement(self):
        state = State("s", TOOLS, (), "start")
        states, lengths = {"k": state}, {"k": 85}
        rows = []
        t = 0
        for phase, key, arm in schedule(lengths):
            begin = t + (GAP_NS if phase == "sparse" else 0)
            rows.append(dict(phase=phase, key=key, arm=arm, shape=85,
                             signature=state.signature, logits=[float(i) for i in range(8)],
                             raw="ASK", masked="ASK", invalid=False, gap_ns=t,
                             begin_ns=begin, ready_ns=begin, received_ns=begin+10))
            t = begin + 10
        self.assertTrue(summarize(rows, states, lengths)["bitwise_exact"])
        rows[-1]["logits"][0] = -0.
        self.assertFalse(summarize(rows, states, lengths)["bitwise_exact"])
        rows[-1]["gap_ns"] += 1
        with self.assertRaises(ValueError):
            summarize(rows, states, lengths)
