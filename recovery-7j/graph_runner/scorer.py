"""Exact-shape CUDA graphs behind a bounded, single-owner queue."""
import threading
from time import monotonic_ns
import torch

from service import Worker, Expired

# Only lengths of active decisions in the fixed training panel.
DEFAULT_LENGTHS = (*range(85, 94), *range(98, 109))


def _signature(model):
    """Refuse accidental model swaps, including LoRA replacement or in-place loads."""
    return tuple((id(x), x.data_ptr(), x._version)
                 for group in (model.parameters(), model.buffers()) for x in group)


class _Backend:
    def __init__(self, model, device):
        self.device = torch.device(device)
        self.model = model
        self.signature = _signature(model)
        self.owner = self.stream = None
        self.graphs = {}
        self.replays = self.eager = 0

    def _capture(self, n):
        if n in self.graphs:
            raise ValueError("already captured")
        # Only synthetic IDs are used to acquire graph resources.
        x = torch.zeros((1, n), dtype=torch.long, device=self.device)
        length = torch.tensor([n], device=self.device)
        for _ in range(2):
            expected = self.model(x, length)
        self.stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=self.stream):
            out = self.model(x, length)
        graph.replay()
        if not torch.equal(out, expected) or not torch.isfinite(out).all().item():
            raise RuntimeError("graph self-check failed")
        # Keep required storage alive, including the length tensor referenced by gather.
        self.graphs[n] = (graph, x, length, out)
        out.zero_()
        self.stream.synchronize()

    @torch.no_grad()
    def __call__(self, task):
        if self.owner is None:
            self.owner = threading.get_ident()
        if self.owner != threading.get_ident() or self.signature != _signature(self.model):
            raise RuntimeError("worker ownership or model changed")
        operation, data = task
        if self.device.type == "cpu":
            return self._run(operation, data)
        with torch.cuda.device(self.device):
            if self.stream is None:
                self.stream = torch.cuda.Stream(device=self.device)
            with torch.cuda.stream(self.stream):
                return self._run(operation, data)

    def _run(self, operation, data):
        if operation == "prepare":
            self._capture(data)
            return (0.,) * 8
        if operation != "score":
            raise ValueError("unknown operation")
        n = len(data)
        ids = torch.tensor([data], dtype=torch.long, device=self.device)
        if n not in self.graphs:
            length = torch.tensor([n], device=self.device)
            values = self.model(ids, length)[0].cpu().tolist()
            self.eager += 1
            return values
        graph, x, _length, out = self.graphs[n]
        x.copy_(ids)
        graph.replay()
        # Read an independent copy, then clear all reusable public I/O storage.
        copy = out[0].clone()
        x.zero_()
        out.zero_()
        result = copy.cpu().tolist()
        self.replays += 1
        return result


class GraphScorer:
    """Actor-compatible. Construct away from live requests; never mutate its weights.

    The caller tokenizes text only. One worker owns the CUDA stream and static buffers.
    Uncaptured shapes use exact eager inference. The outer scheduler retains dispatch.
    """
    def __init__(self, model, tok, device, *, lengths=DEFAULT_LENGTHS, capacity=2):
        self.tok = tok
        self._backend = _Backend(model, device)
        dev = self._backend.device
        if dev.type not in ("cpu", "cuda"):
            raise ValueError("expected CPU or CUDA")
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        self._lane = Worker(self._backend, capacity=capacity, watchdog_ms=15000)
        try:
            if dev.type == "cuda":
                self.prepare(lengths)
        except BaseException:
            self.close()
            raise

    def prepare(self, lengths):
        """Cold preparation only, with no other CUDA work running in the process."""
        lengths = tuple(lengths)
        if any(type(n) is not int or not 1 <= n <= 256 for n in lengths):
            raise ValueError("bad capture length")
        if self._backend.device.type != "cuda":
            raise ValueError("capture requires CUDA")
        for n in lengths:
            self._lane.request(("prepare", n), "capture")

    def __call__(self, state, *, deadline_ns=None):
        tokens = tuple(self.tok.encode(state.text))
        if not 1 <= len(tokens) <= 256:
            raise ValueError("unexpected length")
        receipt = self._lane.request(("score", tokens), "score", deadline_ns=deadline_ns)
        if deadline_ns is not None and monotonic_ns() >= deadline_ns:
            raise Expired("late graph response")
        return list(receipt.logits)

    def stats(self):
        b = self._backend
        return dict(lengths=sorted(b.graphs), replays=b.replays, eager=b.eager)

    def close(self):
        self._lane.close(timeout=15)
        self._backend.graphs.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
