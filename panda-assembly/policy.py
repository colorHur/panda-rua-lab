"""Stage 4 direct policy. No stage labels, demonstration lookup, goal controller or clock input."""

from collections import deque

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch import nn

H = 8
SCALE = [0.5, 0.3, 0.5, 0.06, 0.06, 0.2, 1.0]


def features(prop, part, pin, initial):
    p = prop[:3].astype(float)
    w = Rotation.from_quat(prop[3:7])
    tilt = (w * Rotation.from_euler("x", np.pi).inv()).as_rotvec()
    gap = abs(prop[7] - prop[8])
    # The two rim marks locate the opposing tab and the hole. Coordinates are in metres.
    grasp = initial[:3] - 0.065 * np.array([np.cos(initial[3]), np.sin(initial[3]), 0])
    grasp[2] = 0.831
    local = np.arcsinh((p - grasp) / [0.012, 0.012, 0.025])
    rel = np.arcsinh((part[:3] - pin) / [0.008, 0.008, 0.03])
    return np.r_[
        (p - [0, 0.1, 0.92]) / [0.2, 0.07, 0.10],
        tilt / [0.12, 0.12, 0.6],
        (gap - 0.05) / 0.03,
        local,
        rel,
        part[3] / 0.6,
        (p[2] - part[2]) / 0.05,
        (tilt[2] - initial[3]) / 0.55,
    ].astype(np.float32)


class History:
    def __init__(self):
        self.q = deque(maxlen=6)
        self.pin = self.initial = self.last = None

    def add(self, prop, part, pin):
        if self.pin is None:
            if pin is None or part is None:
                raise ValueError("initial markers missing")
            self.pin = pin.copy()
            self.initial = part.copy()
        if part is not None:
            self.last = part.copy()
        x = features(prop, self.last, self.pin, self.initial)
        if not self.q:
            self.q.extend([x] * 5)
        self.q.append(x)
        return np.r_[x, self.q[0], self.q[-3]].astype(np.float32)


class PolicyNet(nn.Module):
    def __init__(self, inputs=48):
        super().__init__()
        self.register_buffer("scales", torch.tensor(SCALE))
        self.register_buffer("mu", torch.zeros(inputs))
        self.register_buffer("sd", torch.ones(inputs))
        self.register_buffer("angles", torch.arange(1, 9) * torch.pi)
        self.entry = nn.Linear(inputs + 7 * H + 16, 256)
        self.layers = nn.ModuleList(
            nn.Sequential(
                nn.LayerNorm(256), nn.Linear(256, 384), nn.SiLU(), nn.Linear(384, 256)
            )
            for _ in range(3)
        )
        self.out = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 7 * H))

    def forward(self, condition, noisy, t):
        phase = t[:, None] * self.angles
        c = ((condition - self.mu) / self.sd).clamp(-5, 5)
        h = self.entry(torch.cat([c, noisy.flatten(1), phase.cos(), phase.sin()], 1))
        for layer in self.layers:
            h = h + layer(h)
        return self.out(h).reshape(-1, H, 7)

    @torch.inference_mode()
    def sample(self, c, x):
        for j in range(6, 0, -1):
            t = torch.full((len(x),), j / 6, device=x.device)
            clean = self(c, x, t).clamp(-1.65, 1.65)
            a, b = np.cos(j * np.pi / 12), np.sin(j * np.pi / 12)
            a0, b0 = np.cos((j - 1) * np.pi / 12), np.sin((j - 1) * np.pi / 12)
            x = a0 * clean + b0 * (x - a * clean) / b
        return (x * self.scales).clamp(-1, 1)


def noise(seed, index):
    return torch.randn(
        1, H, 7, generator=torch.Generator().manual_seed(seed * 1000 + index)
    )


class Direct:
    def __init__(self, model, seed, take=4):
        self.model = model
        self.seed = seed
        self.take = take
        self.history = History()
        self.queue = deque()
        self.calls = 0
        self.reason = ""
        self.retries = 0
        self.phase = "diffusion"

    def act(self, prop, part, pin):
        c = self.history.add(prop, part, pin)
        if not self.queue:
            pred = self.model.sample(
                torch.from_numpy(c)[None], noise(self.seed, self.calls)
            )
            self.calls += 1
            self.queue.extend(pred[0, : self.take].numpy())
        return self.queue.popleft().copy()


class BC(PolicyNet):
    @torch.inference_mode()
    def sample(self, c, x):
        clean = self(c, torch.zeros_like(x), x.new_zeros(len(x))).clamp(-1.65, 1.65)
        return (clean * self.scales).clamp(-1, 1)
