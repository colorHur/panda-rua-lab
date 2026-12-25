"""Imitate successful trajectories with a feature-conditioned action diffusion model."""

import copy
import json
import time

import numpy as np
import torch

from assets import HERE
from common import configure, read, save, sha
from policy import BC, H, History, PolicyNet


def examples(folder):
    xs, ys, ids = [], [], []
    for r in read(folder / "complete.json")["records"]:
        if not r["accepted"]:
            continue
        p = folder / (r["name"] + ".npz")
        assert sha(p) == r["sha256"]
        ids.append((p.name, sha(p)))
        hist = History()
        with np.load(p) as f:
            u, v, a = f["proprio"], f["vision"], f["actions"]
        for j, (prop, z) in enumerate(zip(u, v)):
            part = z[:4] if np.isfinite(z[:4]).all() else None
            pin = z[4:] if np.isfinite(z[4:]).all() else None
            xs.append(hist.add(prop, part, pin))
            ys.append(a[np.minimum(j + np.arange(H), len(a) - 1)])
    return np.array(xs), np.array(ys, np.float32), ids


def train(out, data, method, steps=6000, seed=410, aug=0.012):
    start = time.monotonic()
    out.mkdir(exist_ok=False)
    configure()
    torch.manual_seed(seed)
    x, y, ids = data
    cls = {"bc": BC, "diffusion": PolicyNet}[method]
    net = cls(x.shape[1]).cuda()
    x = torch.from_numpy(x).cuda()
    y = torch.from_numpy(y).cuda() / net.scales
    net.mu.copy_(x.mean(0))
    net.sd.copy_(x.std(0).clamp_min(0.08))
    ema = copy.deepcopy(net).requires_grad_(False).eval()
    cfg = dict(
        seed=seed,
        batch=256,
        lr=0.0006,
        aug=aug,
        steps=steps,
        ema=0.995,
        schedule="cosine",
        method=method,
        sampling=1 if method == "bc" else 6,
        rows=len(x),
        dim=x.shape[1],
        sources={k: sha(HERE / k) for k in ["policy.py", "train.py", "vision.py"]},
        data=ids,
        torch=str(torch.__version__),
        device=torch.cuda.get_device_name(),
    )
    save(out / "config.json", cfg)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0006, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-5)
    running = 0.0
    for step in range(1, steps + 1):
        ix = torch.randint(len(x), (256,), device="cuda")
        c = x[ix] + torch.randn_like(x[ix]) * net.sd * aug
        target = y[ix]
        t = (torch.rand(len(c), device="cuda") * 1.3).clamp(0.01, 1.0)
        theta = t[:, None, None] * (torch.pi / 2)
        xt = target * theta.cos() + torch.randn_like(target) * theta.sin()
        # Keep identical RNG consumption for both methods. Regression gets no target hints.
        if method == "bc":
            xt, t = torch.zeros_like(xt), torch.zeros_like(t)
        pred = net(c, xt, t)
        loss = (pred - target).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 0.005)
            running += loss.detach()
        if step % 500 == 0:
            row = dict(
                step=step, mse=running.item() / 500, seconds=time.monotonic() - start
            )
            print(row, flush=True)
            with (out / "training.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            running = 0.0
    torch.save(ema.state_dict(), out / "ema.pt")
    other = cls(x.shape[1]).cuda().eval()
    other.load_state_dict(
        torch.load(out / "ema.pt", map_location="cuda", weights_only=True)
    )
    assert torch.equal(ema.sample(c, xt), other.sample(c, xt))
    save(
        out / "complete.json",
        dict(
            seconds=time.monotonic() - start,
            steps=steps,
            checkpoint=sha(out / "ema.pt"),
            reload_exact=True,
            parameters=sum(k.numel() for k in net.parameters()),
        ),
    )


def load(folder):
    cfg = read(folder / "config.json")
    meta = read(folder / "complete.json")
    assert meta["reload_exact"] and sha(folder / "ema.pt") == meta["checkpoint"]
    assert all(sha(HERE / k) == s for k, s in cfg["sources"].items())
    cls = {"bc": BC, "diffusion": PolicyNet}[cfg["method"]]
    model = cls(cfg["dim"])
    model.load_state_dict(
        torch.load(folder / "ema.pt", map_location="cpu", weights_only=True)
    )
    return model.eval().requires_grad_(False)
