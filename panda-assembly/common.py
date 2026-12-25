"""Experiment receipts and deterministic settings."""

import hashlib
import json
from pathlib import Path

import torch


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(p, obj):
    with Path(p).open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def read(p):
    return json.loads(p.read_text())


def configure():
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()
