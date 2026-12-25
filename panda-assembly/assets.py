"""Pinned PH assets. Importing never downloads or changes files."""

import os
import tempfile
import urllib.request
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
REV = "74fa018461f479cd9fd15b924a16103012096203"
BASE = (
    f"https://huggingface.co/datasets/robomimic/robomimic_datasets/resolve/{REV}/v1.5"
)
FILES = {
    "square": (
        51145256,
        "45d8cabb6d57a4c03e839aa5e4b3e58fb60fe8bd20e1951fec563a2abfd14951",
    ),
}


def source(task):
    return f"{BASE}/{task}/ph/low_dim_v15.hdf5"


def path(task):
    return (
        Path(os.environ.get("ASSEMBLY_DATA", HERE / "data"))
        / f"{task}-ph-low_dim_v15.hdf5"
    )


def check(task, p):
    size, target = FILES[task]
    with p.open("rb") as f:
        digest = sha256()
        for part in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(part)
    if p.stat().st_size != size or digest.hexdigest() != target:
        raise ValueError(f"Size or digest mismatch: {p}")


def fetch(task):
    dst = path(task)
    if dst.exists():
        check(task, dst)
        return
    dst.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as scratch:
        tmp = Path(scratch) / "download"
        with (
            urllib.request.urlopen(source(task), timeout=90) as stream,
            tmp.open("xb") as f,
        ):
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                f.write(block)
                if f.tell() > FILES[task][0]:
                    raise ValueError("Oversize response")
        check(task, tmp)
        os.link(tmp, dst)


if __name__ == "__main__":
    fetch("square")
    print("Square PH verified", FILES["square"][1])
