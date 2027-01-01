"""Small checks and checkpoint helpers shared by the public PyTorch modules."""
import hashlib
import json
from dataclasses import dataclass

def require(condition, message):
    if not condition:
        raise ValueError(message)

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def save(path, record):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")

@dataclass
class Data:
    states: list
    labels: list
    keys: list
    rules: list
    fallbacks: list
