"""Read the local Qwen3 Q8_0 GGUF without native runtime dependencies."""
from functools import lru_cache
from pathlib import Path
import os
import struct

import numpy as np
import regex

DEFAULT_PATH = Path(os.environ.get("PANDA_QWEN_GGUF", "Qwen3-0.6B-Q8_0.gguf")).expanduser()
TOOL_IDS = tuple(range(32, 40))
_Q8 = np.dtype([("scale", "<f2"), ("q", "i1", (32,))])


class GGUF:
    """Restricted GGUF v3 reader. Only trusted local files and this architecture."""

    def __init__(self, path, vocab=False):
        self.path = Path(path)
        self.meta = {}
        self.tensors = {}
        with self.path.open("rb") as f:
            def read(fmt):
                return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

            def string():
                return f.read(read("Q")).decode("utf8")

            def value(t):
                if t == 8:
                    return string()
                if t == 9:
                    tt, n = read("I"), read("Q")
                    if not vocab and tt != 8:
                        f.seek(n * struct.calcsize("BbHhIif?  Qqd"[tt]), 1)
                        return None
                    if not vocab:
                        for _ in range(n):
                            f.seek(read("Q"), 1)
                        return None
                    return [value(tt) for _ in range(n)]
                return read("BbHhIif?  Qqd"[t])

            if f.read(4) != b"GGUF" or read("I") != 3:
                raise ValueError("expected GGUF v3")
            count, n_meta = read("Q"), read("Q")
            for _ in range(n_meta):
                k = string()
                self.meta[k] = value(read("I"))
            for _ in range(count):
                name = string()
                shape = tuple(read("Q") for _ in range(read("I")))[::-1]
                self.tensors[name] = shape, read("I"), read("Q")
            a = self.meta.get("general.alignment", 32)
            self.offset = (f.tell() + a - 1) // a * a
        expected = {
            "general.architecture": "qwen3", "qwen3.block_count": 28,
            "qwen3.embedding_length": 1024, "qwen3.feed_forward_length": 3072,
            "qwen3.attention.head_count": 16, "qwen3.attention.head_count_kv": 8,
            "qwen3.attention.key_length": 128, "qwen3.attention.value_length": 128,
            "tokenizer.ggml.pre": "qwen2",
        }
        if any(self.meta.get(k) != v for k, v in expected.items()) or count != 310:
            raise ValueError("requires the tied-embedding Qwen3 0.6B Q8_0 model")
        if self.tensors["token_embd.weight"][:2] != ((151936, 1024), 8):
            raise ValueError("unexpected token embedding")

    def floats(self, name):
        shape, typ, off = self.tensors[name]
        if typ != 0:
            raise ValueError(f"{name} must be F32")
        return np.fromfile(self.path, dtype="<f4", count=int(np.prod(shape)),
                           offset=self.offset + off).reshape(shape)

    def chunks(self, name, indices=None):
        """Yield fp32 row blocks, never a full dequantized embedding."""
        (rows, width), typ, off = self.tensors[name]
        if typ != 8 or width % 32:
            raise ValueError(f"{name} must be Q8_0")
        stride = width // 32 * _Q8.itemsize
        with self.path.open("rb") as f:
            def block(i, n):
                if i < 0 or i + n > rows:
                    raise IndexError(i)
                f.seek(self.offset + off + i * stride)
                q = np.frombuffer(f.read(n * stride), dtype=_Q8)
                return np.multiply(q["scale"][:, None], q["q"],
                                   dtype=np.float32).reshape(n, width)

            if indices is None:
                for i in range(0, rows, 1024):
                    yield i, block(i, min(1024, rows - i))
            else:
                for j, i in enumerate(indices):
                    yield j, block(i, 1)


# Qwen2/3 splits numbers one digit at a time, before byte-level BPE.
_PIECES = regex.compile(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_VISIBLE = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
_ESCAPES = {b: chr(256 + i) for i, b in enumerate(sorted(set(range(256)) - _VISIBLE))}


class Tokenizer:
    """Raw UTF-8 prompts, no BOS, chat template, or control-token parsing."""

    def __init__(self, path=DEFAULT_PATH):
        meta = GGUF(path, vocab=True).meta
        self.vocab = {s: i for i, s in enumerate(meta["tokenizer.ggml.tokens"])}
        self.ranks = {s: i for i, s in enumerate(meta["tokenizer.ggml.merges"])}
        self.pad_id = self.pad_token_id = meta["tokenizer.ggml.padding_token_id"]
        self.tool_ids = [self.vocab[c] for c in "ABCDEFGH"]
        if tuple(self.tool_ids) != TOOL_IDS:
            raise ValueError("unexpected tool IDs")

    @lru_cache(maxsize=8192)
    def _encode_piece(self, piece):
        parts = [_ESCAPES.get(b, chr(b)) for b in piece.encode()]
        while len(parts) > 1:
            rank, i = min((self.ranks.get(a + " " + b, float("inf")), i)
                          for i, (a, b) in enumerate(zip(parts, parts[1:])))
            if rank == float("inf"):
                break
            parts[i:i + 2] = [parts[i] + parts[i + 1]]
        return tuple(self.vocab[s] for s in parts)

    def encode(self, text):
        return [i for part in _PIECES.findall(text) for i in self._encode_piece(part)]
