"""Frozen Qwen3 decoder for eight restricted next-token logits."""
import torch
from torch import nn
from torch.nn import functional as F

from .gguf import DEFAULT_PATH, GGUF, TOOL_IDS


def _dense(gg, name, device, dtype, indices=None):
    rows, width = gg.tensors[name][0]
    w = torch.empty((rows if indices is None else len(indices), width),
                    device=device, dtype=dtype)
    for i, block in gg.chunks(name, indices):
        w[i:i + len(block)].copy_(torch.from_numpy(block))
    return w


def _linear(gg, name, device, dtype, indices=None):
    w = _dense(gg, name, device, dtype, indices)
    mod = nn.Linear(w.size(1), w.size(0), bias=False, device="meta")
    mod.weight = nn.Parameter(w, requires_grad=False)
    return mod


class _CPUEmbedding(nn.Module):
    """Read only used Q8 rows on CPU to keep host RAM bounded."""
    def __init__(self, gg, dtype):
        super().__init__()
        self.gg, self.dtype = gg, dtype

    def forward(self, ids):
        tokens, inverse = torch.unique(ids, return_inverse=True)
        w = _dense(self.gg, "token_embd.weight", "cpu", self.dtype, tokens.tolist())
        return F.embedding(inverse, w)


class _RMS(nn.Module):
    def __init__(self, gg, name, device):
        super().__init__()
        self.eps = gg.meta["qwen3.attention.layer_norm_rms_epsilon"]
        self.register_buffer("weight", torch.from_numpy(gg.floats(name)).to(device))

    def forward(self, x):
        y = x.float()
        return (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps)
                * self.weight).to(x.dtype)


def _rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


class Block(nn.Module):
    def __init__(self, gg, i, device, dtype):
        super().__init__()
        def proj(key):
            return _linear(gg, f"blk.{i}.{key}.weight", device, dtype)

        def norm(key):
            return _RMS(gg, f"blk.{i}.{key}.weight", device)

        self.q_proj, self.k_proj, self.v_proj = map(proj, ("attn_q", "attn_k", "attn_v"))
        self.o_proj = proj("attn_output")
        self.gate_proj, self.up_proj, self.down_proj = map(
            proj, ("ffn_gate", "ffn_up", "ffn_down"))
        self.input_norm, self.q_norm, self.k_norm, self.post_norm = map(
            norm, ("attn_norm", "attn_q_norm", "attn_k_norm", "ffn_norm"))

    def forward(self, x, cos, sin):
        y = self.input_norm(x)
        b, t, _ = y.shape
        q = self.q_norm(self.q_proj(y).view(b, t, 16, 128))
        k = self.k_norm(self.k_proj(y).view(b, t, 8, 128))
        v = self.v_proj(y).view(b, t, 8, 128)
        q, k = _rotate(q, cos, sin), _rotate(k, cos, sin)
        attn = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2).repeat_interleave(2, dim=1),
            v.transpose(1, 2).repeat_interleave(2, dim=1), is_causal=True)
        x = x + self.o_proj(attn.transpose(1, 2).reshape(b, t, -1))
        y = self.post_norm(x)
        return x + self.down_proj(F.silu(self.gate_proj(y)) * self.up_proj(y))


class ToolModel(nn.Module):
    tool_ids = TOOL_IDS

    def __init__(self, path, device, dtype):
        super().__init__()
        gg = GGUF(path)
        self.max_length = gg.meta["qwen3.context_length"]
        self.embed_tokens = (_CPUEmbedding(gg, dtype) if device.type == "cpu" else
                             nn.Embedding.from_pretrained(
                                 _dense(gg, "token_embd.weight", device, dtype), freeze=True))
        self.layers = nn.ModuleList(Block(gg, i, device, dtype) for i in range(28))
        self.norm = _RMS(gg, "output_norm.weight", device)
        self.tool_head = _linear(gg, "token_embd.weight", device, dtype, TOOL_IDS)
        base = gg.meta["qwen3.rope.freq_base"]
        self.register_buffer("inv_freq", base ** (-torch.arange(64, device=device).float() / 64))

    def _rope(self, x):
        n = x.shape[1]
        if not 1 <= n <= self.max_length:
            raise ValueError("sequence outside context length")
        pos = torch.arange(n, device=x.device, dtype=torch.float32)
        freq = torch.outer(pos, self.inv_freq).view(1, n, 1, 64)
        return freq.cos().to(x.dtype), freq.sin().to(x.dtype)

    def prefix(self, input_ids):
        """[B,T] ids -> [B,T,1024] activations after 27 frozen layers."""
        if input_ids.ndim != 2:
            raise ValueError("expected input_ids with shape [B,T]")
        x = self.embed_tokens(input_ids)
        rope = self._rope(x)
        for i in range(len(self.layers) - 1):
            x = self.layers[i](x, *rope)
        return x

    def tail(self, prefix, lengths=None):
        """Apply last layer then normalize the last real token (right padding only)."""
        x = self.layers[-1](prefix, *self._rope(prefix))
        if lengths is None:
            return self.norm(x[:, -1])
        lengths = torch.as_tensor(lengths, device=x.device, dtype=torch.long)
        if lengths.shape != (x.size(0),):
            raise ValueError("expected lengths with shape [B]")
        idx = (lengths - 1).view(-1, 1, 1).expand(-1, 1, x.size(-1))
        return self.norm(x.gather(1, idx).squeeze(1))

    def hidden(self, input_ids, lengths=None):
        return self.tail(self.prefix(input_ids), lengths)

    def forward(self, input_ids, lengths=None):
        return self.tool_head(self.hidden(input_ids, lengths)).float()


def load_model(device="cpu", dtype=torch.float16, path=DEFAULT_PATH):
    """Load frozen base directly on the requested device. No global grad changes."""
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("expected fp16, bf16 or fp32")
    return ToolModel(path, torch.device(device), dtype).eval()
