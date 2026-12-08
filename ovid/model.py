"""A small GPT, written out in full so you can read it top to bottom.

Modern ingredients (the same ones Llama uses), at toy scale:
  * RMSNorm instead of LayerNorm
  * rotary position embeddings (RoPE) instead of learned positions
  * SwiGLU feed-forward
  * tied input/output embeddings
  * a key/value cache so chatting is fast
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 4096
    block_size: int = 512
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.1

    def to_dict(self) -> dict:
        return asdict(self)


PRESETS: dict[str, dict] = {
    # name:   layers, heads, width, context     ~params (with a 4096 vocab)
    "tiny":   dict(n_layer=4,  n_head=4,  n_embd=128, block_size=256, dropout=0.0),   # ~2 M   CPU smoke test
    "small":  dict(n_layer=6,  n_head=6,  n_embd=384, block_size=512, dropout=0.1),   # ~13 M  MacBook Air M3
    "medium": dict(n_layer=10, n_head=8,  n_embd=512, block_size=512, dropout=0.1),   # ~34 M  Mac mini M5 Pro
    "large":  dict(n_layer=12, n_head=12, n_embd=768, block_size=512, dropout=0.1),   # ~91 M  long run on the Mac mini
}


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


def rope_tables(head_dim: int, max_len: int, device, base: float = 10000.0):
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(max_len, device=device).float()
    freqs = torch.outer(t, inv)                      # (T, hd/2)
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, hd); cos/sin: (T, hd/2)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.flatten(-2)


class Attention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head, self.hd = cfg.n_head, cfg.n_embd // cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x, cos, sin, past=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        q, k, v = (t.view(B, T, self.n_head, self.hd).transpose(1, 2) for t in (q, k, v))
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if past is not None:                          # decoding one token with cached keys/values
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=(past is None),
            dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y), (k, v)


class MLP(nn.Module):  # SwiGLU
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        hidden = int(8 * cfg.n_embd / 3 / 32) * 32 or 32
        self.gate = nn.Linear(cfg.n_embd, hidden, bias=False)
        self.up = nn.Linear(cfg.n_embd, hidden, bias=False)
        self.down = nn.Linear(hidden, cfg.n_embd, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.down(F.silu(self.gate(x)) * self.up(x)))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.n1, self.attn = RMSNorm(cfg.n_embd), Attention(cfg)
        self.n2, self.mlp = RMSNorm(cfg.n_embd), MLP(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin, past=None):
        a, kv = self.attn(self.n1(x), cos, sin, past)
        x = x + self.drop(a)
        x = x + self.mlp(self.n2(x))
        return x, kv


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.norm = RMSNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.head.weight = self.wte.weight              # tie embeddings
        self.drop = nn.Dropout(cfg.dropout)
        self.apply(self._init)
        for n, p in self.named_parameters():            # scale residual projections
            if n.endswith("proj.weight") or n.endswith("down.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * cfg.n_layer))
        self._rope: dict = {}

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _tables(self, device):
        key = str(device)
        if key not in self._rope:
            hd = self.cfg.n_embd // self.cfg.n_head
            self._rope[key] = rope_tables(hd, self.cfg.block_size + 1, device)
        return self._rope[key]

    def forward(self, idx, targets=None, past=None):
        """idx: (B,T) token ids.  targets: (B,T) with -100 where no loss.
        past: list of (k,v) per layer for one-token decoding.   -> logits, loss, new_past"""
        B, T = idx.shape
        cos_all, sin_all = self._tables(idx.device)
        off = 0 if past is None else past[0][0].size(2)
        assert off + T <= cos_all.size(0), "sequence longer than the model's context"
        cos, sin = cos_all[off:off + T], sin_all[off:off + T]
        x = self.drop(self.wte(idx))
        new_past = []
        for i, blk in enumerate(self.blocks):
            x, kv = blk(x, cos, sin, None if past is None else past[i])
            new_past.append(kv)
        x = self.norm(x)
        if targets is None:
            logits = self.head(x[:, -1:, :])             # only the last position is needed
            return logits, None, new_past
        logits = self.head(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
        return logits, loss, new_past

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=200, temperature=0.8, top_k=40, top_p=0.95,
                 repetition_penalty=1.1, stop_ids=(), on_token=None):
        """Sample continuations.  idx: (1,T) prompt.  Returns the list of new token ids."""
        self.eval()
        out: list[int] = []
        logits, _, past = self(idx[:, -(self.cfg.block_size - 1):])
        for _ in range(max_new_tokens):
            lg = logits[0, -1].float()
            if repetition_penalty != 1.0 and out:
                seen = torch.tensor(sorted(set(out[-64:])), device=lg.device)
                s = lg[seen]
                lg[seen] = torch.where(s > 0, s / repetition_penalty, s * repetition_penalty)
            if temperature <= 0:
                nxt = int(lg.argmax())
            else:
                lg = lg / temperature
                if top_k:
                    v, _ = torch.topk(lg, min(top_k, lg.numel()))
                    lg[lg < v[-1]] = -float("inf")
                probs = F.softmax(lg, dim=-1)
                if top_p < 1.0:
                    sp, si = torch.sort(probs, descending=True)
                    cut = (torch.cumsum(sp, 0) - sp) > top_p
                    sp[cut] = 0
                    probs = torch.zeros_like(probs).scatter_(0, si, sp)
                    probs = probs / probs.sum()
                nxt = int(torch.multinomial(probs, 1))
            if nxt in stop_ids:
                break
            out.append(nxt)
            if on_token:
                on_token(nxt)
            if past[0][0].size(2) + 1 >= self.cfg.block_size:
                break
            logits, _, past = self(torch.tensor([[nxt]], device=idx.device), past=past)
        return out
