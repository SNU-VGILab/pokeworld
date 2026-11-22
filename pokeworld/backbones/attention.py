"""The attention baseline (window attention): every block attends jointly over all frame tokens of the last `window`
ticks, with 3D rotary positions (tick, row, column; Wan 2.1's channel split) and RMS-normalized queries and keys. Ticks
are generated `chunk_ticks` at a time: attention is bidirectional within a chunk and causal across chunks, as in training
(where a clip runs in one pass under the same mask, with flex attention). The memory is each block's rotary keys and
values of the window.
"""
import functools
import math

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from ..model import WorldModel, modulate, timestep_embedding

SDPA_BACKENDS = [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]


def rotary(positions, dim, theta=10_000.0):
    """positions (L,) -> (L, dim // 2, 2) [cos, sin], angles in float64."""
    inv = theta ** (-torch.arange(0, dim, 2, device=positions.device, dtype=torch.float64) / dim)
    angle = positions[:, None].double() * inv
    return torch.stack([angle.cos(), angle.sin()], dim=-1)


def rotary_3d(ticks, h, w, head_dim, theta=10_000.0):
    """Frequencies of the frame tokens of `ticks` (tick-major, tokens row-major) -> (len(ticks) * h * w, head_dim // 2, 2).
    The head dimension d is split into tick | row | column bands of d - 4(d // 6) | 2(d // 6) | 2(d // 6) channels."""
    d, t, dev = head_dim, len(ticks), ticks.device
    dt, ds = d - 4 * (d // 6), 2 * (d // 6)
    ft = rotary(ticks, dt, theta)[:, None, None].expand(t, h, w, -1, -1)
    fh = rotary(torch.arange(h, device=dev), ds, theta)[None, :, None].expand(t, h, w, -1, -1)
    fw = rotary(torch.arange(w, device=dev), ds, theta)[None, None, :].expand(t, h, w, -1, -1)
    return torch.cat([ft, fh, fw], dim=-2).reshape(t * h * w, d // 2, 2)


def apply_rotary(x, freqs):
    """x (B, L, H, D): channel pairs (2i, 2i + 1) rotated by freqs (L, D // 2, 2), in fp32."""
    b, n, h, d = x.shape
    xf = x.float().reshape(b, n, h, d // 2, 2)
    a, c = xf[..., 0], xf[..., 1]
    cos = freqs[..., 0].reshape(1, n, 1, d // 2).to(a.dtype)
    sin = freqs[..., 1].reshape(1, n, 1, d // 2).to(a.dtype)
    return torch.stack([a * cos - c * sin, a * sin + c * cos], dim=-1).reshape(x.shape).type_as(x)


def block_causal_mask(ticks, n, chunk, window, device):
    """Flex-attention mask over the tokens of `ticks` ticks (n per tick; padded to a multiple of 128): bidirectional
    within a chunk of `chunk` ticks, causal across chunks, at most `window` ticks back; every token also sees itself."""
    from torch.nn.attention.flex_attention import create_block_mask
    total = ticks * n
    padded = math.ceil(total / 128) * 128
    ends = torch.zeros(padded, device=device, dtype=torch.long)
    for t in range(0, total, chunk * n):
        ends[t:t + chunk * n] = t + chunk * n
    reach = window * n

    def mask(b, h, q, kv):
        return ((kv < ends[q]) & (kv >= ends[q] - reach)) | (q == kv)
    return create_block_mask(mask, B=None, H=None, Q_LEN=padded, KV_LEN=padded, device=device, _compile=True)


@functools.lru_cache(maxsize=None)
def flex_attention():
    from torch.nn.attention.flex_attention import flex_attention as flex
    return torch.compile(flex, dynamic=False)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        n = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight * n).type_as(x)


class KVWindow:
    """Rotary keys and values of the last `keep` tokens in order, updated in place. A pass over the tokens from position
    p overwrites what an earlier pass from p wrote, so the denoising passes of a chunk and its final clean pass leave the
    clean keys and values."""

    def __init__(self, keep):
        self.keep, self.k, self.v, self.end, self.filled = keep, None, None, 0, 0

    def update(self, k, v, start):
        """k, v (B, n, H, D) of the tokens from position `start` -> keys and values to attend to (B, filled, H, D)."""
        n = k.shape[1]
        if self.k is None:
            self.k = k.new_zeros(k.shape[0], self.keep, *k.shape[2:])
            self.v = torch.zeros_like(self.k)
        end = max(self.end, start + n)
        first = self.end - self.filled                                  # position of the first slot
        over = end - first - self.keep
        if over > 0:                                                    # evict the oldest tokens
            kept = self.filled - over
            self.k[:, :kept] = self.k[:, over:self.filled].clone()
            self.v[:, :kept] = self.v[:, over:self.filled].clone()
            first += over
        self.end, self.filled = end, end - first
        self.k[:, start - first:start - first + n] = k
        self.v[:, start - first:start - first + n] = v
        return self.k[:, :self.filled], self.v[:, :self.filled]


class WindowAttention(nn.Module):
    def __init__(self, dim, heads, latent_hw, window):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.h, self.w = latent_hw
        self.keep = window * self.h * self.w
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.q_norm, self.k_norm = RMSNorm(self.head_dim), RMSNorm(self.head_dim)

    def forward(self, x, start, cache, mask=None):
        """x (B, T, N, D): the tokens of ticks start..start + T - 1, attending to themselves and the window before them
        (KVWindow, updated with them); with cache None, to each other under `mask` (clip training)."""
        t, n = x.shape[1], x.shape[2]
        q, k, v = rearrange(self.qkv(rearrange(x, 'b t n d -> b (t n) d')), 'b s (three h d) -> three b s h d', three=3,
                            h=self.heads)
        freqs = rotary_3d(torch.arange(start, start + t, device=x.device), self.h, self.w, self.head_dim)
        q, k = apply_rotary(self.q_norm(q), freqs), apply_rotary(self.k_norm(k), freqs)
        if cache is None:
            pad = math.ceil(t * n / 128) * 128 - t * n
            q, k, v = (F.pad(y, (0, 0, 0, 0, 0, pad)).transpose(1, 2) for y in (q, k, v))
            o = flex_attention()(q, k, v, block_mask=mask).transpose(1, 2)[:, :t * n]
            return self.proj(rearrange(o, 'b (t n) h d -> b t n (h d)', t=t))
        k, v = cache.update(k, v, start * n)
        with sdpa_kernel(SDPA_BACKENDS):
            o = F.scaled_dot_product_attention(*(y.transpose(1, 2).contiguous() for y in (q, k, v)))
        return self.proj(rearrange(o, 'b h (t n) d -> b t n (h d)', t=t))


class WindowedWorldModel(WorldModel):
    """Same embeddings, adaLN-Zero blocks and final layer as the recurrent model, with a window-attention mixer and no
    learned position embedding. The memory `state` is (per-block KVWindow caches, ticks seen); the caches are updated in
    place, so a state cannot be branched."""

    def init_state(self, batch=None, device=None, dtype=None):
        return [KVWindow(block.mixer.keep) for block in self.blocks], 0

    def forward(self, latents, inputs, noise_level, state, *, predict=True, chunk=None):
        """latents (B, T, 48, 10, 15) at noise levels (B, T), inputs (B, T, 40), T a multiple of chunk_ticks -> (predicted
        velocity or None, state after the T ticks). Each chunk attends to the window before it and to itself. With state
        None the clip runs in one pass (training; no state is returned)."""
        c, last = self.cfg.chunk_ticks, len(self.blocks) - 1
        assert latents.shape[1] % c == 0, (latents.shape, c)
        if state is None:
            return self.clip(latents, inputs, noise_level), None
        caches, start = state
        embedded, outs = self.input_mlp(inputs.float()), []
        for s in range(0, latents.shape[1], c):
            x = rearrange(self.patch_embed(rearrange(latents[:, s:s + c], 'b t c h w -> (b t) c h w')),
                          '(b t) d h w -> b t (h w) d', b=latents.shape[0])
            cond = (self.noise_mlp(timestep_embedding(noise_level[:, s:s + c], self.cfg.dim))
                    + self.input_proj(embedded[:, s:s + c]))
            for i, block in enumerate(self.blocks):
                mixer_shift, mixer_scale, mixer_gate, ffn_shift, ffn_scale, ffn_gate = block.adaln(F.silu(cond)).chunk(6, -1)
                mixed = block.mixer(modulate(block.norm1(x), mixer_shift, mixer_scale), start + s, caches[i])
                x = x + mixer_gate.unsqueeze(2) * mixed
                if predict or i < last:
                    x = x + ffn_gate.unsqueeze(2) * block.ffn(modulate(block.norm2(x), ffn_shift, ffn_scale))
            if predict:
                outs.append(self.final_layer(x, cond))
        state = caches, start + latents.shape[1]
        if not predict:
            return None, state
        h, w = self.cfg.latent_hw
        return rearrange(torch.cat(outs, 1), 'b t (h w) c -> b t c h w', h=h, w=w), state

    def clip(self, latents, inputs, noise_level):
        b, t = latents.shape[:2]
        x = rearrange(self.patch_embed(rearrange(latents, 'b t c h w -> (b t) c h w')), '(b t) d h w -> b t (h w) d', b=b)
        cond = self.noise_mlp(timestep_embedding(noise_level, self.cfg.dim)) + self.input_proj(self.input_mlp(inputs.float()))
        mask = block_causal_mask(t, x.shape[2], self.cfg.chunk_ticks, self.cfg.window, x.device)
        for block in self.blocks:
            mixer_shift, mixer_scale, mixer_gate, ffn_shift, ffn_scale, ffn_gate = block.adaln(F.silu(cond)).chunk(6, -1)
            x = x + mixer_gate.unsqueeze(2) * block.mixer(modulate(block.norm1(x), mixer_shift, mixer_scale), 0, None, mask)
            x = x + ffn_gate.unsqueeze(2) * block.ffn(modulate(block.norm2(x), ffn_shift, ffn_scale))
        h, w = self.cfg.latent_hw
        return rearrange(self.final_layer(x, cond), 'b t (h w) c -> b t c h w', h=h, w=w)
