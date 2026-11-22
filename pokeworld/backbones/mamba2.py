"""Mamba-2 (SSD) token mixer (Dao & Gu, 2024): input projection to [z, x, B, C, dt], a causal depthwise convolution over
(x, B, C), the selective state-space scan (state per head of size headdim x d_state, fp32), a D skip, a gated RMSNorm
norm(y * silu(z)) and an output projection. The scan runs in the SSD Triton kernel (ssd_kernels, Apache-2.0).
"""
import math

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from .ssd_kernels import mamba_chunk_scan_combined


class Mamba2(nn.Module):
    def __init__(self, dim, d_state=128, headdim=64, expand=2, conv_size=4, chunk_size=128):
        super().__init__()
        self.dim, self.d_state, self.headdim, self.conv_size, self.chunk_size = dim, d_state, headdim, conv_size, chunk_size
        self.inner = expand * dim
        self.heads = self.inner // headdim
        self.conv_dim = self.inner + 2 * d_state
        self.in_proj = nn.Linear(dim, 2 * self.inner + 2 * d_state + self.heads, bias=False)
        self.conv1d = nn.Conv1d(self.conv_dim, self.conv_dim, conv_size, groups=self.conv_dim, padding=conv_size - 1)
        dt = torch.exp(torch.rand(self.heads) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3)).clamp(min=1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.A_log = nn.Parameter(torch.log(torch.empty(self.heads).uniform_(1, 16)))
        self.D = nn.Parameter(torch.ones(self.heads))
        self.norm = GatedRMSNorm(self.inner)
        self.out_proj = nn.Linear(self.inner, dim, bias=False)

    def init_state(self, batch, dim, device, dtype):
        return (torch.zeros(batch, self.heads, self.headdim, self.d_state, device=device, dtype=torch.float32),
                torch.zeros(batch, self.conv_size - 1, dim, device=device, dtype=dtype))

    def forward(self, u, state, tail):
        """u: (B, L, dim) mixer input; state: (B, heads, headdim, d_state) fp32 and tail: the last conv_size - 1 inputs of
        the previous call, or both None for the empty state (clip training). Returns (output, state, tail)."""
        w1 = 0 if tail is None else self.conv_size - 1
        ue = u if tail is None else torch.cat([tail, u], dim=1)
        z, xbc, dt = torch.split(self.in_proj(ue), [self.inner, self.conv_dim, self.heads], dim=-1)
        xbc = self.causal_conv(xbc)[:, w1:]
        z, dt = z[:, w1:], dt[:, w1:]
        x, b, c = torch.split(xbc, [self.inner, self.d_state, self.d_state], dim=-1)
        x = rearrange(x, 'b l (h p) -> b l h p', p=self.headdim)
        y, state = mamba_chunk_scan_combined(x, dt, -torch.exp(self.A_log.float()), rearrange(b, 'b l (g n) -> b l g n', g=1),
                                             rearrange(c, 'b l (g n) -> b l g n', g=1), self.chunk_size, D=None, z=None,
                                             dt_bias=self.dt_bias, dt_softplus=True, initial_states=state,
                                             return_final_states=True)
        y = y.to(x.dtype) + x * rearrange(self.D, 'h -> h 1')
        y = self.norm(rearrange(y, 'b l h p -> b l (h p)'), z)
        return self.out_proj(y), state, ue[:, ue.shape[1] - (self.conv_size - 1):].clone()

    def causal_conv(self, x):
        """Depthwise causal convolution + SiLU as explicit shifted multiply-adds (zero left padding)."""
        x = F.pad(x.transpose(1, 2), (self.conv_size - 1, 0))
        n = x.shape[-1] - (self.conv_size - 1)
        w = self.conv1d.weight[:, 0, :]
        out = self.conv1d.bias[:, None]
        for i in range(self.conv_size):
            out = out + w[:, i:i + 1] * x[:, :, i:i + n]
        return F.silu(out).transpose(1, 2)


class GatedRMSNorm(nn.Module):
    """RMSNorm(x * silu(z)) in fp32 (Mamba-2's gated norm, norm after gate)."""

    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x, z):
        dtype = x.dtype
        x = x.float() * F.silu(z.float())
        return (x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps) * self.weight.float()).to(dtype)
