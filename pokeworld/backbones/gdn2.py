"""Gated DeltaNet-2 token mixer (Hatamizadeh et al., 2026): a matrix state S per head, updated token by token as

    S_i = (I - k_i (b_i * k_i)^T) Diag(exp g_i) S_{i-1} + k_i (w_i * v_i)^T,    o_i = S_i^T q_i / sqrt(K),

with retention exp g (per key channel), erasure b (per key channel) and writing w (per value channel), the paper's
alpha, beta and omega; q, k are L2-normalized, q, k, v pass causal short convolutions, g is a low-rank log-decay, and
the output goes through a gated RMSNorm. The recurrence runs in NVIDIA's chunk kernel (gdn2_kernel.py); convolution and
output norm are fla-core modules.
"""
import math

import torch
import torch.nn.functional as F
from einops import rearrange
from fla.modules import FusedRMSNormSwishGate, ShortConvolution
from torch import nn

from .gdn2_kernel import chunk_gdn2


class GatedDeltaNet2(nn.Module):
    def __init__(self, dim, heads=16, head_dim=128, conv_size=4, state_clamp=0.0, clamp_every=3600):
        super().__init__()
        self.heads, self.head_dim, self.conv_size = heads, head_dim, conv_size
        inner = heads * head_dim
        self.q_proj = nn.Linear(dim, inner, bias=False)
        self.k_proj = nn.Linear(dim, inner, bias=False)
        self.v_proj = nn.Linear(dim, inner, bias=False)
        self.q_conv1d = ShortConvolution(inner, conv_size, bias=False, activation='silu')
        self.k_conv1d = ShortConvolution(inner, conv_size, bias=False, activation='silu')
        self.v_conv1d = ShortConvolution(inner, conv_size, bias=False, activation='silu')
        self.f_proj = nn.Sequential(nn.Linear(dim, head_dim, bias=False), nn.Linear(head_dim, inner, bias=False))
        self.b_proj = nn.Linear(dim, inner, bias=False)
        self.w_proj = nn.Linear(dim, inner, bias=False)
        self.A_log = nn.Parameter(torch.log(torch.empty(heads).uniform_(1, 16)))
        dt = torch.exp(torch.rand(inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)).clamp(min=1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.g_proj = nn.Sequential(nn.Linear(dim, head_dim, bias=False), nn.Linear(head_dim, inner, bias=True))
        self.o_norm = FusedRMSNormSwishGate(head_dim, eps=1e-5)
        self.o_proj = nn.Linear(inner, dim, bias=False)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=2 ** -2.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Guard against state growth (the erase and decay gates can amplify the state non-normally): every `clamp_every`
        # tokens, a head whose largest |S| entry exceeds `state_clamp` is rescaled to it; healthy heads are unchanged.
        # fast_clamp (training) first tries one kernel call and keeps it when nothing exceeded the clamp, which equals
        # the segmented recurrence in exact arithmetic; evaluation uses the segmented recurrence.
        self.state_clamp, self.clamp_every, self.fast_clamp = float(state_clamp), clamp_every, False

    def init_state(self, batch, dim, device, dtype):
        return (torch.zeros(batch, self.heads, self.head_dim, self.head_dim, device=device, dtype=torch.float32),
                torch.zeros(batch, self.conv_size - 1, dim, device=device, dtype=dtype))

    def forward(self, u, state, tail):
        """u: (B, L, dim) mixer input; state: (B, H, K, V) fp32 and tail: the last conv_size - 1 inputs of the previous
        call, or both None for the empty state (clip training: no initial state, the convolutions zero-padded).
        Returns (output, state, tail)."""
        w1 = 0 if tail is None else self.conv_size - 1
        ue = u if tail is None else torch.cat([tail, u], dim=1)
        q, _ = self.q_conv1d(self.q_proj(ue), cache=None, output_final_state=False)
        k, _ = self.k_conv1d(self.k_proj(ue), cache=None, output_final_state=False)
        v, _ = self.v_conv1d(self.v_proj(ue), cache=None, output_final_state=False)
        g = -self.A_log.float().exp().repeat_interleave(self.head_dim) * F.softplus(self.f_proj(ue).float() + self.dt_bias)
        b, w = self.b_proj(ue).sigmoid(), self.w_proj(ue).sigmoid()
        q, k, v, g, b, w = (rearrange(x, '... (h d) -> ... h d', d=self.head_dim)[:, w1:] for x in (q, k, v, g, b, w))
        o, state = self.recurrence(q, k, v, g, b, w, state)
        gate = rearrange(self.g_proj(u), '... (h d) -> ... h d', d=self.head_dim)
        o = self.o_proj(rearrange(self.o_norm(o, gate), 'b t h d -> b t (h d)'))
        return o, state, ue[:, ue.shape[1] - (self.conv_size - 1):].clone()

    def recurrence(self, q, k, v, g, b, w, state):
        kernel = chunk_gdn2()

        def run(*x, state):
            return kernel(q=x[0], k=x[1], v=x[2], g=x[3], b=x[4], w=x[5], initial_state=state, output_final_state=True,
                          use_qk_l2norm_in_kernel=True, use_gate_in_kernel=False)
        if not self.state_clamp or q.shape[1] <= self.clamp_every:
            o, state = run(q, k, v, g, b, w, state=state)
            return o, (self.clamp(state) if self.state_clamp else state)
        if self.fast_clamp:
            o, out = run(q, k, v, g, b, w, state=state)
            if bool(torch.maximum(o.detach().abs().amax().float(), out.detach().abs().amax().float()) <= self.state_clamp):
                return o, out
        outs = []
        for t0 in range(0, q.shape[1], self.clamp_every):
            o, state = run(*(x[:, t0:t0 + self.clamp_every] for x in (q, k, v, g, b, w)), state=state)
            outs.append(o)
            state = self.clamp(state)
        return torch.cat(outs, dim=1), state

    def clamp(self, state):
        amax = state.abs().amax(dim=(-2, -1), keepdim=True)
        return state * (self.state_clamp / amax.clamp_min(self.state_clamp))
