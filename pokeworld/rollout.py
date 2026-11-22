"""Memory from recorded ticks, and closed-loop generation.

Memory is built by replaying recorded latents through the model at noise level 0 without prediction: recurrent models
in bf16 autocast, the attention baseline (whose memory is its window) in fp32. Generation runs two denoising passes (Euler
steps on the shifted grid 1 -> 0.75 -> 0) that read the state before the tick, then a final pass of the generated latent
at noise level 0 produces the next state; the attention baseline generates its chunk of 3 ticks together.
"""
from contextlib import contextmanager

import torch


def sigmas(steps, shift, device):
    t = torch.linspace(1.0, 0.0, steps + 1, device=device)
    return t if shift == 1.0 else shift * t / (1 + (shift - 1) * t)


@contextmanager
def rollout_numerics(model):
    """fp32 without autocast. Recurrent models use TF32 matmuls with cuDNN TF32 off (their closed-loop training setting);
    the attention baseline uses PyTorch's defaults (fp32 matmuls, cuDNN TF32 on)."""
    old = torch.get_float32_matmul_precision(), torch.backends.cudnn.allow_tf32
    recurrent = model.cfg.backbone != 'attention'
    torch.set_float32_matmul_precision('high' if recurrent else 'highest')
    torch.backends.cudnn.allow_tf32 = not recurrent
    try:
        with torch.no_grad(), torch.autocast('cuda', enabled=False):
            yield
    finally:
        torch.set_float32_matmul_precision(old[0])
        torch.backends.cudnn.allow_tf32 = old[1]


@torch.no_grad()
def replay(model, latents, inputs, state, chunk=384):
    """Advance `state` over recorded latents (B, T, 48, 10, 15) with their inputs (B, T, 40)."""
    zeros = latents.new_zeros(latents.shape[:2], dtype=torch.float32)
    if model.cfg.backbone == 'attention':
        with rollout_numerics(model):
            return model(latents.float(), inputs, zeros, state, predict=False)[1]
    with torch.autocast('cuda', dtype=torch.bfloat16):
        return model(latents.float(), inputs, zeros, state, chunk=chunk, predict=False)[1]


def sample(model, inputs, state, noise, steps=2):
    """Generate T ticks from `state`: inputs (B, T, 40), noise (B, T, 48, 10, 15) -> (latents, state)."""
    grid = sigmas(steps, model.cfg.shift, noise.device)
    ticks = model.cfg.chunk_ticks if model.cfg.backbone == 'attention' else 1
    out = []
    with rollout_numerics(model):
        for t in range(0, noise.shape[1], ticks):
            x, a = noise[:, t:t + ticks].float(), inputs[:, t:t + ticks]
            for sigma, following in zip(grid[:-1], grid[1:]):
                v, _ = model(x, a, sigma.expand(x.shape[:2]), state)
                x = x + (following - sigma) * v
            _, state = model(x, a, x.new_zeros(x.shape[:2]), state, predict=False)
            out.append(x)
    return torch.cat(out, 1), state
