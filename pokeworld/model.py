"""The video world model.

Each tick is one Wan 2.2 VAE latent (48 x 10 x 15, four game frames) with the button inputs that produced it (4 frames x
10 buttons). The latent's 150 frame tokens go through a stack of blocks with a recurrent token mixer (GDN-2 or Mamba-2)
that scans all tokens of all ticks in raster order; the mixers' states are the model's recurrent state, its memory.
Every block is adaLN-Zero modulated by the tick's noise level and inputs. PokéWorld adds 16 register tokens after each
tick's frame tokens: they go through the same blocks, and in four read blocks the frame tokens attend to the previous
tick's registers.

Training uses a rectified-flow loss with independent noise levels per tick (diffusion forcing); generation integrates
two Euler steps per tick, then a final pass at noise level zero produces the next recurrent state (rollout.py).
"""
import json
import math
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn
from torch.utils.checkpoint import checkpoint

INPUT_BITS = 40          # 4 game frames x 10 buttons (A, B, START, SELECT, UP, DOWN, LEFT, RIGHT, L, R)


@dataclass
class ModelConfig:
    backbone: str = 'gdn2'                     # 'gdn2' | 'mamba2' | 'attention'
    depth: int = 8
    dim: int = 1024
    heads: int = 16                            # attention baseline: attention heads
    ffn_mult: float = 4.0
    latent_channels: int = 48
    latent_hw: tuple = (10, 15)
    input_hidden: int = 256
    input_embed_dim: int = 128
    shift: float = 3.0                         # timestep shift of the noise levels (training and sampler)
    gdn2_heads: int = 16
    gdn2_head_dim: int = 128
    state_clamp: float = 0.0                   # GDN-2 state clamp (stateful and paired rollout training: 1e4)
    mamba2_state: int = 128                    # Mamba-2 state size
    mamba2_head_dim: int = 64                  # Mamba-2 head size (inner width 2 x dim: 32 heads of 64)
    registers: int = 0                         # register tokens per tick (PokéWorld: 16)
    read_blocks: tuple = ()                    # blocks (from 0) whose frame tokens read the previous tick's registers
    register_read_dim: int = 256
    register_read_heads: int = 8
    window: int = 48                           # attention baseline: ticks of context
    chunk_ticks: int = 3                       # attention baseline: ticks generated together

    @property
    def frame_tokens(self):
        return self.latent_hw[0] * self.latent_hw[1]


def read_config(path, **override):
    """config.json of a checkpoint directory -> ModelConfig (with overrides)."""
    raw = {**json.loads((Path(path)/'config.json').read_text()), **override}
    return ModelConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()})


def timestep_embedding(t, dim, max_period=10_000.0):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device) / half)
    a = t.unsqueeze(-1).float() * freqs
    return torch.cat([torch.cos(a), torch.sin(a)], dim=-1)


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(2)) + shift.unsqueeze(2)


def layer_norm(dim, eps=1e-6):
    return nn.LayerNorm(dim, elementwise_affine=False, eps=eps)


class FFN(nn.Module):
    def __init__(self, dim, mult):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(dim, int(dim * mult)), nn.Linear(int(dim * mult), dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x), approximate='tanh'))


class Block(nn.Module):
    """adaLN-Zero block: x + gate * mixer(modulate(norm(x))), then x + gate * FFN(modulate(norm(x)))."""

    def __init__(self, cfg):
        super().__init__()
        self.norm1, self.norm2 = layer_norm(cfg.dim), layer_norm(cfg.dim)
        if cfg.backbone == 'gdn2':
            from .backbones.gdn2 import GatedDeltaNet2
            self.mixer = GatedDeltaNet2(cfg.dim, cfg.gdn2_heads, cfg.gdn2_head_dim, state_clamp=cfg.state_clamp)
        elif cfg.backbone == 'mamba2':
            from .backbones.mamba2 import Mamba2
            self.mixer = Mamba2(cfg.dim, cfg.mamba2_state, cfg.mamba2_head_dim)
        elif cfg.backbone == 'attention':
            from .backbones.attention import WindowAttention
            self.mixer = WindowAttention(cfg.dim, cfg.heads, cfg.latent_hw, cfg.window)
        else:
            raise ValueError(cfg.backbone)
        self.ffn = FFN(cfg.dim, cfg.ffn_mult)
        self.adaln = nn.Linear(cfg.dim, 6 * cfg.dim)


class RegisterRead(nn.Module):
    """The frame tokens of a tick attend to the previous tick's register bank."""

    def __init__(self, dim, inner, heads):
        super().__init__()
        self.heads, self.head_dim = heads, inner // heads
        self.frame_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.register_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.q = nn.Linear(dim, inner, bias=False)
        self.k = nn.Linear(dim, inner, bias=False)
        self.v = nn.Linear(dim, inner, bias=False)
        self.out = nn.Linear(inner, dim, bias=False)

    def forward(self, frame_tokens, registers):
        b, t, n, _ = frame_tokens.shape

        def split(x):
            return x.reshape(b * t, x.shape[-2], self.heads, self.head_dim).transpose(1, 2)
        q = self.q(self.frame_norm(frame_tokens))
        registers = self.register_norm(registers)
        y = F.scaled_dot_product_attention(split(q), split(self.k(registers)), split(self.v(registers)))
        return frame_tokens + self.out(y.transpose(1, 2).reshape(b, t, n, -1))


class FinalLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm = layer_norm(cfg.dim)
        self.adaln = nn.Linear(cfg.dim, 2 * cfg.dim)
        self.proj = nn.Linear(cfg.dim, cfg.latent_channels)

    def forward(self, x, cond):
        shift, scale = self.adaln(F.silu(cond)).chunk(2, dim=-1)
        return self.proj(modulate(self.norm(x), shift, scale))


class WorldModel(nn.Module):
    """Recurrent world model. Its recurrent state is a list with one (mixer state, convolution tail, register bank) per
    block (a bank only in read blocks)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.dim
        self.input_mlp = nn.Sequential(nn.Linear(INPUT_BITS, cfg.input_hidden), nn.SiLU(),
                                       nn.Linear(cfg.input_hidden, cfg.input_embed_dim))
        self.input_proj = nn.Linear(cfg.input_embed_dim, d)
        self.noise_mlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.patch_embed = nn.Conv2d(cfg.latent_channels, d, 1, 1)
        if cfg.backbone != 'attention':                                   # the attention baseline uses rotary positions
            self.pos_emb = nn.Parameter(torch.randn(1, 1, cfg.frame_tokens, d) * 0.02)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.depth))
        self.final_layer = FinalLayer(cfg)
        if cfg.registers:
            self.register_tokens = nn.Parameter(torch.randn(1, 1, cfg.registers, d) * 0.02)
            self.register_reads = nn.ModuleDict({str(i): RegisterRead(d, cfg.register_read_dim, cfg.register_read_heads)
                                                 for i in cfg.read_blocks})
        for module in [*(b.adaln for b in self.blocks), self.final_layer.adaln, self.final_layer.proj,
                       *(r.out for r in getattr(self, 'register_reads', {}).values())]:
            nn.init.zeros_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        self.grad_checkpoint = False

    def init_state(self, batch, device, dtype=torch.float32):
        """The empty state."""
        state = []
        for i, block in enumerate(self.blocks):
            mixer_state, conv_tail = block.mixer.init_state(batch, self.cfg.dim, device, dtype)
            bank = (torch.zeros(batch, self.cfg.registers, self.cfg.dim, device=device, dtype=torch.float32)
                    if i in self.cfg.read_blocks else None)
            state.append((mixer_state, conv_tail, bank))
        return state

    def use_fast_state_clamp(self, enabled=True):
        for block in self.blocks:
            if hasattr(block.mixer, 'fast_clamp'):
                block.mixer.fast_clamp = enabled

    def forward(self, latents, inputs, noise_level, state, *, chunk=384, predict=True, register_means=False):
        """latents (B, T, 48, 10, 15) at their noise levels (B, T), inputs (B, T, 40) -> (predicted velocity eps - x0 or
        None, state after the T ticks). The ticks run in chunks of `chunk` (None: all in one pass, as in clip training);
        with predict=False the last block stops once the state is updated and no prediction is made. register_means=True
        also returns, per read block, the mean of each tick's register bank as (B, T, read blocks, D): the readout's input
        in training (the next tick attends to the full bank)."""
        cond = self.noise_mlp(timestep_embedding(noise_level, self.cfg.dim)) + self.input_proj(self.input_mlp(inputs.float()))
        x = rearrange(self.patch_embed(rearrange(latents, 'b t c h w -> (b t) c h w')), '(b t) d h w -> b t (h w) d',
                      b=latents.shape[0]) + self.pos_emb
        if self.cfg.registers:
            x = torch.cat((x, self.register_tokens.expand(x.shape[0], x.shape[1], -1, -1)), 2)
        state, outs, means = list(state), [], []
        for s in range(0, x.shape[1], chunk or x.shape[1]):
            xs, cs, per_block = (x, cond, []) if chunk is None else (x[:, s:s + chunk], cond[:, s:s + chunk], [])
            for i in range(len(self.blocks)):
                fn = partial(self.block, i, state_only=not predict and i == len(self.blocks) - 1, keep_registers=register_means)
                if self.grad_checkpoint and torch.is_grad_enabled():
                    xs, state[i], registers = checkpoint(fn, xs, cs, state[i], use_reentrant=False, preserve_rng_state=False)
                else:
                    xs, state[i], registers = fn(xs, cs, state[i])
                if registers is not None:
                    per_block.append(registers)
            if register_means:
                means.append(torch.stack(per_block, dim=2).mean(dim=3))
            if predict:
                outs.append(xs[:, :, :self.cfg.frame_tokens])
        pred = None
        if predict:
            h, w = self.cfg.latent_hw
            pred = rearrange(self.final_layer(torch.cat(outs, 1), cond), 'b t (h w) c -> b t c h w', h=h, w=w)
        return (pred, state, torch.cat(means, 1)) if register_means else (pred, state)

    def block(self, i, x, cond, block_state, state_only=False, keep_registers=False):
        """Block i over a chunk -> (x, block state, the tokens' registers in a read block if keep_registers, else None)."""
        mixer_state, conv_tail, bank = block_state
        block = self.blocks[i]
        mixer_shift, mixer_scale, mixer_gate, ffn_shift, ffn_scale, ffn_gate = block.adaln(F.silu(cond)).chunk(6, -1)
        xm = modulate(block.norm1(x), mixer_shift, mixer_scale)
        t = xm.shape[1]
        mixed, mixer_state, conv_tail = block.mixer(rearrange(xm, 'b t n d -> b (t n) d'), mixer_state, conv_tail)
        x = x + mixer_gate.unsqueeze(2) * rearrange(mixed, 'b (t n) d -> b t n d', t=t)
        if str(i) in getattr(self, 'register_reads', {}):
            n = self.cfg.frame_tokens
            registers = x[:, :, n:]
            kept = registers if keep_registers else None
            if state_only:
                return x, (mixer_state, conv_tail, registers[:, -1].clone()), kept
            previous = torch.cat((bank[:, None], registers[:, :-1]), 1)       # each tick reads the previous tick's bank
            bank = registers[:, -1].clone()
            x = torch.cat((self.register_reads[str(i)](x[:, :, :n], previous), registers), 2)
            x = x + ffn_gate.unsqueeze(2) * block.ffn(modulate(block.norm2(x), ffn_shift, ffn_scale))
            return x, (mixer_state, conv_tail, bank), kept
        if state_only:
            return x, (mixer_state, conv_tail, bank), None
        x = x + ffn_gate.unsqueeze(2) * block.ffn(modulate(block.norm2(x), ffn_shift, ffn_scale))
        return x, (mixer_state, conv_tail, bank), None


def build(cfg: ModelConfig):
    from . import kernels
    kernels.pin()
    if cfg.backbone == 'attention':
        from .backbones.attention import WindowedWorldModel
        return WindowedWorldModel(cfg)
    return WorldModel(cfg)


def load(path, device='cuda'):
    """A released checkpoint directory (config.json + model.safetensors) -> eval model in fp32."""
    from safetensors.torch import load_file
    model = build(read_config(path))
    model.load_state_dict(load_file(Path(path)/'model.safetensors'))
    return model.to(device).eval().requires_grad_(False)


def save(model, path):
    from safetensors.torch import save_file
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    (path/'config.json').write_text(json.dumps(asdict(model.cfg), indent=1) + '\n')
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, path/'model.safetensors')
