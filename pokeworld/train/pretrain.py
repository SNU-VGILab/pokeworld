"""Pretraining and standard training: diffusion forcing on clips with a randomly chosen clean prefix.

Each update draws a clip length (48, 192, 768 or 1,536 ticks, equally likely) and fills a fixed budget of ticks with
clips of that length from reset-free segments of the playthroughs (a segment in proportion to the clips it holds, the
start uniform). Every clip starts from the empty state; every tick gets its own noise level (shifted uniform), and with
a clean prefix a random number of leading ticks per clip stays clean and carries no loss, so the model has to read
distant clean context; the loss is the per-tick rectified-flow loss. AdamW at a constant learning rate, clipping at 1,
EMA 0.999.

The pretrained models learned from the pretraining corpus (short clips of menu interactions and battles, tours of every
map and several playthroughs; not distributed; configs/pretrained-*.json record their settings, the attention baseline
on 48-tick clips without a clean prefix). Standard training, the baseline of the recipe's budget, continues the
pretrained GDN-2's training state (weights, EMA and optimizer at 120k updates) on the 73 training playthroughs'
reset-free segments (recordings/annotations/segments.json) with this objective; its released model averages the EMA weights
at 135k, 140k and 145k updates.

  torchrun --nproc_per_node 4 scripts/train.py pretrain --config configs/standard-gdn2.json --resume <training state>
"""
import json
import os
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from safetensors.torch import load_file
from torch.nn.parallel import DistributedDataParallel

from ..model import ModelConfig, build, read_config, save
from .stateful import EMA, ordered_parameters


class Clips(torch.utils.data.IterableDataset):
    """Batches (latents (S, L, 48, 10, 15) float16, inputs (S, L, 40) uint8) of S = ticks // L clips of one length L.
    Standard training read every playthrough's buttons as captured before the frame (as the pretraining corpus was), so
    on the human playthroughs (captured after) each tick sees the inputs one frame early."""

    def __init__(self, data, segments, lengths, weights, ticks, seed):
        super().__init__()
        self.data, self.ticks, self.seed = Path(data), ticks, seed
        self.segments = [(name, lo, hi) for name, lo, hi in segments if hi - lo >= min(lengths)]
        self.lengths = sorted(lengths)
        self.weights = torch.tensor([dict(zip(lengths, weights))[n] for n in self.lengths], dtype=torch.double)
        self.eligible = {n: [i for i, (_, lo, hi) in enumerate(self.segments) if hi - lo >= n] for n in self.lengths}
        self.counts = {n: torch.tensor([self.segments[i][2] - self.segments[i][1] - n + 1 for i in self.eligible[n]],
                                       dtype=torch.double) for n in self.lengths}
        self.files = {}

    def clip(self, name, lo, hi):
        if name not in self.files:
            d = self.data/'playthroughs'/name
            self.files[name] = np.load(d/'latents.npy', mmap_mode='r'), np.load(d/'buttons.npy', mmap_mode='r')
        latents, buttons = self.files[name]
        t = np.arange(lo, hi)
        f = 4 * t[:, None] + np.arange(-4, 0)[None]
        f[t == 0] = 0
        inputs = np.asarray(buttons[np.clip(f, 0, len(buttons) - 1).ravel()]).reshape(hi - lo, 40)
        return torch.from_numpy(np.array(latents[lo:hi])), torch.from_numpy(inputs)

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        g = torch.Generator().manual_seed(self.seed + 1000 * (info.id if info else 0))
        while True:
            length = self.lengths[int(torch.multinomial(self.weights, 1, generator=g))]
            clips = []
            for _ in range(max(1, self.ticks // length)):
                name, lo, hi = self.segments[self.eligible[length][int(torch.multinomial(self.counts[length], 1, generator=g))]]
                start = int(torch.randint(lo, hi - length + 1, (), generator=g))
                clips.append(self.clip(name, start, start + length))
            yield torch.stack([c[0] for c in clips]), torch.stack([c[1] for c in clips])


def clip_loss(model, clean, inputs, shift, clean_prefix):
    """Diffusion forcing on a batch of clips -> the mean squared velocity error (over the noised ticks)."""
    s, length = clean.shape[:2]
    u = torch.rand(s, length, device=clean.device)
    levels = shift * u / (1 + (shift - 1) * u)
    if clean_prefix:
        noised = torch.arange(length, device=clean.device)[None] >= torch.randint(0, length, (s,), device=clean.device)[:, None]
        levels = levels * noised
    eps = torch.randn_like(clean)
    t = levels[..., None, None, None]
    core = model.module if isinstance(model, DistributedDataParallel) else model
    with torch.autocast('cuda', dtype=torch.bfloat16):
        empty_state = None if core.cfg.backbone == 'attention' else [(None, None, None)] * len(core.blocks)
        pred, _ = model((1 - t) * clean + t * eps, inputs, levels, empty_state, chunk=None)
    err = (pred.float() - (eps - clean)).pow(2)
    if not clean_prefix:
        return err.mean()
    m = noised.float()
    return (err.mean(dim=(2, 3, 4)) * m).sum() / m.sum().clamp(min=1.)


def optimizer(model, lr, weight_decay):
    params = [p for _, p in ordered_parameters(model)]
    return torch.optim.AdamW([dict(params=[p for p in params if p.ndim >= 2], weight_decay=weight_decay),
                              dict(params=[p for p in params if p.ndim < 2], weight_decay=0.)],
                             lr=lr, betas=(0.9, 0.999), fused=True)


def main(c, resume=None):
    dist.init_process_group('nccl')
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', 0)))
    os.environ.setdefault('TRITON_F32_DEFAULT', 'tf32')
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(c['seed'] + rank)
    if resume:
        cfg = read_config(Path(resume)/'model')
    else:
        cfg = ModelConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in c['model'].items()})
    model = build(cfg).cuda().train()
    model.grad_checkpoint = c['grad_checkpoint']
    opt = optimizer(model, c['lr'], c['weight_decay'])
    ema = EMA(model, c['ema'])
    step = 0
    if resume:
        t = torch.load(Path(resume)/'trainer.pt', map_location='cpu', weights_only=False)
        model.load_state_dict(load_file(Path(resume)/'model'/'model.safetensors'))
        opt.load_state_dict(t['opt'])
        ema.shadow = {n: s.cuda() for n, s in t['ema'].items()}
        step = t['step']
        for g in opt.param_groups:
            g['lr'] = c['lr']
    ddp = DistributedDataParallel(model, device_ids=[torch.cuda.current_device()], broadcast_buffers=False)
    params = [p for _, p in ordered_parameters(model)]
    segments = json.loads(Path(c['segments']).read_text())['segments']
    loader = torch.utils.data.DataLoader(Clips(c['data'], segments, c['clip_lengths'], c['clip_length_weights'],
                                               c['ticks_per_gpu'], c['seed'] + rank),
                                         batch_size=None, num_workers=c['workers'], pin_memory=True,
                                         persistent_workers=True, prefetch_factor=4)
    out = Path(c['out'])
    micro, accum = 0, c['accumulate']
    opt.zero_grad(set_to_none=True)
    for clean, inputs in loader:
        clean, inputs = clean.cuda(non_blocking=True).float(), inputs.cuda(non_blocking=True)
        last = (micro + 1) % accum == 0
        with nullcontext() if last else ddp.no_sync():
            loss = clip_loss(ddp, clean, inputs, c['shift'], c['clean_prefix'])
            (loss / accum).backward()
        micro += 1
        if not last:
            continue
        norm = torch.nn.utils.clip_grad_norm_(params, c['grad_clip'])
        if torch.isfinite(norm):
            opt.step()
        opt.zero_grad(set_to_none=True)
        ema.update(model)
        step += 1
        if rank == 0 and step % 20 == 0:
            print(json.dumps(dict(update=step, loss=float(loss), grad_norm=float(norm), ticks=clean.shape[1])), flush=True)
        if rank == 0 and (step % c['checkpoint_every'] == 0 or step == c['updates']):
            save_state(out/f'step_{step:06d}', step, model, opt, ema, world)
        if step >= c['updates']:
            break
    dist.destroy_process_group()


def save_state(d, step, model, opt, ema, world):
    save(model, d/'model')
    ema_model = build(model.cfg)
    ema_model.load_state_dict({n: ema.shadow[n] for n in ema_model.state_dict()})
    save(ema_model, d/'ema')
    torch.save(dict(step=step, world=world, opt=opt.state_dict(), ema=ema.shadow), d/'trainer.pt')
