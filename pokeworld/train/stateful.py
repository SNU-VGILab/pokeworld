"""Stateful training: the pretrained recurrent model learns to keep the game's state across a whole playthrough.

Each GPU walks whole training playthroughs in windows of play of up to 1,536 ticks, carrying the recurrent state from one
window to the next (the state at a window's start comes from a clean second pass over the previous window with the
weights of the update that trained it; gradients stop at the window's start). A window is trained with diffusion forcing
(independent noise levels per tick, shifted) after a random clean prefix that never reaches an answer moment; on the
revealing ticks, where a fact hidden from view reappears on screen, the loss weight is 4 and the noise level has a floor
of .85 (noise level 1 with probability .3), so the answer cannot be read off neighbouring ticks. Sixteen register tokens
per tick read and update the recurrent state like frame tokens; in the four read blocks the next tick's frame tokens
attend to them, and an auxiliary readout on their mean predicts the 88 program-state fields, each after its value has
been shown (loss weight .1). Two hidden-answer windows per GPU and
update add revealing ticks after a 1,536-tick replay. The losses are scaled by a fixed tick count (loss_scale_ticks) for
the backward pass; the update divides the summed gradients by the normalization tick count, then clips at 1 and steps
NorMuon (hidden matrices; AdamW for embeddings, output and 1-D tensors).

  torchrun --nproc_per_node 4 scripts/train.py stateful --config configs/pokeworld-gdn2.json
"""
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from ..data import HiddenAnswers, TrainingData, Walk
from ..model import build, read_config, save

REVEALING_BEFORE, REVEALING_AFTER = 6, 8   # an answer moment's revealing ticks span -6 .. +8
RECALL_WEIGHT = 4.


class Readout(nn.Module):
    """Register banks (mean over the 16 registers, per read block) -> logits of every program-state field."""

    def __init__(self, dim, fields):
        super().__init__()
        schema = fields['schema']['fields']
        self.fields = list(fields['fields'])
        self.sizes = {k: len(schema[k]['values']) for k in self.fields}
        family = {k: schema[k]['family'] for k in self.fields}
        self.divisor = {k: len(set(family.values())) * list(family.values()).count(family[k]) for k in self.fields}
        self.trunk = nn.Sequential(nn.Linear(dim, dim), nn.SiLU())
        self.output = nn.Linear(dim, sum(self.sizes.values()))

    def loss(self, register_means, labels, shown_since, ticks):
        """register_means (B, T, read blocks, D); labels / shown_since (B, T, fields): each field's cross-entropy over the
        ticks (and read blocks) where its value is defined and has already been shown (shown_since <= tick), the six
        families weighted equally."""
        b, t, reads, _ = register_means.shape
        logits, offset = self.output(self.trunk(register_means)), 0
        total = logits.sum() * 0.
        for j, k in enumerate(self.fields):
            size = self.sizes[k]
            y, since = labels[..., j], shown_since[..., j]
            valid = ((y >= 0) & (y < size) & (since >= 0) & (since <= ticks))[:, :, None].expand(b, t, reads)
            target = y.clamp(0, size - 1).long()[:, :, None].expand(b, t, reads)
            ce = F.cross_entropy(logits[..., offset:offset + size].reshape(-1, size), target.reshape(-1),
                                 reduction='none').reshape(b, t, reads)
            total = total + (ce * valid).sum() / valid.sum().clamp_min(1) / self.divisor[k]
            offset += size
        return total


def ordered_parameters(model):
    """Model parameters in the order the paper's runs reduced and optimized them (gradient buckets and optimizer groups
    follow it; the summation order of the reduction depends on it)."""
    named = dict(model.named_parameters())
    top = ['register_tokens', 'input_mlp.', 'pos_emb', 'patch_embed.', 'noise_mlp.', 'input_proj.', 'blocks.', 'final_layer.',
           'register_reads.']
    mixer = ['A_log', 'dt_bias']

    def rank(name):
        group = next(i for i, prefix in enumerate(top) if name.startswith(prefix))
        if group == 6:
            block, rest = name.split('.', 2)[1:]
            inner = 0 if rest.startswith('mixer.') and rest.split('.')[1] in mixer else 1
            return group, int(block), inner
        return group, 0, 0
    return [(n, named[n]) for n in sorted(named, key=lambda n: (rank(n), list(named).index(n)))]


def optimizer(model, readout, lr, weight_decay):
    """NorMuon on hidden matrices (q / k / v orthogonalized per head), AdamW on the embedding side, the output projection,
    1-D tensors and convolution tails, and on the readout."""
    import torch._dynamo
    from dion import NorMuon
    for attr in ('recompile_limit', 'cache_size_limit'):
        setattr(torch._dynamo.config, attr, 128)
    torch._dynamo.config.accumulated_recompile_limit = 4096
    qkv, register_qkv, matrices, adamw_wd, adamw_nowd = [], [], [], [], []
    for name, p in ordered_parameters(model):
        if name.startswith('register_reads.') and name.endswith(('.q.weight', '.k.weight', '.v.weight')):
            register_qkv.append(p)
        elif name.endswith(('.q_proj.weight', '.k_proj.weight', '.v_proj.weight')):
            qkv.append(p)
        elif 'patch_embed' in name or 'pos_emb' in name or name.startswith('input_mlp.') or name.startswith('final_layer.proj'):
            (adamw_wd if p.ndim >= 2 else adamw_nowd).append(p)
        elif p.ndim == 2:
            matrices.append(p)
        else:
            adamw_nowd.append(p)
    groups = [dict(params=qkv, num_heads=model.cfg.gdn2_heads), dict(params=matrices),
              dict(params=adamw_wd, algorithm='adamw', weight_decay=weight_decay),
              dict(params=adamw_nowd, algorithm='adamw', weight_decay=0.0),
              dict(params=register_qkv, num_heads=model.cfg.register_read_heads)]
    opt = NorMuon(groups, distributed_mesh=None, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.999), adjust_lr='rms_norm')
    readout_params = list(readout.parameters())
    opt.add_param_group(dict(params=[p for p in readout_params if p.ndim >= 2], weight_decay=weight_decay, algorithm='adamw'))
    opt.add_param_group(dict(params=[p for p in readout_params if p.ndim < 2], weight_decay=0.0, algorithm='adamw'))
    return opt


class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {n: p.detach().clone().float() for n, p in model.named_parameters()}

    @torch.no_grad()
    def update(self, model):
        named = list(model.named_parameters())
        torch._foreach_lerp_([self.shadow[n] for n, _ in named], [p for _, p in named], 1 - self.decay)


def noise_and_weights(clean, revealing, floor_mask, answer_moments=None, clean_prefix_range=None, shift=3., floor=.85,
                      recall_weight=RECALL_WEIGHT):
    """Per-tick noise levels (shifted uniform) after a random clean prefix: its length is drawn in clean_prefix_range
    (hidden-answer windows: the fact's last sighting clean, nothing clean reaches the answer), else uniformly and moved
    before any answer moment it would reach. Revealing ticks get a noise floor (where floor_mask) and the recall weight;
    clean-prefix ticks weigh 0. -> (noised latents, levels, target, weights)."""
    t = clean.shape[1]
    u = torch.rand(1, t, device=clean.device)
    levels = shift * u / (1 + (shift - 1) * u)
    if clean_prefix_range is not None and clean_prefix_range[1] > max(0, clean_prefix_range[0]):
        lo, hi = max(0, int(clean_prefix_range[0])), min(int(clean_prefix_range[1]), t - 1)
        p = int(torch.randint(lo, max(lo + 1, hi), (), device='cpu'))
    else:
        p = int(torch.randint(0, t, (), device='cpu'))
    moved = True
    while moved and answer_moments:
        moved = False
        for k in sorted(answer_moments, reverse=True):
            if k - REVEALING_BEFORE - 4 < p <= k + REVEALING_AFTER and max(0, k - REVEALING_BEFORE - 4) != p:
                p, moved = max(0, k - REVEALING_BEFORE - 4), True
    scored = torch.arange(t, device=clean.device)[None] >= p
    levels = levels * scored
    if revealing.any():
        draw = floor + (1 - floor) * torch.rand_like(levels)
        draw = torch.where(torch.rand_like(levels) < .3, 1., draw)
        levels = torch.where(floor_mask, torch.maximum(levels, draw), levels)
    weights = torch.where(revealing, recall_weight, 1.) * scored
    eps = torch.randn_like(clean.float())
    lv = levels.float().view(1, t, 1, 1, 1)
    return (1 - lv) * clean.float() + lv * eps, levels, eps - clean.float(), weights


def replay(model, clean, inputs, state, chunk=384):
    """The state after replaying recorded ticks at noise level 0 (no gradient, bf16; one call, in chunks of `chunk`)."""
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        return model(clean, inputs.float(), clean.new_zeros(clean.shape[:2]), state, chunk=chunk, predict=False)[1]


def window_backward(model, readout, batch, carry, *, readout_weight, backward_scale, black, chunk=384):
    """Accumulate one window's gradient numerator ((flow loss + readout_weight * readout loss) * ticks / scale) and return
    (the state at its end: a clean second pass over the window from its start state, or None for a hidden-answer window
    (readout None), statistics). Revealing ticks on black frames (screen fades) keep their weight but get no noise floor."""
    clean, inputs, revealing = batch['clean'], batch['inputs'].float(), batch['revealing']
    if 'replay' in batch:                                            # a restore: replay the recording up to its saved state
        carry = replay(model, *batch['replay'], carry, chunk)
    carry = model.init_state(1, 'cuda') if carry is None else [tuple(None if t is None else t.detach().clone() for t in s)
                                                              for s in carry]
    floor_mask = revealing if black is None else revealing & ~((clean.float() - black).abs().mean(dim=(2, 3, 4)) < .1)
    x, levels, target, weights = noise_and_weights(clean, revealing, floor_mask, batch.get('answer_moments'),
                                                   batch.get('clean_prefix_range'))
    if batch.get('restored'):                                        # the restored tick: a clean seed, not scored
        x, levels, weights = clean.float(), torch.zeros_like(levels), torch.zeros_like(weights)
    use_readout = readout is not None
    with torch.autocast('cuda', dtype=torch.bfloat16):
        out = model(x, inputs, levels, carry, chunk=chunk, register_means=use_readout)
    per_tick = (out[0].float() - target).square().mean(dim=(2, 3, 4))
    flow_loss = (per_tick * weights).sum() / weights.sum().clamp_min(1)
    t = clean.shape[1]
    readout_loss = flow_loss.new_zeros(())
    with torch.autocast('cuda', enabled=False):
        if use_readout:
            ticks = torch.arange(batch['start'], batch['start'] + t, device=clean.device)[None]
            readout_loss = readout.loss(out[2].float(), batch['labels'], batch['shown_since'], ticks)
        ((flow_loss + readout_weight * readout_loss) * t / backward_scale).backward()
    end = replay(model, clean, inputs, carry, chunk) if use_readout else None
    return end, dict(ticks=t, flow_loss=float(flow_loss.detach()), readout_loss=float(readout_loss.detach()))


def reduce_gradients(params, local_ticks, normalization_ticks, backward_scale, gloo, bucket_bytes=32 << 20):
    """Sum the gradient numerators over GPUs and divide by the summed fixed tick counts (one bucketed all-reduce)."""
    torch.cuda.synchronize()
    dist.barrier(group=gloo)
    ticks = torch.tensor([float(local_ticks), float(normalization_ticks)], dtype=torch.float64, device='cuda')
    used = torch.tensor([p.grad is not None for p in params], dtype=torch.int32, device='cuda')
    dist.all_reduce(ticks)
    dist.all_reduce(used, op=dist.ReduceOp.MAX)
    denominator, used = ticks.tolist()[1], used.tolist()
    buckets, bucket, size = [], [], 0
    for i, p in enumerate(params):
        if bucket and (size + p.numel() * p.element_size() > bucket_bytes or p.dtype != bucket[0][1].dtype):
            buckets.append(bucket)
            bucket, size = [], 0
        bucket.append((i, p))
        size += p.numel() * p.element_size()
    buckets.append(bucket)
    for bucket in buckets:
        flat = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for _, p in bucket])
        dist.all_reduce(flat)
        flat.mul_(backward_scale / denominator)
        offset = 0
        for i, p in bucket:
            if used[i]:
                value = flat[offset:offset + p.numel()].view_as(p)
                if p.grad is None:
                    p.grad = value.clone()
                else:
                    p.grad.copy_(value)
            else:
                p.grad = None
            offset += p.numel()


@torch.no_grad()
def broadcast_rank0(tensors, bucket_bytes=32 << 20):
    """Make every GPU hold rank 0's values (parameters and optimizer state after a step)."""
    bucket, size = [], 0

    def flush(bucket):
        flat = torch.cat([t.detach().reshape(-1) for t in bucket])
        dist.broadcast(flat, src=0)
        offset = 0
        for t in bucket:
            t.copy_(flat[offset:offset + t.numel()].view_as(t))
            offset += t.numel()
    for t in tensors:
        n = t.numel() * t.element_size()
        if bucket and (size + n > bucket_bytes or t.dtype != bucket[0].dtype):
            flush(bucket)
            bucket, size = [], 0
        bucket.append(t)
        size += n
    if bucket:
        flush(bucket)


def optimizer_state_tensors(opt):
    out = []

    def collect(v):
        if isinstance(v, torch.Tensor):
            out.append(v)
        elif isinstance(v, dict):
            for k in sorted(v, key=repr):
                collect(v[k])
        elif isinstance(v, (tuple, list)):
            for x in v:
                collect(x)
    collect(opt.state_dict())
    return out


def main(c, resume=None, name=lambda playthrough: playthrough):
    """c: the stateful section of a model config (configs/pokeworld-*.json); name: the playthrough names hashed for the
    ignored-press draws."""
    dist.init_process_group('nccl')
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', 0)))
    gloo = dist.new_group(backend='gloo')
    os.environ.setdefault('TRITON_F32_DEFAULT', 'tf32')
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.allow_tf32 = False
    from safetensors.torch import load_file
    cfg = read_config(c['init'], registers=c['registers'], read_blocks=c['read_blocks'], state_clamp=c['state_clamp'])
    torch.manual_seed(c['seed'])                         # the new parameters (registers, readout) draw from this
    model = build(cfg)
    missing, unexpected = model.load_state_dict(load_file(Path(c['init'])/'model.safetensors'), strict=False)
    assert not unexpected and all(k.startswith('register_') for k in missing), (missing, unexpected)
    data = TrainingData(c['data'], c['recordings'], c['ignored_prob'], c['seed'], name)
    readout = Readout(cfg.dim, data.fields)
    model, readout = model.cuda(), readout.cuda()
    model.grad_checkpoint = True
    model.use_fast_state_clamp(True)
    params = [p for _, p in ordered_parameters(model)] + list(readout.parameters())
    broadcast_rank0([*params, *model.buffers()])
    s = c['seed'] + 7919 * (rank + 1)
    torch.manual_seed(s); random.seed(s); np.random.seed(s)
    opt = optimizer(model, readout, c['lr'], c['weight_decay'])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: min(1., (step + 1) / c['warmup']))
    ema = EMA(model, c['ema'])
    walk, hidden = Walk(data, c['seed'] + 1009 * rank, c['human_weight']), HiddenAnswers(data, c['seed'], rank)
    step, out = 0, Path(c['out'])
    if resume:
        step = load_state(resume, model, readout, opt, sched, ema, walk, hidden, rank)
    black = data.black.cuda()
    while step < c['updates']:
        opt.zero_grad(set_to_none=True)
        play_ticks, hidden_ticks, rows = 0, 0, []
        while play_ticks < c['min_play_ticks']:
            batch = to_cuda(walk.next())
            end, row = window_backward(model, readout, batch, walk.carry_on('cuda'), readout_weight=c['readout_weight'],
                                       backward_scale=c['loss_scale_ticks'], black=black)
            finite = np.isfinite(row['flow_loss']) and np.isfinite(row['readout_loss']) and all(
                torch.isfinite(t).all() for block in end for t in block if t is not None)
            walk.advance(end)
            if not finite:
                walk.drop()
            play_ticks += row['ticks']
            rows.append(row)
        for _ in range(c['hidden_answer_windows']):
            w = hidden.draw()
            batch = to_cuda(data.hidden_answer_window(w))
            memory = hidden_answer_memory(model, data, w, c['replay_ticks'])
            _, row = window_backward(model, None, batch, memory, readout_weight=0., backward_scale=c['loss_scale_ticks'],
                                     black=black)
            hidden_ticks += row['ticks']
            rows.append(row)
        reduce_gradients(params, play_ticks + hidden_ticks, c['normalization_ticks'] + hidden_ticks, c['loss_scale_ticks'], gloo)
        norm = torch.nn.utils.clip_grad_norm_(params, c['grad_clip'])
        if torch.isfinite(norm):
            opt.step()
            broadcast_rank0([*params, *optimizer_state_tensors(opt)])
            sched.step()
            ema.update(model)
        else:
            opt.zero_grad(set_to_none=True)
        step += 1
        if rank == 0:
            print(json.dumps(dict(update=step, grad_norm=float(norm), lr=float(sched.get_last_lr()[0]),
                                  flow_loss=float(np.mean([r['flow_loss'] for r in rows])))), flush=True)
        if step % c['checkpoint_every'] == 0 or step == c['updates']:
            save_state(out/f'step_{step:06d}', step, model, readout, opt, sched, ema, walk, hidden, rank, world)
    dist.destroy_process_group()


def to_cuda(batch):
    return {k: (v.cuda() if torch.is_tensor(v) else tuple(x.cuda() for x in v) if k == 'replay' else v) for k, v in batch.items()}


def hidden_answer_memory(model, data, w, replay_ticks):
    """The state at a hidden-answer window's start: the last `replay_ticks` ticks of its playthrough's actual history
    replayed from an empty state (restored ticks with no inputs)."""
    p, state = data.by_name[w['playthrough']], model.init_state(1, 'cuda')
    for lo, hi, restored in data.replay_spans(w, replay_ticks):
        for a in range(lo, hi, 384):
            b = min(a + 384, hi)
            inputs = torch.from_numpy(data.inputs(p, a, b))[None].cuda().float() * (not restored)
            state = replay(model, torch.from_numpy(p.clean(a, b))[None].cuda(), inputs, state)
    return state


def save_state(d, step, model, readout, opt, sched, ema, walk, hidden, rank, world):
    d.mkdir(parents=True, exist_ok=True)
    torch.save(dict(walk=dict(rng=walk.rng.getstate(), playthrough=None if walk.playthrough is None else walk.playthrough.name,
                              window=walk.window_index, carry=walk.carry, memory_copies=walk.memory_copies),
                    hidden_answers=dict(rng=hidden.rng.getstate(), order=hidden.cycle.order, pos=hidden.cycle.pos,
                                        owed=hidden.cycle.owed),
                    rng=dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(), python=random.getstate(),
                             numpy=np.random.get_state())), d/f'rank{rank}.pt')
    if rank == 0:
        save(model, d/'model')
        ema_model = build(model.cfg)
        ema_model.load_state_dict({n: ema.shadow[n] for n in ema_model.state_dict()})
        save(ema_model, d/'ema')
        torch.save(dict(step=step, world=world, readout=readout.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        ema=ema.shadow), d/'trainer.pt')


def load_state(d, model, readout, opt, sched, ema, walk, hidden, rank):
    d = Path(d)
    t = torch.load(d/'trainer.pt', map_location='cuda', weights_only=False)
    assert t['world'] == dist.get_world_size(), 'resume with the same number of GPUs'
    from safetensors.torch import load_file
    model.load_state_dict(load_file(d/'model'/'model.safetensors'))
    readout.load_state_dict(t['readout']); opt.load_state_dict(t['opt']); sched.load_state_dict(t['sched'])
    ema.shadow = t['ema']
    r = torch.load(d/f'rank{rank}.pt', map_location='cpu', weights_only=False)
    walk.rng.setstate(r['walk']['rng'])
    walk.playthrough = None if r['walk']['playthrough'] is None else walk.data.by_name[r['walk']['playthrough']]
    walk.window_index, walk.carry, walk.memory_copies = r['walk']['window'], r['walk']['carry'], r['walk']['memory_copies']
    hidden.rng.setstate(r['hidden_answers']['rng'])
    hidden.cycle.order, hidden.cycle.pos, hidden.cycle.owed = (r['hidden_answers'][k] for k in ('order', 'pos', 'owed'))
    torch.set_rng_state(r['rng']['torch']); torch.cuda.set_rng_state(r['rng']['cuda'])
    random.setstate(r['rng']['python']); np.random.set_state(r['rng']['numpy'])
    return t['step']
