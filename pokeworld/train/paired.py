"""Paired rollout training: practice story decisions in closed loop, in pairs.

Every update each GPU trains windows of play (up to 512 ticks each, at least 512 play ticks, with the stateful-training
objective) and four practice windows. A practice window holds 128 recorded ticks of context and then the self-rollout
from a scene's trigger: a recorded scene start, or its counterpart where the scene must not start; a history pair repeats
the same approach to a trigger from two constructed histories (from the emulator), the scene due in one and over in the
other. Its memory is the model's replay of the playthrough's actual history (recorded windows: a cached state refreshed
every 12 updates, advanced over the last 1,536 ticks with the current weights; history pairs: their playthrough's whole
recorded prefix). The window is trained with recorded context (diffusion forcing, a clean prefix of at most 128 ticks)
and in closed loop: the context is re-run cleanly with gradient, then the rollout is generated from the model's own
frames (two Euler steps; each tick scores the sampler's velocity at noise level 1 and one extra draw at noise level
U[.85, 1) of the recorded frame), and the generated frames are detached and committed, so gradients reach earlier ticks
only through the recurrent state. Draws come in 12-update blocks over 6 playthroughs; a scene start or a history pair is
followed by its counterpart (so are later scene windows). Each practice window's gradient is capped at the running
median of the last 256 window norms.

  torchrun --nproc_per_node 4 scripts/train.py paired --config configs/pokeworld-gdn2.json
"""
import collections
import json
import os
import random
import statistics
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from .. import rollout as R
from ..data import Cycle, TrainingData, Walk, tensor
from ..model import build, read_config, save
from .stateful import (RECALL_WEIGHT, Readout, broadcast_rank0, optimizer, optimizer_state_tensors, ordered_parameters,
                       reduce_gradients, replay, to_cuda, window_backward)

# scene classes and their weights, in the order the paper's runs drew them
CLASS_WEIGHTS = dict(scene_start=4., scene_later=2., history_pair=1., talk_start=1., talk_later=.5)
WITH_COUNTERPART = ('scene_start', 'scene_later', 'history_pair')
PLAYTHROUGH_RING_SEED_TAG, RANK_SEED_TAG = 'recipe-source-ring:v1', 'recipe-rank'   # hash-seed strings of the paper's runs


class Practice:
    """The practice windows (recordings/annotations/practice.json): recorded scene windows and history-pair members."""

    def __init__(self, data, recordings, regenerated):
        a = json.loads((Path(recordings)/'annotations'/'practice.json').read_text())
        h = json.loads((Path(recordings)/'annotations'/'history.json').read_text())
        self.data, self.windows, self.scene_order, self.context_ticks = data, a['windows'], a['scene_order'], a['context_ticks']
        self.members, self.history_dir = h['members'], Path(regenerated)/'history'
        self.member_index = {w['member']: i for i, w in enumerate(self.windows) if w['kind'] == 'constructed'}

    def read(self, i):
        w, ctx = self.windows[i], self.context_ticks
        if w['kind'] == 'recorded':
            p = self.data.by_name[w['playthrough']]
            lo, hi = w['start'] - ctx, w['end']
            return dict(clean=tensor(p.clean(lo, hi)), inputs=tensor(self.data.inputs(p, lo, hi)),
                        revealing=tensor(p.ann['revealing'][lo:hi]), rollout=(ctx, hi - lo), playthrough=p.name)
        m = self.members[w['member']]
        p = self.data.by_name[m['playthrough']]
        z = np.load(self.history_dir/f"{w['member']}.npz")
        lat, inp = z['latents'][:m['end']], z['inputs'][:m['end']]
        revealing = np.zeros(len(z['latents']), bool)
        revealing[m['revealing']] = True
        lo, hi = m['prefix']['lo'], m['prefix']['hi']
        clean = np.concatenate([p.clean(lo, hi), lat.astype(np.float32)])
        inputs = np.concatenate([p.inputs(lo, hi), inp]).astype(np.float32)
        mask = np.concatenate([np.zeros(hi - lo, bool), revealing[:m['end']]])
        crop = hi - lo + m['start'] - ctx
        batch = dict(clean=tensor(clean[crop:]), inputs=tensor(inputs[crop:]), revealing=tensor(mask[crop:]),
                     rollout=(ctx, len(clean) - crop), playthrough=p.name, history_pair=True)
        if crop:
            batch['replay'] = (tensor(clean[:crop]), tensor(inputs[:crop]))
        return batch


class Sampler:
    """Draws every update of a 12-update block for every GPU at once: 6 playthroughs per block from a shuffled ring; a
    scene class by weight, its scene by cycling, a window of that scene uniformly; the draw after a scene start, later
    scene window or history pair is one of its counterparts."""

    def __init__(self, practice, seed, world, practice_windows=4, block_updates=12, playthroughs_per_block=6, pair_cap=60,
                 pairs_per_repeat=10):
        self.windows, self.world, self.per_update = practice.windows, world, practice_windows
        self.block_updates, self.playthroughs_per_block = block_updates, playthroughs_per_block
        self.by_class, self.counterparts = collections.defaultdict(list), collections.defaultdict(list)
        scenes = collections.defaultdict(set)
        for i, w in enumerate(self.windows):
            if w['scene_class'] == 'counterpart':
                for s in w['scenes']:
                    self.counterparts[s, w['playthrough']].append(i)
            else:
                self.by_class[w['scene_class'], w['scenes'][0], w['playthrough']].append(i)
                scenes[w['scene_class']].add(w['scenes'][0])
        self.member_index = practice.member_index
        self.playthroughs = sorted({w['playthrough'] for w in self.windows})
        random.Random(f'{seed}:{PLAYTHROUGH_RING_SEED_TAG}').shuffle(self.playthroughs)
        self.classes = list(CLASS_WEIGHTS)
        self.rng = [random.Random(f'{seed}:{RANK_SEED_TAG}:{r}') for r in range(world)]
        n = collections.Counter(w['scenes'][0] for w in self.windows if w['scene_class'] == 'history_pair')
        repeats = {s: max(1, round(min(k, pair_cap) / pairs_per_repeat)) for s, k in n.items()}
        self.cycles = [{c: Cycle([s for s in practice.scene_order if s in scenes[c]
                                  for _ in range(repeats.get(s, 1) if c == 'history_pair' else 1)])
                        for c in self.classes} for _ in range(world)]
        self.pending, self.block_id, self.plan = [None] * world, None, None

    def block_playthroughs(self, block):
        return [self.playthroughs[(block * self.playthroughs_per_block + i) % len(self.playthroughs)]
                for i in range(self.playthroughs_per_block)]

    def draw(self, r, playthroughs, counterpart_playthroughs):
        rng = self.rng[r]
        if self.pending[r] is not None:
            scene, playthrough, first = self.pending[r]
            self.pending[r] = None
            named = self.windows[first].get('counterparts')
            same = self.counterparts.get((scene, playthrough), []) if playthrough in playthroughs else []
            if named:
                same = [self.member_index[k] for k in named]
            return rng.choice(same or [i for q in playthroughs for i in self.counterparts.get((scene, q), [])])
        for _ in range(64):
            cls = rng.choices(self.classes, weights=[CLASS_WEIGHTS[c] for c in self.classes])[0]
            available = {s for (c, s, q) in self.by_class if c == cls and q in playthroughs}
            if cls in WITH_COUNTERPART:
                available = {s for s in available if any((s, q) in self.counterparts for q in counterpart_playthroughs)}
            scene = self.cycles[r][cls].next(rng, available)
            if scene is not None:
                break
        i = rng.choice([i for q in playthroughs for i in self.by_class.get((cls, scene, q), [])])
        if cls in WITH_COUNTERPART:
            self.pending[r] = (scene, self.windows[i]['playthrough'], i)
        return i

    def update(self, step):
        block, k = divmod(step, self.block_updates)
        if self.block_id != block:
            now, following = self.block_playthroughs(block), self.block_playthroughs(block + 1)
            last = self.block_updates - 1
            self.plan = [[[self.draw(r, now, following if k == last and j == self.per_update - 1 else now)
                           for j in range(self.per_update)] for r in range(self.world)] for k in range(self.block_updates)]
            self.block_id = block
        return block, k, self.plan[k]

    def block_windows(self):
        return sorted({i for row in self.plan for x in row for i in x})


class HistoryCache:
    """Memory at recorded practice windows: the playthrough's actual history up to the window's context, as a cached
    state at all but its last 1,536 ticks (rebuilt every block with the current weights, split over GPUs by playthrough)
    advanced over those 1,536 ticks at every use."""

    def __init__(self, practice, replay_ticks=1536, chunk=384):
        self.p, self.data, self.replay_ticks, self.chunk = practice, practice.data, replay_ticks, chunk
        self.plans, self.cached_states = {}, {}

    def plan(self, i):
        w = self.p.windows[i]
        pt = self.data.by_name[w['playthrough']]
        spans = pt.history(w['start'] - self.p.context_ticks)
        keep, cached, replayed = max(0, sum(hi - lo for lo, hi, _ in spans) - self.replay_ticks), [], []
        for lo, hi, restored in spans:
            n = min(keep, hi - lo)
            if n:
                cached.append((lo, lo + n, restored))
            if n < hi - lo:
                replayed.append((lo + n, hi, restored))
            keep -= n
        return dict(playthrough=w['playthrough'], cached_tick=cached[-1][1] if cached else 0, cached_spans=cached,
                    replay_spans=replayed)

    def advance(self, model, pt, spans, carry):
        for lo, hi, restored in spans:
            for s in range(lo, hi, self.chunk):
                e = min(s + self.chunk, hi)
                inputs = torch.from_numpy(self.data.inputs(pt, s, e))[None].cuda().float() * (not restored)
                carry = replay(model, torch.from_numpy(pt.clean(s, e))[None].cuda(), inputs, carry, self.chunk)
        return carry

    def build(self, model, playthrough):
        """Cached states of one playthrough at its windows' cached ticks: one chain from tick 0 through every cached tick
        and restore point (in tick order), each step from the latest earlier state after the last restore before it."""
        pt, ids = self.data.by_name[playthrough], [i for i, q in self.plans.items() if q['playthrough'] == playthrough]
        requested = {self.plans[i]['cached_tick'] for i in ids}
        targets = set(requested)
        for i in ids:
            for a, b in zip(self.plans[i]['cached_spans'], self.plans[i]['cached_spans'][1:]):
                if b[2]:
                    targets.add(a[1])
        states, out = {0: model.init_state(1, 'cuda')}, {}

        def at(end):
            if end in states:
                return states[end]
            previous = [t for t in pt.restores if t < end]
            t = max(previous) if previous else None
            after_restore = t + 1 if t is not None else 0
            available = [s for s in states if after_restore <= s <= end]
            if available:
                lo = max(available)
                carry = states[lo]
            else:
                carry = self.advance(model, pt, [(t, t + 1, True)], at(pt.restores[t][1]))
                lo = t + 1
                states[lo] = carry
            states[end] = self.advance(model, pt, [(lo, end, False)], carry)
            return states[end]
        for stop in sorted(targets):
            carry = at(stop)
            if stop in requested:
                out[stop] = [tuple(None if x is None else x.detach().cpu().clone() for x in block) for block in carry]
        return out

    def refresh(self, model, windows, rank, world, gloo):
        self.plans = {i: self.plan(i) for i in windows if self.p.windows[i]['kind'] == 'recorded'}
        cost = collections.defaultdict(int)
        for q in self.plans.values():
            cost[q['playthrough']] = max(cost[q['playthrough']], q['cached_tick'])
        loads, owners = [0] * world, {}
        for pt in sorted(cost, key=lambda name: (-cost[name], name)):
            r = min(range(world), key=lambda r: (loads[r] + cost[pt], r))
            owners[pt] = r
            loads[r] += cost[pt]
        self.cached_states = {}
        with torch.no_grad():
            local = {pt: self.build(model, pt) for pt in sorted(cost) if owners[pt] == rank}
        for pt in sorted(cost):
            box = [local.get(pt)]
            dist.broadcast_object_list(box, src=owners[pt], group=gloo)
            self.cached_states[pt] = box[0]

    def memory(self, model, i):
        q = self.plans[i]
        carry = [tuple(None if x is None else x.cuda() for x in block)
                 for block in self.cached_states[q['playthrough']][q['cached_tick']]]
        return self.advance(model, self.data.by_name[q['playthrough']], q['replay_spans'], carry)


def history_pair_memory(model, data, practice, i, states_by_playthrough):
    """A history-pair member's memory: its playthrough recorded from tick 0 to the member's prefix, with the current
    weights (shared within an update by the members of one playthrough, extended from the latest earlier stop)."""
    m = practice.members[practice.windows[i]['member']]
    pt, stop = data.by_name[m['playthrough']], m['prefix']['lo']
    states = states_by_playthrough.setdefault(pt.name, {0: model.init_state(1, 'cuda')})
    if stop not in states:
        previous = max(t for t in states if t <= stop)
        carry = states[previous]
        for a in range(previous, stop, 384):
            b = min(a + 384, stop)
            carry = replay(model, torch.from_numpy(pt.clean(a, b))[None].cuda(),
                           torch.from_numpy(pt.inputs(a, b))[None].cuda().float(), carry)
        states[stop] = carry
    return states[stop]


def practice_backward(model, batch, memory, backward_scale, floor=.85, shift=3., context_ticks=128):
    """One practice window: the term with recorded context, then the rollout term (separate backwards)."""
    clean, inputs, revealing = batch['clean'], batch['inputs'].float(), batch['revealing']
    carry = memory if memory is not None else model.init_state(1, 'cuda')
    if 'replay' in batch:
        carry = replay(model, *batch['replay'], carry)
    carry = [tuple(None if x is None else x.detach() for x in block) for block in carry]
    t, dev = clean.shape[1], clean.device
    u = torch.rand(1, t, device=dev)                                 # (drawn and discarded, as in the paper's runs)
    torch.randint(0, t, (1,), device=dev)
    p = torch.randint(0, min(context_ticks, t - 1) + 1, (1,), device=dev)
    scored = torch.arange(t, device=dev)[None] >= p[:, None]
    u = torch.rand(1, t, device=dev)
    levels = shift * u / (1 + (shift - 1) * u) * scored
    if revealing.any():
        draw = floor + (1 - floor) * torch.rand_like(levels)
        draw = torch.where(torch.rand_like(levels) < .3, 1., draw)
        levels = torch.where(revealing, torch.maximum(levels, draw), levels)
    weights = torch.where(revealing, RECALL_WEIGHT, 1.) * scored
    eps = torch.randn_like(clean.float())
    lv = levels.float().view(1, t, 1, 1, 1)
    x = (1 - lv) * clean.float() + lv * eps
    with torch.autocast('cuda', dtype=torch.bfloat16):
        pred, _ = model(x, inputs, levels, carry)
    flow_loss = ((pred.float() - (eps - clean.float())).square().mean(dim=(2, 3, 4)) * weights).sum() / weights.sum().clamp_min(1)
    with torch.autocast('cuda', enabled=False):
        (flow_loss * t / backward_scale).backward()
    a, b = batch['rollout']
    with torch.autocast('cuda', dtype=torch.bfloat16):              # the context, cleanly, with gradient
        for s in range(0, a, 384):
            e = min(s + 384, a)
            _, carry = model(clean[:, s:e], inputs[:, s:e], clean.new_zeros(1, e - s), carry, predict=False)
    with torch.autocast('cuda', enabled=False):
        target = clean[:, a:b].float()
        noise = torch.randn_like(target, dtype=torch.float32)
        grid = R.sigmas(2, model.cfg.shift, dev)
        terms = []
        for k in range(b - a):
            x, inp, tgt = noise[:, k:k + 1], inputs[:, a + k:a + k + 1], target[:, k:k + 1]
            v, _ = model(x, inp, grid[0].expand(1, 1), carry)
            t1 = (v.float() - (x - tgt)).square().mean(dim=(1, 2, 3, 4))
            sig = floor + (1. - floor) * torch.rand(1, 1, device=dev)
            eps2 = torch.randn_like(tgt)
            sb = sig.view(1, 1, 1, 1, 1)
            v2, _ = model((1 - sb) * tgt + sb * eps2, inp, sig, carry)
            terms.append(.5 * (t1 + (v2.float() - (eps2 - tgt)).square().mean(dim=(1, 2, 3, 4))))
            x = x + (grid[1] - grid[0]) * v.detach().float()
            with torch.no_grad():
                v, _ = model(x, inp, grid[1].expand(1, 1), carry)
                x = (x + (grid[2] - grid[1]) * v.detach().float()).detach()
            if k + 1 < b - a:
                _, carry = model(x, inp, x.new_zeros(1, 1), carry, predict=False)
        rollout_loss = torch.stack(terms, dim=1).sum()
        (rollout_loss / backward_scale).backward()
    return dict(ticks=t, generated=b - a, flow_loss=float(flow_loss.detach()), rollout_loss=float(rollout_loss.detach()))


def capped_backward(params, fn, window_norms, norm_scale, min_windows=20):
    """Run one practice window's backward alone and cap its gradient norm (in update units, norm_scale) at the running
    median of the last window norms (once there are min_windows of them)."""
    stash = [p.grad for p in params]
    for p in params:
        p.grad = None
    row = fn()
    grads = [p.grad for p in params if p.grad is not None]
    norm = float(torch.linalg.vector_norm(torch.stack([g.detach().float().norm() for g in grads]))) * norm_scale
    cap = statistics.median(window_norms) if len(window_norms) >= min_windows else None
    scale = cap / norm if cap is not None and norm > cap else 1.
    window_norms.append(norm)
    for p, before in zip(params, stash):
        if p.grad is not None and scale != 1.:
            p.grad.mul_(scale)
        if before is not None:
            p.grad = before if p.grad is None else p.grad.add_(before)
    return dict(row, grad_norm=norm, cap_scale=scale)


def main(c, name=lambda playthrough: playthrough):
    """c: the paired section of a model config (configs/pokeworld-*.json); name: the playthrough names hashed for the
    ignored-press draws."""
    dist.init_process_group('nccl')
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', 0)))
    gloo = dist.new_group(backend='gloo')
    os.environ.setdefault('TRITON_F32_DEFAULT', 'tf32')
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.allow_tf32 = False
    from safetensors.torch import load_file
    cfg = read_config(c['init'])
    torch.manual_seed(c['seed'])
    model = build(cfg)
    model.load_state_dict(load_file(Path(c['init'])/'model.safetensors'))
    data = TrainingData(c['data'], c['recordings'], c['ignored_prob'], c['seed'], name)
    readout = Readout(cfg.dim, data.fields)
    readout.load_state_dict(torch.load(c['init_readout'], map_location='cpu'))
    model, readout = model.cuda(), readout.cuda()
    model.grad_checkpoint = True
    model.use_fast_state_clamp(True)
    params = [p for _, p in ordered_parameters(model)] + list(readout.parameters())
    s = c['seed'] + 7919 * (rank + 1)
    torch.manual_seed(s); random.seed(s); np.random.seed(s)
    opt = optimizer(model, readout, c['lr'], c['weight_decay'])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: min(1., (step + 1) / c['warmup']))
    for p in data.playthroughs:                                     # this stage walks windows of play of up to 512 ticks
        p.ann['play_windows'] = p.ann['paired_play_windows']
    walk = Walk(data, c['seed'] + 1009 * rank, c['human_weight'])
    practice = Practice(data, c['recordings'], c['data'])
    sampler = Sampler(practice, c['seed'], world, practice_windows=c['practice_windows'])
    cache, window_norms = HistoryCache(practice, c['replay_ticks']), collections.deque(maxlen=c['grad_cap_windows'])
    step, out = 0, Path(c['out'])
    while step < c['updates']:
        block, k, plan = sampler.update(step)
        if k == 0:
            cache.refresh(model, sampler.block_windows(), rank, world, gloo)
        opt.zero_grad(set_to_none=True)
        play_ticks = 0
        while play_ticks < c['min_play_ticks']:
            batch = to_cuda(walk.next())
            end, r = window_backward(model, readout, batch, walk.carry_on('cuda'), readout_weight=c['readout_weight'],
                                     backward_scale=c['loss_scale_ticks'], black=None, chunk=c['play_chunk'])
            walk.advance(end)
            play_ticks += r['ticks']
        batches = [(i, to_cuda(practice.read(i))) for i in plan[rank]]
        ticks = sum(b['clean'].shape[1] for _, b in batches)
        norm_scale = c['loss_scale_ticks'] / (world * (c['normalization_ticks'] + ticks))
        pair_states = {}
        for i, batch in batches:
            memory = (history_pair_memory(model, data, practice, i, pair_states) if batch.get('history_pair')
                      else cache.memory(model, i))
            capped_backward(params, lambda: practice_backward(model, batch, memory, c['loss_scale_ticks']), window_norms,
                            norm_scale)
        reduce_gradients(params, play_ticks + ticks, c['normalization_ticks'] + ticks, c['loss_scale_ticks'], gloo)
        norm = torch.nn.utils.clip_grad_norm_(params, c['grad_clip'])
        if torch.isfinite(norm):
            opt.step()
            broadcast_rank0([*params, *optimizer_state_tensors(opt)])
            sched.step()
        else:
            opt.zero_grad(set_to_none=True)
        step += 1
        if rank == 0:
            print(json.dumps(dict(update=step, grad_norm=float(norm), lr=float(sched.get_last_lr()[0]))), flush=True)
        if rank == 0 and (step % c['checkpoint_every'] == 0 or step == c['updates']):
            save(model, out/f'step_{step:06d}'/'model')
            torch.save(readout.state_dict(), out/f'step_{step:06d}'/'readout.pt')
    dist.destroy_process_group()
