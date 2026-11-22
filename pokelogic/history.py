"""History: does a story decision follow the playthrough's history when the screen carries no answer?

A history pair repeats the same approach to a scene's trigger in two histories: in one the scene is due, in the other it
is over (in a few pairs: not yet due). Both members receive identical inputs over the generated window. Each member's
memory is the model's replay of its own recorded history: the playthrough up to the split, the constructed history's
ticks, then 128 recorded ticks of the screen; the model then generates 72 ticks from 8 ticks before the trigger under
the screen's recorded inputs, with the same noise for both members. On the latent cells where the recorded outcomes of
the two members differ after the trigger (+ 10 ticks; mean |due - over| over channels > OUTCOME_DIFF), a generation
follows its history when it is closer to its own member's recorded outcome (the pair grader); a pair passes when both
members do. Scenes with fewer than ten pairs, or whose screens alone tell the members apart (a screen-only classifier
above chance), are rolled but not scored.

Memory is replayed in chunks of 384 ticks; the playthrough parts of a pair set's histories form one chain per playthrough
(stops in tick order), and rollouts run in batches of 24 rows (4 pairs x 2 members x 3 seeds), as in the paper's run.
The attention baseline starts each row from the screen's last whole chunks of context.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from pokeworld import rollout as R
from .benchmark import SEEDS, SPECS, noise, tick_frames

OUTCOME_DIFF, SETTLE, BATCH, CHUNK = .25, 10, 24, 384
MEMBERS = ('due', 'over')


def closer_to_due(g, due, over, lo):
    """The pair grader: > 0 when the generation is closer to the due member's recorded outcome on the latent cells where
    the two recorded outcomes differ."""
    mask = np.abs(due[lo:] - over[lo:]).mean(1) > OUTCOME_DIFF
    d = g[lo:]
    to_due = (((d - due[lo:]) ** 2).mean(1) * mask).sum() / max(1, mask.sum())
    to_over = (((d - over[lo:]) ** 2).mean(1) * mask).sum() / max(1, mask.sum())
    return float(to_over - to_due)


class Members:
    """The history-pair members (specs/history.json) and their regenerated latents (data/history/<member>.npz)."""

    def __init__(self, data, spec):
        self.data, self.members, self.context_ticks = Path(data), spec['members'], spec['context_ticks']
        self._constructed, self._playthroughs = {}, {}

    def constructed(self, name):
        if name not in self._constructed:
            z = np.load(self.data/'history'/f'{name}.npz')
            self._constructed[name] = (z['latents'], z['inputs'])
        return self._constructed[name]

    def playthrough(self, name):
        if name not in self._playthroughs:
            d = self.data/'playthroughs'/name
            self._playthroughs[name] = (np.load(d/'latents.npy', mmap_mode='r'), np.load(d/'buttons.npy', mmap_mode='r'))
        return self._playthroughs[name]

    def recorded(self, name, lo, hi):
        lat, buttons = self.playthrough(name)
        return np.array(lat[lo:hi]), np.array(buttons[tick_frames(np.arange(lo, hi)).ravel()].reshape(hi - lo, 40))

    def stop(self, name):
        m = self.members[name]
        return m['playthrough'], (m['prefix']['lo'] if m['prefix']['source'] == 'recorded' else m['split_tick'])

    def read(self, name):
        """(restore part, context, rollout part) of a member: latents float32 and inputs, as recorded."""
        m, p = self.members[name], self.members[name]['prefix']
        if p['source'] == 'recorded':
            plat, pinp = self.recorded(m['playthrough'], p['lo'], p['hi'])
        else:
            lat, inp = self.constructed(p['member'])
            plat, pinp = lat[p['lo']:p['hi']], inp[p['lo']:p['hi']]
        lat, inp = self.constructed(name)
        clean = np.concatenate([plat, lat[:m['end']]]).astype(np.float32)
        inputs = np.concatenate([pinp, inp[:m['end']]]).astype(np.float32)
        crop = len(plat) + m['start'] - self.context_ticks
        c = self.context_ticks
        return (clean[:crop], inputs[:crop]), (clean[crop:crop + c], inputs[crop:crop + c]), (clean[crop + c:], inputs[crop + c:])


def replay(model, latents, inputs, state):
    for s in range(0, len(latents), CHUNK):
        state = R.replay(model, torch.from_numpy(latents[s:s + CHUNK])[None].cuda(),
                         torch.from_numpy(inputs[s:s + CHUNK].astype(np.float32))[None].cuda(), state)
    return state


def run_history(model, data, results):
    spec = json.loads((SPECS/'history.json').read_text())
    members = Members(data, spec)
    windowed = model.cfg.backbone == 'attention'
    for set_name in dict.fromkeys(p['set'] for p in spec['pairs']):
        pairs = [p for p in spec['pairs'] if p['set'] == set_name]
        chains = {}
        if not windowed:                                   # the playthrough part of every member's history, one chain each
            stops = defaultdict(set)
            for p in pairs:
                for k in MEMBERS:
                    pt, t = members.stop(p[k])
                    stops[pt].add(t)
            for pt, ts in stops.items():
                chains[pt], state, at = {}, model.init_state(1, 'cuda'), 0
                for t in sorted(ts):
                    for s in range(at, t, CHUNK):
                        lat, inp = members.recorded(pt, s, min(s + CHUNK, t))
                        state = replay(model, lat.astype(np.float32), inp, state)
                    chains[pt][t], at = state, t
        rows = []
        for i, p in enumerate(pairs):
            rows += pair_rows(model, members, p, chains, windowed)
            if len(rows) >= BATCH or i == len(pairs) - 1:
                grade_batch(model, members, rows, results, windowed)
                rows = []


def pair_rows(model, members, p, chains, windowed):
    """The pair's rows: (pair, member, seed, memory or context, rollout inputs, noise)."""
    out = []
    for member in MEMBERS:
        name = p[member]
        restore, context, rollout = members.read(name)
        if windowed:
            memory = context
        else:
            pt, t = members.stop(name)
            h = chains[pt][t]
            m = members.members[name]
            if m['prefix']['source'] == 'constructed':
                lat, inp = members.constructed(m['prefix']['member'])
                h = replay(model, lat[:m['prefix']['lo']].astype(np.float32), inp[:m['prefix']['lo']], h)
            h = replay(model, *restore, h)
            memory = replay(model, *context, h)
        for s in range(len(SEEDS)):
            out.append(dict(pair=p, member=member, seed=s, memory=memory, inputs=rollout[1],
                            noise=noise(p['noise'][s], len(rollout[1]))))
    return out


def roll(model, rows, windowed):
    """The rows' generated latents [(72, 48, 10, 15) float32]: one batched closed loop (attention baseline: row by row)."""
    if windowed:
        return [roll_windowed(model, r) for r in rows]
    state = [tuple(None if block[0][k] is None else torch.cat([b[k] for b in block]) for k in range(len(block[0])))
             for block in zip(*[r['memory'] for r in rows])]
    inputs = torch.from_numpy(np.stack([r['inputs'] for r in rows])).cuda()
    return list(R.sample(model, inputs, state, torch.cat([r['noise'] for r in rows]).cuda())[0].float().cpu().numpy())


def grade_batch(model, members, rows, results, windowed):
    gen = roll(model, rows, windowed)
    by_pair = defaultdict(dict)
    for r, g in zip(rows, gen):
        by_pair[r['pair']['id']][r['member'], r['seed']] = (r['pair'], g)
    for pid, gs in by_pair.items():
        p = next(iter(gs.values()))[0]
        due, over = members.read(p['due'])[2][0], members.read(p['over'])[2][0]
        lo = members.members[p['due']]['trigger_offset'] + SETTLE
        for s in range(len(SEEDS)):
            score_due = closer_to_due(gs['due', s][1], due, over, lo)
            score_over = closer_to_due(gs['over', s][1], due, over, lo)
            results.write(json.dumps(dict(id=pid, seed=s, column='history', scene=p['scene'], scored=p['scored'],
                                          scores=[round(score_due, 5), round(score_over, 5)],
                                          **{'pass': score_due > 0 and not score_over > 0})) + '\n')
    results.flush()


def roll_windowed(model, r):
    c = model.cfg.chunk_ticks
    lat, inp = r['memory']
    n = (len(lat) // c) * c
    state = R.replay(model, torch.from_numpy(lat[-n:])[None].cuda(), torch.from_numpy(inp[-n:])[None].cuda(),
                     model.init_state())
    t = len(r['inputs'])
    gen, _ = R.sample(model, torch.from_numpy(r['inputs'][:t - t % c])[None].cuda(), state, r['noise'][:, :t - t % c].cuda())
    g = gen[0].float().cpu().numpy()
    return np.concatenate([g, np.repeat(g[-1:], t - len(g), 0)]) if len(g) < t else g
