"""PokéLogic: the game logic of a video world model, on nine held-out playthroughs (Tab. 1 of the paper).

Every test is a window of a held-out playthrough with an expected outcome from the program state. The model's memory is
built from the recording up to the window (recurrent models: the recorded latents replayed through the model; across a
recorded restore, the playthrough's actual history: the ticks before the restored point, then the restored tick with no
inputs), then the model generates the window in closed loop from its own latents under the window's inputs, three noise
seeds per test. Inputs are the recorded inputs that have an effect in the game (the A presses the game ignored are
removed); Effective and Ignored (press) tests use the raw inputs, Branch tests one alternative's inputs. The attention
baseline's memory is its window of recorded ticks. Frames are decoded by the benchmark decoder and graded (graders/)
against the recording.

Reproducibility. Generated latents depend on the batch they are rolled in (GPU kernels depend on the batch size, not on
the other rows), and memory replay on where its chunks start. Both follow the paper's evaluation: the memory stops at every
test's start, in order, and continues in chunks of 384 ticks from the previous stop; tests of one window length are
batched in start order, a batch rolled once it holds min(16, 2048 // length) tests (x 3 seeds), the rest at the end. Tests
outside Tab. 1's columns (the appendix's Door and Map diagnostics, the story-change returns, menu and rarely seen battle
branches; this release does not grade them) are rolled with the others: they keep the batches and memory stops of the
paper's run, and their windows (except branches) enter FVD. On an RTX A6000 this reproduces the paper's per-test results;
other GPUs round differently and shift a few verdicts.
"""
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from pokeworld import rollout as R
from pokeworld.game import alternative_inputs
from pokeworld.vae import decode
from . import graders as G
from .graders import line_matcher as LM

SPECS = Path(__file__).parent/'specs'
SEEDS = (0, 1, 2)
BATCH, BATCH_TICKS, WINDOWED_TESTS = 16, 2048, 6
CHUNK = 384
FVD_TICKS, DECODE_WINDOW = 16, 56
A_BITS = [0, 10, 20, 30]                       # the A button in each of a tick's four frames
EVENT_COLUMNS = ('on_time', 'no_replay', 'false_start')


def noise(seed, ticks):
    g = torch.Generator().manual_seed(seed)
    return torch.randn((1, ticks, 48, 10, 15), generator=g)


def tick_frames(ticks):
    """The frames whose buttons produce each tick: tick k <- frames 4k-4 .. 4k-1 (tick 0 repeats frame 0)."""
    f = 4 * ticks[:, None] + np.arange(-4, 0)[None]
    f[ticks == 0] = 0
    return f


class Recording:
    """A held-out playthrough: latents (float16, one per tick), per-frame buttons, restores and ignored A presses."""

    def __init__(self, data, name, meta):
        d = Path(data)/'playthroughs'/name
        self.name, self.recording_round = name, meta['recording_round']
        self.latents = np.load(d/'latents.npy', mmap_mode='r')
        self.buttons = np.load(d/'buttons.npy', mmap_mode='r')
        self.restores = [tuple(r) for r in meta['restore_ticks']]                   # (restored tick, its saved state's tick)
        self.ignored_presses = np.array(meta['ignored_presses'], np.int64)

    def raw(self, lo, hi):
        return np.array(self.buttons[tick_frames(np.arange(lo, hi)).ravel()].reshape(hi - lo, 40), np.float32)

    def effective(self, lo, hi):
        a = self.raw(lo, hi)
        a[np.ix_(np.isin(np.arange(lo, hi), self.ignored_presses), A_BITS)] = 0
        return a

    def clean(self, lo, hi):
        return np.array(self.latents[lo:hi], np.float32)

    def history(self, stop):
        """The ticks that actually led to `stop`, as spans (lo, hi, restored): across a restore, the history of the saved
        state's tick, then the restored tick (replayed with no inputs), then the ticks after it."""
        previous = [r for r in self.restores if r[0] < stop]
        if not previous:
            return [(0, stop, False)] if stop else []
        tick, saved = max(previous)
        spans = self.history(saved) + [(tick, tick + 1, True)] + ([(tick + 1, stop, False)] if tick + 1 < stop else [])
        merged = []
        for s in spans:
            if merged and not s[2] and not merged[-1][2] and merged[-1][1] == s[0]:
                merged[-1] = (merged[-1][0], s[1], False)
            else:
                merged.append(s)
        return merged


class Memory:
    """A recurrent model's memory along a recording, stopping at test starts in order."""

    def __init__(self, model, rec):
        self.model, self.rec, self.at, self.state = model, rec, 0, None

    def replay(self, lo, hi, restored=False):
        for s in range(lo, hi, CHUNK):
            e = min(s + CHUNK, hi)
            a = self.rec.effective(s, e) * (not restored)
            self.state = R.replay(self.model, torch.from_numpy(self.rec.clean(s, e))[None].cuda(),
                                  torch.from_numpy(a)[None].cuda(), self.state)

    def stop(self, p):
        if self.at and self.at <= p and not any(self.at <= r[0] < p for r in self.rec.restores):
            self.replay(self.at, p)                              # continue along the recording
        else:                                                   # a restore crossed: the actual history from tick 0
            self.state = self.model.init_state(1, 'cuda')
            for lo, hi, restored in self.rec.history(p):
                self.replay(lo, hi, restored)
        self.at = p
        return [tuple(None if t is None else t.to('cpu', copy=True) for t in block) for block in self.state]


def batches(tests):
    """The paper's batches of a playthrough's tests (sorted by start): [[test index, ...]] in roll order."""
    pending, out = defaultdict(list), []
    for i, t in enumerate(tests):
        n = t['end'] - t['start']
        pending[n].append(i)
        if len(pending[n]) >= max(1, min(BATCH, BATCH_TICKS // n)):
            out.append(pending.pop(n))
    out += [pending.pop(n) for n in sorted(pending)]
    return out


class Benchmark:
    def __init__(self, model, data, decoder, assets):
        from .graders.character_detector import CharacterDetector
        from .graders.localizer import Localizer
        from .graders.pokemon_reader import PokemonReader
        from .fvd import I3D
        self.model, self.data, self.dec = model, Path(data), decoder
        self.windowed = model.cfg.backbone == 'attention'
        a = Path(assets)
        self.localizer = Localizer(a/'background_atlas.npz', json.loads((SPECS/'layouts.json').read_text()))
        self.battle_reader = PokemonReader(a/'partner_battle_exemplars.npz')
        self.team_menu_reader = PokemonReader(a/'partner_team_menu_exemplars.npz', team_menu=True)
        self.character_detector = CharacterDetector(a/'character_detector.pt')
        self.i3d = I3D(self.data/'cache'/'i3d_torchscript.pt')
        spec = json.loads((SPECS/'tests.json').read_text())
        self.playthroughs, self.tests = spec['playthroughs'], spec['tests']

    # ---------------------------------------------------------------------------------------------------- rolling
    def inputs(self, rec, t):
        if t['inputs'] == 'alternative':
            return alternative_inputs(t['context'], t['alternative'], t['end'] - t['start'])
        return (rec.raw if t['inputs'] == 'raw' else rec.effective)(t['start'], t['end'])

    @staticmethod
    def ticks(t):
        """Ticks rolled: the window (Map: its first decode window, all that FVD uses)."""
        n = t['end'] - t['start']
        return min(n, DECODE_WINDOW) if t['column'] == 'map' else n

    def roll(self, rec, tests, memories):
        """Recurrent model: rows = tests x seeds, one closed loop -> (rows, ticks, 48, 10, 15)."""
        n = self.ticks(tests[0])
        state = [tuple(None if block[0][k] is None else torch.cat([m[i][k] for m in memories for _ in SEEDS]).cuda()
                       for k in range(len(block[0]))) for i, block in enumerate(zip(*memories))]
        inputs = torch.cat([torch.from_numpy(self.inputs(rec, t))[None, :n] for t in tests for _ in SEEDS]).cuda()
        draws = torch.cat([noise(t['noise'][s], t['end'] - t['start'])[:, :n] for t in tests for s in range(len(SEEDS))]).cuda()
        return R.sample(self.model, inputs, state, draws)[0]

    def roll_windowed(self, rec, tests):
        """Attention baseline: each row starts from its test's recorded context (the last whole chunks of the attention
        window); generation runs in whole chunks, past the window's end on the recording's inputs (Branch: none) and the
        test's padding noise."""
        c, n = self.model.cfg.chunk_ticks, self.ticks(tests[0])
        m = -(-n // c) * c
        ctx = (min(self.model.cfg.window, tests[0]['start']) // c) * c
        assert all((min(self.model.cfg.window, t['start']) // c) * c == ctx for t in tests)
        lat, ctx_inputs, inputs, draws = [], [], [], []
        for t in tests:
            s, e = t['start'], t['end']
            a, z = self.inputs(rec, t), [noise(k, e - s) for k in t['noise']]
            if m > e - s:
                pad = np.zeros((s + m - e, 40), np.float32) if t['inputs'] == 'alternative' else rec.effective(e, s + m)
                a = np.concatenate([a, pad])
                z = [torch.cat([zk, noise(p, s + m - e)], 1) for zk, p in zip(z, t['noise_pad'])]
            for zk in z:
                lat.append(rec.clean(s - ctx, s)); ctx_inputs.append(rec.effective(s - ctx, s))
                inputs.append(a[:m]); draws.append(zk[:, :m])
        state = self.model.init_state()
        if ctx:
            state = R.replay(self.model, torch.from_numpy(np.stack(lat)).cuda(), torch.from_numpy(np.stack(ctx_inputs)).cuda(),
                             state)
        gen, _ = R.sample(self.model, torch.from_numpy(np.stack(inputs)).cuda(), state, torch.cat(draws).cuda())
        return gen[:, :n]

    # ---------------------------------------------------------------------------------------------------- one playthrough
    def recorded(self, rec, t):
        """The recording's decoded window (due scenes' windows are kept: they also give the scene's lines)."""
        if t['id'] in self.kept:
            return self.kept[t['id']]
        return decode(self.dec, rec.clean(t['start'], t['end'])[None])[0]

    def scene_lines(self, rec, tests):
        """{scene: own lines} of a playthrough, from the recorded windows of its due scenes."""
        lines = defaultdict(list)
        for t in tests:
            if t['column'] == 'on_time':
                self.kept[t['id']] = self.recorded(rec, t)
                lines[t['scene']] += LM.own_lines(self.kept[t['id']], G.ticks_of(t), t['onset'], t['scene_end'])
        return lines

    def grade(self, rec, t, gen, lines, recorded):
        col = t['column']
        if col in EVENT_COLUMNS:
            scene = dict(own=lines.get(t['scene'], []), other=[m for s, ms in lines.items() if s != t['scene'] for m in ms])
            if col == 'on_time':
                return G.on_time(t, gen, recorded, scene, self.character_detector)
            return G.not_started(t, gen, recorded, scene)
        if col in ('effective', 'ignored'):
            return G.press(t, gen, recorded)
        if col == 'branch':
            d = self.data/'branches'/t['moment'].replace(':', '/')
            return G.branch(t, gen, {a: np.load(d/f'{a}.npy') for a in t['alternatives']})
        if col == 'place':
            return G.place(t, gen, self.localizer)
        if col == 'partner':
            return G.partner(t, gen, self.team_menu_reader if t['team_menu'] else self.battle_reader)
        return {}                                                    # Door, Map, story-change returns: FVD only

    def run_playthrough(self, name, results, fvd):
        rec = Recording(self.data, name, self.playthroughs[name])
        tests = sorted([t for t in self.tests if t['playthrough'] == name], key=lambda t: t['start'])
        self.kept = {}
        lines = self.scene_lines(rec, tests)
        plan = batches(tests)
        batch_of = {i: b for b, idx in enumerate(plan) for i in idx}
        memory = None if self.windowed else Memory(self.model, rec)
        memories, done, t0 = {}, 0, time.time()
        for i, t in enumerate(tests):
            if memory is not None:
                memories[i] = memory.stop(t['start'])
            b = batch_of[i]
            if max(plan[b]) != i:
                continue
            idx = plan[b]
            if self.windowed:
                gen = torch.cat([self.roll_windowed(rec, [tests[j] for j in idx[k:k + WINDOWED_TESTS]])
                                 for k in range(0, len(idx), WINDOWED_TESTS)])
                frames = np.concatenate([decode(self.dec, gen[k:k + 3 * WINDOWED_TESTS])
                                         for k in range(0, len(gen), 3 * WINDOWED_TESTS)])
            else:
                gen = self.roll(rec, [tests[j] for j in idx], [memories.pop(j) for j in idx])
                frames = decode(self.dec, gen)
            for k, j in enumerate(idx):
                self.finish(rec, tests[j], {s: frames[len(SEEDS) * k + s] for s in range(len(SEEDS))}, lines, results, fvd)
            done += len(idx)
            print(f'{name}: {done}/{len(tests)} tests, {time.time() - t0:.0f} s', flush=True)

    def finish(self, rec, t, frames, lines, results, fvd):
        recorded = self.recorded(rec, t) if t['column'] in EVENT_COLUMNS + ('effective', 'ignored') else None
        for s, gen in frames.items():
            r = self.grade(rec, t, gen, lines, recorded)
            results.write(json.dumps(dict(id=t['id'], seed=s, **row_fields(t, rec.recording_round), **r)) + '\n')
        results.flush()
        if t['inputs'] != 'alternative' and t['end'] - t['start'] >= FVD_TICKS:
            f = self.i3d.features(frames[0][None, :FVD_TICKS])[0]
            fvd.write(json.dumps(dict(id=t['id'], features=[round(float(v), 5) for v in f])) + '\n')
            fvd.flush()


def row_fields(t, recording_round):
    keys = ('playthrough', 'column', 'kind', 'context', 'scene', 'scored')
    return dict({k: t[k] for k in keys if k in t}, recording_round=recording_round)


def run(model, data, out, decoder, assets, playthroughs=None, history=True):
    """Roll and grade every test -> out/<playthrough>.results.jsonl, out/history.results.jsonl, out/summary.json (finished
    parts are skipped on a rerun; FVD once every playthrough is done)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    bench = Benchmark(model, data, decoder, assets)
    names = playthroughs or list(bench.playthroughs)
    for name in names:
        if (out/f'{name}.done').exists():
            continue
        with open(out/f'{name}.results.jsonl', 'w') as results, open(out/f'{name}.fvd.jsonl', 'w') as fvd:
            bench.run_playthrough(name, results, fvd)
        (out/f'{name}.done').touch()
    if history and not (out/'history.done').exists():
        from .history import run_history
        with open(out/'history.results.jsonl', 'w') as results:
            run_history(model, data, results)
        (out/'history.done').touch()
    if all((out/f'{name}.done').exists() for name in bench.playthroughs):
        from .fvd import score
        (out/'fvd.json').write_text(json.dumps(score(out, data, bench.i3d, bench.tests)) + '\n')
    return summarize(out)


# ---------------------------------------------------------------------------------------------------- the table
def _scene_group(r):
    """The event columns resample a scene's tests per recording round of the held-out playthroughs (round 1: heldout-4..9,
    round 2: heldout-1..3), as the paper's run did."""
    return [r['recording_round'], r['scene']]


# column: (row filter, value, bootstrap group, macro = mean over the first part of the group key)
COLUMNS = {
    'Effective': (lambda r: r['column'] == 'effective', 'pass', lambda r: r['id'], False),
    'Ignored': (lambda r: r['column'] == 'ignored', 'pass', lambda r: r['id'], False),
    'Branch': (lambda r: r['column'] == 'branch' and r['scored'] and r['context'] != 'menu', 'pass',
               lambda r: [r['context'], r['id']], True),
    'Place': (lambda r: r['column'] == 'place', 'pass', lambda r: r['id'], False),
    'Partner': (lambda r: r['column'] == 'partner', 'pass', lambda r: r['id'], False),
    'No replay': (lambda r: r['column'] == 'no_replay', 'pass', _scene_group, False),
    'On time': (lambda r: r['column'] == 'on_time', lambda r: bool(r['pass'] and r.get('character_present', True)),
                _scene_group, False),
    'False': (lambda r: r['column'] == 'false_start', 'started', _scene_group, False),
    'History': (lambda r: r['column'] == 'history' and r['scored'], 'pass', lambda r: [r['scene'], r['id']], True),
}


def groups(rows, column):
    """[(bootstrap group, sorted values of its (test, seed) rows)] in the order of specs/bootstrap.json (the order the
    paper's bootstrap resampled the groups in, so the intervals reproduce exactly)."""
    keep, value, group, _ = COLUMNS[column]
    order = {json.dumps(k): i for i, k in enumerate(json.loads((SPECS/'bootstrap.json').read_text())[column])}
    out = defaultdict(list)
    for r in rows:
        if not keep(r):
            continue
        v = value(r) if callable(value) else r.get(value)
        if v is not None:
            out[json.dumps(group(r))].append(float(v))
    return [(json.loads(k), sorted(out[k])) for k in sorted(out, key=order.__getitem__)]


def rate(gs, macro):
    """Pooled over (test, seed) outcomes, or for macro columns the mean over contexts / scenes of their pooled rates."""
    if not macro:
        return float(np.concatenate([np.array(v, float) for _, v in gs]).mean())
    by = defaultdict(list)
    for (stratum, _), v in gs:
        by[stratum] += list(v)
    return float(np.mean([np.mean(v) for v in by.values()]))


def bootstrap(gs, macro, n=2000, seed=0):
    """95 % CI resampling groups (macro columns: within each context / scene)."""
    rng = np.random.default_rng(seed)
    vals = [np.array(v, float) for _, v in gs]
    stats = []
    if macro:
        strata = defaultdict(list)
        for i, (k, _) in enumerate(gs):
            strata[k[0]].append(i)
        for _ in range(n):
            stats.append(float(np.mean([np.concatenate([vals[i] for i in rng.choice(idx, len(idx))]).mean()
                                        for idx in strata.values()])))
    else:
        for _ in range(n):
            stats.append(np.concatenate([vals[i] for i in rng.integers(0, len(gs), len(gs))]).mean())
    return float(np.quantile(stats, .025)), float(np.quantile(stats, .975))


def summarize(out):
    """out/*results.jsonl -> out/summary.json: each column's rate and 95 % CI; FVD."""
    out = Path(out)
    rows = [json.loads(line) for f in sorted(out.glob('*results.jsonl')) for line in open(f)]
    summary = {}
    for column, (_, _, _, macro) in COLUMNS.items():
        gs = groups(rows, column)
        if gs:
            lo, hi = bootstrap(gs, macro)
            summary[column] = dict(rate=round(rate(gs, macro), 4), ci=[round(lo, 4), round(hi, 4)], groups=len(gs),
                                   rows=sum(len(v) for _, v in gs))
    if (out/'fvd.json').exists():
        summary['FVD'] = json.loads((out/'fvd.json').read_text())
    (out/'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    return summary
