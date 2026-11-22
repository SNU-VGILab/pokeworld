"""Regenerate the data from your own copy of the game and our recordings (input logs and state labels; no frames or
latents are distributed).

  python scripts/regenerate.py --rom pokeemerald.gba --recordings recordings --out data [--playthroughs heldout-1,...] [--training]
  python scripts/regenerate.py --rom pokeemerald.gba --recordings recordings --assets checkpoints/assets --playthroughs none

The emulator (mGBA) is only a data source (pokeworld/game.py, run as a separate process). Each playthrough is replayed
from power-on with its recorded buttons; where the recording restored a saved state, the state saved after the logged
frame is loaded and one frame is run with no buttons. One pass yields
  data/playthroughs/<name>/latents.npy   Wan 2.2 VAE latents (1025-frame chunks sharing their boundary frame), float16
  data/playthroughs/<name>/buttons.npy   the recorded buttons per frame
  data/playthroughs/<name>/clips/<t>.npy the raw frames of FVD windows (one per tick, the last of its four)
  data/branches/<name>/branch-<context>@<t>/<alternative>.npy   each Branch alternative's recorded outcome (one per tick)
  data/history/<member>.npz              history-pair members played as constructed, encoded like the playthroughs
The nine held-out playthroughs are the evaluation data (about 10 GPU-hours on RTX A6000s); with --training the 73 training
playthroughs are regenerated the same way (about 70 more). --assets DIR builds the localizer's background atlas and the
Pokémon reader's exemplars from the scripted training playthroughs into DIR (which holds the downloaded decoder.pth).
Frames are byte-exact on any machine; latents are bit-exact on an RTX A6000 (other GPUs round differently).
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SPECS = ROOT/'pokelogic/specs'
ROM_SHA256 = 'a9dec84dfe7f62ab2220bafaef7479da0929d066ece16a6885f6226db19085af'


def frames_from(proc):
    """The worker's frames, one (160, 240, 3) uint8 array at a time."""
    from pokeworld.game import FRAME_BYTES
    while True:
        b = proc.stdout.read(FRAME_BYTES)
        if len(b) < FRAME_BYTES:
            return
        yield np.frombuffer(b, np.uint8).reshape(160, 240, 3)


def encode_stream(encoder, frames, n):
    """The first n frames of `frames` -> latents, chunk by chunk (1025 frames sharing their boundary frame)."""
    from pokeworld.vae import CHUNK
    used, buf, out = 1 + (n - 1) // 4 * 4, [], []
    for f in range(n):
        frame = next(frames)
        if f >= used:
            continue
        buf.append(frame)
        if len(buf) == CHUNK or f == used - 1:
            z = encoder.encode_chunk(np.stack(buf))
            out.append(z if not out else z[1:])
            buf = buf[-1:]
    return np.concatenate(out)


def regenerate(name, rom, recordings, out, encoder):
    t0, recordings, out = time.time(), Path(recordings), Path(out)
    tests = [t for t in json.loads((SPECS/'tests.json').read_text())['tests'] if t['playthrough'] == name]
    members = json.loads((SPECS/'history.json').read_text())['members']                      # held-out history pairs
    if (recordings/'annotations'/'history.json').exists():                                         # training history pairs
        members.update(json.loads((recordings/'annotations'/'history.json').read_text())['members'])
    members = {k: m for k, m in members.items() if m['playthrough'] == name}
    d = out/'playthroughs'/name
    (d/'clips').mkdir(parents=True, exist_ok=True)
    recording = recordings/'playthroughs'/f'{name}.npz'
    buttons = np.load(recording)['buttons']
    np.save(d/'buttons.npy', ((buttons[:, None] >> np.arange(10)) & 1).astype(np.uint8))
    moments = {}
    for t in tests:
        if t['column'] == 'branch':
            moments.setdefault(4 * (t['start'] - 1), dict(dir=str(out/'branches'/t['moment'].replace(':', '/')),
                                                          context=t['context'], alternatives=t['alternatives'],
                                                          ticks=t['end'] - t['start']))
    jobs = [dict(name=k, inputs=str(recordings/'history'/f'{k}.npy'), **m['construction']) for k, m in sorted(members.items())]
    job = dict(rom=str(rom), recording=str(recording), clips_dir=str(d/'clips'), moments=moments, members=jobs,
               clips=sorted({t['start'] for t in tests if t['inputs'] != 'alternative' and t['end'] - t['start'] >= 16}))
    with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as f:
        json.dump(job, f)
    proc = subprocess.Popen([sys.executable, '-m', 'pokeworld.game', f.name], stdout=subprocess.PIPE, cwd=ROOT,
                            bufsize=1 << 24)
    frames = frames_from(proc)
    np.save(d/'latents.npy', encode_stream(encoder, frames, len(buttons)))
    print(f'{name}: playthrough encoded, {time.time() - t0:.0f} s', flush=True)
    (out/'history').mkdir(parents=True, exist_ok=True)
    for m in jobs:
        z = encode_stream(encoder, frames, m['frames'])
        np.savez(out/'history'/f"{m['name']}.npz", latents=z, inputs=np.load(m['inputs']))
    rc = proc.wait()
    Path(f.name).unlink()
    if rc != 0:
        raise RuntimeError(f'{name}: the emulator process failed')
    print(f'{name}: done, {len(jobs)} history-pair members, {time.time() - t0:.0f} s', flush=True)


def build_assets(rom, recordings, assets, encoder, workers=8):
    """The background atlas and the Pokémon reader exemplars from the 61 scripted training playthroughs
    (pokelogic/assets.py), `workers` emulators at a time."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Lock
    from pokelogic import assets as A
    from pokeworld.vae import decode, decoder
    recordings, assets = Path(recordings), Path(assets)
    dec, tmp, gpu = decoder(assets/'decoder.pth'), Path(tempfile.mkdtemp(prefix='pokeworld_assets_')), Lock()
    place, partner = np.load(recordings/'assets'/'place.npz'), json.loads((recordings/'assets'/'partner.json').read_text())
    names = sorted({b[0] for b in partner['battle']} | {f'scripted-{i:02d}' for i in np.unique(place['playthrough'])})
    sel = [('battle', i, b[0], [b[1] + o for o in partner['battle_offsets']]) for i, b in enumerate(partner['battle'])]
    sel += [('team_menu', i, s[0], s[1]) for i, s in enumerate(partner['team_menu'])]

    def one(name):
        t0, mine, got = time.time(), [s for s in sel if s[2] == name], {}
        here = place['playthrough'] == int(name.split('-')[1])
        np.savez(tmp/f'{name}.place.npz', **{k: place[k][here] for k in ('frame', 'map', 'x', 'y')})
        chunks = sorted({A.chunk_of(t) for s in mine for t in range(min(s[3]), max(s[3]) + 1)})
        n = len(np.load(recordings/'playthroughs'/f'{name}.npz')['buttons'])
        used = 1 + (n - 1) // 4 * 4
        job = dict(rom=str(rom), recording=str(recordings/'playthroughs'/f'{name}.npz'), place=str(tmp/f'{name}.place.npz'),
                   chunks=chunks, used=used, samples_out=str(tmp/f'{name}.samples.npz'))
        (tmp/f'{name}.job.json').write_text(json.dumps(job))
        proc = subprocess.Popen([sys.executable, '-m', 'pokelogic.assets', str(tmp/f'{name}.job.json')], stdout=subprocess.PIPE,
                                cwd=ROOT, bufsize=1 << 24)
        frames, latents = frames_from(proc), {}
        for c in chunks:
            k = min(A.CHUNK_FRAMES * c + A.CHUNK_FRAMES + 1, used) - A.CHUNK_FRAMES * c
            clip = np.stack([next(frames) for _ in range(k)])
            with gpu:
                z = encoder.encode_chunk(clip)
            first = 0 if c == 0 else 256 * c + 1
            latents.update(zip(range(first, first + len(z) - (c > 0)), z if c == 0 else z[1:]))
        if proc.wait() != 0:
            raise RuntimeError(f'{name}: the asset worker failed')
        for kind, i, _, ticks in mine:
            lo, hi = min(ticks), max(ticks) + 1
            with gpu:
                fr = decode(dec, np.stack([latents[t] for t in range(lo, hi)])[None])[0]
            got[kind, i] = A.crops(fr[[t - lo for t in ticks]], A.BATTLE_CROPS if kind == 'battle' else A.TEAM_MENU_CROPS)
        print(f'assets: {name}, {len(chunks)} chunks, {time.time() - t0:.0f} s', flush=True)
        return got
    got = {}
    with ThreadPoolExecutor(workers) as pool:
        for part in pool.map(one, names):
            got.update(part)
    A.atlas([tmp/f'{name}.samples.npz' for name in names], assets/'background_atlas.npz')
    for kind, file in (('battle', 'partner_battle_exemplars.npz'), ('team_menu', 'partner_team_menu_exemplars.npz')):
        entries = partner[kind]
        np.savez(assets/file, **{f'c_{w}': np.concatenate([got[kind, i][w] for i in range(len(entries))])
                                 for w in ('name', 'sprite')},
                 species=np.array([s for e in entries for s in e[2]]), level=np.array([v for e in entries for v in e[3]]))
    shutil.rmtree(tmp)                                       # job files and decoded game frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rom', required=True)
    ap.add_argument('--recordings', default='recordings')
    ap.add_argument('--out', default='data')
    ap.add_argument('--playthroughs', default='', help="held-out playthroughs (default: all nine; 'none': only --assets)")
    ap.add_argument('--training', action='store_true', help='also the 73 training playthroughs (training data)')
    ap.add_argument('--assets', metavar='DIR', help="build the graders' atlas and exemplars into DIR (holding decoder.pth)")
    a = ap.parse_args()
    if hashlib.sha256(Path(a.rom).read_bytes()).hexdigest() != ROM_SHA256:
        sys.exit('This is not the ROM the recordings were made with (sha256 differs).')
    from pokeworld.vae import Encoder
    encoder = Encoder()
    names = ([] if a.playthroughs == 'none' else [p for p in a.playthroughs.split(',') if p]
             or list(json.loads((SPECS/'tests.json').read_text())['playthroughs']))
    if a.training:
        names += sorted(p.stem for p in (Path(a.recordings)/'playthroughs').glob('*.npz') if not p.stem.startswith('heldout-'))
    for name in names:
        regenerate(name, Path(a.rom).resolve(), a.recordings, a.out, encoder)
    if a.assets:
        build_assets(Path(a.rom).resolve(), a.recordings, a.assets, encoder)


if __name__ == '__main__':
    main()
