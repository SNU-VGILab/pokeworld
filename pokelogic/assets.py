"""The graders' reference assets, rebuilt from the training playthroughs (no game imagery is distributed); recordings/assets
holds which frames and ticks to use and the program state there.
- Background atlas (localizer): each map tile's colour, the median of up to 16 tile means from still overworld frames of
  the scripted training playthroughs (in playthrough order, up to 16 per playthrough; frames with a white text box over
  the bottom of the screen are skipped).
- Pokémon reader exemplars: crops of decoded frames (the name box and the back sprite at 900 battle starts, ticks
  reveal + 8 .. reveal + 48 every 8; the first slot's name and sprite at team-menu openings), labelled by the program
  state.
This module does not import torch: its worker (python -m pokelogic.assets JOB) replays a playthrough next to the
emulator (pokeworld/game.py), writes its atlas samples and streams the raw frames of the encoding chunks the exemplars
need to scripts/regenerate.py, which encodes and decodes them.
"""
import json
import sys
from pathlib import Path

import numpy as np

PLAYER_COL, PLAYER_ROW = 7, 5                     # as graders/localizer.py
N_PER_TILE = 16                                   # atlas samples per tile
CHUNK_FRAMES = 1024                               # encoding chunk stride (pokeworld.vae.CHUNK - 1)
PLAYER_TILES = {(4, 7), (5, 7)}
BATTLE_CROPS = dict(name=(132, 74, 204, 90), sprite=(40, 48, 104, 112))   # (x0, y0, x1, y1), as graders/pokemon_reader.py
TEAM_MENU_CROPS = dict(name=(32, 36, 80, 48), sprite=(4, 32, 28, 56))


def tile_means(frames):
    return np.asarray(frames, np.float32).reshape(len(frames), 10, 16, 15, 16, 3).mean((2, 4))


def text_box(frames):
    box = np.asarray(frames)[:, 116:152, 16:224].reshape(len(frames), -1).astype(np.float32)
    return (box.mean(1) > 200) & (box.std(1) < 60)


def chunk_of(tick):
    """The 1025-frame encoding chunk that holds a tick's latent."""
    return 0 if tick <= 256 else (tick - 1) // 256


def worker(job):
    """Replay a scripted playthrough: write its atlas samples, stream the frames of the requested encoding chunks."""
    from pokeworld.game import Game, playthrough
    p = np.load(job['place'])
    picks = {int(f): (int(m), int(x), int(y)) for f, m, x, y in zip(p['frame'], p['map'], p['x'], p['y'])}
    want, used, out = sorted(job['chunks']), job['used'], sys.stdout.buffer
    samples, buf = {}, {}
    for f, frame in playthrough(Game(job['rom']), job['recording']):
        if f in picks and not text_box(frame[None])[0]:
            m, px, py = picks[f]
            v = tile_means(frame[None])[0]
            for r in range(10):
                for j in range(15):
                    lst = samples.setdefault((m, px + j - PLAYER_COL, py + r - PLAYER_ROW), [])
                    if (r, j) not in PLAYER_TILES and len(lst) < N_PER_TILE:
                        lst.append(v[r, j])
        for c in want:
            if CHUNK_FRAMES * c <= f < min(CHUNK_FRAMES * c + CHUNK_FRAMES + 1, used):
                buf.setdefault(c, []).append(frame)
                if f == min(CHUNK_FRAMES * c + CHUNK_FRAMES, used - 1):
                    out.write(np.stack(buf.pop(c)).tobytes())
    keys = [k for k, v in samples.items() if v]
    np.savez(job['samples_out'], tile=np.array(keys, np.int32).reshape(-1, 3), count=np.array([len(samples[k]) for k in keys]),
             samples=np.stack([np.pad(np.stack(samples[k]), ((0, N_PER_TILE - len(samples[k])), (0, 0))) for k in keys]))
    out.flush()


def atlas(sample_files, out):
    """Per-playthrough samples, in playthrough order -> the background atlas (each tile: median of its first 16 samples)."""
    acc = {}
    for f in sample_files:
        z = np.load(f)
        for (m, cx, cy), n, s in zip(z['tile'].tolist(), z['count'], z['samples']):
            lst = acc.setdefault(m, {}).setdefault((cx, cy), [])
            lst.extend(list(s[:n][:N_PER_TILE - len(lst)]))
    rows = [(m, cx, cy, np.median(np.stack(v), 0), len(v)) for m in sorted(acc) for (cx, cy), v in acc[m].items()]
    np.savez(out, tile=np.array([r[:3] for r in rows], np.int32), rgb=np.stack([r[3] for r in rows]).astype(np.float32),
             n=np.array([r[4] for r in rows]))


def crops(frames, boxes):
    return {w: np.asarray(frames)[:, y0:y1, x0:x1] for w, (x0, y0, x1, y1) in boxes.items()}


if __name__ == '__main__':
    worker(json.loads(Path(sys.argv[1]).read_text()))
