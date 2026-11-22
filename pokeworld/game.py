"""The game as a data source: an mGBA core as the recordings were collected (no save file, fixed real-time clock, buttons
held for one frame), and the replay of a recorded playthrough. This module must not import torch: with torch loaded in
the same process the core runs orders of magnitude slower, so scripts/regenerate.py runs it as a separate process
(python -m pokeworld.game JOB) that writes the raw frames it needs and streams the frames to encode to its stdout.
"""
import atexit
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

BUTTONS = ('a', 'b', 'start', 'select', 'up', 'down', 'left', 'right', 'l', 'r')   # bit i of a frame's buttons
RNG, NO_WILD = (0x03005D80, 0x03005D84), 0x02038C00      # gRngValue, gRng2Value; sWildEncountersDisabled
FRAME_BYTES = 160 * 240 * 3


class Game:
    def __init__(self, rom):
        import mgba.core
        import mgba.image
        import mgba.log
        from mgba._pylib import ffi, lib
        mgba.log.silence()
        self.ffi = ffi
        tmp = Path(tempfile.mkdtemp(prefix='pokeworld_rom_'))           # a folder with no save file beside the ROM
        atexit.register(shutil.rmtree, tmp, True)
        (tmp/'rom.gba').write_bytes(Path(rom).read_bytes())
        self.core = mgba.core.load_path(str(tmp/'rom.gba'))
        self.core.reset()
        self.video = mgba.image.Image(*self.core.desired_video_dimensions())
        self.core.set_video_buffer(self.video)
        self.core.reset()
        rtc = ffi.new('struct mRTCGenericSource *')
        lib.mRTCGenericSourceInit(rtc, self.core._core)
        rtc.override, rtc.value = lib.RTC_FIXED, 0
        lib.mCoreSetRTC(self.core._core, ffi.addressof(rtc, 'd'))
        self._rtc, self._c = rtc, self.core._core
        self._vbuf = ffi.buffer(self.video.buffer)
        keys = [lib.GBA_KEY_A, lib.GBA_KEY_B, lib.GBA_KEY_START, lib.GBA_KEY_SELECT, lib.GBA_KEY_UP, lib.GBA_KEY_DOWN,
                lib.GBA_KEY_LEFT, lib.GBA_KEY_RIGHT, lib.GBA_KEY_L, lib.GBA_KEY_R]
        self.masks = [sum(1 << k for i, k in enumerate(keys) if b >> i & 1) for b in range(1 << len(keys))]
        self._regions = {}
        for region in (2, 3):                           # EWRAM, IWRAM
            size = ffi.new('size_t *')
            self._regions[region] = (ffi.cast('uint8_t *', self._c.getMemoryBlock(self._c, region, size)), size[0])

    def step(self, buttons):
        """One frame with `buttons` (bit i = BUTTONS[i]) held."""
        self._c.setKeys(self._c, self.masks[int(buttons)])
        self._c.runFrame(self._c)
        self._c.setKeys(self._c, 0)

    def rgb(self):
        return np.frombuffer(self._vbuf, np.uint8).reshape(160, 240, 4)[:, :, :3].copy()

    def save(self):
        raw = self.core.save_raw_state()
        return bytes(raw.buffer) if hasattr(raw, 'buffer') else bytes(raw)

    def load(self, state):
        if not self.core.load_raw_state(state):
            raise RuntimeError('state rejected')

    def read(self, addr, n):
        ptr, size = self._regions[addr >> 24]
        return self.ffi.buffer(ptr + (addr & (size - 1)), n)[:]

    def write(self, addr, data):
        ptr, size = self._regions[addr >> 24]
        self.ffi.buffer(ptr + (addr & (size - 1)), len(data))[0:len(data)] = data


def frame_buttons(inputs):
    """(ticks, 40) per-tick inputs (4 frames x 10 buttons) -> per-frame button bits."""
    return (np.asarray(inputs).reshape(-1, 10) > 0).astype(np.int64) @ (1 << np.arange(10))


def alternative_inputs(context, alternative, ticks):
    """(ticks, 40) inputs of a Branch alternative from the moment on (each press held 4 frames)."""
    n = 4 * ticks

    def presses(seq, gap):
        out = []
        for p in seq:
            out += [p] * 4 + [()] * gap
        return (out + [()] * n)[:n]
    seqs = {'overworld': lambda a: [(a,)] * 32 + [()] * (n - 32),
            'menu': lambda a: presses([('start',)] + [('down',)] * int(a[-1]), 12),
            'battle': lambda a: presses({'fight': [('up',), ('left',)], 'bag': [('up',), ('right',)],
                                         'pokemon': [('down',), ('left',)], 'run': [('down',), ('right',)]}[a] + [('a',)], 8),
            'dialogue': lambda a: presses([('a',)] if a == 'a' else [], 0)}
    frames = seqs[context](alternative)
    out = np.zeros((ticks, 40), np.float32)
    for i in range(ticks):
        for j in range(4):
            for b in frames[4 * i + j]:
                out[i, 10 * j + BUTTONS.index(b)] = 1
    return out


def play_member(game, start, inputs, frames, rng=None, approach_end=None, keep_frames=True):
    """A constructed history-pair member from the saved state `start` (frame counts are 60-fps frames): one frame with no
    buttons, then the member's inputs; a member that repeats another history's approach also writes that history's random
    state after frame rng[0], and keeps wild encounters off until frame approach_end."""
    buttons = frame_buttons(np.asarray(inputs)[1:])
    game.load(start)
    game.step(0)
    out = [game.rgb()] if keep_frames else None
    prev = None
    if approach_end is not None and approach_end > 0:
        prev = game.read(NO_WILD, 1)
        game.write(NO_WILD, b'\x01')
    for j in range(1, frames):
        game.step(buttons[j - 1] if j - 1 < len(buttons) else 0)
        if keep_frames:
            out.append(game.rgb())
        if approach_end is not None and j == approach_end:
            game.write(NO_WILD, prev)
        if rng is not None and j == rng[0]:
            for a, v in zip(RNG, rng[1]):
                game.write(a, int(v).to_bytes(4, 'little'))
    return game.save(), out


def playthrough(game, recording):
    """Replay a recorded playthrough, yielding (frame index, frame). Frame f is produced by the buttons of frame f - 1
    (playthroughs captured after the buttons: of frame f); at a logged restore the state saved after its frame is loaded
    and one frame is run with no buttons."""
    rec = np.load(recording)
    buttons, restores = rec['buttons'], {int(r): int(a) for r, a in rec['restores']}
    after = bool(rec['captured_after_buttons']) if 'captured_after_buttons' in rec.files else False
    saved_at, saved = set(restores.values()), {}
    for f in range(len(buttons)):
        if f in restores:
            game.load(saved[restores[f]])
            game.step(0)
        elif after:
            game.step(buttons[f])
        elif f:
            game.step(buttons[f - 1])
        if f in saved_at:
            saved[f] = game.save()
        yield f, game.rgb()


def replay(job, emit):
    """A held-out or training playthrough: write its FVD clips and the recorded outcomes of the Branch alternatives;
    emit(frame) for every playthrough frame, then for every frame of each constructed history-pair member in job order."""
    clip_of = {}
    for s in job['clips']:
        for k in range(16):
            clip_of.setdefault(4 * (s + k), []).append(s)
    moments = {int(f): m for f, m in job['moments'].items()}
    sources = {m['source_frame'] for m in job['members'] if m['continues'] is None}
    game = Game(job['rom'])
    states, clips = {}, {}
    for f, frame in playthrough(game, job['recording']):
        emit(frame)
        for s in clip_of.get(f, ()):
            clips.setdefault(s, []).append(frame)
            if len(clips[s]) == 16:
                np.save(Path(job['clips_dir'])/f'{s}.npy', np.stack(clips.pop(s)))
        if f in sources:
            states[f] = game.save()
        if f in moments:                                 # a Branch moment: every alternative from this state
            m, here = moments[f], game.save()
            d = Path(m['dir'])
            d.mkdir(parents=True, exist_ok=True)
            for alternative in m['alternatives']:
                game.load(here)
                fr = []
                for b in frame_buttons(alternative_inputs(m['context'], alternative, m['ticks'])):
                    game.step(b)
                    fr.append(game.rgb())
                np.save(d/f'{alternative}.npy', np.stack(fr[3::4]))
            game.load(here)
    by_name = {m['name']: m for m in job['members']}
    for m in job['members']:
        start = states.get(m['source_frame'])
        if m['continues'] is not None:                   # continue the other member's constructed history
            c = by_name[m['continues']]
            start = play_member(game, states[c['source_frame']], np.load(c['inputs']), c['frames'], c['rng'],
                                c['approach_end'], keep_frames=False)[0]
        for frame in play_member(game, start, np.load(m['inputs']), m['frames'], m['rng'], m['approach_end'])[1]:
            emit(frame)


if __name__ == '__main__':
    out = sys.stdout.buffer
    replay(json.loads(Path(sys.argv[1]).read_text()), lambda frame: out.write(frame.tobytes()))
    out.flush()
