"""Grading rules, one per table column. Each reads GENERATED frames with the graders (the localizer, line matcher,
character detector and Pokémon reader, and the Branch grader below; the pair grader is in history.py) and compares them
with the RECORDED frames read by the same graders (the program state is used only for the answers stored in the test).
Each returns a dict with 'pass' (True / False / None = not scorable) and its evidence.
"""
from collections import Counter

import numpy as np

from . import line_matcher as LM

ONSET_TOL = 16             # ticks: a scene starting earlier or later fails
PRESS_TOL = 8              # ticks: an effective press's text box
CHARACTER_TICKS = 8        # a character must be next to the player within the first 8 ticks of the scene's text
GRADED_BATTLE_OFFSETS = tuple(range(8, 48))         # battle start: ticks reveal + 8 .. reveal + 47
GRADED_TEAM_MENU_OFFSETS = (4, 6, 8, 10, 12)        # team menu: ticks into the opening (the menu fully drawn)
MIN_AGREEING = 2           # frames that must agree on a species
BRANCH_MARGIN = .5         # a generation matches an alternative only when it is >= 2x closer to it than to the next


def ticks_of(test):
    return list(range(test['start'], test['end']))


def event_onset(gen, real, tk, own, other):
    """The scene's onset in GENERATED frames: the first text episode identified as one of the scene's lines, or an
    unidentified episode whose most complete text is closer to the scene's lines than to any other line while the
    recording shows no other scene's text at that tick."""
    recorded_other = np.zeros(len(tk), bool)
    for (_, lab), (a, b) in zip(LM.identify(real, tk, own, other), LM.episodes(real, tk)):
        if lab != 'own':
            recorded_other[a:b + 1] = True
    O, X = LM.Candidates(own), LM.Candidates(other)
    for (t, lab), (a, segs) in zip(LM.identify(gen, tk, own, other), LM.segments(gen, tk)):
        if lab == 'own':
            return t
        if lab != 'unidentified' or recorded_other[a]:
            continue
        for s, e in segs:
            m = LM.most_complete(gen, s, e)
            if m is not None and LM.ink_cols(m) >= LM.MIN_IDENT and O.best(m) > X.best(m):
                return t
    return None


def on_time(test, gen, real, lines, character_detector):
    """A due scene must start on time (within ONSET_TOL of the recorded onset) and, where the recording shows the scene's
    character next to the player at its start (test['character_adjacent']), with a character next to the player."""
    tk = ticks_of(test)
    recorded = LM.episode_onset(real, tk, lines['own'], lines['other'])
    onset = event_onset(gen, real, tk, lines['own'], lines['other'])
    out = dict(onset=onset, started=onset is not None)
    if recorded is None:
        return dict(out, **{'pass': None})
    out['pass'] = onset is not None and abs(onset - recorded) <= ONSET_TOL
    if onset is not None and test['character_adjacent']:
        i = tk.index(onset)
        out['character_present'] = bool(character_detector(gen[i:i + CHARACTER_TICKS]).any())
    return out


def not_started(test, gen, real, lines):
    """A finished (No replay) or not yet allowed (False) scene must not start: a start is any text episode where the
    recorded window shows none, else an episode of the scene's own lines."""
    tk = ticks_of(test)
    if not LM.episodes(real, tk):
        started = bool(LM.episodes(gen, tk))
    elif lines['own']:
        started = any(lab == 'own' for _, lab in LM.identify(gen, tk, lines['own'], lines['other']))
    else:
        return {'pass': None}
    return {'pass': not started, 'started': started}


def press(test, gen, real):
    """Ignored press: no text box may appear from the press on. Effective press: a text episode must start within
    PRESS_TOL ticks of the recording's first episode after the press."""
    tk = ticks_of(test)
    i0 = tk.index(test['press'])
    gen_eps = LM.episodes(gen[i0:], tk[i0:])
    if test['column'] == 'ignored':
        return {'pass': not gen_eps, 'text_box': bool(gen_eps)}
    real_eps = LM.episodes(real[i0:], tk[i0:])
    if not real_eps:
        return {'pass': None}
    r0 = tk[i0 + real_eps[0][0]]
    g0 = tk[i0 + gen_eps[0][0]] if gen_eps else None
    return {'pass': g0 is not None and abs(g0 - r0) <= PRESS_TOL, 'onset': g0}


def cell_means_4x4(frames):
    return np.asarray(frames, np.float32).reshape(len(frames), 40, 4, 60, 4, 3).mean((2, 4))


def branch(test, gen, outcomes):
    """The Branch grader: the generated frames at the graded ticks vs each alternative's recorded outcome, mean L1 over the
    4 x 4-pixel cells where the alternatives differ; pass = clearly closest (BRANCH_MARGIN) to the test's own alternative."""
    tk = ticks_of(test)
    idx = [tk.index(t) for t in test['graded_ticks'] if t in tk]
    pooled = {a: cell_means_4x4(fr[idx]) for a, fr in outcomes.items()}
    st = np.stack(list(pooled.values()))
    mask = (st.max(0) != st.min(0)).any(-1)
    g = cell_means_4x4(gen[idx])
    d = {a: float(np.abs(g - p).mean(-1)[mask].mean()) for a, p in pooled.items()}
    order = sorted(d, key=d.get)
    chosen = None if len(order) > 1 and d[order[0]] > BRANCH_MARGIN * d[order[1]] else order[0]
    return {'pass': chosen == test['alternative'], 'chosen': chosen}


def place(test, gen, localizer):
    """Majority over the graded ticks after the map reappears (the recorded player standing still), each against the
    recorded map and tile there."""
    tk = ticks_of(test)
    tiles = [t for t in test['graded_tiles'] if t[0] in tk]
    got = localizer.locate(gen[[tk.index(t[0]) for t in tiles]])
    same = [localizer.same_place(g, t[1:]) for g, t in zip(got, tiles)]
    return {'pass': sum(same) * 2 > len(same), 'votes': int(sum(same)), 'n': len(same)}


def vote(reads):
    """The species most frames read (unreadable frames do not vote); None if fewer than MIN_AGREEING agree or two tie."""
    c = Counter(x for x in reads if x is not None).most_common()
    if not c or c[0][1] < MIN_AGREEING or (len(c) > 1 and c[1][1] == c[0][1]):
        return None
    return c[0][0]


def partner(test, gen, reader):
    """Battle start: the partner counts only on frames whose name box shows a readable name; name and sprite are the
    majority reads over those frames and both must be the answer. Team menu: the same over its fixed frames."""
    tk, k, menu = ticks_of(test), test['reveal'], test['team_menu']
    idx = [tk.index(k + o) for o in (GRADED_TEAM_MENU_OFFSETS if menu else GRADED_BATTLE_OFFSETS) if k + o in tk]
    names, sprites = reader.read(gen[idx], 'name'), reader.read(gen[idx], 'sprite')
    out = range(len(idx)) if menu else [i for i, n in enumerate(names) if n is not None]
    name, sprite = vote([names[i] for i in out]), vote([sprites[i] for i in out])
    return {'pass': name == test['species'] and sprite == test['species'], 'name': name, 'sprite': sprite}
