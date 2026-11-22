"""The line matcher: which dialogue line does a decoded frame show? A closed set, no OCR: decoding blurs letters, but
whole lines stay apart.

A frame's text is the dark-pixel mask inside the text box (light interior, teal border above and below, >= 12 dark
pixels). Candidate lines are masks from the RECORDED decoded frames of the same playthrough: a scene's own lines (from
its recorded window, 2 ticks before its onset to its end) and the other scenes' lines. Similarity is a symmetric F1 with
a 1-pixel tolerance, prefix-aware: in each of the box's two text bands the candidate is clipped to the columns the shown
text has reached, and a candidate counts only when the shown text covers at least min(MIN_COLS, COVER x its inked
columns). Timing is measured on text EPISODES
(stretches of ticks with text, gaps <= GAP bridged), split into line SEGMENTS (the box clears or a new line starts); each
segment is identified by its most complete frame, and one or two glyphs (< MIN_IDENT inked columns) identify nothing.
"""
import numpy as np

BOX_Y, BOX_X = (117, 155), (8, 232)
TXT_Y, TXT_X = (119, 153), (10, 230)
TAU, MIN_COLS, COVER, MARGIN, GAP, MIN_IDENT = .65, 60, .8, .05, 2, 15
BANDS = ((0, 17), (17, 34))


def border_row(f, rows):
    seg = f[rows[0]:rows[1], 12:228].astype(np.int16)
    ok = (seg[..., 1] > 180) & (seg[..., 1] - seg[..., 0] > 120)
    return bool((ok.mean(1) > .8).any())


def text_mask(f):
    """(160, 240, 3) uint8 -> the box's dark-text mask (34, 220), or None (no box / no text)."""
    f = np.asarray(f, np.int16)
    box = f[BOX_Y[0]:BOX_Y[1], BOX_X[0]:BOX_X[1]]
    if (box.min(-1) > 190).mean() < .6:
        return None
    if not (border_row(f, (113, 120)) and border_row(f, (153, 160))):
        return None
    t = f[TXT_Y[0]:TXT_Y[1], TXT_X[0]:TXT_X[1]].max(-1) < 120
    return t if t.sum() >= 12 else None


def dilate(m):
    d = m.copy()
    d[..., 1:, :] |= m[..., :-1, :]; d[..., :-1, :] |= m[..., 1:, :]
    d[..., :, 1:] |= m[..., :, :-1]; d[..., :, :-1] |= m[..., :, 1:]
    return d


def f1(a, b):
    p = (a & dilate(b)).sum() / max(1, a.sum())
    r = (b & dilate(a)).sum() / max(1, b.sum())
    return 0. if p + r == 0 else float(2 * p * r / (p + r))


def ink_cols(m):
    return int(sum(m[lo:hi].any(0).sum() for lo, hi in BANDS))


def clipped(shown, cand):
    """(shown, cand) restricted per band to the columns the shown text has reached, or None if too little is covered."""
    g, c = np.zeros_like(shown), np.zeros_like(cand)
    cols, total = 0, ink_cols(cand)
    for lo, hi in BANDS:
        gb = shown[lo:hi]
        if not gb.any():
            continue
        last = int(np.flatnonzero(gb.any(0)).max()) + 2
        g[lo:hi, :last] = gb[:, :last]
        c[lo:hi, :last] = cand[lo:hi, :last]
        cols += int(cand[lo:hi, :last].any(0).sum())
    return (g, c) if total and cols >= min(MIN_COLS, COVER * total) else None


def dedupe(masks, tau=.95):
    """Distinct masks only: of near-identical prefixes (a line printing over several frames) the most complete one."""
    out = []
    for m in sorted(masks, key=lambda m: -m.sum()):
        if not any((cl := clipped(m, o)) is not None and f1(*cl) >= tau for o in out):
            out.append(m)
    return out


def own_lines(frames, ticks, first, last):
    """A scene's candidate lines from RECORDED decoded frames: the text masks of ticks [first - 2, last]."""
    return dedupe([m for f, t in zip(frames, ticks) if first - 2 <= t <= last for m in [text_mask(f)] if m is not None])


class Candidates:
    """Candidate lines stacked for vectorized prefix-aware F1 (lines of < MIN_IDENT inked columns left out)."""

    def __init__(self, masks):
        masks = [m for m in masks if ink_cols(m) >= MIN_IDENT]
        self.n = len(masks)
        if self.n:
            self.C = np.stack(masks)
            self.total = np.array([ink_cols(m) for m in masks])

    def best(self, shown):
        if not self.n:
            return 0.
        K = np.zeros_like(shown)
        for lo, hi in BANDS:
            gb = shown[lo:hi]
            if gb.any():
                K[lo:hi, :int(np.flatnonzero(gb.any(0)).max()) + 2] = True
        g, c = shown & K, self.C & K[None]
        cols = sum(c[:, lo:hi].any(1).sum(-1) for lo, hi in BANDS)
        ok = (self.total > 0) & (cols >= np.minimum(MIN_COLS, COVER * self.total))
        gd, cd = dilate(g), dilate(c)
        p = (g[None] & cd).sum((1, 2)) / max(1, int(g.sum()))
        r = (c & gd[None]).sum((1, 2)) / np.maximum(1, c.sum((1, 2)))
        f = np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0.)
        return float(np.where(ok, f, 0.).max())


def episodes(frames, ticks):
    """[(start index, end index)] of the text episodes."""
    out, start, last = [], None, None
    for i, f in enumerate(frames):
        if text_mask(f) is not None:
            if start is None:
                start = i
            elif ticks[i] - ticks[last] > GAP + 1:
                out.append((start, last)); start = i
            last = i
    if start is not None:
        out.append((start, last))
    return out


def segments(frames, ticks):
    """[(episode start index, [(segment start, segment end), ...])]: a segment ends where the ink count halves."""
    out = []
    for a, b in episodes(frames, ticks):
        ink = [int(m.sum()) if (m := text_mask(frames[i])) is not None else 0 for i in range(a, b + 1)]
        segs, s0 = [], a
        for j in range(1, len(ink)):
            if ink[j] < .5 * ink[j - 1]:
                segs.append((s0, a + j - 1)); s0 = a + j
        segs.append((s0, b))
        out.append((a, segs))
    return out


def most_complete(frames, s, e):
    i = max(range(s, e + 1), key=lambda i: int(m.sum()) if (m := text_mask(frames[i])) is not None else -1)
    return text_mask(frames[i])


def identify(frames, ticks, own, other):
    """Per episode (start tick, 'own' | 'other' | 'unidentified'): 'own' if any segment shows an own line (>= TAU, MARGIN
    above every other line), else 'other' if any segment shows another scene's line."""
    O, X = Candidates(own), Candidates(other)
    res = []
    for a, segs in segments(frames, ticks):
        labs = []
        for s, e in segs:
            m = most_complete(frames, s, e)
            if m is None:
                continue
            if ink_cols(m) < MIN_IDENT:
                labs.append('unidentified')
                continue
            so, sx = O.best(m), X.best(m)
            labs.append('own' if so >= TAU and so >= sx + MARGIN else 'other' if sx >= TAU and sx > so + MARGIN
                        else 'unidentified')
        res.append((int(ticks[a]), 'own' if 'own' in labs else 'other' if 'other' in labs else 'unidentified'))
    return res


def episode_onset(frames, ticks, own, other):
    """The start tick of the first episode identified as 'own', or None."""
    return next((t for t, lab in identify(frames, ticks, own, other) if lab == 'own'), None)
