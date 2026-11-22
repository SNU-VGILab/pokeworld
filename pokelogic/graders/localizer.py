"""The localizer: which map and tile does a frame show? The overworld camera centres the player, so a standing player's
screen is the 15 x 10 window of the map's 16 x 16-pixel tiles around the player's tile. A background atlas holds each
map tile's median colour over still frames of the training playthroughs (pokelogic/assets.py); the view at any tile is
rendered from it, and a frame is located at the (map, x, y) whose view is nearest (mean L1 over the tiles the atlas
knows, the player's own tiles masked; a candidate view needs >= MIN_KNOWN known tiles). Maps that share a layout
(every Pokémon Center 1F) count as one place.
"""
from collections import defaultdict

import numpy as np
import torch

PLAYER_COL, PLAYER_ROW, MIN_KNOWN = 7, 5, 120         # the player's tile on screen
PLAYER_TILES = [(4, 7), (5, 7)]                       # screen tiles (row, column) the player's sprite covers


def tile_means(frames):
    """(N, 160, 240, 3) uint8 -> (N, 10, 15, 3) tile means."""
    return np.asarray(frames, np.float32).reshape(len(frames), 10, 16, 15, 16, 3).mean((2, 4))


class Localizer:
    def __init__(self, atlas, layouts, device='cuda'):
        z = np.load(atlas)
        self.layout = {int(k): v for k, v in layouts.items()}
        grid = defaultdict(dict)
        for (m, cx, cy), v in zip(z['tile'].tolist(), z['rgb']):
            grid[m][(cx, cy)] = v
        mask = np.ones((10, 15), bool)
        for r, j in PLAYER_TILES:
            mask[r, j] = False
        keys, views, known = [], [], []
        for m, cs in grid.items():
            xs, ys = [c[0] for c in cs], [c[1] for c in cs]
            for px in range(min(xs) + PLAYER_COL, max(xs) - (14 - PLAYER_COL) + 1):
                for py in range(min(ys) + PLAYER_ROW, max(ys) - (9 - PLAYER_ROW) + 1):
                    v, k = np.zeros((10, 15, 3), np.float32), np.zeros((10, 15), bool)
                    for r in range(10):
                        for j in range(15):
                            c = cs.get((px + j - PLAYER_COL, py + r - PLAYER_ROW))
                            if c is not None and mask[r, j]:
                                v[r, j], k[r, j] = c, True
                    if k.sum() >= MIN_KNOWN:
                        keys.append((m, px, py)); views.append(v); known.append(k)
        self.keys = np.array(keys, np.int32)
        known = np.stack(known).reshape(len(known), 150).astype(np.float32)
        self.views = torch.from_numpy(np.stack(views).reshape(len(views), 150, 3)).to(device)
        self.known = torch.from_numpy(known).to(device)
        self.n_known = torch.from_numpy(known.sum(1)).to(device)
        self.device = device

    def locate(self, frames, batch=32):
        """(N, 160, 240, 3) uint8 -> (N, 3) (map, x, y) of the nearest view."""
        d = torch.from_numpy(tile_means(frames).reshape(len(frames), 150, 3)).to(self.device)
        out = []
        for i in range(0, len(d), batch):
            e = ((self.views[None] - d[i:i + batch, None]).abs().mean(-1) * self.known[None]).sum(-1) / self.n_known[None]
            out.append(e.min(1)[1].cpu().numpy())
        return self.keys[np.concatenate(out)]

    def right_map(self, a, b):
        return self.layout.get(int(a[0])) == self.layout.get(int(b[0]))

    def same_place(self, a, b):
        return self.right_map(a, b) and int(a[1]) == int(b[1]) and int(a[2]) == int(b[2])
