"""The Pokémon reader: the player's Pokémon on decoded frames, by nearest exemplars (1-NN, L1) for the name box and the
back sprite at battle start, and for the first slot's name and sprite in the team menu. Exemplars are crops of decoded
training playthroughs labelled by the program state (pokelogic/assets.py). A crop is read only when its nearest distance
is below 1.5 x the 99.5th percentile of exemplar-to-exemplar nearest distances; otherwise nothing recognizable is shown
(None).
"""
import numpy as np
import torch

BATTLE_CROPS = dict(name=(132, 74, 204, 90), sprite=(40, 48, 104, 112))       # battle start: (x0, y0, x1, y1)
TEAM_MENU_CROPS = dict(name=(32, 36, 80, 48), sprite=(4, 32, 28, 56))         # team menu, first slot


def crop(frames, box):
    x0, y0, x1, y1 = box
    return np.asarray(frames, np.float32)[:, y0:y1, x0:x1].reshape(len(frames), -1)


def nearest(bank, labels, queries):
    """1-NN labels and distances (mean L1), on the GPU in chunks of 512 queries."""
    bank, queries = torch.from_numpy(bank).cuda(), torch.from_numpy(queries).cuda()
    out, dist = [], []
    for i in range(0, len(queries), 512):
        d = torch.cdist(queries[i:i + 512], bank, p=1) / bank.shape[1]
        dv, di = d.topk(1, largest=False)
        out.append(labels[di[:, 0].cpu().numpy()])
        dist.append(dv[:, 0].cpu().numpy())
    return np.concatenate(out), np.concatenate(dist)


class PokemonReader:
    def __init__(self, exemplars, team_menu=False):
        z = np.load(exemplars)
        self.crops = TEAM_MENU_CROPS if team_menu else BATTLE_CROPS
        self.species = z['species']
        self.bank, self.threshold = {}, {}
        for w in self.crops:
            x = z[f'c_{w}'].astype(np.float32).reshape(len(z[f'c_{w}']), -1)
            self.bank[w] = x
            _, d = nearest(x[::2], self.species[::2], x[1::2])
            self.threshold[w] = float(np.quantile(d, .995)) * 1.5

    def read(self, frames, which):
        """frames (N, 160, 240, 3) uint8 -> [species or None] * N."""
        pred, d = nearest(self.bank[which], self.species, crop(frames, self.crops[which]))
        return [None if dd > self.threshold[which] else int(p) for p, dd in zip(pred, d)]
