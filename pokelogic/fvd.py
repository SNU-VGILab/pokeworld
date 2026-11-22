"""FVD: Fréchet distance between I3D features (inputs in [-1, 1] resized to 224, 400-d features) of 16-tick clips: the
first 16 ticks of the seed-0 rollout of each test with recorded inputs (2,387 clips, including the Door, Map and
story-change windows), against the corresponding recorded windows (one raw frame per tick, the last of its four).

The feature extractor is StyleGAN-V's TorchScript export (Skorokhodov et al., 2022) of the PyTorch port by Y. Hasson
(MIT) of DeepMind's Kinetics-400 I3D (Carreira & Zisserman, 2017; weights Apache-2.0). It is not redistributed here: it
is downloaded from its authors' URL on first use and checked by sha256.
"""
import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
import torch

I3D_URL = 'https://www.dropbox.com/s/ge9e5ujwgetktms/i3d_torchscript.pt?dl=1'
I3D_SHA256 = 'bec6519f66ea534e953026b4ae2c65553c17bf105611c746d904657e5860a5e2'


def i3d_file(path):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + '.part')
        urllib.request.urlretrieve(I3D_URL, part)
        part.rename(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != I3D_SHA256:
        raise RuntimeError(f'{path}: not the I3D file FVD was computed with (sha256 differs); delete it to download again')
    return path


class I3D:
    def __init__(self, path):
        self.net = torch.jit.load(str(i3d_file(path))).eval().cuda()

    @torch.no_grad()
    def features(self, clips, batch=16):
        """(N, 16, 160, 240, 3) uint8 -> (N, 400) float64."""
        out = []
        for i in range(0, len(clips), batch):
            x = torch.from_numpy(np.asarray(clips[i:i + batch])).cuda().float() / 127.5 - 1
            x = x.permute(0, 4, 1, 2, 3).contiguous()
            out.append(self.net(x, rescale=False, resize=True, return_features=True).double().cpu().numpy())
        return np.concatenate(out)


def frechet(a, b):
    from scipy import linalg
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean = linalg.sqrtm(s1.dot(s2), disp=False)[0].real
    return float(((a.mean(0) - b.mean(0)) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


def score(out, data, i3d, tests, batch=64):
    """out/*.fvd.jsonl (generated features) vs the raw clips of the same windows (features cached in data/cache)."""
    gen = {}
    for f in sorted(Path(out).glob('*.fvd.jsonl')):
        for line in open(f):
            r = json.loads(line)
            gen[r['id']] = r['features']
    ids = [t['id'] for t in tests if t['id'] in gen]
    cache = Path(data)/'cache/fvd_real.npz'
    real = dict(np.load(cache)) if cache.exists() else {}
    todo = [t for t in tests if t['id'] in gen and t['id'] not in real]
    for i in range(0, len(todo), batch):
        part = todo[i:i + batch]
        clips = np.stack([np.load(Path(data)/'playthroughs'/t['playthrough']/'clips'/f"{t['start']}.npy") for t in part])
        real.update(zip([t['id'] for t in part], i3d.features(clips)))
    if todo:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, **real)
    value = frechet(np.array([gen[i] for i in ids], np.float64), np.stack([real[i] for i in ids]))
    return dict(fvd=round(value, 2), clips=len(ids))
