"""Checkpoint averaging: uniform averages of three checkpoints of one run.

ema: EMA weights, summed in float32 (as trained): stateful training at 14k, 15k and 16k updates (the start of paired
     rollout training, with the readout of the last of them; the readout keeps no EMA), standard training at 135k, 140k
     and 145k (the released standard-training model).
raw: raw weights, summed in float64: paired rollout training at 1,500, 1,750 and 2,000 updates (the released model).
"""
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

ACCUMULATE = dict(ema=torch.float32, raw=torch.float64)
SUBDIR = dict(ema='ema', raw='model')


def average(checkpoints, weights, out):
    """checkpoints: step directories of one run (step_*/{model,ema}/, with trainer.pt or readout.pt) -> out/ (config.json,
    model.safetensors, and readout.pt when the run trains a readout)."""
    dirs = [Path(d)/SUBDIR[weights] for d in checkpoints]
    configs = {(d/'config.json').read_text() for d in dirs}
    tensors = [load_file(d/'model.safetensors') for d in dirs]
    assert len(configs) == 1 and all(t.keys() == tensors[0].keys() for t in tensors), 'checkpoints of different models'
    mean = {}
    for k, first in tensors[0].items():
        assert first.is_floating_point(), k
        mean[k] = (sum(t[k].to(ACCUMULATE[weights]) for t in tensors) / len(tensors)).to(first.dtype)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(dirs[-1]/'config.json', out/'config.json')
    save_file(mean, out/'model.safetensors')
    last = Path(checkpoints[-1])
    trainer = torch.load(last/'trainer.pt', map_location='cpu', weights_only=False) if (last/'trainer.pt').exists() else {}
    readout = trainer.get('readout')
    if readout is None and (last/'readout.pt').exists():
        readout = torch.load(last/'readout.pt', map_location='cpu')
    if readout is not None:
        torch.save(readout, out/'readout.pt')
