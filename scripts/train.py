"""Train the models (one process per GPU; the paper used 4 A100s) and average their checkpoints.

  torchrun --nproc_per_node 4 scripts/train.py stateful --config configs/pokeworld-gdn2.json
  python scripts/train.py average ema runs/pokeworld-gdn2/stateful/average runs/pokeworld-gdn2/stateful/step_0{14,15,16}000
  torchrun --nproc_per_node 4 scripts/train.py paired --config configs/pokeworld-gdn2.json
  python scripts/train.py average raw runs/pokeworld-gdn2/paired/average runs/pokeworld-gdn2/paired/step_00{1500,1750,2000}

  torchrun --nproc_per_node 4 scripts/train.py pretrain --config configs/standard-gdn2.json \\
      --resume checkpoints/pretrained-gdn2-training-state
  python scripts/train.py average ema runs/standard-gdn2/average runs/standard-gdn2/step_{135,140,145}000

stateful: stateful training from a pretrained model, 16k updates; paired rollout training starts from the average of
          its EMA weights at 14k, 15k and 16k (with the last readout).
paired:   paired rollout training, 2k updates; the released model averages the raw weights at 1,500, 1,750 and 2,000.
pretrain: diffusion forcing on clips (configs/pretrained-*.json; standard-gdn2.json continues the pretrained GDN-2).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='command', required=True)
    for stage in ('pretrain', 'stateful', 'paired'):
        s = sub.add_parser(stage)
        s.add_argument('--config', required=True)
        if stage != 'paired':
            s.add_argument('--resume', help='a step directory of the same run (a training state)')
    s = sub.add_parser('average')
    s.add_argument('weights', choices=['ema', 'raw'])
    s.add_argument('out')
    s.add_argument('checkpoints', nargs='+')
    a = ap.parse_args()
    if a.command == 'average':
        from pokeworld.train.average import average
        average(a.checkpoints, a.weights, a.out)
        return
    c = json.loads(Path(a.config).read_text())
    c = c.get(a.command, c)
    if a.command == 'pretrain':
        from pokeworld.train import pretrain
        pretrain.main(c, resume=a.resume)
    elif a.command == 'stateful':
        from pokeworld.train import stateful
        stateful.main(c, resume=a.resume)
    else:
        from pokeworld.train import paired
        paired.main(c)


if __name__ == '__main__':
    main()
