"""PokéLogic evaluation of a world model (Tab. 1).

  python scripts/evaluate.py --model checkpoints/pokeworld-gdn2 --data data --out results/pokeworld-gdn2
  python scripts/evaluate.py --model ... --playthroughs heldout-1,heldout-2 --no-history   # a part (resumable)
  python scripts/evaluate.py --summarize results/pokeworld-gdn2

data: the directory written by scripts/regenerate.py (playthroughs, branches, history; the I3D feature extractor is
fetched into data/cache on first use); assets: the decoder, the character detector (downloaded with the checkpoints) and
the localizer's atlas and Pokémon reader's exemplars (built by regenerate.py --assets). Results are written
per playthrough and for History (finished parts are skipped on a rerun); out/summary.json holds the columns of Tab. 1.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', help='checkpoint directory (config.json + model.safetensors)')
    ap.add_argument('--data', default='data')
    ap.add_argument('--assets', default='checkpoints/assets')
    ap.add_argument('--out')
    ap.add_argument('--playthroughs', default='', help='comma-separated subset (default: all nine)')
    ap.add_argument('--no-history', action='store_true')
    ap.add_argument('--summarize', metavar='OUT', help='only aggregate a results directory')
    a = ap.parse_args()
    from pokelogic import benchmark as B
    if a.summarize:
        print(json.dumps(B.summarize(a.summarize), indent=1))
        return
    if not (a.model and a.out):
        ap.error('--model and --out (or --summarize)')
    from pokeworld.model import load
    from pokeworld.vae import decoder
    assets = Path(a.assets)
    summary = B.run(load(a.model), a.data, a.out, decoder(assets/'decoder.pth'), assets,
                    playthroughs=[p for p in a.playthroughs.split(',') if p] or None, history=not a.no_history)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
