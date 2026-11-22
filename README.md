<h1 align="center">PokéWorld: Training Video World Models<br>for an Hours-Long Role-Playing Game</h1>

<p align="center">
  Minhyuk Hwang · Joonghyuk Shin · Jaesik Park<br>
  Seoul National University
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.07628"><img src="https://img.shields.io/badge/arXiv-2612.07628-b31b1b" alt="arXiv"></a>
  <a href="https://arxiv.org/pdf/2612.07628"><img src="https://img.shields.io/badge/Paper-PDF-b31b1b" alt="PDF"></a>
  <a href="https://sisyphm.com/pokeworld-page/"><img src="https://img.shields.io/badge/Project-Page-1f6feb" alt="Project page"></a>
  <a href="https://huggingface.co/sisyphm/pokeworld"><img src="https://img.shields.io/badge/%F0%9F%A4%97-Models-ffcc4d" alt="Models"></a>
  <a href="https://huggingface.co/datasets/sisyphm/pokeworld-recordings"><img src="https://img.shields.io/badge/%F0%9F%A4%97-Recordings-ffcc4d" alt="Recordings"></a>
</p>

https://github.com/user-attachments/assets/9f9c4d26-8121-4e07-be6d-62d5016814dd

<p align="center"><i>31 minutes of real-time play, from the start of the game to the first gym badge, generated entirely by
PokéWorld with no game engine or emulator. Shown at 16×.</i></p>

**TL;DR** Video world models show plausible generation following interactive inputs, yet their outcomes can disagree
with distant history: in Pokémon Emerald, choices made minutes to hours earlier determine what appears on screen or
whether a story event should occur. We find that standard training fails on this long-context game logic and propose
**PokéWorld**, a three-stage training recipe. On our **PokéLogic** benchmark, it improves recall of the Pokémon chosen
at the start (the partner) from 31% to 91% and the score on history-dependent story events from 1% to 86%, compared
with standard training of the same backbone on the same data and training ticks.

## Setup

```bash
git clone https://github.com/SNU-VGILab/pokeworld && cd pokeworld
pip install -e .   # Python 3.11, CUDA GPU
pip install --no-deps "gated-deltanet-2 @ git+https://github.com/NVlabs/GatedDeltaNet-2@95709fc"
```

## Data and weights

We distribute no game data. You need your own copy of Pokémon Emerald (its sha256 is checked); the code replays our
recordings (button inputs and state labels) in the emulator to rebuild every frame.

```bash
hf download sisyphm/pokeworld --local-dir checkpoints
hf download sisyphm/pokeworld-recordings --repo-type dataset --local-dir recordings
python scripts/regenerate.py --rom pokeemerald.gba --recordings recordings --out data --assets checkpoints/assets
```

This rebuilds the nine held-out playthroughs (about 10 GPU-hours) and the graders' assets (about 2.5 hours). Add
`--training` for the 73 training playthroughs (about 70 GPU-hours more).

## Play

```bash
python scripts/play.py --model checkpoints/pokeworld-gdn2 --data data --playthrough heldout-4 --tick 1200
```

Open http://localhost:8000 and play with the keyboard (arrows, Z = A, X = B, Enter = START). `--tick` is where you take
over: the model reads the recording up to that tick as its memory (tick 1200 is inside the moving truck, right after the
opening), then generates every frame from the buttons you press. The model learned from playthroughs that follow the
story, so it is most reliable when you play along the story route.

## Evaluate

```bash
python scripts/evaluate.py --model checkpoints/pokeworld-gdn2 --data data --out results/pokeworld-gdn2
```

`results/pokeworld-gdn2/summary.json` holds the columns of Tab. 1 with 95% bootstrap intervals. On an RTX A6000 the
per-test results equal the paper's.

## Train

```bash
# stateful training (16k updates) from the pretrained model, then checkpoint averaging
torchrun --nproc_per_node 4 scripts/train.py stateful --config configs/pokeworld-gdn2.json
python scripts/train.py average ema runs/pokeworld-gdn2/stateful/average runs/pokeworld-gdn2/stateful/step_0{14,15,16}000
# paired rollout training (2k updates), then checkpoint averaging
torchrun --nproc_per_node 4 scripts/train.py paired --config configs/pokeworld-gdn2.json
python scripts/train.py average raw runs/pokeworld-gdn2/paired/average runs/pokeworld-gdn2/paired/step_00{1500,1750,2000}
```

Training uses the 73 training playthroughs (`regenerate.py --training`). `configs/pokeworld-mamba2.json` trains the
Mamba-2 model.

<details>
<summary><b>More details</b></summary>

- **Several GPUs.** Split `regenerate.py` with `--playthroughs heldout-1,heldout-2`, and `evaluate.py` with
  `--playthroughs ... --no-history`. A last `evaluate.py` run without `--playthroughs` adds History, FVD and the summary.
- **Exactness.** Frames are byte-exact on any machine. Latents and per-test results are bit-exact on an RTX A6000; other
  GPUs round differently and move a few verdicts.
- **What is scored.** 3,685 test windows and 188 history pairs, three seeds each. Tab. 1 scores 3,098 tests and 133
  pairs; FVD uses 2,387 clips.
- **Standard training** (the baseline) continues the pretrained GDN-2:
  ```bash
  torchrun --nproc_per_node 4 scripts/train.py pretrain --config configs/standard-gdn2.json \
      --resume checkpoints/pretrained-gdn2-training-state
  python scripts/train.py average ema runs/standard-gdn2/average runs/standard-gdn2/step_{135,140,145}000
  ```
- **Pretraining.** The pretraining corpus is not distributed; `configs/pretrained-*.json` record the settings.
- **FVD** uses StyleGAN-V's TorchScript I3D (Kinetics-400 weights by DeepMind, Apache-2.0; PyTorch port by Y. Hasson,
  MIT), downloaded from its authors on first use and checked by sha256.

</details>

## Repository

```
pokeworld/   the world model (model.py, backbones/) and the training recipe (train/)
pokelogic/   the PokéLogic benchmark: tests and history pairs (specs/), graders, FVD
scripts/     regenerate.py · play.py · evaluate.py · train.py
configs/     one per model of Tab. 1
```

## Citation

```bibtex
@article{hwang2026pokeworld,
  title   = {{Pok{\'e}World}: Training Video World Models for an Hours-Long Role-Playing Game},
  author  = {Hwang, Minhyuk and Shin, Joonghyuk and Park, Jaesik},
  journal = {arXiv preprint arXiv:2612.07628},
  year    = {2026}
}
```

## Acknowledgements

We build on [Gated DeltaNet-2](https://github.com/NVlabs/GatedDeltaNet-2), the Mamba-2 kernels of
[state-spaces/mamba](https://github.com/state-spaces/mamba), [flash-linear-attention](https://github.com/fla-org/flash-linear-attention),
the NorMuon optimizer of [Dion](https://github.com/microsoft/dion), the [Wan 2.2](https://github.com/Wan-Video/Wan2.2)
VAE, [TAEHV](https://github.com/madebyollin/taehv), [mGBA](https://mgba.io) and the I3D network of
[StyleGAN-V](https://github.com/universome/stylegan-v) for FVD.

## License

The code, the model weights and the recordings are for non-commercial research and educational use only
([PokéWorld Research License](LICENSE)). This is a research project, not affiliated with or endorsed by Nintendo,
Game Freak or The Pokémon Company.
