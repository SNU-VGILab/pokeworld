"""Play the world model in a browser: the model is the game.

  python scripts/play.py --model checkpoints/pokeworld-gdn2 --data data --playthrough heldout-4 --tick 1200 --port 8000

The memory is built from a held-out playthrough's recording up to --tick (as in the benchmark); from there every tick is
generated in closed loop from the buttons you hold. Open http://localhost:PORT (forward the port from a server).
Arrows = D-pad, Z = A, X = B, Enter = START, Backspace = SELECT, A / S = L / R.
"""
import argparse
import io
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

KEYS = {'z': 0, 'x': 1, 'Enter': 2, 'Backspace': 3, 'ArrowUp': 4, 'ArrowDown': 5, 'ArrowLeft': 6, 'ArrowRight': 7,
        'a': 8, 's': 9}
PAGE = """<!doctype html><meta charset=utf-8><title>PokéWorld</title>
<body style="margin:0;background:#111;display:grid;place-items:center;height:100vh;color:#ccc;font:14px sans-serif">
<div><img id=f width=720 height=480 style="image-rendering:pixelated;display:block">
<p>Arrows: D-pad &middot; Z: A &middot; X: B &middot; Enter: START &middot; Backspace: SELECT &middot; A / S: L / R</p></div>
<script>
const held = new Set(), keys = %s;
const send = () => fetch('/keys', {method: 'POST', body: JSON.stringify([...held])});
onkeydown = e => { if (e.key in keys) { e.preventDefault(); if (!held.has(e.key)) { held.add(e.key); send(); } } };
onkeyup = e => { if (held.delete(e.key)) send(); };
const f = document.getElementById('f');
let seq = 0;
(async function loop() { const r = await fetch('/frame?' + seq); seq = +r.headers.get('X-Seq');
  f.src = URL.createObjectURL(await r.blob()); loop(); })();
</script>"""


class World:
    def __init__(self, model, dec, state, context, seed=0):
        self.model, self.dec, self.state = model, dec, state
        self.latents = list(context)                  # the last ticks, decoding context for the display
        self.held, self.frame, self.seq, self.lock = set(), None, 0, threading.Condition()
        self.gen = torch.Generator(device='cuda').manual_seed(seed)

    def buttons(self):
        row = np.zeros(10, np.float32)
        for k in list(self.held):
            row[KEYS[k]] = 1
        return np.tile(row, 4)                         # a tick = 4 frames with the same buttons

    def run(self):
        from PIL import Image
        from pokeworld import rollout as R
        from pokeworld.vae import decode
        ticks = self.model.cfg.chunk_ticks if self.model.cfg.backbone == 'attention' else 1
        while True:
            t0 = time.time()
            a = torch.from_numpy(np.stack([self.buttons()] * ticks))[None].cuda()
            noise = torch.randn((1, ticks, 48, 10, 15), generator=self.gen, device='cuda')
            x, self.state = R.sample(self.model, a, self.state, noise)
            self.latents = (self.latents + list(x[0].float().cpu().numpy()))[-(8 + ticks):]
            frames = decode(self.dec, np.stack(self.latents)[None])[0][-ticks:]
            for fr in frames:
                buf = io.BytesIO()
                Image.fromarray(fr).save(buf, 'JPEG', quality=90)
                with self.lock:
                    self.frame, self.seq = buf.getvalue(), self.seq + 1
                    self.lock.notify_all()
                time.sleep(max(0., t0 + 1 / 15 - time.time()))
                t0 = time.time()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--data', default='data')
    ap.add_argument('--assets', default='checkpoints/assets')
    ap.add_argument('--playthrough', default='heldout-4')
    ap.add_argument('--tick', type=int, default=1200, help='the memory is the recording up to this tick')
    ap.add_argument('--port', type=int, default=8000)
    a = ap.parse_args()
    from pokelogic.benchmark import SPECS, Memory, Recording
    from pokeworld import rollout as R
    from pokeworld.model import load
    from pokeworld.vae import decoder
    model = load(a.model)
    dec = decoder(Path(a.assets)/'decoder.pth')
    meta = json.loads((SPECS/'tests.json').read_text())['playthroughs'][a.playthrough]
    rec = Recording(a.data, a.playthrough, meta)
    if model.cfg.backbone == 'attention':
        n = (min(model.cfg.window, a.tick) // model.cfg.chunk_ticks) * model.cfg.chunk_ticks
        state = R.replay(model, torch.from_numpy(rec.clean(a.tick - n, a.tick))[None].cuda(),
                         torch.from_numpy(rec.effective(a.tick - n, a.tick))[None].cuda(), model.init_state())
    else:
        memory = Memory(model, rec)
        memory.stop(a.tick)
        state = memory.state
    world = World(model, dec, state, rec.clean(max(0, a.tick - 8), a.tick))
    threading.Thread(target=world.run, daemon=True).start()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            seq = 0
            if self.path.startswith('/frame'):
                last = int(self.path.partition('?')[2] or 0)
                with world.lock:
                    world.lock.wait_for(lambda: world.seq > last)
                    body, kind, seq = world.frame, 'image/jpeg', world.seq
            else:
                body, kind = (PAGE % json.dumps(KEYS)).encode(), 'text/html'
            self.send_response(200)
            self.send_header('Content-Type', kind)
            self.send_header('X-Seq', str(seq))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            held = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            world.held = {k for k in held if k in KEYS}
            self.send_response(204)
            self.end_headers()

    print(f'playing {a.playthrough} from tick {a.tick}: http://localhost:{a.port}', flush=True)
    ThreadingHTTPServer(('', a.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
