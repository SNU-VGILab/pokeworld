"""Fixed Triton kernel configurations.

Triton chooses a kernel's launch configuration by timing the candidates on first use, and another choice changes the last
bits of the results (and, in closed loop, the frames). The configurations our evaluation ran with on RTX A6000s are
listed in kernels.json, per kernel and autotuning key; pin() makes Triton use them, so evaluation reruns reproduce the
paper. Keys that are not listed (other shapes, e.g. in training) are still autotuned. POKEWORLD_AUTOTUNE=1 turns pinning
off.
"""
import json
import os
from pathlib import Path

TABLE = Path(__file__).with_name('kernels.json')


def _key(tuner, args, kwargs):
    """The autotuning key exactly as triton.runtime.autotuner.Autotuner.run forms it."""
    named = {**dict(zip(tuner.arg_names, args)), **kwargs}
    named = {k: v for k, v in named.items() if k in tuner.arg_names}
    key = [named[k] for k in tuner.keys if k in named]
    key += [str(v.dtype) for v in named.values() if hasattr(v, 'dtype')]
    return tuple(key)


def _config_id(c):
    return json.dumps([c.kwargs, c.num_warps, c.num_stages, c.num_ctas, c.maxnreg], sort_keys=True)


def pin(table=TABLE):
    from triton.runtime.autotuner import Autotuner
    if os.environ.get('POKEWORLD_AUTOTUNE') == '1' or getattr(Autotuner, '_pokeworld_pinned', False) or not Path(table).exists():
        return
    pinned = json.loads(Path(table).read_text())
    run = Autotuner.run

    def pinned_run(self, *args, **kwargs):
        if len(self.configs) > 1:
            key = _key(self, args, kwargs)
            want = pinned.get(self.base_fn.__name__, {}).get(json.dumps(key))
            if key not in self.cache and want is not None:
                match = [c for c in self.configs if _config_id(c) == want]
                if match:
                    self.cache[key] = match[0]
        return run(self, *args, **kwargs)
    Autotuner.run = pinned_run
    Autotuner._pokeworld_pinned = True


def record(path):
    """Write every (kernel, key) -> configuration chosen in this process to `path` at exit (how kernels.json was made)."""
    import atexit
    from triton.runtime.autotuner import Autotuner
    seen, run = {}, Autotuner.run

    def recording_run(self, *args, **kwargs):
        out = run(self, *args, **kwargs)
        if len(self.configs) > 1:
            seen.setdefault(self.base_fn.__name__, {})[json.dumps(_key(self, args, kwargs))] = _config_id(self.best_config)
        return out
    Autotuner.run = recording_run
    atexit.register(lambda: Path(path).write_text(json.dumps(seen, indent=1, sort_keys=True) + '\n'))
