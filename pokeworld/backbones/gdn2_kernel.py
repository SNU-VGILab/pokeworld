"""The Gated DeltaNet-2 chunk kernel from NVlabs/GatedDeltaNet-2 (NVIDIA Source Code License-NC; not redistributed here).

Install it without its training dependencies:
    pip install --no-deps "gated-deltanet-2 @ git+https://github.com/NVlabs/GatedDeltaNet-2@95709fc"
Only `lit_gpt/gdn2_ops` is loaded: the package's own `__init__` imports the language-model stack (Lightning, ...).
The kernels target an fla snapshot older than fla-core 0.5.1, whose `chunk_gla_fwd_o_gk` dropped `use_exp2` (exp2 is now
always on) and renamed `transpose_state_layout` to `state_v_first`; the call is translated while the two kernel modules
are imported, and fla itself is left unchanged.
"""
import functools
import importlib
import importlib.util
import sys
import types


def _fla_compat(fn):
    @functools.wraps(fn)
    def call(*args, use_exp2=True, transpose_state_layout=False, **kwargs):
        assert use_exp2, 'fla >= 0.5.1 always uses exp2'
        return fn(*args, state_v_first=transpose_state_layout, **kwargs)
    return call


@functools.lru_cache(maxsize=None)
def chunk_gdn2():
    spec = importlib.util.find_spec('lit_gpt')
    if spec is None or not spec.submodule_search_locations:
        raise ImportError('Gated DeltaNet-2 kernels not found; install NVlabs/GatedDeltaNet-2 '
                          '(see pokeworld/backbones/gdn2_kernel.py)')
    if 'lit_gpt' not in sys.modules:
        package = types.ModuleType('lit_gpt')
        package.__path__ = list(spec.submodule_search_locations)
        sys.modules['lit_gpt'] = package
    gla = importlib.import_module('fla.ops.gla.chunk')
    original = gla.chunk_gla_fwd_o_gk
    gla.chunk_gla_fwd_o_gk = _fla_compat(original)
    try:
        module = importlib.import_module('lit_gpt.gdn2_ops.chunk_gdn2')
    finally:
        gla.chunk_gla_fwd_o_gk = original
    return module.chunk_gdn2
