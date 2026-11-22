"""Mamba-2 SSD Triton kernels from state-spaces/mamba (Tri Dao, Albert Gu; Apache-2.0, see ./LICENSE).

Copied unchanged except for import paths: `mamba_ssm.ops.triton.*` -> relative imports, `mamba_ssm.utils.torch` ->
`.torch_compat`, `mamba_ssm.utils.determinism` -> `.determinism`, and `ssd_combined.ssd_selective_scan` (the unused
Mamba-1 reference) raises instead of importing the CUDA selective scan.
"""
from .ssd_combined import mamba_chunk_scan_combined

__all__ = ["mamba_chunk_scan_combined"]
