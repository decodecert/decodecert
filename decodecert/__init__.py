"""decodecert: certify an approximate LLM decode against its full-attention reference.

The question it answers is not "how close" but "no worse than the reference by more than a stated margin, with a
bound". See docs/PROTOCOL.md for the input files and the method.
"""
from .gate import (DELTA, ALPHA, BAND_LO, BAND_HI, MIN_N_CERT, MIN_DET_ITEMS, N_BOOT, BOOT_SEEDS, CORE_TASKS, DEFAULT_REQUIRED,  # noqa: F401
                   score_item, paired_scores, bca_bounds, bca_bounds_two_stage, mean_ci, provenance_status,
                   arm_status, identity_status, determinism_status, task_metric, gate_task, matches_required)

__version__ = "0.1.0"
