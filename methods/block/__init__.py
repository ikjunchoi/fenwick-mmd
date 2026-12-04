"""Block MMD with pooled-label permutation calibration."""

from .mmd import BlockMMDPreprocessor, block_mmd, mmdtest, permutation_stats

__all__ = ["BlockMMDPreprocessor", "block_mmd", "mmdtest", "permutation_stats"]
