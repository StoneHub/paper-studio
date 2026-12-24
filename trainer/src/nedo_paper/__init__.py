"""Apple Silicon (MLX / Metal) unsupervised NeDO trainer for stiff, creasing paper."""

import os

# Disable TF32 matmul truncation on Apple M5+ Metal GPUs by default so NeDO
# preserves full IEEE-754 FP32 precision and matches nedo-web-sim (< 1e-6).
os.environ.setdefault("MLX_ENABLE_TF32", "0")

__all__ = ["__version__"]
__version__ = "0.1.0"
