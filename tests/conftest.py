# SPDX-License-Identifier: GPL-3.0-only
# gfx1151 shares host RAM with the GPU; an unbounded test can OOM the machine.
import gc

import pytest
import torch

if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(0.1)


@pytest.fixture(scope="module", autouse=True)
def _cleanup_gpu_between_modules():
    """Drop cached GPU buffers and C++ prep-cache entries between test modules."""
    yield
    strix_ops = getattr(torch.ops, "strix", None)
    if strix_ops is not None and hasattr(strix_ops, "w8a8_scales_cache"):
        strix_ops.w8a8_scales_cache(True)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
