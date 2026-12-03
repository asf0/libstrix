# SPDX-License-Identifier: GPL-3.0-only
"""Shared by candidates that change the loaded model rather than a module
attribute: the in-process engine's model runner (hot_ab runs the engine in
this process, VLLM_ENABLE_V1_MULTIPROCESSING=0)."""


def _live_objects() -> list:
    """gc.get_objects(), including what gc.freeze() moved out of its view
    (vLLM freezes the heap after engine start)."""
    import gc

    frozen = gc.get_freeze_count()
    if frozen:
        gc.unfreeze()
    try:
        return gc.get_objects()
    finally:
        if frozen:
            gc.freeze()


def model_runner():
    """The GPUModelRunner of this process."""
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    for o in _live_objects():
        if isinstance(o, GPUModelRunner):
            return o
    raise RuntimeError("no GPUModelRunner in this process")


def draft_model():
    """The speculator's draft model."""
    spec = model_runner().speculator
    model = getattr(spec, "model", None)
    if model is None:
        raise RuntimeError("the engine runs no draft model")
    return model
