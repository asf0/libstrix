# SPDX-License-Identifier: GPL-3.0-only
"""Meta tensors answer the alignment checks of the routing code (P0.2 d).

The routing functions check `t.data_ptr() % 16`, strides and storage offsets
before picking a kernel; the choice-parity tests run them on meta tensors
(tests/legacy/recorder.py). A meta tensor has no memory, but its data_ptr()
is its storage offset in bytes (base 0), so views, slices and as_strided
offsets give the same remainders as a 16-byte-aligned real allocation."""

import torch

META = "meta"


def test_meta_data_ptr_is_offset_bytes():
    x = torch.empty(8, 64, dtype=torch.bfloat16, device=META)
    assert x.data_ptr() == 0 and x.storage_offset() == 0
    v = x[:, 3:]  # column-slice view
    assert (v.storage_offset(), v.data_ptr(), v.stride()) == (3, 6, (64, 1))
    r = x[2:]
    assert (r.storage_offset(), r.data_ptr()) == (128, 256)
    a = torch.empty(100, dtype=torch.float32, device=META).as_strided((4, 4), (4, 1), 7)
    assert (a.storage_offset(), a.data_ptr()) == (7, 28)
    assert v.data_ptr() % 16 == 6  # misaligned, as on a real allocation


def test_meta_copies_are_fresh_and_contiguous():
    v = torch.empty(8, 64, dtype=torch.bfloat16, device=META)[:, 3:]
    for c in (v.contiguous(), v.clone(memory_format=torch.contiguous_format)):
        assert c.is_contiguous() and c.storage_offset() == 0 and c.data_ptr() == 0
        assert c.stride() == (61, 1)
    # untyped_storage sizes are tracked (padded-storage checks can use them)
    buf = torch.empty((16, 1024 + 128), dtype=torch.uint8, device=META)
    w = buf[:, :1024]
    assert w.untyped_storage().nbytes() == 16 * 1152 and w.stride() == (1152, 1)
