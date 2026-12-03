# SPDX-License-Identifier: GPL-3.0-only
"""CPU-only: strix::w8a16_skinny_gemm's host plan (csrc/gemm/w8a16_skinny_plan.h),
compiled with the host C++ compiler: which kernel takes a call (v2 unless a
bench config bit asks for the wvSplitK kernel), how v2 stages the activations
(whole when they fit 64 KiB, else chunks of <= 16 KiB with 4 rows per wave),
and v2's rows per wave."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CXX = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
pytestmark = pytest.mark.skipif(CXX is None, reason="no host C++ compiler")

DRIVER = r"""
#include <cstdio>
#include <cstdlib>
#include "w8a16_skinny_plan.h"
int main(int argc, char** argv) {
  // argv: M K N cu cfg legacy_built, repeated
  std::printf("[");
  for (int i = 1; i + 5 < argc; i += 6) {
    const strix::W8sPlan p = strix::w8s_v2_plan(
        std::atoll(argv[i]), std::atoll(argv[i + 1]), std::atoll(argv[i + 2]),
        std::atoi(argv[i + 3]), std::atoi(argv[i + 4]), std::atoi(argv[i + 5]) != 0);
    std::printf("%s{\"v2\": %d, \"chunked\": %d, \"nchunks\": %d, \"yt\": %d,"
                " \"grid\": %d, \"ntiles\": %d, \"span\": %d, \"lds\": %zu}",
                i > 1 ? ", " : "", p.v2, p.chunked, p.nchunks, p.yt, p.grid, p.ntiles,
                p.span, p.lds);
  }
  std::printf("]\n");
}
"""


@pytest.fixture(scope="module")
def plan(tmp_path_factory):
    d = tmp_path_factory.mktemp("w8s_plan")
    (d / "drv.cpp").write_text(DRIVER)
    exe = d / "drv"
    subprocess.run([CXX, "-std=c++17", "-O1", f"-I{ROOT / 'csrc' / 'gemm'}",
                    str(d / "drv.cpp"), "-o", str(exe)], check=True)

    def run(cases):
        args = [str(int(v)) for c in cases for v in c]
        return json.loads(subprocess.run([str(exe), *args], check=True,
                                         capture_output=True, text=True).stdout)

    def one(m, k, n, cu=20, cfg=0, legacy=True):
        return run([(m, k, n, cu, cfg, legacy)])[0]

    return one


def fits(k, n):
    return n * -(-k // 512) * 512 * 2 <= 64 * 1024


# Served shapes (N out, K) of the int8 models: Raon-1-mini, Qwen3.8-27B INT8,
# Flint, Qwen3.8-Flash-Next.
SERVED = [
    (20688, 2560), (5120, 128), (2560, 5120), (6272, 2560), (7680, 576), (10240, 512),
    (2176, 2560), (2560, 1088), (24064, 2560), (2560, 12032), (259840, 2560),
    (16384, 5120), (5120, 6144), (14336, 5120), (34816, 5120), (5120, 17408),
    (248320, 5120), (5120, 2048), (2048, 4096), (12288, 2048), (2048, 6144),
    (2048, 1024), (256, 2048), (150144, 2048), (13312, 2560), (1280, 2560), (2560, 640),
]


@pytest.mark.parametrize("m,k", SERVED)
@pytest.mark.parametrize("n", range(1, 9))
def test_v2_takes_every_call(plan, m, k, n):
    npass = -(-k // 512)
    for legacy in (True, False):
        p = plan(m, k, n, legacy=legacy)
        assert p["v2"] and p["chunked"] == (not fits(k, n))
        assert p["span"] % 512 == 0
        if p["chunked"]:
            # chunks of <= 16 KiB (STRIX_W8S_CHUNK_KB), spread evenly, 4 rows per wave
            assert p["yt"] == 4 and p["lds"] <= 16 * 1024
            assert p["nchunks"] >= 2 and -(-npass // p["nchunks"]) * 512 == p["span"]
        else:
            assert p["nchunks"] == 1 and p["span"] == npass * 512 and p["lds"] <= 64 * 1024


def test_examples_from_the_bench(plan):
    # Qwen3.8-27B INT8 verify (8 rows, K 5120 / 6144 / 17408) and its
    # down_proj from 2 rows are chunked; Raon at 8 rows on K 2560 is not.
    for m, k in [(34816, 5120), (14336, 5120), (5120, 6144), (248320, 5120)]:
        p = plan(m, k, 8)
        assert p["v2"] and p["chunked"] and p["nchunks"] >= 5 and p["span"] == 1024
    assert plan(5120, 17408, 2)["chunked"] and not plan(5120, 17408, 1)["chunked"]
    assert not plan(24064, 2560, 8)["chunked"]


def test_cfg_bits(plan):
    assert not plan(20688, 2560, 1, cfg=1)["v2"]          # bit 0: wvSplitK
    assert not plan(5120, 17408, 8, cfg=1)["v2"]
    assert not plan(5120, 17408, 8, cfg=64)["v2"]         # bit 6: wvSplitK if chunked
    assert plan(20688, 2560, 8, cfg=64)["v2"]             # ... only then
    assert plan(5120, 17408, 8, cfg=64, legacy=False)["v2"]
    for code, yt in ((1, 1), (2, 2), (3, 4)):
        assert plan(20688, 2560, 1, cfg=code << 1)["yt"] == yt
    assert plan(5120, 17408, 8, cfg=1 << 1)["yt"] == 4     # chunked: always 4
    assert plan(20688, 2560, 1, cfg=3 << 3)["grid"] == 60  # occ 3 x 20
    assert plan(20688, 2560, 1)["grid"] == 40              # STRIX_W8S_OCC 2


def test_rows_per_wave(plan):
    # From K 5120 four rows per wave when every slot still gets a tile.
    assert plan(34816, 5120, 1)["yt"] == 4
    assert plan(14336, 5120, 2)["yt"] == 4
    assert plan(2048, 6144, 1)["yt"] == 4
    assert plan(576, 5120, 1)["yt"] != 4          # 18 tiles of 4 rows < 40 slots
    # Below it the slot-filling rule: merged RDA in_proj 1, shared gate_up 1,
    # 576 rows 2, 5120 rows 4.
    assert plan(20688, 2560, 1)["yt"] == 1
    assert plan(2176, 2560, 1)["yt"] == 1
    assert plan(576, 2560, 1)["yt"] == 2
    assert plan(5120, 2560, 1)["yt"] == 4


def test_grid_never_exceeds_tiles(plan):
    for m, k in [(16, 16), (40, 4096), (999, 1024), (1, 16)]:
        for n in (1, 8):
            p = plan(m, k, n)
            assert 1 <= p["grid"] <= p["ntiles"]
