# SPDX-License-Identifier: GPL-3.0-only
"""CPU-only: strix::w8a16_stream_gemm's host plan (csrc/gemm/w8a16_stream_plan.h),
compiled with the host C++ compiler: the split-K count (part of the
arithmetic: v2 must keep v1's on every call, whatever its own workgroup width),
which kernel takes a call (cfg bits 4 / 5, the default per m-fragment count, a
build without v1), and v2's unit size, ring depth and LDS."""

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
#include "w8a16_stream_plan.h"
int main(int argc, char** argv) {
  // argv: M N K wgps cfg legacy_built, repeated
  std::printf("[");
  for (int i = 1; i + 5 < argc; i += 6) {
    const strix::W8stPlan p = strix::w8st_plan(
        std::atoll(argv[i]), std::atoll(argv[i + 1]), std::atoll(argv[i + 2]),
        std::atoi(argv[i + 3]), std::atoll(argv[i + 4]), std::atoi(argv[i + 5]) != 0);
    std::printf("%s{\"v2\": %d, \"fm\": %d, \"nst\": %d, \"split\": %d, \"wv\": %d,"
                " \"blocks\": %d, \"ku\": %d, \"depth\": %d}",
                i > 1 ? ", " : "", p.v2, p.fm, p.nst, p.split, p.wv, p.blocks, p.ku,
                p.depth);
  }
  std::printf("]\n");
}
"""


def _build(d: Path, defines=()):
    (d / "drv.cpp").write_text(DRIVER)
    exe = d / "drv"
    subprocess.run([CXX, "-std=c++17", "-O1", *(f"-D{x}" for x in defines),
                    f"-I{ROOT / 'csrc' / 'gemm'}", str(d / "drv.cpp"), "-o", str(exe)],
                   check=True)

    def one(m, n, k, wgps=20, cfg=-1, legacy=True):
        out = subprocess.run([str(exe), *map(str, (m, n, k, wgps, cfg, int(legacy)))],
                             check=True, capture_output=True, text=True).stdout
        return json.loads(out)[0]

    return one


@pytest.fixture(scope="module")
def plan(tmp_path_factory):
    return _build(tmp_path_factory.mktemp("w8st_plan"))


def v1_split(n, k, wgps=20, cfg=-1):
    """The split-K rule of w8a16_stream_plan.h: 128-column blocks."""
    blocks = -(-n // 128)
    nst = -(-k // 128)
    forced = (cfg >> 1) & 7 if cfg >= 0 else 0
    if forced:
        return min(forced, 4, nst)
    if blocks >= wgps and nst <= 12:
        return 1
    best, best_num, best_den = 1, 0, 1
    for sp in range(1, 5):
        if sp > 1 and nst < 4 * sp:
            break
        work = blocks * sp
        den = -(-work // wgps) * wgps
        if 10 * work >= 9 * den:
            return sp
        if work * best_den >= best_num * den:
            best, best_num, best_den = sp, work, den
    return best


# Served (N, K) at 9-64 rows: Raon-1-mini and its DFlash 2 draft, Flint,
# Qwen3.8-Flash-Next, Qwen3.8-27B INT8 (group 128), edge K.
SERVED = [
    (20688, 2560), (5120, 128), (2560, 5120), (6272, 2560), (7680, 576), (10240, 512),
    (2176, 2560), (2560, 1088), (24064, 2560), (2560, 12032), (259840, 2560),
    (3840, 2560), (2560, 2560), (16384, 2560), (2560, 8192), (640, 2560), (256, 2560),
    (2560, 51200), (5120, 2048), (2048, 4096), (12288, 2048), (2048, 6144), (2048, 2048),
    (2048, 1024), (150144, 2048), (2560, 6144), (13312, 2560), (1280, 2560), (2560, 640),
    (248320, 2560), (16384, 5120), (5120, 6144), (14336, 5120), (34816, 5120),
    (5120, 17408), (576, 2560), (100, 1088), (16, 128),
]


@pytest.mark.parametrize("n,k", SERVED)
@pytest.mark.parametrize("m", [1, 9, 16, 17, 32, 33, 48, 49, 64])
def test_split_matches_v1_and_v2_default(plan, n, k, m):
    for cfg in (-1, 0, 2, 4, 6, 8, 16, 32, 16 | 4, 32 | 6):
        p = plan(m, n, k, cfg=cfg)
        assert p["split"] == v1_split(n, k, cfg=cfg), cfg
        assert 1 <= p["split"] <= min(4, p["nst"])
    p = plan(m, n, k)
    assert p["fm"] == -(-m // 16) and p["nst"] == -(-k // 128)
    assert p["v2"] and p["wv"] == 8 and p["blocks"] == -(-n // 128)


@pytest.mark.parametrize("wgps", [1, 8, 20, 40])
def test_split_other_wgp_counts(plan, wgps):
    for n, k in SERVED:
        assert plan(16, n, k, wgps=wgps)["split"] == v1_split(n, k, wgps=wgps)


def test_kernel_choice_bits(plan):
    assert plan(16, 4096, 2560)["v2"]
    p = plan(16, 4096, 2560, cfg=16)
    assert not p["v2"] and p["wv"] == 8 and p["blocks"] == 32
    assert plan(16, 4096, 2560, cfg=16 | 32)["v2"]  # bit 5 wins
    assert plan(16, 4096, 2560, cfg=16, legacy=False)["v2"]  # no v1 built


def test_unit_and_ring_per_fragment_count(plan):
    # 32 KiB activation budget: 2-stage units at 1-2 m-fragments, 1-stage at
    # 3-4, with the deeper ring there.
    for m, ku, depth in [(9, 2, 2), (16, 2, 2), (32, 2, 2), (48, 1, 3), (64, 1, 3)]:
        p = plan(m, 4096, 2560)
        assert (p["ku"], p["depth"]) == (ku, depth), m
        assert 2 * p["ku"] * p["fm"] * 4096 <= 32 * 1024


@pytest.mark.parametrize("defines,expect", [
    (("STRIX_W8ST_V2_MAX_FM=2",), {16: True, 32: True, 48: False, 64: False}),
    (("STRIX_W8ST_V2=0",), {16: False, 64: False}),
    (("STRIX_W8ST_WV=4",), {16: True}),
    (("STRIX_W8ST_KU=4", "STRIX_W8ST_ALDS_KB=60"), {16: True}),
])
def test_knobs(tmp_path, defines, expect):
    one = _build(tmp_path, defines)
    for m, v2 in expect.items():
        p = one(m, 20688, 2560)
        assert p["v2"] == v2, (defines, m)
        assert p["split"] == v1_split(20688, 2560)
        if "STRIX_W8ST_WV=4" in defines:
            assert p["wv"] == 4 and p["blocks"] == -(-20688 // 64)
        if "STRIX_W8ST_KU=4" in defines:
            assert p["ku"] == (4 if m <= 16 else 2 if m <= 48 else 1)
    # cfg bit 5 forces v2 in every build.
    assert one(64, 20688, 2560, cfg=32)["v2"]
