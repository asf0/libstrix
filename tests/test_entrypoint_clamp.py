# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for --gpu-memory-utilization auto-clamping in docker/entrypoint.sh."""

from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
ENTRYPOINT = REPO / "docker" / "entrypoint.sh"
GIB = 1024**3
MIB_KB = 1024


def _run_entrypoint(
    tmp_path: Path,
    args: list[str],
    *,
    gtt_total_gib: int = 128,
    gtt_used_gib: int = 1,
    mem_total_gib: int = 128,
    mem_avail_gib: int = 120,
    extra_env: dict[str, str] | None = None,
) -> tuple[list[str], str]:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    argv_file = tmp_path / "vllm_argv.json"
    fake_vllm = bindir / "vllm"
    fake_vllm.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        f"open({str(argv_file)!r}, 'w').write(json.dumps(sys.argv[1:]))\n"
    )
    fake_vllm.chmod(fake_vllm.stat().st_mode | stat.S_IXUSR)

    model_dir = tmp_path / "model"
    model_dir.mkdir()

    card_dev = tmp_path / "sys" / "class" / "drm" / "card0" / "device"
    card_dev.mkdir(parents=True)
    (card_dev / "mem_info_gtt_total").write_text(f"{gtt_total_gib * GIB}\n")
    (card_dev / "mem_info_gtt_used").write_text(f"{gtt_used_gib * GIB}\n")

    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        f"MemTotal:       {mem_total_gib * 1024 * MIB_KB} kB\n"
        f"MemFree:        {mem_avail_gib * 1024 * MIB_KB} kB\n"
        f"MemAvailable:   {mem_avail_gib * 1024 * MIB_KB} kB\n"
    )

    env = os.environ.copy()
    env.update(
        {
            "PATH": f"{bindir}:{env['PATH']}",
            "STRIX_SYSFS": str(tmp_path / "sys"),
            "STRIX_MEMINFO": str(meminfo),
            "STRIX_PREFETCH": "0",
            "SERVED_MODEL_NAME": "test-model",
            "EXTRA_ARGS": "",
            "MTP": "0",
        }
    )
    if extra_env:
        env.update(extra_env)

    proc = subprocess.run(
        ["bash", str(ENTRYPOINT), str(model_dir), *args],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(argv_file.read_text()), proc.stderr


def test_clamp_equals_form_by_gtt(tmp_path: Path) -> None:
    # (96 - 4 - 14 - 2) / 96 = 76 / 96 = 0.7916... -> 0.79
    argv, stderr = _run_entrypoint(
        tmp_path,
        ["--trust-remote-code", "--gpu-memory-utilization=0.85"],
        gtt_total_gib=96,
        gtt_used_gib=4,
    )
    assert "--gpu-memory-utilization=0.79" in argv
    assert "--gpu-memory-utilization=0.85" not in argv
    assert "clamping --gpu-memory-utilization 0.85 -> 0.79 (STRIX_AUTO_GPU_UTIL=0 to disable)" in stderr


def test_clamp_space_form_by_ram(tmp_path: Path) -> None:
    # (98 - 9 - 2) / 128 = 87 / 128 = 0.6796... -> 0.67
    argv, stderr = _run_entrypoint(
        tmp_path,
        ["--gpu-memory-utilization", "0.80", "--max-model-len=131072"],
        mem_total_gib=128,
        mem_avail_gib=98,
    )
    idx = argv.index("--gpu-memory-utilization")
    assert argv[idx + 1] == "0.67"
    assert "clamping --gpu-memory-utilization 0.80 -> 0.67" in stderr


def test_clamp_repeated_flag_updates_last(tmp_path: Path) -> None:
    argv, _ = _run_entrypoint(
        tmp_path,
        ["--gpu-memory-utilization=0.85", "--gpu-memory-utilization", "0.80"],
        mem_total_gib=128,
        mem_avail_gib=98,
    )
    assert argv[-3:] == ["--gpu-memory-utilization=0.85", "--gpu-memory-utilization", "0.67"]


def test_noop_when_within_budget(tmp_path: Path) -> None:
    # GTT cap (128 - 1 - 14 - 2) / 128 = 0.86, RAM cap (120 - 9 - 2) / 128 = 0.85
    argv, stderr = _run_entrypoint(
        tmp_path,
        ["--gpu-memory-utilization=0.80"],
    )
    assert "--gpu-memory-utilization=0.80" in argv
    assert "clamping" not in stderr


def test_noop_when_flag_absent(tmp_path: Path) -> None:
    argv, stderr = _run_entrypoint(tmp_path, ["--max-model-len=8192"])
    assert "--max-model-len=8192" in argv
    assert "clamping" not in stderr


def test_opt_out_disables_clamp(tmp_path: Path) -> None:
    argv, stderr = _run_entrypoint(
        tmp_path,
        ["--gpu-memory-utilization=0.85"],
        gtt_total_gib=96,
        gtt_used_gib=4,
        extra_env={"STRIX_AUTO_GPU_UTIL": "0"},
    )
    assert "--gpu-memory-utilization=0.85" in argv
    assert "clamping" not in stderr


def test_clamp_reads_extra_args(tmp_path: Path) -> None:
    """EXTRA_ARGS is appended last and wins over the recipe's flags: the clamp
    pass has to inspect it too, and hand the clamped word back."""
    # (98 - 9 - 2) / 128 = 0.67
    argv, stderr = _run_entrypoint(
        tmp_path,
        ["--max-model-len=8192"],
        mem_total_gib=128,
        mem_avail_gib=98,
        extra_env={"EXTRA_ARGS": "--gpu-memory-utilization=0.80"},
    )
    assert "--gpu-memory-utilization=0.67" in argv
    assert "--gpu-memory-utilization=0.80" not in argv
    assert "clamping --gpu-memory-utilization 0.80 -> 0.67" in stderr
    # Still last: what the serve line appends after the recipe's flags.
    assert argv.index("--gpu-memory-utilization=0.67") > argv.index("--max-model-len=8192")


def test_clamp_reads_the_space_form_in_extra_args(tmp_path: Path) -> None:
    argv, _ = _run_entrypoint(
        tmp_path,
        ["--max-model-len=8192"],
        mem_total_gib=128,
        mem_avail_gib=98,
        extra_env={"EXTRA_ARGS": "--gpu-memory-utilization 0.80 --trust-remote-code"},
    )
    idx = argv.index("--gpu-memory-utilization")
    assert argv[idx + 1] == "0.67"
    assert argv[-1] == "--trust-remote-code"
    assert argv.index("--trust-remote-code") > argv.index("--max-model-len=8192")


def test_clamp_takes_the_last_flag_across_extra_args(tmp_path: Path) -> None:
    """A recipe flag and an EXTRA_ARGS one: vLLM reads the last, so the clamp
    rewrites that one and leaves the recipe's alone."""
    argv, stderr = _run_entrypoint(
        tmp_path,
        ["--gpu-memory-utilization=0.85"],
        mem_total_gib=128,
        mem_avail_gib=98,
        extra_env={"EXTRA_ARGS": "--gpu-memory-utilization=0.80"},
    )
    assert "--gpu-memory-utilization=0.85" in argv  # the recipe's, untouched
    assert argv[-1] == "--gpu-memory-utilization=0.67"
    assert "clamping --gpu-memory-utilization 0.80 -> 0.67" in stderr


def test_noop_when_the_extra_args_flag_fits(tmp_path: Path) -> None:
    argv, stderr = _run_entrypoint(
        tmp_path,
        ["--gpu-memory-utilization=0.80"],
        extra_env={"EXTRA_ARGS": "--gpu-memory-utilization=0.75"},
    )
    assert argv[-1] == "--gpu-memory-utilization=0.75"
    assert "clamping" not in stderr


def test_below_floor_leaves_unchanged_and_warns(tmp_path: Path) -> None:
    # (50 - 9 - 2) / 128 = 0.3046... -> 0.30 < 0.50
    argv, stderr = _run_entrypoint(
        tmp_path,
        ["--gpu-memory-utilization=0.80"],
        mem_total_gib=128,
        mem_avail_gib=50,
    )
    assert "--gpu-memory-utilization=0.80" in argv
    assert "0.30 (< 0.50); leaving 0.80 unchanged" in stderr
