# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for offline EXPECTED_WEIGHTS_SHA drift check in docker/entrypoint.sh."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ENTRYPOINT = REPO / "docker" / "entrypoint.sh"


def _run_with_model(
    tmp_path: Path,
    *,
    files: dict[str, bytes] | None = None,
    extra_env: dict[str, str] | None = None,
) -> tuple[list[str], str]:
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    argv_file = tmp_path / "vllm_argv.json"
    fake_vllm = bindir / "vllm"
    fake_vllm.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        f"open({str(argv_file)!r}, 'w').write(json.dumps(sys.argv[1:]))\n"
    )
    fake_vllm.chmod(fake_vllm.stat().st_mode | stat.S_IXUSR)

    model_dir = tmp_path / "Qwen4-35B-A3B-Strix-W4-G16"
    model_dir.mkdir(exist_ok=True)
    for name, data in (files or {}).items():
        (model_dir / name).write_bytes(data)

    env = os.environ.copy()
    env.update(
        {
            "PATH": f"{bindir}:{env['PATH']}",
            "STRIX_AUTO_GPU_UTIL": "0",
            "STRIX_MIN_AVAIL_GB": "0",
            "STRIX_MIN_GPU_FREE_GB": "0",
            "STRIX_PREFETCH": "0",
            "SERVED_MODEL_NAME": "test-model",
            "EXTRA_ARGS": "",
            "MTP": "0",
            "HF_REPO": "asf0/Qwen4-35B-A3B-Strix-W4-G16",
        }
    )
    if extra_env:
        env.update(extra_env)

    proc = subprocess.run(
        ["bash", str(ENTRYPOINT), str(model_dir), "--gpu-memory-utilization=0.80"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(argv_file.read_text()), proc.stderr


def test_weights_sha_match_is_silent(tmp_path: Path) -> None:
    payload = b'{"weight_map": {"a": "model-00001.safetensors"}}\n'
    digest = hashlib.sha256(payload).hexdigest()
    _, stderr = _run_with_model(
        tmp_path,
        files={"model.safetensors.index.json": payload},
        extra_env={"EXPECTED_WEIGHTS_SHA": f"model.safetensors.index.json:{digest}"},
    )
    assert "WARNING:" not in stderr


def test_weights_sha_auto_file_and_prefix_match(tmp_path: Path) -> None:
    payload = b'{"weight_map": {"b": "consolidated-00001.safetensors"}}\n'
    digest = hashlib.sha256(payload).hexdigest()
    _, stderr = _run_with_model(
        tmp_path,
        files={"consolidated.safetensors.index.json": payload},
        extra_env={"EXPECTED_WEIGHTS_SHA": digest[:16].upper()},
    )
    assert "WARNING:" not in stderr


def test_weights_sha_mismatch_warns_non_blocking(tmp_path: Path) -> None:
    payload = b'{"weight_map": {"old": "shard.safetensors"}}\n'
    want = "0" * 64
    argv, stderr = _run_with_model(
        tmp_path,
        files={"model.safetensors.index.json": payload},
        extra_env={"EXPECTED_WEIGHTS_SHA": f"model.safetensors.index.json:{want}"},
    )
    assert argv[0] == "serve"
    assert "SHA256 mismatch" in stderr
    assert "hf download asf0/Qwen4-35B-A3B-Strix-W4-G16" in stderr


def test_weights_sha_skip_silences_warning(tmp_path: Path) -> None:
    payload = b'{"weight_map": {"old": "shard.safetensors"}}\n'
    _, stderr = _run_with_model(
        tmp_path,
        files={"model.safetensors.index.json": payload},
        extra_env={
            "EXPECTED_WEIGHTS_SHA": f"model.safetensors.index.json:{'0' * 64}",
            "STRIX_SKIP_WEIGHTS_SHA": "1",
        },
    )
    assert "WARNING:" not in stderr
