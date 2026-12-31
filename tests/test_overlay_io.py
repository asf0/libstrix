# SPDX-License-Identifier: GPL-3.0-only
"""Tests for local and `hf://` overlay path resolution (`strix_vllm.overlay_io`)."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from strix_vllm.overlay_io import (
    BAKED_OVERLAY_FILENAME,
    detect_baked_overlay_spec,
    parse_hf_uri,
    resolve_baked_overlay,
    resolve_overlay_path,
)


def test_parse_hf_uri_variants():
    assert parse_hf_uri("hf://asf0/Qwen4-35B-A3B-Strix-Overlays/qwen4-mtp-d5.safetensors") == (
        "asf0/Qwen4-35B-A3B-Strix-Overlays",
        "qwen4-mtp-d5.safetensors",
        None,
    )
    assert parse_hf_uri("hf://asf0/repo/sub/dir/file.safetensors") == (
        "asf0/repo",
        "sub/dir/file.safetensors",
        None,
    )
    assert parse_hf_uri("hf://asf0/repo@abc123/file.safetensors") == (
        "asf0/repo",
        "file.safetensors",
        "abc123",
    )
    assert parse_hf_uri("hf://asf0/repo/file.safetensors@v2") == (
        "asf0/repo",
        "file.safetensors",
        "v2",
    )


@pytest.mark.parametrize(
    "bad",
    [
        "not-hf://a/b/c",
        "hf://onlyorg/onlyrepo",
        "hf://org/repo/",
        "hf://org/repo@r1/file@r2",
        "hf://org/repo@/file.safetensors",
        "hf://org/repo/file.safetensors@",
    ],
)
def test_parse_hf_uri_invalid(bad):
    with pytest.raises(ValueError):
        parse_hf_uri(bad)


def test_resolve_local_file_and_missing(tmp_path):
    f = tmp_path / "ov.safetensors"
    f.write_bytes(b"ok")
    assert resolve_overlay_path(f, env_name="STRIX_TEST") == f
    assert resolve_overlay_path(str(f), env_name="STRIX_TEST") == f

    with pytest.raises(FileNotFoundError, match="STRIX_TEST"):
        resolve_overlay_path(tmp_path / "missing.safetensors", env_name="STRIX_TEST")


def test_resolve_hf_prefers_local_overlay_dir(tmp_path, monkeypatch):
    local = tmp_path / "qwen4-mtp-d5.safetensors"
    local.write_bytes(b"local")
    monkeypatch.setenv("STRIX_OVERLAY_DIR", str(tmp_path))

    called = []
    fake_hf = types.ModuleType("huggingface_hub")
    fake_hf.hf_hub_download = lambda **kw: called.append(kw) or str(local)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    out = resolve_overlay_path(
        "hf://asf0/Qwen4-35B-A3B-Strix-Overlays/qwen4-mtp-d5.safetensors",
        env_name="STRIX_QWEN4_MTP_OVERLAY",
    )
    assert out == local
    assert called == [], "should not hit HF Hub when file exists in STRIX_OVERLAY_DIR"


def test_resolve_hf_empty_overlay_dir_uses_default(tmp_path, monkeypatch):
    import strix_vllm.overlay_io as overlay_io

    local = tmp_path / "nemochonk-mtp-d5.safetensors"
    local.write_bytes(b"local-default")
    monkeypatch.setattr(overlay_io, "_DEFAULT_OVERLAY_DIR", str(tmp_path))
    monkeypatch.setenv("STRIX_OVERLAY_DIR", "")

    called = []
    fake_hf = types.ModuleType("huggingface_hub")
    fake_hf.hf_hub_download = lambda **kw: called.append(kw) or str(local)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    out = resolve_overlay_path(
        "hf://asf0/NemoChonk-Nano-95B-Strix-Overlays/nemochonk-mtp-d5.safetensors",
        env_name="STRIX_MISTRAL5_MTP_OVERLAY",
    )
    assert out == local
    assert called == [], "empty STRIX_OVERLAY_DIR (common.yaml default) must still check default dir"

    # Explicit disable ("0"/"none") bypasses the local overlay directory.
    monkeypatch.setenv("STRIX_OVERLAY_DIR", "0")
    out2 = resolve_overlay_path(
        "hf://asf0/NemoChonk-Nano-95B-Strix-Overlays/nemochonk-mtp-d5.safetensors",
        env_name="STRIX_MISTRAL5_MTP_OVERLAY",
    )
    assert out2 == local
    assert len(called) == 1


def test_resolve_hf_downloads_when_missing_or_pinned(tmp_path, monkeypatch):
    cached = tmp_path / "cached.safetensors"
    cached.write_bytes(b"downloaded")
    ov_dir = tmp_path / "empty_overlays"
    ov_dir.mkdir()
    monkeypatch.setenv("STRIX_OVERLAY_DIR", str(ov_dir))
    monkeypatch.setenv("HF_TOKEN", "hf_secret_tok")

    calls = []
    fake_hf = types.ModuleType("huggingface_hub")

    def _download(*, repo_id, filename, revision=None, token=None):
        calls.append((repo_id, filename, revision, token))
        return str(cached)

    fake_hf.hf_hub_download = _download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    out = resolve_overlay_path(
        "hf://asf0/NemoChonk-Nano-95B-Strix-Overlays/nemochonk-mtp-d5.safetensors",
        env_name="STRIX_MISTRAL5_MTP_OVERLAY",
    )
    assert out == cached
    assert calls == [
        (
            "asf0/NemoChonk-Nano-95B-Strix-Overlays",
            "nemochonk-mtp-d5.safetensors",
            None,
            "hf_secret_tok",
        )
    ]

    # When revision is explicitly pinned, bypass STRIX_OVERLAY_DIR even if filename exists locally.
    (ov_dir / "nemochonk-mtp-d5.safetensors").write_bytes(b"unpinned-local")
    out2 = resolve_overlay_path(
        "hf://asf0/NemoChonk-Nano-95B-Strix-Overlays/nemochonk-mtp-d5.safetensors@rev9",
        env_name="STRIX_MISTRAL5_MTP_OVERLAY",
    )
    assert out2 == cached
    assert calls[-1][2] == "rev9"


def test_resolve_baked_overlay_local_and_remote(tmp_path, monkeypatch):
    # Plain local dir without strix_overlay returns None with zero Hub calls.
    plain_dir = tmp_path / "plain"
    plain_dir.mkdir()
    (plain_dir / "config.json").write_text('{"model_type": "muse_glimmer"}')
    dummy = types.SimpleNamespace(config=types.SimpleNamespace(_name_or_path=str(plain_dir)))
    assert detect_baked_overlay_spec(dummy, plain_dir) is None
    assert resolve_baked_overlay(dummy, plain_dir) is None

    # Local dir with strix_overlay.safetensors auto-detects without env var.
    baked_dir = tmp_path / "baked"
    baked_dir.mkdir()
    ov_file = baked_dir / BAKED_OVERLAY_FILENAME
    ov_file.write_bytes(b"baked")
    (baked_dir / "params.json").write_text('{"strix_overlay": "strix_overlay.safetensors"}')
    assert detect_baked_overlay_spec(dummy, baked_dir) == BAKED_OVERLAY_FILENAME
    assert resolve_baked_overlay(dummy, baked_dir) == ov_file

    # Remote HF repo ID without config.strix_overlay makes zero Hub calls.
    calls = []
    fake_hf = types.ModuleType("huggingface_hub")
    fake_hf.hf_hub_download = lambda **kw: calls.append(kw) or str(ov_file)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    remote_plain = types.SimpleNamespace(config=types.SimpleNamespace(_name_or_path="org/plain"))
    assert resolve_baked_overlay(remote_plain, "org/plain") is None
    assert calls == []

    # Remote HF repo ID declaring strix_overlay downloads from that repo.
    remote_baked = types.SimpleNamespace(
        config=types.SimpleNamespace(
            _name_or_path="asf0/NemoChonk-Nano-95B-Strix-W5",
            strix_overlay="strix_overlay.safetensors",
        )
    )
    out = resolve_baked_overlay(remote_baked, "asf0/NemoChonk-Nano-95B-Strix-W5", revision="main")
    assert out == ov_file
    assert calls == [
        {
            "repo_id": "asf0/NemoChonk-Nano-95B-Strix-W5",
            "filename": "strix_overlay.safetensors",
            "revision": "main",
            "token": None,
        }
    ]
