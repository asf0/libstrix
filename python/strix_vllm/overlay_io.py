# SPDX-License-Identifier: GPL-3.0-only
"""Resolve local or Hugging Face Hub (`hf://`) weight overlay paths.

Overlay environment variables (`STRIX_MISTRAL5_OVERLAY`,
`STRIX_MISTRAL5_MTP_OVERLAY`, `STRIX_QWEN4_MTP_OVERLAY`, `STRIX_MUSE_OVERLAY`,
`STRIX_ABLITERATION_OVERLAY`) accept either:

- A local filesystem path (`/models/overlays/foo.safetensors`), or
- A Hugging Face URI (`hf://<org>/<repo>/<filename>`, optionally pinned with
  `hf://<org>/<repo>@<rev>/<filename>` or `hf://<org>/<repo>/<filename>@<rev>`).

For `hf://` URIs, local pre-mounted files under `STRIX_OVERLAY_DIR` (default
`/models/overlays`) are checked first so offline/local setups work with zero
network traffic; otherwise the file is fetched once via `hf_hub_download` into
the standard Hugging Face cache (`/cache/huggingface` in Docker recipes).
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

_DEFAULT_OVERLAY_DIR = "/models/overlays"
BAKED_OVERLAY_FILENAME = "strix_overlay.safetensors"


def _log(msg: str) -> None:
    try:
        from vllm.logger import init_logger

        init_logger("vllm.strix_vllm.overlay_io").info("libstrix: %s", msg)
    except Exception:
        logging.getLogger(__name__).info("libstrix: %s", msg)


def parse_hf_uri(uri: str) -> tuple[str, str, str | None]:
    """Parse `hf://<org>/<repo>[@rev]/<filename>[@rev]` -> `(repo_id, filename, rev)`."""
    if not uri.startswith("hf://"):
        raise ValueError(f"not an hf:// URI: {uri!r}")
    rest = uri[len("hf://") :].strip("/")
    parts = rest.split("/", 2)
    if len(parts) != 3 or not all(parts):
        raise ValueError(
            f"invalid hf:// overlay URI {uri!r} "
            "(expected hf://<org>/<repo>/<filename>)"
        )
    org, repo_part, filename = parts
    revision: str | None = None
    if "@" in repo_part:
        repo_part, revision = repo_part.split("@", 1)
    if "@" in filename:
        filename, rev_tail = filename.split("@", 1)
        if revision is not None:
            raise ValueError(f"duplicate @revision in hf:// URI: {uri!r}")
        revision = rev_tail
    if not org or not repo_part or not filename or (revision is not None and not revision):
        raise ValueError(f"invalid hf:// overlay URI: {uri!r}")
    return f"{org}/{repo_part}", filename, revision


def resolve_overlay_path(
    spec: str | Path,
    *,
    env_name: str = "overlay",
) -> Path:
    """Resolve a local path or `hf://` URI to an existing local safetensors file."""
    spec_str = str(spec).strip()
    if not spec_str:
        raise ValueError(f"{env_name} path is empty")

    if spec_str.startswith("hf://"):
        repo_id, filename, revision = parse_hf_uri(spec_str)

        # Prefer pre-mounted local overlays (e.g. /models/overlays/<file>) when
        # no explicit revision is pinned, avoiding any network check. Treat an
        # empty STRIX_OVERLAY_DIR (e.g. common.yaml's `${STRIX_OVERLAY_DIR:-}`)
        # as the default `/models/overlays`; pass `0`/`none`/`off` to disable.
        raw_dir = os.environ.get("STRIX_OVERLAY_DIR")
        overlay_dir = (raw_dir.strip() if raw_dir is not None else "") or _DEFAULT_OVERLAY_DIR
        if overlay_dir.lower() in ("0", "none", "off", "false"):
            overlay_dir = ""
        if overlay_dir and revision is None:
            base = Path(overlay_dir)
            for cand in (base / filename, base / Path(filename).name):
                if cand.is_file():
                    _log(f"{env_name}: using local overlay {cand} for {spec_str}")
                    return cand

        from huggingface_hub import hf_hub_download

        token = os.environ.get("HF_TOKEN") or None
        _log(
            f"{env_name}: fetching {repo_id}/{filename}"
            + (f"@{revision}" if revision else "")
            + " from Hugging Face Hub"
        )
        local_path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            token=token,
        )
        return Path(local_path)

    path = Path(spec_str)
    if not path.is_file():
        raise FileNotFoundError(f"{env_name} not found: {path}")
    return path


def detect_baked_overlay_spec(
    root: object,
    model_source: str | Path | None = None,
) -> str | None:
    """Return the baked overlay filename declared by `root` or `model_source`, if any.

    Checks in order:
      1. `strix_overlay` attribute on `root.config`, `root.text_config`, or
         `root.language_model.config`.
      2. For a local checkpoint directory `model_source`: `"strix_overlay"` in
         `params.json` / `config.json`, or a direct `strix_overlay.safetensors`
         file inside `model_source`.
    """
    candidates = [root]
    lm = getattr(root, "language_model", None)
    if lm is not None:
        candidates.append(lm)
    for obj in candidates:
        for attr in ("config", "text_config"):
            cfg = getattr(obj, attr, None)
            if cfg is None:
                continue
            spec = getattr(cfg, "strix_overlay", None)
            if isinstance(spec, str) and spec.strip():
                return spec.strip()

    if model_source:
        base = Path(str(model_source))
        if base.is_dir():
            for cfg_name in ("params.json", "config.json"):
                cfg_path = base / cfg_name
                if cfg_path.is_file():
                    try:
                        data = json.loads(cfg_path.read_text(encoding="utf-8"))
                    except Exception:
                        continue
                    spec = data.get("strix_overlay") if isinstance(data, dict) else None
                    if isinstance(spec, str) and spec.strip():
                        return spec.strip()
            if (base / BAKED_OVERLAY_FILENAME).is_file():
                return BAKED_OVERLAY_FILENAME
    return None


def resolve_baked_overlay(
    root: object,
    model_source: str | Path | None = None,
    *,
    revision: str | None = None,
    env_name: str = "baked_overlay",
) -> Path | None:
    """Resolve a baked `strix_overlay.safetensors` bundled inside a checkpoint.

    Returns `None` for normal checkpoints without a baked overlay (zero network
    traffic). For local directories, returns `<model_dir>/<filename>`. For
    remote Hugging Face repo IDs whose config declares `strix_overlay`, fetches
    `<filename>` via `hf_hub_download` into the standard HF cache.
    """
    src = str(model_source).strip() if model_source else ""
    if not src:
        cfg = getattr(root, "config", None)
        src = str(getattr(cfg, "_name_or_path", "") or "").strip()

    filename = detect_baked_overlay_spec(root, src or None)
    if not filename:
        return None

    if src:
        base = Path(src)
        if base.is_dir():
            cand = base / filename
            if not cand.is_file():
                raise FileNotFoundError(
                    f"{env_name}: checkpoint declares strix_overlay={filename!r} "
                    f"but {cand} is missing"
                )
            _log(f"{env_name}: using baked overlay {cand}")
            return cand

        # Remote Hugging Face repo ID (e.g. "asf0/NemoChonk-Nano-95B-Strix-W5").
        if "/" in src and not src.startswith("/"):
            from huggingface_hub import hf_hub_download

            token = os.environ.get("HF_TOKEN") or None
            _log(
                f"{env_name}: fetching baked overlay {src}/{filename}"
                + (f"@{revision}" if revision else "")
                + " from Hugging Face Hub"
            )
            local_path = hf_hub_download(
                repo_id=src,
                filename=filename,
                revision=revision,
                token=token,
            )
            return Path(local_path)

    return None
