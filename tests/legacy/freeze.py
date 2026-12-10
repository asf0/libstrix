# SPDX-License-Identifier: GPL-3.0-only
"""Writes registry_snapshot.json and op_schemas.json next to this file.

Run once, in the image the copies were taken from (0.2.0, built from the same
csrc and python as this commit), with no GPU needed:

    docker run --rm --entrypoint "" -v $PWD:/work -w /work \
        ghcr.io/asf0/strix-vllm:0.2.0 python tests/legacy/freeze.py

registry_snapshot.json: the frozen registry's kernels(), JSON-encoded by
legacy.encode_kernels. op_schemas.json: the schema of every strix:: op in the
image's _C.so (the recorder binds arguments by these names).
SHA256SUMS.json: the copies' hashes (tests/test_legacy_oracle.py checks them).
"""

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import torch  # noqa: E402

import legacy  # noqa: E402


def main() -> None:
    import strix  # loads _C.so

    rows = legacy.encode_kernels(legacy.load("registry").kernels())
    (HERE / "registry_snapshot.json").write_text(json.dumps(rows, indent=1) + "\n")
    names = sorted(
        {
            n.split("::", 1)[1].split(".", 1)[0]
            for n in torch._C._dispatch_get_all_op_names()
            if n.startswith("strix::")
        }
    )
    schemas = {
        n: str(getattr(torch.ops.strix, n).default._schema).removeprefix("strix::")
        for n in names
    }
    (HERE / "op_schemas.json").write_text(json.dumps(schemas, indent=1) + "\n")
    sums = {n: hashlib.sha256((HERE / n).read_bytes()).hexdigest() for n in sorted(
        set(legacy.FILES.values()))}
    (HERE / "SHA256SUMS.json").write_text(json.dumps(sums, indent=1) + "\n")
    print(f"{len(rows)} registry rows, {len(schemas)} ops ({strix.__file__})")


if __name__ == "__main__":
    main()
