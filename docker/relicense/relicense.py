"""Put the GPL-3.0-only license files and headers of libstrix's source into a
strix-vllm 0.1.0 / 0.2.0 image. Runs inside the image during `docker build`
(see Dockerfile); /ctx is the build context, /ctx/src the libstrix release
tree (LICENSE, NOTICE, LICENSES/, python/).

Changes only: /opt/strix/{LICENSE,NOTICE,LICENSES/,SOURCE}, the libstrix
dist-info (licenses/, METADATA license fields, RECORD rows of the changed
files), the SPDX line of the shipped strix / strix_vllm .py files and their
bytecode. Fails if a shipped .py file then differs from the release tree.
"""
import base64
import compileall
import glob
import hashlib
import os
import shutil
import sys

SRC = "/ctx/src"
SP = glob.glob("/opt/venv/lib/python3*/site-packages")[0]
(DIST,) = glob.glob(os.path.join(SP, "libstrix-*.dist-info"))
VERSION = os.environ["LIBSTRIX_VERSION"]
COMMIT = os.environ["LIBSTRIX_COMMIT"]
SOURCE_URL = os.environ["LIBSTRIX_SOURCE_URL"]
OLD_SPDX = b"SPDX-License-Identifier: LicenseRef-libstrix"
NEW_SPDX = b"SPDX-License-Identifier: GPL-3.0-only"


def die(msg):
    sys.exit("relicense: " + msg)


if not DIST.endswith("libstrix-%s.dist-info" % VERSION):
    die("image has %s, expected libstrix %s" % (DIST, VERSION))


def put_license_files(dst):
    lic = os.path.join(dst, "LICENSES")
    dir_mode = os.stat(lic).st_mode & 0o777
    file_mode = os.stat(os.path.join(dst, "LICENSE")).st_mode & 0o777
    shutil.copyfile(os.path.join(SRC, "LICENSE"), os.path.join(dst, "LICENSE"))
    shutil.copyfile(os.path.join(SRC, "NOTICE"), os.path.join(dst, "NOTICE"))
    shutil.rmtree(lic)
    os.mkdir(lic)
    os.chmod(lic, dir_mode)
    for name in sorted(os.listdir(os.path.join(SRC, "LICENSES"))):
        p = os.path.join(lic, name)
        shutil.copyfile(os.path.join(SRC, "LICENSES", name), p)
        os.chmod(p, file_mode)


# 1. License files in /opt/strix and in the dist-info, plus the source pointer.
put_license_files("/opt/strix")
put_license_files(os.path.join(DIST, "licenses"))
with open("/opt/strix/SOURCE", "w") as f:
    f.write(
        "libstrix %s is free software under the GNU General Public License,\n"
        "version 3 only (GPL-3.0-only; /opt/strix/LICENSE). Its complete source:\n"
        "\n"
        "  %s\n"
        "  commit %s\n"
        "\n"
        "The vLLM fork in this image is asf0/strix-vllm (Apache-2.0), commit in\n"
        "/opt/strix/strix-vllm.ref.\n" % (VERSION, SOURCE_URL, COMMIT)
    )

# 2. SPDX headers of the shipped Python files.
changed = []
for pkg in ("strix", "strix_vllm"):
    for p in sorted(glob.glob(os.path.join(SP, pkg, "*.py"))):
        with open(p, "rb") as f:
            data = f.read()
        if OLD_SPDX in data:
            with open(p, "wb") as f:
                f.write(data.replace(OLD_SPDX, NEW_SPDX))
            changed.append(p)
        ref = os.path.join(SRC, "python", pkg, os.path.basename(p))
        with open(p, "rb") as a, open(ref, "rb") as b:
            if a.read() != b.read():
                die("%s differs from the release tree" % p)
if not changed:
    die("no LicenseRef-libstrix header found")

# 3. Package metadata.
meta_path = os.path.join(DIST, "METADATA")
with open(meta_path) as f:
    lines = f.read().split("\n")
files = ["LICENSE"] + sorted(
    "LICENSES/" + n for n in os.listdir(os.path.join(SRC, "LICENSES"))
) + ["NOTICE"]
out, seen_expr = [], False
for line in lines:
    if line.startswith("License-Expression:"):
        out.append("License-Expression: GPL-3.0-only AND Apache-2.0")
        seen_expr = True
    elif line.startswith("License-File:"):
        if not any(l.startswith("License-File:") for l in out):
            out.extend("License-File: " + n for n in files)
    else:
        out.append(line)
if not seen_expr:
    die("METADATA has no License-Expression")
with open(meta_path, "w") as f:
    f.write("\n".join(out))

# 4. RECORD rows for every file this changed.
def record_row(rel):
    with open(os.path.join(SP, rel), "rb") as f:
        data = f.read()
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
    return "%s,sha256=%s,%d" % (rel, digest.decode(), len(data))

dist_rel = os.path.basename(DIST)
lic_rel = [os.path.relpath(os.path.join(r, n), SP)
           for r, _, ns in os.walk(os.path.join(DIST, "licenses")) for n in ns]
rewrite = set(lic_rel) | {os.path.relpath(p, SP) for p in changed}
rewrite.add(dist_rel + "/METADATA")
rec_path = os.path.join(DIST, "RECORD")
with open(rec_path) as f:
    rows = [r for r in f.read().splitlines() if r]
kept = [r for r in rows
        if r.split(",", 1)[0] not in rewrite
        and not r.startswith(dist_rel + "/licenses/")]
with open(rec_path, "w") as f:
    f.write("\n".join(kept + sorted(record_row(r) for r in rewrite)) + "\n")

# 5. Bytecode of the edited files, so imports need no recompile.
for p in changed:
    if not compileall.compile_file(p, quiet=1, force=True):
        die("compile failed: " + p)

print("relicense: %d .py headers, license files, METADATA and RECORD updated"
      % len(changed))
