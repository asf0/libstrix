#!/bin/sh
# Build strix-vllm:<version>-gpl: the published ghcr.io/asf0/strix-vllm:<version>
# (pinned by digest below) plus one layer with the GPL-3.0-only license files
# and headers of libstrix's source.
#
#   SRC=/path/to/libstrix docker/relicense/build.sh 0.2.0
#
# SRC is a clone of asf0/libstrix; the source of each version is its commit
# "release: vX.Y.Z" on main. TAG overrides the output tag.
set -eu
VERSION=${1:?usage: build.sh 0.1.0|0.2.0}
SRC=${SRC:?SRC=path to a libstrix clone}
case $VERSION in
  0.2.0) base=sha256:2b0939634b96897a6806121d36420cdf009161aa1716e46e3bfee0a3afb4cdcb ;;
  0.1.0) base=sha256:096369074ac04cc5867d15fe8aac7bc4f009157e27c1bcc2834a32fb919f8146 ;;
  *) echo "build.sh: unknown version $VERSION" >&2; exit 2 ;;
esac
commit=$(git -C "$SRC" log -1 --format=%H --grep="^release: v$VERSION" main)
[ -n "$commit" ] || { echo "build.sh: no release: v$VERSION commit on main" >&2; exit 1; }
url=https://github.com/asf0/libstrix/tree/$commit
grep -q "^version = \"$VERSION\"$" <<EOF || { echo "build.sh: $commit is not libstrix $VERSION" >&2; exit 1; }
$(git -C "$SRC" show "$commit:pyproject.toml")
EOF
TAG=${TAG:-strix-vllm:$VERSION-gpl}
here=$(cd "$(dirname "$0")" && pwd)
ctx=$(mktemp -d)
trap 'rm -rf "$ctx"' EXIT
cp "$here/Dockerfile" "$here/relicense.py" "$ctx/"
mkdir "$ctx/src"
git -C "$SRC" archive "$commit" LICENSE NOTICE LICENSES python | tar -x -C "$ctx/src"
docker build --provenance=false \
  --build-arg BASE=ghcr.io/asf0/strix-vllm@$base \
  --build-arg LIBSTRIX_VERSION="$VERSION" \
  --build-arg LIBSTRIX_COMMIT="$commit" \
  --build-arg LIBSTRIX_SOURCE_URL="$url" \
  -t "$TAG" "$ctx"
