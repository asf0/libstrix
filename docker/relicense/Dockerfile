# One layer on a published strix-vllm 0.1.0 / 0.2.0 image: the GPL-3.0-only
# license files, SPDX headers and source pointer of libstrix's release source
# (the release commits on main). Binaries and everything else stay as they are.
# Build with build.sh, which fills the context from the release tree.
ARG BASE=ghcr.io/asf0/strix-vllm@sha256:2b0939634b96897a6806121d36420cdf009161aa1716e46e3bfee0a3afb4cdcb
FROM ${BASE}
ARG LIBSTRIX_VERSION
ARG LIBSTRIX_COMMIT
ARG LIBSTRIX_SOURCE_URL
RUN --mount=type=bind,target=/ctx \
    LIBSTRIX_VERSION=${LIBSTRIX_VERSION} LIBSTRIX_COMMIT=${LIBSTRIX_COMMIT} \
    LIBSTRIX_SOURCE_URL=${LIBSTRIX_SOURCE_URL} \
    PYTHONDONTWRITEBYTECODE=1 /opt/venv/bin/python -I /ctx/relicense.py
LABEL org.opencontainers.image.licenses="GPL-3.0-only AND Apache-2.0"
