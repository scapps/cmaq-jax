# syntax=docker/dockerfile:1
# =============================================================================
# CMAQ-JAX image for Drexel FLAME (Kubernetes + Kueue; GH200 arm64, B200/RTX A6000 amd64)
# =============================================================================
# FLAME only supports images built FROM a URCF base, by pushing a repo whose root
# holds this file to git.flamecluster.io/<workspace>/<repo> (see docs/FLAME.md).
# FLAME's Tekton pipeline builds amd64 + arm64 and pushes
#   registry.flamecluster.io/<workspace>/<repo>:<commit[:12]>  (+ :<git tag> for releases).
#
# Design: cmaq-jax lives in its own uv venv (/opt/cmaq-jax/venv, Python 3.12) with
# pip-wheel CUDA libraries from jax[cudaXX]; the base image's PyTorch/CUDA stack is
# left untouched so the two never share site-packages.
#
# UNVERIFIED (check on FLAME before relying on it):
#   - BASE_IMAGE tag: 2026.07.5 is the example tag in FLAME's docs, not a checked
#     current tag. Browse git.flamecluster.io/urcf/-/packages and pin a real one.
#   - Node driver version: jax[cuda12] needs a CUDA-12-capable driver (>= 525);
#     jax[cuda13] needs >= 580. Check with `nvidia-smi` in a FLAME pod.
#   - The FLAME builder needs outbound access to github.com, pypi.org and
#     files.pythonhosted.org, plus uv's Python download host (python-build-standalone
#     on github.com) if the base image lacks Python ${PYTHON_VERSION}.
# =============================================================================

ARG BASE_IMAGE=registry.flamecluster.io/urcf/pytorch:2026.07.5
FROM ${BASE_IMAGE}
ARG BASE_IMAGE
ARG UV_VERSION=0.13.14

# Pin CMAQ_JAX_REF to a commit SHA for reproducible images; a branch name is
# resolved at build time and the resolved SHA is recorded in /opt/cmaq-jax/BUILD_INFO.
ARG CMAQ_JAX_REPO=https://github.com/scapps/cmaq-jax.git
ARG CMAQ_JAX_REF=main
ARG PYTHON_VERSION=3.12
ARG JAX_VERSION=0.12.1
ARG JAX_CUDA=cuda12
# Upstream EPA CMAQ v6.0 sources for the Fortran-parity tests that look for
# external/CMAQ (they skip when it is absent). Set to "" to omit (~smaller image).
ARG CMAQ_FORTRAN_REF=CMAQv6.0_9Oct2026

USER root

# uv goes into its own prefix so the base image's site-packages stay untouched.
RUN python3 -m pip install --no-cache-dir --target /opt/uv "uv==${UV_VERSION}" \
 && ln -s /opt/uv/bin/uv /usr/local/bin/uv

ENV UV_PYTHON_INSTALL_DIR=/opt/cmaq-jax/python \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1

RUN set -eux; \
    mkdir -p /opt/cmaq-jax; \
    git clone --filter=blob:none "${CMAQ_JAX_REPO}" /opt/cmaq-jax/src; \
    git -C /opt/cmaq-jax/src checkout --detach "${CMAQ_JAX_REF}"; \
    if [ -n "${CMAQ_FORTRAN_REF}" ]; then \
      git clone --depth 1 --branch "${CMAQ_FORTRAN_REF}" \
        https://github.com/USEPA/CMAQ.git /opt/cmaq-jax/src/external/CMAQ; \
      rm -rf /opt/cmaq-jax/src/external/CMAQ/.git; \
    fi; \
    uv python install "${PYTHON_VERSION}"; \
    uv venv --python "${PYTHON_VERSION}" /opt/cmaq-jax/venv; \
    uv pip install --python /opt/cmaq-jax/venv/bin/python \
      -e "/opt/cmaq-jax/src[dev]" \
      "jax[${JAX_CUDA}]==${JAX_VERSION}"; \
    /opt/cmaq-jax/venv/bin/python -c "import jax, cmaq_jax; print('jax', jax.__version__, 'cmaq_jax', cmaq_jax.__version__)"; \
    { \
      echo "cmaq_jax_repo=${CMAQ_JAX_REPO}"; \
      echo "cmaq_jax_commit=$(git -C /opt/cmaq-jax/src rev-parse HEAD)"; \
      echo "cmaq_fortran_ref=${CMAQ_FORTRAN_REF}"; \
      echo "jax=${JAX_VERSION} (${JAX_CUDA})"; \
      echo "python=${PYTHON_VERSION}"; \
      echo "base_image=${BASE_IMAGE}"; \
      echo "arch=$(uname -m)"; \
    } > /opt/cmaq-jax/BUILD_INFO; \
    /opt/cmaq-jax/venv/bin/pip freeze > /opt/cmaq-jax/pip-freeze.txt 2>/dev/null \
      || uv pip freeze --python /opt/cmaq-jax/venv/bin/python > /opt/cmaq-jax/pip-freeze.txt; \
    chown -R ubuntu:ubuntu /opt/cmaq-jax

# `cmaq-jax-python` runs the venv interpreter with the base image's LD_LIBRARY_PATH
# removed, so JAX loads its own pip CUDA libraries rather than the NGC/PyTorch ones.
# The driver (libcuda) is injected into a default linker path and is unaffected.
# Set CMAQ_JAX_KEEP_LD_LIBRARY_PATH=1 to keep it.
RUN set -eux; \
    printf '%s\n' \
      '#!/bin/sh' \
      'if [ -z "${CMAQ_JAX_KEEP_LD_LIBRARY_PATH:-}" ]; then unset LD_LIBRARY_PATH; fi' \
      'exec /opt/cmaq-jax/venv/bin/python "$@"' \
      > /usr/local/bin/cmaq-jax-python; \
    chmod 0755 /usr/local/bin/cmaq-jax-python

ENV CMAQ_JAX_HOME=/opt/cmaq-jax/src \
    XLA_PYTHON_CLIENT_PREALLOCATE=false

USER ubuntu
WORKDIR /home/ubuntu
