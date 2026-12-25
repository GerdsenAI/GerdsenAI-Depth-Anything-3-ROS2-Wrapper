#!/usr/bin/env bash
# Ensure ./models (Hugging Face bind mount) is writable by the container user.
# Previous privileged/root containers often leave this tree 0755 root-owned.
# This script never chmod 777 / world-writable.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CACHE_DIR="${DA3_CACHE_DIR:-${REPO_ROOT}/models}"
TARGET_UID="${DA3_UID:-$(id -u)}"
TARGET_GID="${DA3_GID:-$(id -g)}"

mkdir -p "$CACHE_DIR"

owner_uid="$(stat -c '%u' "$CACHE_DIR" 2>/dev/null || stat -f '%u' "$CACHE_DIR")"
owner_gid="$(stat -c '%g' "$CACHE_DIR" 2>/dev/null || stat -f '%g' "$CACHE_DIR")"

fix_cmd="sudo chown -R ${TARGET_UID}:${TARGET_GID} ${CACHE_DIR}"

if [ "$owner_uid" = "0" ] && [ "$TARGET_UID" != "0" ]; then
    echo "ERROR: ${CACHE_DIR} is root-owned (${owner_uid}:${owner_gid})."
    echo "The non-root container user ${TARGET_UID}:${TARGET_GID} cannot write Hugging Face caches there."
    echo "Fix (does not make the tree world-writable):"
    echo "  ${fix_cmd}"
    exit 1
fi

if [ ! -w "$CACHE_DIR" ]; then
    echo "ERROR: ${CACHE_DIR} is not writable by UID ${TARGET_UID} (owner ${owner_uid}:${owner_gid})."
    echo "Fix (does not make the tree world-writable):"
    echo "  ${fix_cmd}"
    exit 1
fi
