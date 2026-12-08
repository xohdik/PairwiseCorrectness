#!/usr/bin/env bash
# Replay the published supplementary archive, using its pinned dependencies.
set -euo pipefail

if [ "$#" -ne 2 ]; then
    echo "Usage: bash replay_revision_archive.sh ARCHIVE NEW_OUTPUT_DIRECTORY" >&2
    exit 2
fi

archive="$(realpath "$1")"
output="$(realpath -m "$2")"
test -f "$archive"
test ! -e "$output"

expected=2b58a73504b4042c192fa6ccefc4c304fdd21d1cc628772ff3ed9e1ea4b60779
actual="$(sha256sum "$archive" | cut -d ' ' -f1)"
test "$actual" = "$expected"

work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
tar -xzf "$archive" -C "$work"
cd "$work/revision_supplement"
sha256sum -c MANIFEST.sha256
python reproduce_revision.py "$output"
