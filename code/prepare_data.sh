#!/usr/bin/env bash
set -e
shopt -s nullglob

archive_dir="${1:-downloads}"
repo_dir="$(cd "$(dirname "$0")/.." && pwd)"

for first in "$archive_dir"/*.zip.part001; do
    archive="${first%.part001}"
    cat "$archive".part* > "$archive"
done

for archive in "$archive_dir"/zympro-*-20260925.zip; do
    printf 'Extracting %s\n' "$(basename "$archive")"
    unzip -oq "$archive" -d "$repo_dir"
done
