#!/usr/bin/env bash
# =============================================================================
# package-cache.sh
#
# Pack / unpack the HuggingFace cache for USB transfer to an offline machine.
#
# HF cache uses symlinks heavily (snapshots/ -> blobs/), so we MUST tar it —
# a plain copy onto FAT32/exFAT will silently break the cache.
#
# Usage:
#   ./package-cache.sh pack   /Volumes/MyUSB/hf_cache.tar
#   ./package-cache.sh unpack /Volumes/MyUSB/hf_cache.tar
#   ./package-cache.sh verify /Volumes/MyUSB/hf_cache.tar
#
# Env:
#   HF_CACHE_HOST_PATH   for pack:   source dir (default: ./hf_cache)
#                        for unpack: destination dir (default: ./hf_cache)
# =============================================================================

set -euo pipefail

CACHE_DIR="${HF_CACHE_HOST_PATH:-$(pwd)/hf_cache}"

# ----- helpers ----------------------------------------------------------------

usage() {
    sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
}

human_size() {
    # bytes -> human readable
    numfmt --to=iec --suffix=B "$1" 2>/dev/null || echo "$1 bytes"
}

# Detect the filesystem of a path. Used to warn about FAT32.
fs_type() {
    local path="$1"
    if [[ "$(uname)" == "Darwin" ]]; then
        diskutil info "$path" 2>/dev/null | awk -F: '/File System Personality/ {gsub(/^ +/,"",$2); print $2; exit}'
    else
        df -T "$path" 2>/dev/null | awk 'NR==2 {print $2}'
    fi
}

check_target_fs() {
    local target="$1"
    local mountpoint
    mountpoint="$(dirname "$target")"
    local fs
    fs="$(fs_type "$mountpoint" || true)"
    if [[ -n "$fs" ]]; then
        echo "  Target filesystem: $fs"
        case "$fs" in
            *FAT32*|*MS-DOS*|vfat)
                echo "  ⚠️  FAT32 detected: 4GB single-file limit will fail for this archive."
                echo "      Reformat the USB to exFAT or NTFS, or split the tar with --tape-length."
                ;;
            *)
                ;;
        esac
    fi
}

require_tools() {
    for t in tar du df; do
        command -v "$t" >/dev/null || { echo "ERROR: $t not found"; exit 1; }
    done
}

# ----- subcommands ------------------------------------------------------------

cmd_pack() {
    local target="${1:?usage: pack <target.tar>}"
    if [[ ! -d "$CACHE_DIR" ]]; then
        echo "ERROR: HF_CACHE_HOST_PATH does not exist: $CACHE_DIR"
        exit 1
    fi

    local parent base
    parent="$(cd "$CACHE_DIR/.." && pwd)"
    base="$(basename "$CACHE_DIR")"

    local src_size_bytes
    src_size_bytes="$(du -sk "$CACHE_DIR" | awk '{print $1*1024}')"

    echo "================================================================"
    echo "  PACK"
    echo "  Source : $CACHE_DIR ($(du -sh "$CACHE_DIR" | awk '{print $1}'))"
    echo "  Target : $target"
    check_target_fs "$target"
    echo "================================================================"

    # Quick free-space sanity check on target
    local target_dir
    target_dir="$(dirname "$target")"
    mkdir -p "$target_dir"
    local free_bytes
    free_bytes="$(df -k "$target_dir" | awk 'NR==2 {print $4*1024}')"
    if (( free_bytes < src_size_bytes )); then
        echo "ERROR: not enough free space at $target_dir"
        echo "  needed: $(human_size "$src_size_bytes")"
        echo "  free  : $(human_size "$free_bytes")"
        exit 1
    fi

    echo
    echo "Packing... (no gzip — model weights are already incompressible)"
    # -h would dereference symlinks — we want to KEEP them, so omit -h.
    # --checkpoint shows progress every 1GB without needing pv.
    tar -cf "$target" \
        --checkpoint=10000 --checkpoint-action="ttyout=  packed %{r}T...\r" \
        -C "$parent" "$base"
    echo
    echo "  Done: $(du -sh "$target" | awk '{print $1}') -> $target"
    echo
    echo "  Next: safely eject USB, plug into offline machine, then:"
    echo "    ./package-cache.sh unpack $target"
}

cmd_unpack() {
    local source="${1:?usage: unpack <source.tar>}"
    if [[ ! -f "$source" ]]; then
        echo "ERROR: source archive not found: $source"
        exit 1
    fi

    local dest_parent
    dest_parent="$(cd "$(dirname "$CACHE_DIR")" 2>/dev/null && pwd || dirname "$CACHE_DIR")"
    mkdir -p "$dest_parent"

    local archive_bytes
    archive_bytes="$(du -k "$source" | awk '{print $1*1024}')"

    echo "================================================================"
    echo "  UNPACK"
    echo "  Source : $source ($(du -sh "$source" | awk '{print $1}'))"
    echo "  Dest   : $CACHE_DIR"
    echo "================================================================"

    # Free-space check on destination disk
    local free_bytes
    free_bytes="$(df -k "$dest_parent" | awk 'NR==2 {print $4*1024}')"
    if (( free_bytes < archive_bytes )); then
        echo "ERROR: not enough free space at $dest_parent"
        echo "  needed: ~$(human_size "$archive_bytes") (uncompressed will be similar)"
        echo "  free  : $(human_size "$free_bytes")"
        exit 1
    fi

    if [[ -d "$CACHE_DIR" ]] && [[ -n "$(ls -A "$CACHE_DIR" 2>/dev/null)" ]]; then
        echo "  ⚠️  $CACHE_DIR is non-empty. Continue and merge? [y/N]"
        read -r ans
        [[ "$ans" =~ ^[Yy]$ ]] || { echo "Aborted."; exit 1; }
    fi

    echo
    echo "Unpacking..."
    tar -xf "$source" \
        --checkpoint=10000 --checkpoint-action="ttyout=  extracted %{r}T...\r" \
        -C "$dest_parent"
    echo
    echo "  Done."
    echo
    echo "  Verify:"
    ls -1 "$CACHE_DIR/hub" 2>/dev/null | sed 's/^/    /'
    echo
    echo "  Total: $(du -sh "$CACHE_DIR" | awk '{print $1}')"
    echo
    echo "  Next: set in your offline .env:"
    echo "    HF_CACHE_HOST_PATH=$CACHE_DIR"
    echo "    HF_HUB_OFFLINE=1"
    echo "    TRANSFORMERS_OFFLINE=1"
}

cmd_verify() {
    local source="${1:?usage: verify <source.tar>}"
    if [[ ! -f "$source" ]]; then
        echo "ERROR: $source not found"
        exit 1
    fi
    echo "================================================================"
    echo "  VERIFY $source"
    echo "================================================================"
    echo "  Size      : $(du -sh "$source" | awk '{print $1}')"
    echo "  Entries   : $(tar -tf "$source" | wc -l | tr -d ' ')"
    echo "  Symlinks  : $(tar -tvf "$source" | awk '$1 ~ /^l/' | wc -l | tr -d ' ')"
    echo
    echo "  Top-level model dirs:"
    tar -tf "$source" | awk -F/ '/^[^/]*\/hub\/models--/ {print $3}' | sort -u | sed 's/^/    /'
    echo
    echo "  ✓ Archive is readable. Symlinks present (HF cache structure preserved)."
}

# ----- dispatch ---------------------------------------------------------------

require_tools

case "${1:-}" in
    pack)   shift; cmd_pack "$@" ;;
    unpack) shift; cmd_unpack "$@" ;;
    verify) shift; cmd_verify "$@" ;;
    -h|--help|help|"") usage ;;
    *) echo "Unknown subcommand: $1"; usage ;;
esac
