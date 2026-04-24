#!/bin/bash
# =============================================================================
# HF Cache Cleaner Script
#
# Periodic cleanup of HuggingFace cache:
#   - tmp/ directory (temporary download files)
#   - hubs/*/refs/ (stale version references)
#   - hubs/*/blobs/*.tmp (incomplete downloads)
#
# Usage: Set CLEAN_INTERVAL_HOURS env var to customize interval (default: 6 hours)
# =============================================================================

set -e

# Default cleanup interval: 6 hours
CLEAN_INTERVAL_HOURS="${CLEAN_INTERVAL_HOURS:-6}"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] HF Cache Cleaner started (interval: ${CLEAN_INTERVAL_HOURS}h)"

# Infinite loop
while true; do
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting HF cache cleanup..."

    # Clean tmp directory
    if [ -d "/hf_cache/tmp" ] && [ "$(ls -A /hf_cache/tmp 2>/dev/null)" ]; then
        rm -rf /hf_cache/tmp/*
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] Cleaned /hf_cache/tmp/"
    fi

    # Clean stale refs directories
    if [ -d "/hf_cache/hubs" ]; then
        find /hf_cache/hubs -type d -name 'refs' -exec rm -rf {} + 2>/dev/null || true
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] Cleaned stale refs directories"
    fi

    # Clean incomplete download files
    if [ -d "/hf_cache/hubs" ]; then
        find /hf_cache/hubs -name '*.tmp' -delete 2>/dev/null || true
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] Cleaned incomplete download files"
    fi

    echo "[$(date '+%Y-%m-%d %H:%M:%S')] HF cache cleanup completed"

    # Wait for next interval
    sleep $((CLEAN_INTERVAL_HOURS * 3600))
done