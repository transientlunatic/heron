#!/bin/bash
# CONTROL variant of run_frozen.sh: same wrapper, but with the OLD dense30_demod.pt.
# Writes a provenance sidecar. Usage: run_oldckpt.sh OUTPUT_PREFIX SCRIPT [ARGS...]
# The env's installed heron is an unversioned copy, so PYTHONPATH forces this worktree.
set -euo pipefail
WT=/home/daniel/repositories/ligo/heron-registry
CKPT=/scratch/wiay/daniel/heron-dense45/checkpoints/phenomd_nonspinning_dense30_demod.pt   # OLD checkpoint (2026-07-27), control run
SHA=ad31ca726b5391c8cd02a1f21ae4d54ada1b21bf316d552b51bbeb5c47af5478
OUT="$1"; shift; SCRIPT="$1"; shift
[ "$(sha256sum "$CKPT" | cut -d' ' -f1)" = "$SHA" ] || { echo "checkpoint hash mismatch" >&2; exit 3; }
cd "$WT"; export PYTHONPATH="$WT"
cat > "${OUT}.provenance.json" <<JSON
{"checkpoint": "$CKPT", "sha256": "$SHA", "heron_commit": "$(git rev-parse HEAD)",
 "dirty": $(git diff --quiet -- heron scripts && echo false || echo true),
 "host": "$(hostname)", "started": "$(date -Is)", "script": "$SCRIPT", "args": "$*"}
JSON
exec /scratch/wiay/daniel/micromamba_envs/heron-dense45/bin/python "$SCRIPT" --checkpoint "$CKPT" --output "$OUT" "$@"
