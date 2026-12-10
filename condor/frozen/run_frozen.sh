#!/bin/bash
# Run a heron script from the git worktree with the FROZEN checkpoint, and write
# a provenance sidecar. Usage: run_frozen.sh OUTPUT_PREFIX SCRIPT [ARGS...]
# The env's installed heron is an unversioned copy, so PYTHONPATH forces this worktree.
set -euo pipefail
# Detached worktree of the code the frozen model is used with. It must support
# envelope_noise, or the model is silently predicted with flat noise.
WT=/home/daniel/repositories/ligo/heron-frozen-code
CKPT=/home/daniel/heron-frozen-models/phenomd_nonspinning_dense30_demod_env28u_eta_scaled_prof.pt
SHA=8709dc2d60fbe98695293eae6d81b9e52e90cc0b4de5f80396d89931540490f6
OUT="$1"; shift; SCRIPT="$1"; shift
[ "$(sha256sum "$CKPT" | cut -d' ' -f1)" = "$SHA" ] || { echo "checkpoint hash mismatch" >&2; exit 3; }
cd "$WT"; export PYTHONPATH="$WT"
cat > "${OUT}.provenance.json" <<JSON
{"checkpoint": "$CKPT", "sha256": "$SHA", "heron_commit": "$(git rev-parse HEAD)",
 "dirty": $(git diff --quiet -- heron scripts && echo false || echo true),
 "host": "$(hostname)", "started": "$(date -Is)", "script": "$SCRIPT", "args": "$*"}
JSON
exec /scratch/wiay/daniel/micromamba_envs/heron-dense45/bin/python "$SCRIPT" --checkpoint "$CKPT" --output "$OUT" "$@"
