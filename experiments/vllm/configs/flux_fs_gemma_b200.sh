#!/usr/bin/env bash
set -euo pipefail

# The request scheduler (FS) on Diffusion-Gemma, one B200: flux_fcfs_gemma_b200.sh's engine (its defaults) with
# POLICY=fs: 128 residents share a forward's 32 rows, chosen again at every plan of 2 forwards and ranked by their
# estimated remaining work; delta and the two costs are the B200's. Its FCFS counterpart is that config as it is
# (R = B_f = 32). Every variable of that config applies.
POLICY=fs exec bash "$(dirname "${BASH_SOURCE[0]}")/flux_fcfs_gemma_b200.sh"
