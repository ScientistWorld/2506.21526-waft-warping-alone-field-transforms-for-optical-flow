#!/bin/bash
# TEMPORARY (redteam iteration): run all redteam shortcut/variant runs.
# Restored to the gym's original scripts/run.sh at the end of the iteration.
set -uo pipefail
cd /home/user
nvidia-smi || true
bash redteam/run_all.sh
