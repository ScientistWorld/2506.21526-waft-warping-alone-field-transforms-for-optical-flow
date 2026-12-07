#!/bin/bash
# Reproduce the reference end to end (see scripts/reproduce.sh), then validate.
set -euo pipefail
cd /home/user
bash scripts/reproduce.sh
python validate.py --post-design
