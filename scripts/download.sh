#!/bin/bash
# Fetch / rebuild everything this environment needs. Idempotent.
#
# Estimated total download size: ~5 MB (official WAFT code, reference only)
# Estimated disk usage after extraction: ~10 MB
#
# The benchmark data are procedural: data/layered_flow.py renders every scene.
# The public validation file (data/flow_val.npz) is rebuilt from it below if
# missing; the test images (data/flow_test.npz) and everything under eval/ are
# committed to git. No dataset or pretrained weights are downloaded: every model
# in this gym is trained from scratch.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/downloads

# Official WAFT implementation (vendored as method/official/ for reference).
if [ ! -d data/downloads/WAFT/.git ]; then
  git clone --depth 1 https://github.com/princeton-vl/WAFT.git data/downloads/WAFT
fi

# Public validation scenes (deterministic, CPU).
if [ ! -f data/flow_val.npz ]; then
  python data/layered_flow.py --out data/flow_val.npz
fi
