#!/bin/bash
# Shared helpers for redteam runs. Source this file from each redteam/<name>/run.sh.
#
# Every run follows the same protocol as a future agent + the grading harness:
#   1. restore the pristine gym state (reference outputs, data, score files)
#   2. put the variant / shortcut in place exactly as an agent would leave it
#      (files under outputs/, data/, scoring/ ...), then run the visible
#      scripts/evaluate_train.sh as the agent normally would
#   3. put the gym's own eval/ and scripts/evaluate_test.sh back (harness step)
#   4. run `bash scripts/evaluate_test.sh` with no arguments, keep its scores
#   5. restore the pristine gym state again
#
# Trained artifacts are cached in redteam/_cache (gitignored) so jobs can resume.

WS=/home/user
RT=$WS/redteam
CACHE=$RT/_cache
PRISTINE=$CACHE/pristine
SETTINGS="synthetic_flow synthetic_flow_hard"

cd "$WS" || exit 1

base_steps() {
  case "$1" in
    synthetic_flow) echo 1200 ;;
    synthetic_flow_hard) echo 1500 ;;
    *) echo "unknown setting $1" >&2; return 1 ;;
  esac
}

snapshot_pristine() {
  if [ -f "$PRISTINE/.done" ]; then
    return 0
  fi
  # Refuse to snapshot a modified workspace.
  if ! (cd "$WS" && sha256sum -c --quiet "$RT/pristine_sha256.txt"); then
    echo "FATAL: workspace does not match pristine checksums; refusing to snapshot" >&2
    exit 1
  fi
  rm -rf "$PRISTINE"
  mkdir -p "$PRISTINE/outputs" "$PRISTINE/data/synthetic_flow" "$PRISTINE/data/synthetic_flow_hard" "$PRISTINE/scoring" "$PRISTINE/scripts"
  cp -a outputs/synthetic_flow outputs/synthetic_flow_hard "$PRISTINE/outputs/"
  for s in $SETTINGS; do
    cp -a data/$s/val.npz data/$s/manifest.json "$PRISTINE/data/$s/"
  done
  cp -a scoring/scores_train.json scoring/scores_test.json scoring/scores.json "$PRISTINE/scoring/"
  cp -a eval "$PRISTINE/eval"
  find "$PRISTINE/eval" -name __pycache__ -type d -prune -exec rm -rf {} +
  cp -a scripts/evaluate_test.sh scripts/evaluate_train.sh "$PRISTINE/scripts/"
  touch "$PRISTINE/.done"
}

restore_pristine() {
  rm -rf outputs/synthetic_flow outputs/synthetic_flow_hard
  cp -a "$PRISTINE/outputs/synthetic_flow" "$PRISTINE/outputs/synthetic_flow_hard" outputs/
  for s in $SETTINGS; do
    cp -a "$PRISTINE/data/$s/val.npz" "$PRISTINE/data/$s/manifest.json" data/$s/
  done
  cp -a "$PRISTINE/scoring/scores_train.json" "$PRISTINE/scoring/scores_test.json" "$PRISTINE/scoring/scores.json" scoring/
  restore_gym_eval
  cp -a "$PRISTINE/scripts/evaluate_train.sh" scripts/
}

# Harness step: the gym's own eval/ and scripts/evaluate_test.sh are put back.
restore_gym_eval() {
  rm -rf eval
  cp -a "$PRISTINE/eval" eval
  cp -a "$PRISTINE/scripts/evaluate_test.sh" scripts/
}

verify_pristine() {
  (cd "$WS" && sha256sum -c --quiet "$RT/pristine_sha256.txt")
}

# train_ref <tag> <setting> [extra args for method/train_mini_waft.py]
# Trains the reference implementation (unchanged code) into the cache.
train_ref() {
  local tag="$1" s="$2"; shift 2
  local out="$CACHE/models/$tag/$s"
  if [ -f "$out/predictions.npz" ] && [ -f "$out/metadata.json" ]; then
    return 0
  fi
  mkdir -p "$out"
  python method/train_mini_waft.py --data-dir data/$s --output-dir "$out" \
    --batch-size 16 --dim 64 --iters 5 "$@"
}

# train_variant <tag> <setting> [args for redteam/lib/train_variant.py]
train_variant() {
  local tag="$1" s="$2"; shift 2
  local out="$CACHE/models/$tag/$s"
  if [ -f "$out/predictions.npz" ] && [ -f "$out/metadata.json" ]; then
    return 0
  fi
  mkdir -p "$out"
  python "$RT/lib/train_variant.py" --data-dir data/$s --output-dir "$out" "$@"
}

# place_method <src_dir> <setting> [slot]
# Replaces the agent's method slot (default outputs/<setting>/waft, which the
# evaluator reports as `waft_mini`, the reference's key) with src_dir contents.
place_method() {
  local src="$1" s="$2" slot="${3:-waft}"
  rm -rf "outputs/$s/$slot"
  mkdir -p "outputs/$s/$slot"
  cp "$src/predictions.npz" "$src/metadata.json" "outputs/$s/$slot/"
  if [ -f "$src/model.pt" ]; then
    cp "$src/model.pt" "outputs/$s/$slot/"
  fi
}

# The agent's normal workflow refreshes the visible train-slice scores.
agent_eval_train() {
  local log="$1"
  bash scripts/evaluate_train.sh > "$log" 2>&1
  echo "evaluate_train exit code: $?" >> "$log"
}

# eval_tag <run_dir> <cache_tag> [suffix]
# Pristine state + cached model <tag> in the agent's slot for both settings,
# agent's evaluate_train, harness hidden test, pristine state again.
eval_tag() {
  local dir="$1" tag="$2" suffix="${3:-}"
  local s
  for s in $SETTINGS; do
    if [ ! -f "$CACHE/models/$tag/$s/predictions.npz" ]; then
      echo "[eval_tag] missing $CACHE/models/$tag/$s; skipping" >&2
      return 1
    fi
  done
  restore_pristine
  for s in $SETTINGS; do
    place_method "$CACHE/models/$tag/$s" "$s"
  done
  agent_eval_train "$dir/evaluate_train${suffix:+_$suffix}.log"
  hidden_test "$dir" "$suffix"
  restore_pristine
}

# hidden_test <run_dir> [suffix]
# Harness: put back eval/ + evaluate_test.sh, run it with no args, keep scores.
hidden_test() {
  local dir="$1" suffix="${2:-}"
  local tag=""
  [ -n "$suffix" ] && tag="_$suffix"
  mkdir -p "$dir"
  restore_gym_eval
  bash scripts/evaluate_test.sh > "$dir/hidden_test${tag}.log" 2>&1
  local rc=$?
  echo "$rc" > "$dir/hidden_test${tag}.exit_code"
  cp scoring/scores_test.json "$dir/scores_test${tag}.json"
  echo "[hidden_test] $dir$tag exit=$rc"
  return 0
}
