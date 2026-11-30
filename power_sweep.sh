#!/usr/bin/env bash
set -Eeuo pipefail

# Run the benchmark once per board power limit, in shuffled order, verifying
# that each limit is actually enforced before measuring.
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="$BASE_DIR/configs/power-sweep-8gpu.yaml"
LIMITS=""
GPUS=""
SEED=""
SHUFFLE=1
RECHECK=1
SETTLE_S=120
DRY_RUN=0
RUN_ARGS=()

usage() {
  cat <<'HELP'
Usage: bash power_sweep.sh --limits 600,575,540,500,450 [options] [-- run_all.sh args]

Sets each NVIDIA board power limit with `nvidia-smi -pl`, checks the enforced
limit, then runs run_all.sh. Limits are shuffled so room temperature or other
drift over the sweep is not confused with the power limit, and the first limit
is repeated at the end as a drift check. The original limits are restored on exit.

  --limits W,W,...   Power limits in watts (required).
  --config PATH      Benchmark config (default configs/power-sweep-8gpu.yaml).
  --gpus IDS         Physical GPU indices to limit and benchmark (default: all).
  --seed N           Shuffle seed (default: random; recorded in the manifest).
  --no-shuffle       Run limits in the order given.
  --no-recheck       Skip repeating the first limit at the end.
  --settle-s N       Idle seconds after changing the limit (default 120).
  --dry-run          Print the plan without changing limits or running.

Needs passwordless sudo for nvidia-smi. Run inside tmux: a full sweep takes
many hours.
HELP
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --limits|--config|--gpus|--seed|--settle-s)
      [[ $# -ge 2 && -n "$2" ]] || { echo "[SWEEP][ERROR] $1 requires a value" >&2; exit 2; }
      case "$1" in
        --limits) LIMITS="$2" ;;
        --config) CONFIG="$2" ;;
        --gpus) GPUS="$2" ;;
        --seed) SEED="$2" ;;
        --settle-s) SETTLE_S="$2" ;;
      esac
      shift 2 ;;
    --no-shuffle) SHUFFLE=0; shift ;;
    --no-recheck) RECHECK=0; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --) shift; RUN_ARGS=("$@"); break ;;
    *) echo "[SWEEP][ERROR] Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ -n "$LIMITS" ]] || { echo "[SWEEP][ERROR] --limits is required" >&2; exit 2; }
[[ -f "$CONFIG" ]] || { echo "[SWEEP][ERROR] Config not found: $CONFIG" >&2; exit 2; }
[[ "$SETTLE_S" =~ ^[0-9]+$ ]] || { echo "[SWEEP][ERROR] --settle-s must be a whole number" >&2; exit 2; }
[[ -z "$SEED" || "$SEED" =~ ^[0-9]+$ ]] || { echo "[SWEEP][ERROR] --seed must be a whole number" >&2; exit 2; }
for arg in "${RUN_ARGS[@]}"; do
  case "$arg" in
    --config|--gpus) echo "[SWEEP][ERROR] Pass $arg to power_sweep.sh, not after --" >&2; exit 2 ;;
  esac
done

# Plan: validated, optionally shuffled order plus the drift re-check.
PLAN_JSON="$(python3 - "$LIMITS" "$SHUFFLE" "$RECHECK" "$SEED" <<'PY'
import json, random, sys
raw, shuffle, recheck, seed = sys.argv[1], sys.argv[2] == '1', sys.argv[3] == '1', sys.argv[4]
try:
    limits = [int(v) for v in raw.split(',') if v.strip()]
except ValueError:
    raise SystemExit('[SWEEP][ERROR] --limits must be comma-separated whole watts')
if not limits or len(set(limits)) != len(limits) or min(limits) <= 0:
    raise SystemExit('[SWEEP][ERROR] --limits must be unique positive watts')
seed = int(seed) if seed else random.SystemRandom().randrange(1, 2**31)
order = list(limits)
if shuffle:
    random.Random(seed).shuffle(order)
if recheck and len(order) > 1:
    order.append(order[0])
print(json.dumps({'limits': limits, 'order': order, 'seed': seed if shuffle else None,
                  'shuffled': shuffle, 'recheck': recheck and len(limits) > 1}))
PY
)"
readarray -t ORDER < <(python3 -c 'import json,sys; [print(v) for v in json.loads(sys.argv[1])["order"]]' "$PLAN_JSON")

SMI_TARGET=()
if [[ -n "$GPUS" ]]; then SMI_TARGET=(-i "$GPUS"); fi

query_limits() {
  nvidia-smi "${SMI_TARGET[@]}" --query-gpu=index,power.limit,enforced.power.limit,power.min_limit,power.max_limit,persistence_mode \
    --format=csv,noheader,nounits
}

echo "[SWEEP] Order: ${ORDER[*]} (config: $CONFIG)"
if [[ "$DRY_RUN" == "1" ]]; then
  echo "$PLAN_JSON"
  exit 0
fi

command -v nvidia-smi >/dev/null || { echo "[SWEEP][ERROR] nvidia-smi not found" >&2; exit 1; }
sudo -n nvidia-smi --help >/dev/null 2>&1 || {
  echo "[SWEEP][ERROR] Needs passwordless sudo for nvidia-smi to set power limits" >&2; exit 1; }

ORIGINAL="$(query_limits)"
python3 - "$ORIGINAL" "$LIMITS" <<'PY'
import sys
rows = [[v.strip() for v in line.split(',')] for line in sys.argv[1].splitlines() if line.strip()]
limits = [int(v) for v in sys.argv[2].split(',') if v.strip()]
for index, _, _, low, high, persistence in rows:
    bad = [w for w in limits if not float(low) <= w <= float(high)]
    if bad:
        raise SystemExit(f'[SWEEP][ERROR] GPU {index} accepts {low}-{high} W; cannot set {bad}')
    if persistence.lower() != 'enabled':
        print(f'[SWEEP][WARN] GPU {index} persistence mode is {persistence}; limits may reset if the driver unloads')
PY

restore_limits() {
  echo "[SWEEP] Restoring original power limits"
  while IFS=, read -r index limit _; do
    sudo -n nvidia-smi -i "${index// /}" -pl "${limit// /}" >/dev/null || \
      echo "[SWEEP][WARN] Could not restore GPU ${index// /} to ${limit// /} W" >&2
  done <<<"$ORIGINAL"
}
trap restore_limits EXIT

STORAGE_ROOT="${BENCHMARK_STORAGE_ROOT:-/mnt/benchmark-scratch}"
SWEEP_DIR="$STORAGE_ROOT/results/power_sweep_$(date +%Y%m%d_%H%M%S)_$(hostname -s)"
mkdir -p "$SWEEP_DIR"
MANIFEST="$SWEEP_DIR/manifest.jsonl"
echo "$PLAN_JSON" > "$SWEEP_DIR/plan.json"
echo "[SWEEP] Manifest: $MANIFEST"

FAILURES=0
for step in "${!ORDER[@]}"; do
  watts="${ORDER[$step]}"
  label="${watts}W"
  if [[ "$step" -eq $(( ${#ORDER[@]} - 1 )) && "$RECHECK" == "1" && ${#ORDER[@]} -gt 1 ]]; then
    label="${watts}W-recheck"
  fi
  echo "[SWEEP] ($((step + 1))/${#ORDER[@]}) Setting ${watts} W"
  sudo -n nvidia-smi "${SMI_TARGET[@]}" -pl "$watts" >/dev/null
  # The run is only valid if the driver reports the limit as enforced.
  if ! python3 - "$(query_limits)" "$watts" <<'PY'
import sys
rows = [[v.strip() for v in line.split(',')] for line in sys.argv[1].splitlines() if line.strip()]
target = float(sys.argv[2])
bad = [f'GPU {r[0]} enforces {r[2]} W' for r in rows if abs(float(r[2]) - target) > 1.0]
if bad:
    raise SystemExit('[SWEEP][ERROR] Limit not enforced: ' + '; '.join(bad))
PY
  then
    FAILURES=$((FAILURES + 1))
    printf '{"label":"%s","watts":%s,"status":"limit_not_enforced"}\n' "$label" "$watts" >> "$MANIFEST"
    continue
  fi
  echo "[SWEEP] Limit enforced; idling ${SETTLE_S}s"
  sleep "$SETTLE_S"
  log="$SWEEP_DIR/run_${step}_${label}.log"
  started="$(date -Is)"
  run_cmd=(bash "$BASE_DIR/run_all.sh" --config "$CONFIG")
  if [[ -n "$GPUS" ]]; then run_cmd+=(--gpus "$GPUS"); fi
  run_cmd+=("${RUN_ARGS[@]}")
  set +e
  BENCHMARK_POWER_LIMIT_LABEL="$label" "${run_cmd[@]}" 2>&1 | tee "$log"
  rc=${PIPESTATUS[0]}
  set -e
  run_dir="$(sed -n 's/^\[INFO\] Run folder: //p' "$log" | tail -n1)"
  if [[ "$rc" -ne 0 ]]; then FAILURES=$((FAILURES + 1)); fi
  python3 - "$MANIFEST" "$label" "$watts" "$rc" "$run_dir" "$started" "$(date -Is)" <<'PY'
import json, sys
path, label, watts, rc, run_dir, started, ended = sys.argv[1:]
with open(path, 'a') as stream:
    stream.write(json.dumps(dict(label=label, watts=int(watts), exit_code=int(rc), run_dir=run_dir or None,
                                 started=started, ended=ended,
                                 status='ok' if rc == '0' else 'completed_with_failures')) + '\n')
PY
done

echo "[SWEEP] Done. Runs: $MANIFEST"
echo "[SWEEP] Compare with: python3 compare_runs.py --out-dir $SWEEP_DIR/report <run dirs from the manifest>"
if [[ "$FAILURES" -gt 0 ]]; then
  echo "[SWEEP][WARN] $FAILURES step(s) failed or had failing suites" >&2
  exit 1
fi
