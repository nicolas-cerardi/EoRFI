#!/bin/bash
#SBATCH --job-name=satcat_array
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --mem=0
#SBATCH --partition=normal
#SBATCH --output=logs/satcat_array-%A_%a.out
#SBATCH --error=logs/satcat_array-%A_%a.out
# No --time here: set it at submission. --account on the command line overrides the one above.
#
# Usage (from the project root):
#   sbatch --array=0-LAST[%MAX_PARALLEL] --account=<account> --time=HH:MM:SS satcat_array.sh TASKFILE K
#
# TASKFILE: <run>_templates.txt from scripts/make_configs.py (one OB template per line).
# K:        templates per array task. Array task i runs lines i*K+1 .. i*K+K,
#           so LAST = ceil(n_lines / K) - 1.
#
# The K templates are dealt round-robin to the node's 4 GPUs, one make_satcat.py process
# per GPU. A template whose catalogue sat_catalogues/[<master>/]<res_dir>_<satcat seed>.csv already
# exists is skipped, so resubmitting only redoes the missing ones.
# Per-OB logs: logs/<task_file_name>/<template_name>.log

if [[ $# -ne 2 ]]; then
  echo "Usage: sbatch --array=0-LAST --time=HH:MM:SS $0 TASKFILE K"; exit 1
fi
tasks="$1"; per_task="$2"
n_gpus=4

eval "$(micromamba shell hook --shell bash)"
micromamba activate tabsim-finufft

log_dir="logs/$(basename "$tasks" .txt)"
mkdir -p "$log_dir" sat_catalogues

start=$(( SLURM_ARRAY_TASK_ID * per_task ))
mapfile -t cfgs < <(sed -n "$((start + 1)),$((start + per_task))p" "$tasks")
if [[ ${#cfgs[@]} -eq 0 ]]; then
  echo "No lines $((start + 1))-$((start + per_task)) in $tasks"; exit 1
fi

stamp() { date +'%Y-%m-%d %H:%M:%S'; }

echo "[$(stamp)] Array task ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} on $(hostname):" \
     "lines $((start + 1))-$((start + ${#cfgs[@]})) of $tasks"

# Catalogue path written by make_satcat.py for one template.
catalogue_of() {
  python -c 'import sys, yaml; from pathlib import Path; sys.path.insert(0, "scripts"); from make_configs import satcat_path; print(satcat_path(yaml.safe_load(open(sys.argv[1])), Path(sys.argv[1]).parent))' "$1"
}

# Run every n_gpus-th template of this task on one GPU; return 1 if any failed.
run_on_gpu() {
  local gpu=$1 failed=0 i cfg name catalogue rc
  export CUDA_VISIBLE_DEVICES=$gpu

  for (( i = gpu; i < ${#cfgs[@]}; i += n_gpus )); do
    cfg=${cfgs[$i]}
    [[ -n $cfg ]] || continue
    name=$(basename "$cfg" .yaml)

    if [[ ! -f $cfg ]]; then
      echo "[$(stamp)] GPU $gpu FAILED   $name (config not found: $cfg)"
      failed=1; continue
    fi
    catalogue=$(catalogue_of "$cfg")
    if [[ -f $catalogue ]]; then
      echo "[$(stamp)] GPU $gpu skipped  $name ($catalogue exists)"
      continue
    fi

    echo "[$(stamp)] GPU $gpu started  $name"
    echo "===== $(stamp) job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} GPU $gpu $(hostname) =====" >> "$log_dir/$name.log"
    python scripts/make_satcat.py "$cfg" >> "$log_dir/$name.log" 2>&1
    rc=$?

    if (( rc == 0 )); then
      echo "[$(stamp)] GPU $gpu finished $name -> $catalogue"
    else
      echo "[$(stamp)] GPU $gpu FAILED   $name (exit code $rc, see $log_dir/$name.log)"
      failed=1
    fi
  done

  return $failed
}

pids=()
for (( gpu = 0; gpu < n_gpus; gpu++ )); do
  run_on_gpu "$gpu" &
  pids+=($!)
done

status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done

echo "[$(stamp)] Array task done, $([[ $status -eq 0 ]] && echo 'all catalogues OK' || echo 'some catalogues FAILED')"
exit $status
