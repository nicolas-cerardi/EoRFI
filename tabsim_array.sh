#!/bin/bash
#SBATCH --job-name=tabsim_array
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --mem=0
#SBATCH --partition=normal
#SBATCH --output=logs/tabsim_array-%A_%a.out
#SBATCH --error=logs/tabsim_array-%A_%a.out
# No --time here: set it at submission. --account on the command line overrides the one above.
#
# Usage (from the project root):
#   sbatch --array=0-LAST[%MAX_PARALLEL] --account=<account> --time=HH:MM:SS tabsim_array.sh TASKFILE K
#
# TASKFILE: task file from scripts/make_configs.py (one chunk config per line).
# K:        chunks per array task. Array task i runs lines i*K+1 .. i*K+K,
#           so LAST = ceil(n_lines / K) - 1. Keep K identical across resubmissions.
#
# The K chunks are dealt round-robin to the node's 4 GPUs, one process per GPU.
# run_tabsim.py writes <config>.done next to its config as its last step (content: the
# zarr path); it means "simulated, and imaged if imaging_params.within_sim". Chunks whose
# marker is newer than their config are skipped, so resubmitting only redoes the rest.
# Per-chunk logs: logs/<task_file_name>/<config_name>.log

if [[ $# -ne 2 ]]; then
  echo "Usage: sbatch --array=0-LAST --time=HH:MM:SS $0 TASKFILE K"; exit 1
fi
tasks="$1"; per_task="$2"
n_gpus=4

eval "$(micromamba shell hook --shell bash)"
micromamba activate tabsim-finufft

log_dir="logs/$(basename "$tasks" .txt)"
mkdir -p "$log_dir"

start=$(( SLURM_ARRAY_TASK_ID * per_task ))
mapfile -t cfgs < <(sed -n "$((start + 1)),$((start + per_task))p" "$tasks")
if [[ ${#cfgs[@]} -eq 0 ]]; then
  echo "No lines $((start + 1))-$((start + per_task)) in $tasks"; exit 1
fi

stamp() { date +'%Y-%m-%d %H:%M:%S'; }

echo "[$(stamp)] Array task ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} on $(hostname):" \
     "lines $((start + 1))-$((start + ${#cfgs[@]})) of $tasks"

# Run every n_gpus-th config of this task on one GPU; return 1 if any chunk failed.
run_on_gpu() {
  local gpu=$1 failed=0 i cfg name done_flag rc
  export CUDA_VISIBLE_DEVICES=$gpu

  for (( i = gpu; i < ${#cfgs[@]}; i += n_gpus )); do
    cfg=${cfgs[$i]}
    [[ -n $cfg ]] || continue
    name=$(basename "$cfg" .yaml)
    done_flag="${cfg%.yaml}.done"

    if [[ ! -f $cfg ]]; then
      echo "[$(stamp)] GPU $gpu FAILED   $name (config not found: $cfg)"
      failed=1; continue
    fi
    if [[ -f $done_flag && $done_flag -nt $cfg ]]; then
      echo "[$(stamp)] GPU $gpu skipped  $name (already done)"
      continue
    fi

    echo "[$(stamp)] GPU $gpu started  $name"
    echo "===== $(stamp) job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} GPU $gpu $(hostname) =====" >> "$log_dir/$name.log"
    # -u: unbuffered output, so the log shows how far a killed or hung run got.
    python -u scripts/run_tabsim.py "$cfg" >> "$log_dir/$name.log" 2>&1
    rc=$?

    if (( rc == 0 )); then
      touch "$done_flag"
      echo "[$(stamp)] GPU $gpu finished $name"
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

echo "[$(stamp)] Array task done, $([[ $status -eq 0 ]] && echo 'all chunks OK' || echo 'some chunks FAILED')"
exit $status
