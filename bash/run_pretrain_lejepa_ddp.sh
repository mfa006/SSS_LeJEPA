#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

# Load environment variables.
if [[ -f "$repo_root/.env" ]]; then
  set -a
  source "$repo_root/.env"
  set +a
fi

if [[ -z "${WANDB_API_KEY:-}" && -n "${wandb_api_key:-}" ]]; then
  export WANDB_API_KEY="$wandb_api_key"
fi

# -------------------------------------------------------------------
# Configuration
# -------------------------------------------------------------------

mode="distributed"
config="configs/pretrain_lejepa.yaml"

GPU_0="${GPU_0:-MIG-8d06d90a-5bb0-59fe-a0a9-7d6dd62f0d4c}"
GPU_1="${GPU_1:-MIG-36120834-9b57-5c92-b709-903d31938244}"

single_gpu="${SINGLE_GPU_UUID:-$GPU_0}"

config_set=false
mode_set=false
gpu_set=false

usage() {
  cat <<'EOF'
Usage: bash scripts/run_pretrain_lejepa_ddp.sh [OPTIONS] [CONFIG]

Options:
  --distributed       Run distributed training on both configured GPUs (default)
  --single-gpu        Run on one GPU (defaults to GPU_0)
  --gpu UUID          Run on one selected GPU/MIG UUID
  --config PATH       Pretraining YAML (default: configs/pretrain_lejepa.yaml)
  -h, --help          Show this help

Environment:
  GPU_0               First GPU/MIG UUID
  GPU_1               Second GPU/MIG UUID
  SINGLE_GPU_UUID     Default GPU for --single-gpu

Examples:
  bash scripts/run_pretrain_lejepa_ddp.sh
  bash scripts/run_pretrain_lejepa_ddp.sh --distributed
  bash scripts/run_pretrain_lejepa_ddp.sh --single-gpu
  bash scripts/run_pretrain_lejepa_ddp.sh --gpu MIG-...
  bash scripts/run_pretrain_lejepa_ddp.sh --config configs/custom.yaml
EOF
}

# -------------------------------------------------------------------
# Parse arguments
# -------------------------------------------------------------------

while (($#)); do
  case "$1" in
    --distributed)
      if [[ "$mode_set" == true ]]; then
        printf 'Choose only one execution mode\n' >&2
        exit 2
      fi
      mode="distributed"
      mode_set=true
      ;;

    --single-gpu)
      if [[ "$mode_set" == true ]]; then
        printf 'Choose only one execution mode\n' >&2
        exit 2
      fi
      mode="single-gpu"
      mode_set=true
      ;;

    --gpu)
      if [[ "$gpu_set" == true || $# -lt 2 || "$mode_set" == true ]]; then
        printf 'Use --gpu UUID once, without another execution mode\n' >&2
        exit 2
      fi
      mode="single-gpu"
      mode_set=true
      gpu_set=true
      single_gpu="$2"
      shift
      ;;

    --config)
      if [[ $# -lt 2 ]]; then
        printf 'Missing path after --config\n' >&2
        exit 2
      fi
      config="$2"
      config_set=true
      shift
      ;;

    -h|--help)
      usage
      exit 0
      ;;

    -*)
      printf 'Unknown option: %s\n' "$1" >&2
      usage >&2
      exit 2
      ;;

    *)
      if [[ "$config_set" == true ]]; then
        printf 'Only one config path may be provided\n' >&2
        exit 2
      fi
      config="$1"
      config_set=true
      ;;
  esac
  shift
done

# -------------------------------------------------------------------
# Validate configuration
# -------------------------------------------------------------------

if [[ ! -f "$config" ]]; then
  printf 'Config file not found: %s\n' "$config" >&2
  exit 2
fi

# -------------------------------------------------------------------
# Single-GPU training
# -------------------------------------------------------------------

if [[ "$mode" == "single-gpu" ]]; then

  if [[ -z "$single_gpu" ]]; then
    printf 'A GPU/MIG UUID must be selected\n' >&2
    exit 2
  fi

  echo "Starting LeJEPA single-GPU training"
  echo "GPU: $single_gpu"
  echo "Config: $config"

  export CUDA_VISIBLE_DEVICES="$single_gpu"

  exec torchrun \
    --nnodes=1 \
    --nproc_per_node=1 \
    --standalone \
    --max_restarts=0 \
    --module scripts.pretrain_lejepa \
    --config "$config" \
    --world-size 1
fi

# -------------------------------------------------------------------
# Distributed training (default)
# -------------------------------------------------------------------

if [[ -z "$GPU_0" || -z "$GPU_1" ]]; then
  printf 'Both GPU_0 and GPU_1 must be configured\n' >&2
  exit 2
fi

if [[ "$GPU_0" == "$GPU_1" ]]; then
  printf 'GPU_0 and GPU_1 must refer to different devices\n' >&2
  exit 2
fi

echo "Starting LeJEPA distributed training"
echo "GPU 0: $GPU_0"
echo "GPU 1: $GPU_1"
echo "Config: $config"

master_addr="${MASTER_ADDR:-127.0.0.1}"
master_port="${MASTER_PORT:-29501}"
torchrun_args=(
  --nnodes=2
  --nproc_per_node=1
  --rdzv_backend=static
  --master_addr="$master_addr"
  --master_port="$master_port"
  --max_restarts=0
)

CUDA_VISIBLE_DEVICES="$GPU_0" \
  torchrun "${torchrun_args[@]}" --node_rank=0 \
  --module scripts.pretrain_lejepa --config "$config" --world-size 2 &
rank0_pid=$!

CUDA_VISIBLE_DEVICES="$GPU_1" \
  torchrun "${torchrun_args[@]}" --node_rank=1 \
  --module scripts.pretrain_lejepa --config "$config" --world-size 2 &
rank1_pid=$!

if wait -n -p completed_pid "$rank0_pid" "$rank1_pid"; then
  first_status=0
else
  first_status=$?
fi

if [[ "$first_status" -ne 0 ]]; then
  if [[ "$completed_pid" == "$rank0_pid" ]]; then
    remaining_pid="$rank1_pid"
  else
    remaining_pid="$rank0_pid"
  fi
  kill "$remaining_pid" 2>/dev/null || true
  wait "$remaining_pid" || true
  printf 'LeJEPA DDP worker failed with status %s\n' "$first_status" >&2
  exit 1
fi

if [[ "$completed_pid" == "$rank0_pid" ]]; then
  remaining_rank=1
  remaining_pid="$rank1_pid"
else
  remaining_rank=0
  remaining_pid="$rank0_pid"
fi

if wait "$remaining_pid"; then
  exit 0
else
  remaining_status=$?
  printf 'LeJEPA DDP rank %s failed with status %s\n' \
    "$remaining_rank" "$remaining_status" >&2
  exit "$remaining_status"
fi