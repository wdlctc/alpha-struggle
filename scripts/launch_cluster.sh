#!/usr/bin/env bash
set -euo pipefail

# Multi-GPU CUDA cluster launcher for AlphaStruggle via torchrun DDP.
# Usage:
#   bash scripts/launch_cluster.sh                           # 8 GPUs with configs/cluster_8gpu.yaml
#   NPROC_PER_NODE=1 CONFIG=configs/single_gpu_4090.yaml bash scripts/launch_cluster.sh
#   RUN_DIR=runs/exp1 NPROC_PER_NODE=4 bash scripts/launch_cluster.sh

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NPROC_PER_NODE="${NPROC_PER_NODE:-$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ' || echo 1)}"
CONFIG="${CONFIG:-${ROOT_DIR}/configs/cluster_8gpu.yaml}"
RUN_DIR="${RUN_DIR:-${ROOT_DIR}/runs/cluster_$(date +%Y%m%d_%H%M%S)}"
PYTHON_BIN="${PYTHON_BIN:-${ROOT_DIR}/.venv/bin/python}"
if [[ ! -x "${PYTHON_BIN}" ]]; then
    PYTHON_BIN="$(command -v python3)"
fi

# Partition CPU cores cleanly across DDP ranks so DeepStruggle's libgomp thread pool never oversubscribes
TOTAL_CPUS="$(nproc 2>/dev/null || sysctl -n hw.ncpu)"
THREADS_PER_RANK=$(( TOTAL_CPUS / (NPROC_PER_NODE > 0 ? NPROC_PER_NODE : 1) ))
if (( THREADS_PER_RANK < 2 )); then THREADS_PER_RANK=2; fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${THREADS_PER_RANK}}"
export MKL_NUM_THREADS=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export PYTHONUNBUFFERED=1

echo "[launch_cluster] GPUs=${NPROC_PER_NODE} | OMP_NUM_THREADS=${OMP_NUM_THREADS} | CONFIG=${CONFIG} | RUN_DIR=${RUN_DIR}"

if (( NPROC_PER_NODE <= 1 )); then
    exec "${PYTHON_BIN}" "${ROOT_DIR}/scripts/train.py" \
        --config "${CONFIG}" \
        --run-dir "${RUN_DIR}" \
        "$@"
else
    exec "${PYTHON_BIN}" -m torch.distributed.run \
        --standalone \
        --nnodes=1 \
        --nproc_per_node="${NPROC_PER_NODE}" \
        "${ROOT_DIR}/scripts/train.py" \
        --config "${CONFIG}" \
        --run-dir "${RUN_DIR}" \
        "$@"
fi
