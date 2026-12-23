#!/bin/bash
# Evaluate one SFT or GRPO checkpoint on one GPU.
#   bash scripts/sft/eval_single.sh --epoch 6 --gpu 0 --repeat 20
#   bash scripts/sft/eval_single.sh --ckpt checkpoints/grpo/final --tag grpo_final
set -euo pipefail

usage() {
    echo "Usage: bash scripts/sft/eval_single.sh (--epoch N | --ckpt DIR) [--gpu ID] [--repeat N]"
    echo "       [--tag NAME] [--flops-mode estimate|profile|off] [--multimodality]"
}

fail() {
    echo "Error: $*" >&2
    usage >&2
    exit 2
}

PROJECT_DIR=$(cd "$(dirname "$0")/../.." && pwd)
cd "${PROJECT_DIR}"
CKPT=""
GPU=""
REPEAT=1
TAG=""
FLOPS_MODE="estimate"
EXTRA_ARGS=()

while (( $# )); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --multimodality) EXTRA_ARGS+=(--multimodality); shift; continue ;;
        --epoch|--ckpt|--gpu|--repeat|--tag|--flops-mode)
            [[ -n "${2:-}" && "$2" != --* ]] || fail "Missing value for $1" ;;
        *) fail "Unknown argument: $1" ;;
    esac

    case "$1" in
        --epoch|--ckpt)
            [[ -z "$CKPT" ]] || fail "Specify exactly one checkpoint"
            if [[ "$1" == --epoch ]]; then
                [[ "$2" =~ ^[0-9]+$ ]] || fail "Invalid epoch: $2"
                CKPT="${PROJECT_DIR}/checkpoints/sft/runs/checkpoint-epoch$2"
            else
                CKPT="$2"
            fi ;;
        --gpu)
            [[ -z "$GPU" && "$2" =~ ^[0-9]+$ ]] || fail "Specify one numeric GPU ID"
            GPU="$2" ;;
        --repeat)
            [[ "$2" =~ ^[1-9][0-9]*$ ]] || fail "Repeat must be a positive integer"
            REPEAT="$2" ;;
        --tag) TAG="$2" ;;
        --flops-mode) FLOPS_MODE="$2" ;;
    esac
    shift 2
done

[[ -n "$CKPT" ]] || fail "Specify --epoch or --ckpt"
[[ -d "$CKPT" ]] || fail "Checkpoint directory not found: $CKPT"
GPU=${GPU:-0}
TAG=${TAG:-$(basename "$CKPT")}
[[ "$TAG" != */* ]] || fail "Tag must be a file name"

mkdir -p eval_results logs
OUT="eval_results/${TAG}.json"
LOG="logs/eval_${TAG}.log"
echo "Evaluating $CKPT on GPU $GPU (repeat=$REPEAT)"
CUDA_VISIBLE_DEVICES="$GPU" TOKENIZERS_PARALLELISM=false \
    "${PYTHON:-python}" eval_t2m.py options/sft/t2m_coconut.yaml \
    --checkpoint "$CKPT" --device cuda:0 --repeat "$REPEAT" \
    --flops-mode "$FLOPS_MODE" --output "$OUT" "${EXTRA_ARGS[@]}" \
    2>&1 | tee "$LOG"
echo "Results saved to $OUT"
