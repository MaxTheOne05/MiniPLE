#!/usr/bin/env bash
# Default 3B-token single-GPU recipe, initialized from scratch. Pass --resume PATH to continue a checkpoint.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python_bin="${PYTHON:-$PWD/.venv/bin/python}"
out_dir="${OUT_DIR:-runs/baseline_3b}"
data_dir="${DATA_DIR:-data/ultrafineweb_3b}"
gpu_id="${GPU_ID:-0}"
stage1_tokens="${STAGE1_TOKENS:-2100000000}"
decay_tokens="${DECAY_TOKENS:-900000000}"
mix_start_tokens="${MIX_START_TOKENS:-1500000000}"
warmup_tokens="${WARMUP_TOKENS:-10000000}"
# Optimizer/schedule overrides for controlled experiments; defaults are the reference recipe.
lr="${LR:-6e-4}"
muon_lr="${MUON_LR:-8e-4}"
weight_decay="${WEIGHT_DECAY:-0.1}"
decay_shape="${DECAY_SHAPE:-linear}"
decay_floor="${DECAY_FLOOR:-0.0}"
seed="${SEED:-1337}"
# Architecture & EXP08 overrides; defaults reproduce C0 (146,496,016 params) with an identical CLI.
ple_dim="${PLE_DIM:-64}"
d_ff="${D_FF:-3072}"
d_model="${D_MODEL:-640}"
n_heads="${N_HEADS:-8}"
n_kv_heads="${N_KV_HEADS:-2}"
n_layers="${N_LAYERS:-18}"
attention_pattern="${ATTENTION_PATTERN:-}"
value_residual="${VALUE_RESIDUAL:-0}"
value_residual_per_head="${VALUE_RESIDUAL_PER_HEAD:-0}"
x0_residual="${X0_RESIDUAL:-0}"
unet_skip="${UNET_SKIP:-0}"
branch_scale="${BRANCH_SCALE:-0}"
sampled_softmax="${SAMPLED_SOFTMAX:-pr360}"
lr_decay_start_step="${LR_DECAY_START_STEP:--1}"
ema_decay="${EMA_DECAY:-0.0}"
ema_start_frac="${EMA_START_FRAC:-0.85}"
ema_update_every="${EMA_UPDATE_EVERY:-10}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-4}"
export PYTHONUNBUFFERED=1

mkdir -p "$out_dir"
exec 9>"$out_dir/job.lock"
flock -n 9 || { echo "A job already owns $out_dir" >&2; exit 1; }
resume=0
if (( $# > 0 )); then
  if (( $# == 2 )) && [[ "$1" == --resume ]]; then
    resume=1
    [[ -f "$2" ]] || { echo "Checkpoint not found: $2" >&2; exit 1; }
  elif (( $# == 1 )) && [[ "$1" == --resume=* ]]; then
    resume=1
    [[ -f "${1#--resume=}" ]] || { echo "Checkpoint not found: ${1#--resume=}" >&2; exit 1; }
  else
    echo "Usage: GPU_ID=0 OUT_DIR=runs/my_run bash scripts/train.sh [--resume CHECKPOINT]" >&2
    exit 2
  fi
fi
if (( ! resume )) && [[ -e "$out_dir/metrics.jsonl" || -e "$out_dir/latest.pt" ]]; then
  echo "Output directory already contains training. Use OUT_DIR for a fresh run or --resume PATH." >&2
  exit 1
fi
trap 'code=$?; if (( code != 0 )); then printf "failed (exit %s)\n" "$code" >"$out_dir/status"; fi' EXIT

for reference in baselines/validation/val_l2.bin baselines/validation/tokenizer.json; do
  [[ -f "$reference" ]] || { echo "Missing frozen course reference: $reference" >&2; exit 1; }
done
if [[ ! -f "$data_dir/metadata.json" ]]; then
  printf '%s\n' preparing_data >"$out_dir/status"
  prepare_args=(--out-dir "$data_dir"
    --stage1-tokens "$stage1_tokens" --decay-tokens "$decay_tokens"
    --mix-start-tokens "$mix_start_tokens" --val-tokens 5000000
    --validation-reference baselines/validation/val_l2.bin
    --tokenizer-json baselines/validation/tokenizer.json)
  "$python_bin" -u prepare_data.py "${prepare_args[@]}" \
    2>&1 | tee -a "$out_dir/prepare.log"
fi
printf '%s\n' validating_data >"$out_dir/status"
CUDA_VISIBLE_DEVICES="" "$python_bin" -u train.py --data-dir "$data_dir" --validate-data-only \
  2>&1 | tee -a "$out_dir/prepare.log"
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$gpu_id" --query-gpu=uuid --format=csv,noheader)"
printf '%s\n' waiting_for_gpu >"$out_dir/status"
while [[ -n "$(nvidia-smi -i "$gpu_id" --query-compute-apps=pid --format=csv,noheader)" ]]; do
  echo "$(date -Is) Waiting for GPU $gpu_id" >>"$out_dir/job.log"
  sleep 60
done
printf '%s\n' training >"$out_dir/status"
extra_args=()
if [[ "$ple_dim" != "64" ]]; then
  extra_args+=(--ple-dim "$ple_dim")
fi
if [[ "$d_ff" != "3072" ]]; then
  extra_args+=(--d-ff "$d_ff")
fi
if [[ "$d_model" != "640" ]]; then
  extra_args+=(--d-model "$d_model")
fi
if [[ "$n_heads" != "8" ]]; then
  extra_args+=(--n-heads "$n_heads")
fi
if [[ "$n_kv_heads" != "2" ]]; then
  extra_args+=(--n-kv-heads "$n_kv_heads")
fi
if [[ "$n_layers" != "18" ]]; then
  extra_args+=(--n-layers "$n_layers")
fi
if [[ -n "$attention_pattern" ]]; then
  extra_args+=(--attention-pattern "$attention_pattern")
fi
if [[ "$value_residual" == "1" || "$value_residual" == "true" ]]; then
  extra_args+=(--value-residual)
fi
if [[ "$value_residual_per_head" == "1" || "$value_residual_per_head" == "true" ]]; then
  extra_args+=(--value-residual-per-head)
fi
if [[ "$x0_residual" == "1" || "$x0_residual" == "true" ]]; then
  extra_args+=(--x0-residual)
fi
if [[ "$unet_skip" == "1" || "$unet_skip" == "true" ]]; then
  extra_args+=(--unet-skip)
fi
if [[ "$branch_scale" == "1" || "$branch_scale" == "true" ]]; then
  extra_args+=(--branch-scale)
fi
if [[ "$lr_decay_start_step" != "-1" ]]; then
  extra_args+=(--lr-decay-start-step "$lr_decay_start_step")
fi
if [[ "$ema_decay" != "0.0" && "$ema_decay" != "0" ]]; then
  extra_args+=(--ema-decay "$ema_decay" --ema-start-frac "$ema_start_frac" --ema-update-every "$ema_update_every")
fi
"$python_bin" -u train.py --data-dir "$data_dir" --out-dir "$out_dir" \
  --stage1-tokens "$stage1_tokens" --decay-tokens "$decay_tokens" \
  --mix-start-tokens "$mix_start_tokens" \
  --micro-batch 20 --grad-accum 4 --seq-len 2048 \
  --lr "$lr" --muon-lr "$muon_lr" --weight-decay "$weight_decay" --warmup-tokens "$warmup_tokens" \
  --decay-shape "$decay_shape" --decay-floor "$decay_floor" \
  --attn flash --loss-backend liger --dtype bf16 \
  --sampled-softmax "$sampled_softmax" --full-softmax-at-decay \
  --compile --compile-mode max-autotune-no-cudagraphs \
  --log-interval 10 --eval-interval 250 --eval-sequences 128 --save-interval 1000 --seed "$seed" \
  ${extra_args[@]+"${extra_args[@]}"} "$@" 2>&1 | tee -a "$out_dir/train.log"
printf '%s\n' complete >"$out_dir/status"
