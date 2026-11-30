#!/usr/bin/env bash
set -Eeuo pipefail

job=$(realpath "$1")
repo="$job/repo"
bin=${DIGG_VLLM_BIN:-/root/anaconda3/envs/vllm/bin}
model=${DIGG_MODEL_PATH:-/mnt/lc_share/llm/qwen/Qwen3.5-4B}
workers=${DIGG_PAIR_WORKERS:-12}
ports=(18551 18552 18553 18554)
read -r -a gpus <<< "${DIGG_GPU_IDS:-0 1 2 3}"
if (( ${#gpus[@]} != ${#ports[@]} )); then
  echo 'Specify exactly four GPU indexes.' >&2
  exit 2
fi
cd "$job"
exec 9>run.lock
flock -n 9 || { echo 'The experiment is already running.' >&2; exit 2; }

mkdir -p logs
pids=()
cleanup() {
  code=$?
  printf '%s\n' "$code" > "$job/exit-code.tmp"
  mv "$job/exit-code.tmp" "$job/exit-code"
  for pid in "${pids[@]}"; do kill -- "-$pid" 2>/dev/null || true; done
  wait || true
  printf 'Exit status %s\n' "$code"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
rm -f "$job/exit-code"

for gpu in "${gpus[@]}"; do
  used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
  if (( used > 1024 )); then
    echo "GPU $gpu is already in use ($used MiB)." >&2
    exit 2
  fi
done
for i in "${!ports[@]}"; do
  gpu="${gpus[i]}"
  port="${ports[i]}"
  setsid env CUDA_VISIBLE_DEVICES="$gpu" "$bin/vllm" serve "$model" \
    --host 127.0.0.1 --port "$port" --served-model-name qwen35-4b \
    --dtype bfloat16 --enforce-eager --max-model-len 3072 \
    --gpu-memory-utilization 0.65 --max-num-seqs 128 --disable-log-requests \
    >"logs/vllm-$port.log" 2>&1 9>&- &
  pids+=("$!")
done

for attempt in $(seq 1 150); do
  ready=0
  for i in "${!ports[@]}"; do
    if ! kill -0 "${pids[i]}"; then
      tail -n 30 "logs/vllm-${ports[i]}.log" >&2
      exit 1
    fi
    if curl -fs --max-time 2 "http://127.0.0.1:${ports[i]}/v1/models" | grep -q qwen35-4b; then
      ready=$((ready + 1))
    fi
  done
  if (( ready == ${#ports[@]} )); then break; fi
  sleep 2
done
if (( ready != ${#ports[@]} )); then echo 'Timed out waiting for vLLM.' >&2; exit 1; fi
echo 'Four Qwen3.5-4B replicas are ready.'
"$bin/python" -u "$repo/experiments/OASIS/digg_comparison/run.py" \
  "$job/inputs" "$job/results" --ports "${ports[@]}" --workers "$workers" \
  --model-path "$model" --topology "${DIGG_TOPOLOGY:-digg2009}"
