#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")"
bin=/root/anaconda3/envs/vllm/bin
model=/mnt/lc_share/llm/qwen/Qwen3.5-4B
pids=()
cleanup() {
  for pid in "${pids[@]}"; do kill -- "-$pid" 2>/dev/null || true; done
  wait || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
for i in 0 1 2 3; do
  port=$((18541+i))
  setsid env CUDA_VISIBLE_DEVICES="$i" "$bin/vllm" serve "$model" \
    --host 127.0.0.1 --port "$port" --served-model-name qwen35-4b \
    --dtype bfloat16 --enforce-eager --max-model-len 3072 \
    --gpu-memory-utilization 0.65 --max-num-seqs 128 --disable-log-requests \
    >"gpu-$i.log" 2>&1 &
  pids+=("$!")
done
for attempt in $(seq 1 120); do
  healthy=0
  for i in 0 1 2 3; do
    kill -0 "${pids[i]}" || { tail -30 "gpu-$i.log"; exit 1; }
    if curl -fsS --max-time 2 "http://127.0.0.1:$((18541+i))/v1/models" | grep -q qwen35-4b; then
      healthy=$((healthy+1))
    fi
  done
  if (( healthy == 4 )); then break; fi
  sleep 3
done
if (( healthy != 4 )); then exit 1; fi
echo 'All four vLLM replicas are ready.'
while [[ ! -e fit-ready ]]; do sleep 3; done
"$bin/python" -u experiments/OASIS/fit_twitter15_exposure.py --workers 12