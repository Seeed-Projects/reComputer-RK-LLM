#!/usr/bin/env bash
# A short, exclusive NPU smoke test for a published RK3572 model image.
set -euo pipefail
image=${1:?Usage: scripts/test-rk3572.sh IMAGE}
exec 9>/tmp/rk3572-llm-smoke.lock
flock -n 9 || { echo 'Another LLM smoke test is running.' >&2; exit 1; }
name="rk3572-llm-test-$$"
api_address=${BIND_ADDRESS:-127.0.0.1}
output=${OUTPUT_DIR:-"$PWD/rk3572-test-results/$(date +%Y%m%d-%H%M%S)"}
mkdir -p "$output"
restore_yolo=0
cleanup() {
    docker logs "$name" > "$output/runtime.txt" 2>&1 || true
    docker rm -f "$name" >/dev/null 2>&1 || true
    if [[ "$restore_yolo" == 1 ]]; then docker start cv-api-rk3572; fi
}
trap cleanup EXIT
if [[ "$(docker inspect -f '{{.State.Running}}' cv-api-rk3572 2>/dev/null || true)" == true ]]; then
    restore_yolo=1
    docker stop cv-api-rk3572
fi
# Refuse concurrent workloads. Do not stop arbitrary user containers.
if [[ -n "$(docker ps -q)" ]]; then
    echo 'Stop other containers before testing the NPU.' >&2
    exit 1
fi
docker run -d --name "$name" --memory=3g --memory-swap=3g \
    --device=/dev/rknpu3 --device=/dev/dma_heap \
    -v /proc/device-tree/compatible:/proc/device-tree/compatible:ro \
    -p "$api_address:18080:8080" -e CORE_MASK=0x1 -e N_PREDICT=48 \
    -e TEMPERATURE=0 "$image"
ready=0
for _ in $(seq 1 180); do
    if curl -fsS --max-time 2 "http://$api_address:18080/health" > "$output/health.json" 2>/dev/null; then
        ready=1; break
    fi
    [[ "$(docker inspect -f '{{.State.Running}}' "$name")" == true ]] || break
    sleep 1
done
[[ "$ready" == 1 ]] || { echo 'Model did not become ready.' >&2; exit 1; }
curl -fsS --max-time 120 "http://$api_address:18080/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d '{"messages":[{"role":"user","content":"Name the capital city of France and a famous landmark there. Answer in one short sentence."}],"max_tokens":48,"temperature":0}' \
    > "$output/completion.json"
docker stats --no-stream --format '{{.MemUsage}}' "$name" > "$output/memory.txt"
docker logs "$name" > "$output/runtime.txt" 2>&1
if grep -E 'rknn3_run failed|logits vector is empty|Task timeout' "$output/runtime.txt"; then exit 1; fi
python3 - "$output/completion.json" <<'PY'
import json, sys
with open(sys.argv[1]) as source:
    result = json.load(source)
answer = result['choices'][0]['message']['content']
assert 'paris' in answer.lower(), result
assert result['usage']['completion_tokens'] >= 3, result
print(answer)
print(result['usage'])
PY
cat "$output/memory.txt"
printf 'PASS. Results: %s\n' "$output"
