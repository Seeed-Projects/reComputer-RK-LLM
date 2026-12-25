#!/usr/bin/env bash
set -euo pipefail
: "${GHCR_TOKEN:?}" "${GHCR_USER:?}" "${GITHUB_REPOSITORY:?}" "${GITHUB_SHA:?}" "${RUNNER_TEMP:?}"
model_id=${MODEL_ID:-gemma-4-e2b-it}
quantization=${QUANTIZATION:-w4a16}
[[ "$model_id" =~ ^[a-z0-9][a-z0-9._-]*$ ]]
[[ "$quantization" =~ ^[a-z0-9][a-z0-9._-]*$ ]]
# shellcheck source=/dev/null
source "models/llm/$model_id/rk3572/$quantization.env"
[[ "${ARTIFACT_SOURCE:-}" == huggingface ]]
[[ "${HF_REPO_ID:-}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$ ]]
[[ "${HF_REVISION:-}" =~ ^[a-f0-9]{40}$ ]]
[[ "${VALIDATION_STATUS:-}" == passed ]] || { echo 'Model has not passed board validation.' >&2; exit 1; }
[[ "$RKNN3_TOOLKIT_VERSION" == 1.1.* ]]
registry="ghcr.io/${GITHUB_REPOSITORY,,}/rkllm3"
base="$registry:${BASE_TAG:-env-rk3572-1.1.0}"
image="$registry/llm/$model_id:rk3572-$quantization"
work=$(mktemp -d "$RUNNER_TEMP/rk3572-publish.XXXXXX")
cleanup() { rm -rf "$work"; }
trap cleanup EXIT
ARTIFACT_DIR="$work/artifacts"
mkdir -p "$ARTIFACT_DIR"
export DOCKER_CONFIG="$work/auth"
mkdir -p "$DOCKER_CONFIG"
curl -fsSL --retry 3 https://github.com/google/go-containerregistry/releases/download/v0.22.1/go-containerregistry_Linux_x86_64.tar.gz -o "$work/crane.tar.gz"
printf '%s  %s\n' 0ab7a1d6932a213aed964ce97666c3077fe691c8606413674a8b3e0b9ec4cda0 "$work/crane.tar.gz" | sha256sum -c
tar -xzf "$work/crane.tar.gz" -C "$work" crane
crane="$work/crane"
printf '%s' "$GHCR_TOKEN" | "$crane" auth login ghcr.io --username "$GHCR_USER" --password-stdin
"$crane" config "$base" --platform linux/arm64 > "$work/base-config.json"
python3 - "$work/base-config.json" <<'CHECK_BASE'
import json, sys
with open(sys.argv[1]) as source:
    config = json.load(source)
env = dict(item.split('=', 1) for item in config['config'].get('Env', []))
assert config['architecture'] == 'arm64' and config['os'] == 'linux'
assert env.get('RKNN3_TRANSPORT') == 'native', 'RK3572 requires the native environment'
assert env.get('RKNN3_RUNTIME_VERSION', '').startswith('1.1.'), 'This workflow requires RKNN3 1.1.x'
CHECK_BASE
files=()
args=()
for name in MODEL WEIGHT VOCAB EMBED ROPE EMBED_PLE; do
    file_var="${name}_FILE" sha_var="${name}_SHA256" url_var="${name}_URL"
    file=${!file_var:-} sha=${!sha_var:-} url=${!url_var:-}
    if [[ -z "$file" && ( "$name" == ROPE || "$name" == EMBED_PLE ) ]]; then
        [[ -z "$sha" && -z "$url" ]]
        args+=(--env "$file_var=")
        continue
    fi
    [[ "$file" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]
    [[ "$sha" =~ ^[a-f0-9]{64}$ ]]
    expected_url="https://huggingface.co/$HF_REPO_ID/resolve/$HF_REVISION/RK3572/$quantization/$file"
    [[ "$url" == "$expected_url" ]] || { echo "Artifact URL must pin the declared Hugging Face revision." >&2; exit 1; }
    curl -fsSL --retry 5 --retry-all-errors --connect-timeout 20 --output "$ARTIFACT_DIR/$file" "$url"
    printf '%s  %s\n' "$sha" "$ARTIFACT_DIR/$file" | sha256sum -c
    files+=("$file")
    args+=(--env "$file_var=$file")
done
# Normalize the model layer exactly as before; unchanged model files reuse the
# same registry blob even when publication runs on a fresh GitHub-hosted runner.
layer="$work/model-layer.tar.gz"
# shellcheck disable=SC2016  # the sed transform is literal, no expansion wanted
tar -C "$ARTIFACT_DIR" --sort=name --mtime=@0 --owner=0 --group=0 --mode='u=rw,go=r' \
    --transform='s,^,app/models/,' -I "gzip -1" -cf "$layer" "${files[@]}"
"$crane" mutate "$base" --platform linux/arm64 --append "$layer" \
    "${args[@]}" --env "MODEL_ALIAS=$MODEL_ALIAS" --env "EMBED_MMAP=${EMBED_MMAP:-1}" \
    --env "CTX_SIZE=${CTX_SIZE:-1024}" --env N_PREDICT=48 --env TEMPERATURE=0 --env REASONING=off \
    --env CORE_MASK=0x1 --env TARGET_PLATFORM=rk3572 --env "QUANTIZATION=$quantization" \
    --env "RKNN3_TOOLKIT_VERSION=$RKNN3_TOOLKIT_VERSION" \
    --label "org.opencontainers.image.source=https://github.com/$GITHUB_REPOSITORY" \
    --label "org.opencontainers.image.revision=$GITHUB_SHA" \
    --label io.rknn3.target.platform=rk3572 --label "io.rknn3.quantization=$quantization" \
    --label "io.rknn3.toolkit.version=$RKNN3_TOOLKIT_VERSION" \
    --label "io.rknn3.huggingface.repo=$HF_REPO_ID" --label "io.rknn3.huggingface.revision=$HF_REVISION" \
    --tag "$image-$GITHUB_SHA"
"$crane" tag "$image-$GITHUB_SHA" "rk3572-$quantization"
"$crane" digest "$image-$GITHUB_SHA" | tee "$RUNNER_TEMP/rk3572-model.digest"
if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
    printf 'Published `%s`\n\nDigest: `%s`\n\nArtifacts: https://huggingface.co/%s/tree/%s/RK3572/%s\n' "$image" "$(cat "$RUNNER_TEMP/rk3572-model.digest")" "$HF_REPO_ID" "$HF_REVISION" "$quantization" >> "$GITHUB_STEP_SUMMARY"
fi
