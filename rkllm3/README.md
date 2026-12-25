# RKLLM3 — RK182x / RK3572 support

Run pre-converted RKNN3 LLM models on RK3572 boards and RK1820/RK1828 PCIe
accelerators through Rockchip's OpenAI-compatible HTTP API. RK3572 uses the
native NPU runtime; RK182x uses the host transfer proxy.

This directory is the **RKNN3 generation** of reComputer-RK-LLM. It is fully
separate from the RKNN2 code in the repository root (`app/`, `docker/`,
`models/`, `runtime/`), which targets RK3576/RK3588 with RKLLM v1.3.1. The two
generations share no runtime, server, model definitions, or build workflows.
It is ported from [Hanzo-Huang/rkllm3-docker](https://github.com/Hanzo-Huang/rkllm3-docker).

> [!IMPORTANT]
> This subtree **runs and packages pre-converted RKNN3 models**. Model
> conversion is performed with Rockchip's RKNN3 toolchain before using this
> project.

> [!WARNING]
> RKNN3 support is new and validated on a limited set of boards and models.
> Verify everything on your own hardware before relying on it.

**RK3572:** [Native runtime, Gemma 4 validation, and Docker usage](docs/rk3572.md).

## Quick start

### Run MiniCPM5-2B on RK1820

```bash
sudo docker run --rm -it \
  --name rkllm3 \
  --privileged \
  --network host \
  -v /dev:/dev \
  ghcr.io/seeed-projects/recomputer-rk-llm/rkllm3/llm/minicpm5-2b:rk1820-w4a16
```

> [!NOTE]
> On RK1828, use the image tag `rk1828-w4a16`. Models compiled for RK1820 and
> RK1828 are not interchangeable.

The host must have the RKNN3 v1.1.0 package installed and `rknn3.service`
running. See [Host setup](#host-setup) for the one-time preparation.

### Run Gemma 4 E2B IT on RK3572

```bash
sudo docker run --rm -d --name rkllm3-gemma4 \
  --memory=3g --memory-swap=3g \
  --device=/dev/rknpu3 --device=/dev/dma_heap \
  -v /proc/device-tree/compatible:/proc/device-tree/compatible:ro \
  -p 18080:8080 \
  ghcr.io/seeed-projects/recomputer-rk-llm/rkllm3/llm/gemma-4-e2b-it:rk3572-w4a16
```

Run only one NPU workload at a time on RK3572. See
[RK3572 usage and validation](docs/rk3572.md).

## What's included

- ARM64 environment images containing `rkllm3-server` and the RKNN3 v1.1.0
  userspace runtime (proxy transport for RK182x, native transport for RK3572)
- Model-specific images for RK1820, RK1828, and RK3572
- OpenAI-compatible chat completions and streaming responses
- Model-free runtime images for host-mounted custom models
- SHA-256 verification for every downloaded model artifact
- GitHub Actions workflows for environment and model images

The RK182x runtime is extracted from Rockchip's Debian package committed under
`runtime/`. RK3572 uses checksum-verified native libraries fetched from a
pinned Rockchip SDK revision by `docker/fetch-rk3572-runtime.sh`; the fetched
libraries are not committed.

## Bundled versions

- RKNN3 runtime: `v1.1.0`
- RKLLM3 server: `v1.1.0p1`
- Runtime package: `rknn3-rk182x-m2_1.1.0_arm64.deb`

The toolkit version used to convert each model is stored in its model
definition and published as `io.rknn3.toolkit.version` on the image.

## Host setup

### RK1820 / RK1828 (PCIe accelerator)

Requirements:

- A Linux ARM64 host connected to an RK1820 or RK1828 PCIe accelerator
- Docker Engine with permission to access `/dev`
- The RKNN3 v1.1.0 Debian package installed on the host
- `rknn3.service` running on the host
- Enough RAM for the selected model

Install the package and start Rockchip's transfer proxy:

```bash
sudo dpkg -i rkllm3/runtime/rknn3-rk182x-m2_1.1.0_arm64.deb
sudo apt-get -f install
sudo systemctl enable --now rknn3.service
```

Verify the host runtime:

```bash
systemctl is-active rknn3.service
ls /dev/pcie-rkep-*
```

The container uses `--network host` because `rkllm3-server` connects to the
host's abstract Unix socket, `@transfer_proxy3`. The `/dev` mount provides the
DMA devices used by the client runtime.

### RK3572 (native NPU)

The board's kernel must expose `/dev/rknpu3` and the DMA heaps. Pass them to
Docker with `--device=/dev/rknpu3 --device=/dev/dma_heap` and mount
`/proc/device-tree/compatible` read-only. No host proxy service is needed.

## Model images

Images live in a dedicated `rkllm3` namespace so they never collide with the
RKNN2 images:

```text
ghcr.io/seeed-projects/recomputer-rk-llm/rkllm3/llm/<model-id>:<platform>-<quantization>
```

| LLM model | RK1820 W4A16 | RK1828 W4A16 | RK3572 W4A16 | Model repository |
| --- | :---: | :---: | :---: | --- |
| MiniCPM5-2B | ✅ | ✅ | — | [HanzoHuang/MiniCPM5-2B-RKNN3](https://huggingface.co/HanzoHuang/MiniCPM5-2B-RKNN3) |
| Gemma 4 E2B IT (text) | — | — | ✅ | [HanzoHuang/Gemma-4-E2B-it-RKNN3](https://huggingface.co/HanzoHuang/Gemma-4-E2B-it-RKNN3) |

The RK1820 and RK1828 `.rknn` files are device-specific. The W4A16 weight,
tokenizer, and embedding files are shared by both images and stored once in
the Hugging Face repository.

Environment image tags (package `…/recomputer-rk-llm/rkllm3`):

| Transport | Latest | Version | Commit |
| --- | --- | --- | --- |
| RK182x proxy | `env-latest` | `env-1.1.0` | `env-<sha>` |
| RK3572 native | `env-rk3572-latest` | `env-rk3572-1.1.0` | `env-rk3572-<sha>` |

Model licenses and usage restrictions are determined by their original
authors. Review them before deployment or redistribution.

## Use your own model

Mount the converted artifacts into the model-free RK182x image:

```bash
sudo docker run --rm -it \
  --name rkllm3 \
  --privileged \
  --network host \
  -v /dev:/dev \
  -v /absolute/path/to/models:/app/models:ro \
  -e MODEL_FILE=my-model.rknn \
  -e WEIGHT_FILE=my-model.weight \
  -e VOCAB_FILE=my-model.tokenizer.gguf \
  -e EMBED_FILE=my-model.embed.bin \
  -e MODEL_ALIAS=my-model \
  ghcr.io/seeed-projects/recomputer-rk-llm/rkllm3:env-latest
```

For RK3572, use the native environment (`…/rkllm3:env-rk3572-latest`) with the
device mounts shown in the quick start instead of `--network host`.

`WEIGHT_FILE` and `EMBED_FILE` are optional. For tie-word, multimodal,
encrypted, multi-card, or other configurations, append the corresponding
official `rkllm3-server` arguments after `serve`:

```bash
sudo docker run --rm -it \
  --privileged \
  --network host \
  -v /dev:/dev \
  -v /absolute/path/to/models:/app/models:ro \
  -e MODEL_FILE=tie-word-model.rknn \
  -e VOCAB_FILE=model.tokenizer.gguf \
  ghcr.io/seeed-projects/recomputer-rk-llm/rkllm3:env-latest \
  serve --tie-word-embedding 1
```

Set `PARAMS_FILE` to load an `rkllm3-server` JSON configuration from
`/app/models`.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `RKNN3_TRANSPORT` | `proxy` (`native` in the RK3572 image) | Transport check performed by the entrypoint. |
| `MODEL_DIR` | `/app/models` | Directory containing model artifacts inside the container. |
| `MODEL_FILE` | empty | LLM `.rknn` filename or absolute path. |
| `WEIGHT_FILE` | empty | External `.weight` filename or absolute path. |
| `VOCAB_FILE` | empty | Tokenizer `.gguf` filename or absolute path. |
| `EMBED_FILE` | empty | Embedding `.bin` filename or absolute path. |
| `ROPE_FILE` | empty | External RoPE tensor file (Gemma packages). |
| `EMBED_PLE_FILE` | empty | Per-layer input embeddings file (Gemma 4). |
| `EMBED_MMAP` | `0` | Set `1` to memory-map embeddings. |
| `MODEL_ALIAS` | empty | Public model name returned by the API. |
| `PARAMS_FILE` | empty | JSON configuration for one or more models. |
| `PORT` | `8080` | HTTP server port. |
| `CTX_SIZE` | server default | Prompt context size. |
| `N_PREDICT` | server default | Default number of generated tokens. |
| `CORE_MASK` | automatic | NPU core mask. |
| `DEVICE_ID` | automatic | RK182x device ID. |
| `LOG_LEVEL` | server default | RKLLM3 server log level. |

Sampling variables `TEMPERATURE`, `TOP_K`, `TOP_P`, `REPEAT_PENALTY`,
`PRESENCE_PENALTY`, and `FREQUENCY_PENALTY` are also passed to `rkllm3-server`
when set. `REASONING` and `REASONING_FORMAT` control reasoning output.

Additional server arguments can be appended after `serve`. See Rockchip's
[`rkllm3-server` documentation](https://github.com/airockchip/rknn3-toolkit/tree/main/rknn3-runtime/rkllm3-server)
for all supported options.

## Build locally

Build the RK182x environment image on an ARM64 machine (or with an ARM64
Buildx builder). The build context is this directory:

```bash
docker buildx build --platform linux/arm64 \
  -f rkllm3/docker/Dockerfile \
  -t rkllm3:env-latest --load rkllm3
```

Build the RK3572 native environment image (fetches the pinned runtime first):

```bash
bash rkllm3/docker/fetch-rk3572-runtime.sh
docker buildx build --platform linux/arm64 \
  -f rkllm3/docker/Dockerfile.rk3572 \
  -t rkllm3:env-rk3572-latest --load rkllm3
```

## Add a model image

Create a definition using this path:

```text
rkllm3/models/llm/<model-id>/<platform>/<quantization>.env
```

Each definition records URLs, filenames, and SHA-256 checksums for the
`.rknn`, `.weight`, tokenizer, and embedding artifacts. See
[models/README.md](models/README.md) for the complete format.

- RK1820/RK1828: run **Actions → Build RKLLM3 model images** and select the
  scope, model, platform, and quantization.
- RK3572: definitions must be board-validated (`VALIDATION_STATUS=passed`)
  with artifacts pinned to an immutable Hugging Face revision
  (`ARTIFACT_SOURCE=huggingface`). The **Publish RKLLM3 RK3572 model**
  workflow publishes them automatically after the native environment image
  builds on `main`, or on manual dispatch.

## Workflows

| Workflow | Purpose |
| --- | --- |
| `rkllm3-build-env-image.yml` | RK182x proxy environment image. |
| `rkllm3-build-model-images.yml` | RK1820/RK1828 model images (skips RK3572). |
| `rkllm3-build-rk3572-env-image.yml` | RK3572 native environment image. |
| `rkllm3-publish-rk3572-model.yml` | Publish board-validated RK3572 models from pinned Hugging Face artifacts. |
| `rkllm3-upload-rk3572-huggingface.yml` | Upload new converted artifacts from the self-hosted publisher runner to Hugging Face (`HF_TOKEN`). |

## Limitations

- RK182x hosts must run the version-matched RKNN3 transfer proxy.
- RK182x containers require host networking to reach `@transfer_proxy3`.
- RK1820 and RK1828 require their corresponding converted `.rknn` files.
- MiniCPM5-2B is configured for RK182x. Gemma 4 E2B IT text inference is
  configured for RK3572. Qwen board tests currently fail with NPU timeouts;
  see the [RK3572 validation report](docs/rk3572.md).
- This subtree packages Rockchip's basic server and does not add a separate
  Python API layer (unlike the RKNN2 servers in `app/`).

## References

- [Hanzo-Huang/rkllm3-docker](https://github.com/Hanzo-Huang/rkllm3-docker) — upstream project
- [airockchip/rknn3-toolkit](https://github.com/airockchip/rknn3-toolkit)
- [airockchip/rknn3-model-zoo](https://github.com/airockchip/rknn3-model-zoo)
