[![Contributors][contributors-shield]][contributors-url]
[![Forks][forks-shield]][forks-url]
[![Stargazers][stars-shield]][stars-url]
[![Issues][issues-shield]][issues-url]
[![MIT License][license-shield]][license-url]

# reComputer-RK-LLM

Docker-based deployment for pre-converted large language models (LLMs) and
vision-language models (VLMs) on Seeed Studio reComputer boards with Rockchip
RK3576 and RK3588-family processors. The bundled servers expose
OpenAI-compatible APIs, with an Ollama-compatible chat endpoint for LLMs.

RKNN3-generation hardware (RK1820/RK1828 PCIe accelerators and the RK3572
NPU) is supported through the separate [`rkllm3/`](rkllm3/README.md) subtree,
which packages Rockchip's `rkllm3-server` with the RKNN3 v1.1.0 runtime.

## reComputer AI Lab

reComputer AI Lab is Seeed Studio's platform for discovering and deploying
AI models on reComputer edge devices. Browse models for your hardware and
find deployment tools for computer vision, LLMs, and VLMs.

[![Browse RK3576 models in reComputer AI Lab](https://files.seeedstudio.com/Edge_box/reComputer_Lab.webp)](https://sensecraft.seeed.cc/ai-lab/en/models?device=rk3576)

[Browse RK3576 models in reComputer AI Lab](https://sensecraft.seeed.cc/ai-lab/en/models?device=rk3576).

## Hardware

This project targets reComputer RK3576 and reComputer RK3588 boards with a
64-bit Linux image, Docker, and Docker Buildx installed. The repository
includes the ARM64 runtime libraries and Python wheel required by the image.
The containers need access to the board's NPU devices.

## Deployment guides

- [LLM deployment](docs/LLM.md)
- [VLM deployment](docs/VLM.md)
- [RKLLM3 deployment (RK182x / RK3572)](rkllm3/README.md)

## Architecture

The repository builds a reusable ARM64 environment image and separate model
images:

```text
runtime/ + app/ + scripts/  ->  environment image  ->  model image
```

The environment image contains the pinned RKLLM/RKNN runtimes and API servers.
Model images add only the selected `.rkllm` and optional `.rknn` artifacts.
Custom models can use the environment image directly by mounting their files.

## Quick start

Run a published model image. This example starts the Qwen2.5 1.5B Instruct
model for RK3576 with the `w8a8` quantization:

```bash
sudo docker run --rm -it \
  --name recomputer-rk-llm \
  --privileged \
  -p 8001:8001 \
  -v /dev:/dev \
  -e INTERACTIVE_CHAT=true \
  -e LOG_LEVEL=warning \
  ghcr.io/seeed-projects/recomputer-rk-llm/llm/qwen2.5-1.5b-instruct:rk3576-w8a8
```

The command stays attached to the terminal and enables interactive chat for
testing. If you want to run the same service in the background, use this
command instead:

```bash
sudo docker run --rm -d \
  --name recomputer-rk-llm \
  --privileged \
  -p 8001:8001 \
  -v /dev:/dev \
  ghcr.io/seeed-projects/recomputer-rk-llm/llm/qwen2.5-1.5b-instruct:rk3576-w8a8
```

Choose another model from [Available model definitions](#available-model-definitions).
New or updated images must be built and published before they can be pulled.
The image already contains the converted model and its matching runtime; use
the [LLM guide](docs/LLM.md) or [VLM guide](docs/VLM.md) for custom model
files and request examples.

Check readiness and call the OpenAI-compatible API:

```bash
curl http://localhost:8001/health
curl http://localhost:8001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"rkllm-model","messages":[{"role":"user","content":"Hello"}],"stream":false}'
```

For a custom VLM, set `MODEL_KIND=vlm` and provide both `MODEL_FILE` and
`VISION_MODEL_FILE`; see the [VLM guide](docs/VLM.md) for the complete request
format.

## Build locally

To build the shared environment image on the target board or with an ARM64
Buildx builder:

```bash
docker buildx build --platform linux/arm64 \
  -f docker/Dockerfile \
  -t recomputer-rk-llm:env --load .
```

## Available model definitions

The definitions under [`models/`](models/) are used by the **Build model
images** GitHub Actions workflow. Each row below is a separate model image;
the values show the available quantization tags for each board:

| Type | Model | RK3576 | RK3588 |
| --- | --- | --- | --- |
| LLM | [Qwen2.5 1.5B Instruct](models/llm/qwen2.5-1.5b-instruct) | `w4a16`, `w8a8` | `w8a8` |
| LLM | [Qwen2.5 3B Instruct](models/llm/qwen2.5-3b-instruct) | `w4a16`, `w8a8` | `w8a8` |
| LLM | [Qwen2 0.5B Instruct](models/llm/qwen2-0.5b-instruct) | `w4a16-g128`, `w8a8` | `w8a8` |
| LLM | [Qwen3 1.7B](models/llm/qwen3-1.7b) | `w4a16`, `w4a16-g128`, `w8a8` | `w8a8` |
| LLM | [Qwen3 4B](models/llm/qwen3-4b) | `w4a16`, `w4a16-g128`, `w8a8` | `w8a8` |
| LLM | [Qwen3 0.6B](models/llm/qwen3-0.6b) | `w4a16-g128`, `w8a8` | — |
| LLM | [DeepSeek R1 Distill Qwen 1.5B](models/llm/deepseek-r1-distill-qwen-1.5b) | `w4a16-g128`, `w8a8` | `w8a8` |
| LLM | [Gemma 4 E2B IT](models/llm/gemma-4-e2b-it) | `w4a16-g128`, `w8a8` | `w8a8` |
| LLM | [Gemma 3 4B IT](models/llm/gemma-3-4b-it) | `w4a16`, `w8a8` | `w8a8` |
| LLM | [MiniCPM3 4B](models/llm/minicpm3-4b) | `w4a16-g128`, `w8a8` | `w8a8` |
| LLM | [MiniCPM4 0.5B](models/llm/minicpm4-0.5b) | `w4a16-g128`, `w8a8` | `w8a8` |
| LLM | [Llama 3.2 1B Instruct](models/llm/llama-3.2-1b-instruct) | `w4a16-g128`, `w8a8` | `w8a8` |
| LLM | [Llama 3.2 3B Instruct](models/llm/llama-3.2-3b-instruct) | `w4a16-g128`, `w8a8` | `w8a8` |
| LLM | [Spark-X2.5 1.7B](models/llm/spark-x2.5-1.7b) | `w4a16-g128`, `w8a8` | `w8a8` |
| VLM | [Gemma 4 E2B IT](models/vlm/gemma-4-e2b-it) | `w4a16-g128`, `w8a8` | `w8a8` |
| VLM | [Qwen2.5-VL 3B Instruct](models/vlm/qwen2.5-vl-3b-instruct) | `w4a16-g128`, `w8a8` | `w8a8` |
| VLM | [Qwen3-VL 2B Instruct](models/vlm/qwen3-vl-2b-instruct) | `w4a16-g128`, `w8a8` | `w8a8` |
| VLM | [Qwen3-VL 4B Instruct](models/vlm/qwen3-vl-4b-instruct) | `w4a16-g128`, `w8a8` | `w8a8` |
| VLM | [Qwen3.5 2B](models/vlm/qwen3.5-2b) | `w4a16-g128`, `w8a8` | `w8a8` |
| VLM | [Qwen3.5 4B](models/vlm/qwen3.5-4b) | `w4a16-g128`, `w8a8` | `w8a8` |
| VLM | [Qwen3.5 0.8B](models/vlm/qwen3.5-0.8b) | `w4a16-g128`, `w8a8` | — |
| VLM | [Qwen3.5 9B](models/vlm/qwen3.5-9b) | — | `w8a8-g512` |
| VLM | [Gemma 4 E2B IT 8K preview](models/vlm/gemma-4-e2b-it-8k) | `w4a16-g128`, `w8a8` | `w8a8` |

The Gemma 4 VLM definitions under `gemma-4-e2b-it` use the existing 4K
artifacts. The RK3576 variants have reduced vision accuracy, and RK3576 W8A8
also fails exact recall. The separate 8K previews have their own evaluation
results in the model definition comments.

Published image names follow this pattern:

```text
ghcr.io/seeed-projects/recomputer-rk-llm/<type>/<model-id>:<platform>-<quantization>
```

To build a published model image, run [Build RKLLM model images](https://github.com/Seeed-Projects/reComputer-RK-LLM/actions/workflows/build-model-images.yml)
and select the desired scope, model, platform, and quantization.

## RKLLM3 models (RK182x / RK3572)

The [`rkllm3/`](rkllm3/README.md) subtree adds the RKNN3 generation: RK1820
and RK1828 PCIe accelerators (host transfer proxy) and RK3572 boards (native
`/dev/rknpu3` runtime). It is fully separate from the RKNN2 code above —
its own Dockerfiles, runtime, model definitions, scripts, and workflows —
and publishes into a dedicated image namespace:

```text
ghcr.io/seeed-projects/recomputer-rk-llm/rkllm3/llm/<model-id>:<platform>-<quantization>
```

| Type | Model | RK1820 | RK1828 | RK3572 |
| --- | --- | --- | --- | --- |
| LLM | [MiniCPM5-2B](rkllm3/models/llm/minicpm5-2b) | `w4a16` | `w4a16` | — |
| LLM | [Gemma 4 E2B IT (text)](rkllm3/models/llm/gemma-4-e2b-it) | — | — | `w4a16` |

Example (MiniCPM5-2B on RK1820; the host must run `rknn3.service`):

```bash
sudo docker run --rm -it \
  --name rkllm3 \
  --privileged \
  --network host \
  -v /dev:/dev \
  ghcr.io/seeed-projects/recomputer-rk-llm/rkllm3/llm/minicpm5-2b:rk1820-w4a16
```

See the [RKLLM3 guide](rkllm3/README.md) for host setup, custom models, and
the [RK3572 validation report](rkllm3/docs/rk3572.md). Build and publish with
the **Build RKLLM3 environment image**, **Build RKLLM3 model images**, and
**Publish RKLLM3 RK3572 model** workflows.

## Runtime

The bundled RKLLM runtime is v1.3.1, with RKNN runtime and Toolkit Lite 2
v2.5.0. The ctypes definitions in
[`app/fastapi_server_llm.py`](app/fastapi_server_llm.py) and
[`app/fastapi_server_vlm.py`](app/fastapi_server_vlm.py) match that ABI.
Runtime artifacts are kept under [`runtime/`](runtime/).

The servers include per-request cache reset and Gemma 4 image/audio support.
Model weights remain downloads performed by the model-image build workflow.
Build the environment image first, then rebuild the selected model images to
include the updated runtime.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `MODEL_PATH` | `/app/models/model.rkllm` | Full model path |
| `MODEL_FILE` | empty | Model filename under `/app/models` |
| `MODEL_KIND` | `llm` | `llm` or `vlm` |
| `VISION_MODEL_FILE` | empty | VLM `.rknn` filename |
| `AUDIO_MODEL_FILE` | empty | Optional Gemma 4 `.rknn` audio encoder filename |
| `VLM_MODEL_FAMILY` | `auto` | Model profile: `auto`, `qwen`, or `gemma4` |
| `VLM_IMAGE_SIZE` | `392` | Image size; model images supply the matching value |
| `RKLLM_EMBED_FLASH` | `0` | Embedding flash mode; model images supply the matching value |
| `TARGET_PLATFORM` | `auto` | `rk3576`, `rk3588`, or `rk3588s` |
| `RUN_FREQ_FIX` | `true` | Apply board frequency setup |
| `PORT` | `8001` | HTTP port |
| `API_MODEL_NAME` | `rkllm-model` (LLM), `rkllm-vision` (VLM) | Public API model name |
| `INTERACTIVE_CHAT` | `false` | Enable terminal chat for LLM |

## Repository layout

```text
app/                         API servers (RKNN2)
runtime/lib/                 ARM64 RKLLM/RKNN shared libraries
runtime/wheels/              ARM64 Python runtime wheels
models/<kind>/<id>/<board>/  Model metadata and download URLs
docker/Dockerfile            Reusable environment image
docker/Dockerfile.model      Thin model image
docker/entrypoint.sh         Runtime/model selection and validation
scripts/                     Board frequency setup
rkllm3/                      RKNN3 generation (RK182x / RK3572), self-contained
rkllm3/docker/               RKLLM3 environment and model Dockerfiles
rkllm3/models/               RKNN3 model metadata and download URLs
rkllm3/runtime/              RKNN3 runtime package (RK3572 libs fetched)
rkllm3/scripts/              RK3572 publish/test/upload helpers
rkllm3/docs/                 RK3572 guide and Hugging Face package docs
.github/workflows/           Environment and model image builds (rkllm3-*)
docs/LLM.md                  LLM deployment guide
docs/VLM.md                  VLM deployment guide
tools/                       API performance test clients
```

## Speed test

The performance clients measure time to first token (TTFT) and time per output
token (TPOT):

```bash
python -m venv .env && source .env/bin/activate
pip install -r requirements.txt
python tools/llm_speed_test.py --help
python tools/vlm_speed_test.py --help
```

## Safety

The examples use `--privileged` and `-v /dev:/dev` because Rockchip NPU access
varies by board image. Keep the service on a trusted network; authentication
and TLS are not included.

## References

- [airockchip/rknn-llm](https://github.com/airockchip/rknn-llm)
- [airockchip/rknn3-toolkit](https://github.com/airockchip/rknn3-toolkit)
- [Hanzo-Huang/rkllm3-docker](https://github.com/Hanzo-Huang/rkllm3-docker) — upstream RKLLM3 packaging
- [Seeed Studio reComputer](https://www.seeedstudio.com/reComputer.html)

## Community

<a href="https://github.com/Seeed-Projects/reComputer-RK-LLM/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=Seeed-Projects/reComputer-RK-LLM" alt="Contributors" />
</a>

![Star History Chart](https://api.star-history.com/svg?repos=Seeed-Projects/reComputer-RK-LLM&type=Date)

[contributors-shield]: https://img.shields.io/github/contributors/Seeed-Projects/reComputer-RK-LLM.svg?style=for-the-badge
[contributors-url]: https://github.com/Seeed-Projects/reComputer-RK-LLM/graphs/contributors
[forks-shield]: https://img.shields.io/github/forks/Seeed-Projects/reComputer-RK-LLM.svg?style=for-the-badge
[forks-url]: https://github.com/Seeed-Projects/reComputer-RK-LLM/network/members
[stars-shield]: https://img.shields.io/github/stars/Seeed-Projects/reComputer-RK-LLM.svg?style=for-the-badge
[stars-url]: https://github.com/Seeed-Projects/reComputer-RK-LLM/stargazers
[issues-shield]: https://img.shields.io/github/issues/Seeed-Projects/reComputer-RK-LLM.svg?style=for-the-badge
[issues-url]: https://github.com/Seeed-Projects/reComputer-RK-LLM/issues
[license-shield]: https://img.shields.io/github/license/Seeed-Projects/reComputer-RK-LLM.svg?style=for-the-badge
[license-url]: https://github.com/Seeed-Projects/reComputer-RK-LLM/blob/main/LICENSE
