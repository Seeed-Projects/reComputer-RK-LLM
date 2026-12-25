# RKLLM3 model definitions

Model metadata follows the same layout as the RKNN2 definitions in the
repository root, but lives in this separate RKNN3 tree:

```text
rkllm3/models/<model-kind>/<model-id>/<platform>/<quantization>.env
```

Platforms: `rk1820`, `rk1828` (host transfer proxy), and `rk3572` (native
NPU runtime).

An RKNN3 LLM definition records the four artifacts required by `rkllm3-server`:

```dotenv
MODEL_URL=https://example.com/RK1820/model.rknn
MODEL_FILE=model.rknn
MODEL_SHA256=lowercase-sha256

WEIGHT_URL=https://example.com/model.weight
WEIGHT_FILE=model.weight
WEIGHT_SHA256=lowercase-sha256

VOCAB_URL=https://example.com/model.tokenizer.gguf
VOCAB_FILE=model.tokenizer.gguf
VOCAB_SHA256=lowercase-sha256

EMBED_URL=https://example.com/model.embed.bin
EMBED_FILE=model.embed.bin
EMBED_SHA256=lowercase-sha256

RKNN3_TOOLKIT_VERSION=1.1.0
MODEL_ALIAS=model-name
```

The **Build RKLLM3 model images** workflow downloads every artifact into
`rkllm3/models/.build/`, verifies its SHA-256 checksum, and copies it into a
model-specific image based on the model-free RK182x runtime.

The MiniCPM5-2B definitions intentionally reference the same weight,
tokenizer, and embedding URLs for RK1820 and RK1828. Only the `.rknn` graph
is target-specific.

Published model images use a dedicated namespace:

```text
ghcr.io/<owner>/<repo>/rkllm3/<model-kind>/<model-id>:<platform>-<quantization>
```

## RK3572 native packages

RK3572 definitions use `ARTIFACT_SOURCE=huggingface`, immutable `HF_REVISION`,
and explicit `*_URL`, `*_FILE`, and `*_SHA256` fields. Optional artifacts use
the `ROPE_*` and `EMBED_PLE_*` fields (external RoPE tensor and per-layer
input embeddings). The **Publish RKLLM3 RK3572 model** workflow downloads
them on a GitHub-hosted runner and builds an image from the native RKNN3
1.1.x environment, preserving shared runtime layers.
`VALIDATION_STATUS=passed` is required. No build-server paths are part of the
published model definition. The separate **Upload RKLLM3 RK3572 model to
Hugging Face** workflow uploads new converted files from the self-hosted
publisher runner using the `HF_TOKEN` Actions secret; its summary reports the
revision to pin in the definition. The general RK182x workflow skips RK3572
definitions. See [RK3572 usage and validation](../docs/rk3572.md).
