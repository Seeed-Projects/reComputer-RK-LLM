---
license: apache-2.0
base_model: google/gemma-4-E2B-it
pipeline_tag: text-generation
tags:
  - rknn3
  - rk3572
  - w4a16
---
# Gemma 4 E2B IT — RKNN3, RK3572

Board-validated W4A16 text-tower conversion for the Rockchip RK3572 NPU.
Requires **RKNN3 1.1.x**. Image and audio encoders are not included.

The converted files are in `RK3572/w4a16/`, with a `SHA256SUMS` manifest.
Keep the graph, weight, tokenizer, token embeddings, external RoPE, and
per-layer embeddings together. This package was tested on a 4 GiB RK3572
using Toolkit/API 1.1.0, RKLLM3 Server 1.1.0p1 and rknpu3 driver 1.1.3.

Original checkpoint: `google/gemma-4-E2B-it`, revision
`4adf15748de9e1a0097b6274cee9c15836c41c37`.
Model Zoo: `airockchip/rknn3-model-zoo`, revision
`174e44c77230735b1458946debb62b3982c1ee58`.
Compiled context: 1,024 tokens. Quantization: W4A16.

A short isolated Docker API smoke test produced a complete 25-token answer
at approximately 8.7 decode tokens/s and 1.46 GiB container RAM usage.
This is not a quality or long-duration stability benchmark. Output can
include a leading `<|im_end|>` marker.

Docker images:
`ghcr.io/seeed-projects/recomputer-rk-llm/rkllm3/llm/gemma-4-e2b-it:rk3572-w4a16`
(reComputer-RK-LLM) and
`ghcr.io/hanzo-huang/rkllm3-docker/llm/gemma-4-e2b-it:rk3572-w4a16` (upstream).
Run only one NPU workload at a time.

[Docker instructions and validation evidence](https://github.com/Seeed-Projects/reComputer-RK-LLM/blob/main/rkllm3/docs/rk3572.md)
([upstream](https://github.com/Hanzo-Huang/rkllm3-docker/blob/main/docs/rk3572.md)).
The source model declares Apache-2.0. The canonical license and a conversion
notice are included.
