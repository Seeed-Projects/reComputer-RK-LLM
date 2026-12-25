# syntax=docker/dockerfile:1.7
FROM ubuntu:22.04

ARG TARGETARCH
ARG VERSION=dev
ARG RKNN3_RUNTIME_VERSION=1.1.0

LABEL org.opencontainers.image.title="RKLLM3 runtime" \
      org.opencontainers.image.description="ARM64 RKNN3 OpenAI-compatible LLM runtime for RK182x" \
      org.opencontainers.image.version="${VERSION}" \
      io.rknn3.runtime.version="${RKNN3_RUNTIME_VERSION}"

ENV DEBIAN_FRONTEND=noninteractive \
    MODEL_DIR=/app/models \
    MODEL_FILE= \
    WEIGHT_FILE= \
    VOCAB_FILE= \
    EMBED_FILE= \
    MODEL_ALIAS= \
    PARAMS_FILE= \
    PORT=8080 \
    RKNN3_RUNTIME_VERSION=${RKNN3_RUNTIME_VERSION}

RUN test "${TARGETARCH}" = "arm64" \
    && apt-get update \
    && apt-get install -y --no-install-recommends bash ca-certificates curl libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

COPY runtime/rknn3-rk182x-m2_1.1.0_arm64.deb /tmp/rknn3.deb
RUN dpkg-deb -x /tmp/rknn3.deb / \
    && rm -rf /tmp/rknn3.deb /usr/src/pcie-rkep-* /usr/share/pcie-rkep-dkms \
    && ldconfig \
    && mkdir -p /app/models

COPY docker/entrypoint.sh /app/docker-entrypoint.sh
RUN chmod 0755 /app/docker-entrypoint.sh

WORKDIR /app
EXPOSE 8080
HEALTHCHECK --interval=10s --timeout=5s --start-period=180s --retries=18 \
    CMD curl -fsS "http://127.0.0.1:${PORT}/health" || exit 1

ENTRYPOINT ["/app/docker-entrypoint.sh"]
CMD ["serve"]
