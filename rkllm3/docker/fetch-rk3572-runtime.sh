#!/usr/bin/env bash
set -euo pipefail

source_revision=af2989a19d1c62468b7194b60c23f6bbea67cead
source_url="https://raw.githubusercontent.com/airockchip/rknn3-toolkit/$source_revision/rknn3-runtime"
directory="$(cd "$(dirname "$0")/.." && pwd)/runtime/rk3572"
mkdir -p "$directory"

for artifact in rkllm3-server/bin/linux-aarch64/rkllm3-server \
    rkllm3-server/lib/linux-aarch64/librkllm3-server.so \
    rknn3-api/Linux/aarch64/{librknn3_api.so,librknn3_api_native.so}; do
    name=${artifact##*/}
    curl --fail --silent --show-error --location --retry 4 --retry-all-errors \
        --connect-timeout 15 --max-time 180 "$source_url/$artifact" -o "$directory/$name.tmp"
    mv "$directory/$name.tmp" "$directory/$name"
done
(
    cd "$directory"
    sha256sum -c <<'SUMS'
fb81d320407db09ce4c1b353dabb66e0fcd1833661fc2afaf99b07f07b466912  rkllm3-server
e84d7176b3785bd957860ed7c43442d7e96c1b6282baed7b8a437a8c5cda18fc  librkllm3-server.so
c6d84cf2104658f11d4d0540250c930e13887cce76d2ccf5d6ffed2ef7efed72  librknn3_api.so
0193c4276eec301c438470c23eaf7692b944fc7a20d2e0a9754a06a010e958d0  librknn3_api_native.so
SUMS
)
