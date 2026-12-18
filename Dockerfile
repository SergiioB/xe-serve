# syntax=docker/dockerfile:1.7
# Official xe-serve container for Intel Arc Battlemage (Xe2 / BMG G21 & G31) GPUs.
# Multi-stage build: compiles native C++20 binary + prepares Xe2 AOT & SPIR-V kernels,
# then ships a minimal Level Zero runtime image (no Python, no PyTorch, no compiler).

FROM ubuntu:26.04 AS base

ARG DEBIAN_FRONTEND=noninteractive

# Keep downloaded packages in the BuildKit cache instead of clearing them on install.
RUN rm -f /etc/apt/apt.conf.d/docker-clean \
    && echo 'Binary::apt::APT::Keep-Downloaded-Packages "true";' > /etc/apt/apt.conf.d/keep-cache

FROM base AS builder
RUN --mount=type=cache,id=xe-serve-resolute-apt,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,id=xe-serve-resolute-lists,target=/var/lib/apt/lists,sharing=locked \
    apt-get --error-on=any -o Acquire::Retries=3 update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        ccache \
        cmake \
        libze-dev \
        lld \
        ninja-build

ENV CCACHE_DIR=/ccache \
    CCACHE_MAXSIZE=4G \
    CCACHE_SLOPPINESS=pch_defines,time_macros,include_file_mtime,include_file_ctime

WORKDIR /src
RUN --mount=type=cache,target=/ccache \
    --mount=type=bind,source=CMakeLists.txt,target=/src/CMakeLists.txt \
    --mount=type=bind,source=src,target=/src/src \
    --mount=type=bind,source=third_party,target=/src/third_party \
    cmake -S . -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    && cmake --build /build --target xe-serve --parallel "$(nproc)" \
    && ccache -s
COPY --link LICENSE NOTICE ./

FROM base AS kernels
RUN --mount=type=cache,id=xe-serve-resolute-apt,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,id=xe-serve-resolute-lists,target=/var/lib/apt/lists,sharing=locked \
    apt-get --error-on=any -o Acquire::Retries=3 update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        intel-ocloc \
        libigc2 \
        libigdfcl2 \
        python3

ARG XE_SERVE_VERSION=""
ARG KERNEL_PACK_VERSION=""
ARG KERNELS_SHA256=""
ARG BUILD_KERNELS="auto"
# Comma-separated ocloc targets. Add acm_g10 (DG2/Xe1, the A770 family) for the fork.
ARG KERNEL_DEVS="bmg_g21,bmg_g31"
ARG KERNEL_GATE_FREE_DEVS=""
ARG ALLOW_MISSING_KERNELS=""

WORKDIR /src
COPY kernels/*.cl kernels/*.h kernels/build_all.sh ./kernels/

RUN set -eux; \
    used_pack=0; \
    pack_ver="${KERNEL_PACK_VERSION:-${XE_SERVE_VERSION}}"; \
    if [ "${BUILD_KERNELS}" = "auto" ] && [ -n "${pack_ver}" ] && [ -n "${KERNELS_SHA256}" ]; then \
        url="https://github.com/SergiioB/xe-serve/releases/download/${pack_ver}/xe-serve-kernels-${pack_ver}.tar.gz"; \
        if curl -fsSL "${url}" -o /tmp/kernels.tar.gz; then \
            echo "${KERNELS_SHA256}  /tmp/kernels.tar.gz" | sha256sum -c -; \
            tar -xzf /tmp/kernels.tar.gz -C kernels; \
            rm -f /tmp/kernels.tar.gz; \
            used_pack=1; \
        fi; \
    fi; \
    if [ "${used_pack}" -eq 0 ]; then \
        KERNEL_DEVS="${KERNEL_DEVS}" KERNEL_GATE_FREE_DEVS="${KERNEL_GATE_FREE_DEVS}" \
        ALLOW_MISSING_KERNELS="${ALLOW_MISSING_KERNELS}" bash kernels/build_all.sh; \
    fi; \
    count="$(ls -1 kernels/*.bin kernels/*.spv 2>/dev/null | wc -l)"; \
    test "${count}" -ge 105

FROM base AS runtime
RUN --mount=type=cache,id=xe-serve-resolute-apt,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,id=xe-serve-resolute-lists,target=/var/lib/apt/lists,sharing=locked \
    apt-get --error-on=any -o Acquire::Retries=3 update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        libigc2 \
        libze-intel-gpu1 \
        libze1

WORKDIR /opt/xe-serve
COPY --link --from=builder /build/xe-serve /opt/xe-serve/build/xe-serve
COPY --link --from=kernels /src/kernels/*.bin /src/kernels/*.spv /opt/xe-serve/kernels/
COPY --from=builder /src/LICENSE /src/NOTICE /opt/xe-serve/
RUN ln -sf /opt/xe-serve/build/xe-serve /usr/local/bin/xe-serve

ARG XE_SERVE_VERSION="dev"

LABEL org.opencontainers.image.title="xe-serve" \
      org.opencontainers.image.description="Native C++20 + Intel oneAPI Level Zero inference server for Intel Arc Xe2 GPUs" \
      org.opencontainers.image.url="https://github.com/SergiioB/xe-serve" \
      org.opencontainers.image.source="https://github.com/SergiioB/xe-serve" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.version="${XE_SERVE_VERSION}"

EXPOSE 8000
ENTRYPOINT ["/usr/local/bin/xe-serve"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
