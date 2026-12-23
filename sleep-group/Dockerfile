# The image of a sleep group: vLLM, llama-swap and the patched vllm-wrapper.
# Build: docker build -t sleep-group:v1 sleep-group
ARG VLLM_VERSION=v0.35.0

FROM golang:1.27 AS build
ARG LLAMA_SWAP_VERSION=v286
RUN git clone --depth 1 --branch ${LLAMA_SWAP_VERSION} https://github.com/mostlygeek/llama-swap.git /src
WORKDIR /src
COPY vllm-wrapper.patch /
RUN git apply /vllm-wrapper.patch && go test ./cmd/vllm-wrapper \
    && CGO_ENABLED=0 go build -o /out/vllm-wrapper ./cmd/vllm-wrapper
RUN release=llama-swap_${LLAMA_SWAP_VERSION#v} \
    && url=https://github.com/mostlygeek/llama-swap/releases/download/${LLAMA_SWAP_VERSION} \
    && archive=${release}_linux_$(go env GOARCH).tar.gz \
    && curl -fsSLO ${url}/${archive} && curl -fsSLO ${url}/${release}_checksums.txt \
    && sha256sum --check --ignore-missing ${release}_checksums.txt \
    && tar -xzf ${archive} -C /out llama-swap

FROM vllm/vllm-openai:${VLLM_VERSION}
COPY --from=build /out/llama-swap /out/vllm-wrapper /usr/local/bin/
COPY start.py /
ENTRYPOINT ["python3", "/start.py"]
