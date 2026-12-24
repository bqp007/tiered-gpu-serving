# The image of a sleep group: vLLM, llama-swap and the member program.
# Build: docker build -t sleep-group:v1 sleep-group
ARG VLLM_IMAGE=vllm/vllm-openai:v0.35.0

FROM golang:1.27-alpine AS build
ARG LLAMA_SWAP_VERSION=v286
WORKDIR /out
COPY member.go /src/
RUN CGO_ENABLED=0 go build -trimpath -o member /src/member.go
RUN release=llama-swap_${LLAMA_SWAP_VERSION#v} \
    && url=https://github.com/mostlygeek/llama-swap/releases/download/${LLAMA_SWAP_VERSION} \
    && archive=${release}_linux_$(go env GOARCH).tar.gz \
    && wget -q ${url}/${archive} ${url}/${release}_checksums.txt \
    && grep ${archive} ${release}_checksums.txt | sha256sum -c \
    && tar -xzf ${archive} llama-swap

FROM ${VLLM_IMAGE}
COPY --from=build /out/llama-swap /out/member /usr/local/bin/
COPY start.py /
ENTRYPOINT ["python3", "/start.py"]
