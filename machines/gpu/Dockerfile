# The image of every copy that `tgs` starts, and of every sleep group: vLLM behind tgs-gpu.
# Build: docker build -t tgs-gpu:v1 machines/gpu
ARG VLLM_IMAGE=vllm/vllm-openai:v0.35.0

FROM golang:1.27-alpine AS build
COPY go.mod *.go /src/
RUN cd /src && CGO_ENABLED=0 go build -trimpath -o /tgs-gpu .

FROM ${VLLM_IMAGE}
ENV VLLM_SERVER_DEV_MODE=1
COPY --from=build /tgs-gpu /usr/local/bin/
ENTRYPOINT ["tgs-gpu"]
