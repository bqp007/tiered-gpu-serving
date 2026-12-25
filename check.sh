#!/bin/sh
# Everything that must pass before a commit. The simulation's scenarios are apart: see simulation/README.md.
set -e
cd "$(dirname "$0")"
ruff format --check .
ruff check .
test -z "$(gofmt -l gpu-proxy)" || { gofmt -d gpu-proxy; exit 1; }
go -C gpu-proxy vet ./...
go -C gpu-proxy test -race ./...
python3 -m pytest
