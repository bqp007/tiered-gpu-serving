#!/bin/sh
# Everything that must pass before a commit. The lab's scenarios are apart: see lab/README.md.
set -e
cd "$(dirname "$0")"
ruff format --check .
ruff check .
test -z "$(gofmt -l machines/gpu)" || { gofmt -d machines/gpu; exit 1; }
go -C machines/gpu vet ./...
go -C machines/gpu test -race ./...
python3 -m pytest
