"""The copy-list file of a sleep-group member. The scaler's files are written by machine-helper/tgs-machine."""

from __future__ import annotations

import yaml

INFERENCE_PATHS = "PathPrefix(`/v1/`)"  # never llama-swap's /api and /upstream, nor vLLM's sleep calls


def route_file(deployment: str, domain: str, url: str, bearer_key: str) -> str:
    """Traefik replaces the client's key with the deployment's own llama-swap key."""
    http = {
        "routers": {
            deployment: {
                "rule": f"Host(`{deployment}.{domain}`) && {INFERENCE_PATHS}",
                "service": deployment,
                "middlewares": [f"{deployment}-key"],
            }
        },
        "middlewares": {
            f"{deployment}-key": {"headers": {"customRequestHeaders": {"Authorization": f"Bearer {bearer_key}"}}}
        },
        "services": {
            deployment: {
                "loadBalancer": {
                    "strategy": "p2c",
                    "servers": [{"url": url}],
                    "healthCheck": {"path": "/health", "interval": "5s", "timeout": "3s"},
                }
            }
        },
    }
    return yaml.safe_dump({"http": http}, sort_keys=False)
