from pathlib import Path

import pytest

from tiered_gpu_serving.settings import load_company, load_deployments

EXAMPLES = Path(__file__).parent.parent / "config"


@pytest.fixture
def company():
    return load_company(EXAMPLES / "company.example.yaml")


@pytest.fixture
def deployments(company):
    return load_deployments(EXAMPLES / "deployments.example.yaml", company)
