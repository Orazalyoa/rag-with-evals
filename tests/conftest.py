import pytest

from ragevals.config import RagConfig
from ragevals.pipeline import RagPipeline


@pytest.fixture(scope="session")
def config() -> RagConfig:
    return RagConfig()


@pytest.fixture(scope="session")
def pipeline(config: RagConfig) -> RagPipeline:
    """Built once: fitting the embedder for every test would dominate the run."""
    return RagPipeline(config)
