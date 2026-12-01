import importlib.util
from pathlib import Path
import pytest


@pytest.fixture
def load_authenticated_service(monkeypatch):
    """Build an isolated app after setting its startup authentication token."""
    def load(relative):
        monkeypatch.setenv("APP_ENV", "development")
        monkeypatch.setenv("INTERNAL_API_TOKEN", "test-internal")
        monkeypatch.setenv("RATE_LIMIT_REQUESTS", "0")
        path = Path(__file__).parents[1] / relative
        spec = importlib.util.spec_from_file_location("authenticated_test_" + path.parent.name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    return load
