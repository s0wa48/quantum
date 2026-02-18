import asyncio, sqlite3, tempfile, os
import pytest
from unittest import mock
from qbittensor.validator.reward import ScoringManager


# NOTE: The session-scoped `event_loop` fixture override was removed in
# pytest-asyncio 0.24+ (compatible with pytest 9). Per the new API, async
# test scope is controlled via `asyncio_mode` in pytest.ini / pyproject.toml
# or the `@pytest.mark.asyncio(loop_scope="session")` marker instead.
# The custom override below is intentionally removed to avoid the
# DeprecationWarning/error raised by pytest 9 + pytest-asyncio 0.24+.
#
# If session-scoped async fixtures are required, add to pytest.ini:
#   [pytest]
#   asyncio_mode = auto


@pytest.fixture
def gpu_patch():
    """Pretend there are 2 GPUs so code paths relying on _GPU_COUNT run."""
    with mock.patch("torch.cuda.device_count", return_value=2):
        yield


@pytest.fixture
def tmp_db_path(tmp_path):
    """Creates a temp SQLite file and passes its str path."""
    db_file = tmp_path / "validator_data.db"
    yield str(db_file)               # production code wants a str path
    sqlite3.connect(db_file).close() # cleanliness


@pytest.fixture
def scoring_mgr(tmp_db_path):
    return ScoringManager(database_path=tmp_db_path)
