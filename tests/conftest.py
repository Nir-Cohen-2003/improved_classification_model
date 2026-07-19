"""
pytest configuration: add project root to sys.path so that ``import src``
works without requiring ``PYTHONPATH=.``.

This is needed because pytest 9+ does not guarantee that the current working
directory is in ``sys.path`` during test collection.
"""

import sys
from pathlib import Path

import pytest

# Add the project root (parent of tests/) to sys.path so src/ is importable.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def pytest_addoption(parser):
    """Add mutually exclusive E2E training-mode switches."""
    group = parser.getgroup("e2e")
    group.addoption(
        "--finetune",
        action="store_true",
        help="Run the E2E lifecycle with the finetune config triplet (default).",
    )
    group.addoption(
        "--pretrain",
        action="store_true",
        help="Run the E2E lifecycle with the pretrain config triplet.",
    )


def pytest_configure(config):
    """Register custom markers and validate E2E mode switches."""
    config.addinivalue_line("markers", "ddp: marks DDP multi-GPU tests (requires >=2 GPUs).")
    config.addinivalue_line("markers", "e2e: marks end-to-end tests using real temporary pipeline artifacts.")
    config.addinivalue_line("markers", "fast: marks tests suitable for the fast validation tier.")
    if config.getoption("--finetune") and config.getoption("--pretrain"):
        raise pytest.UsageError("--finetune and --pretrain are mutually exclusive; choose one E2E mode")


@pytest.fixture
def e2e_mode(request):
    """Return the selected E2E mode, retaining finetune as the default."""
    return "pretrain" if request.config.getoption("--pretrain") else "finetune"
