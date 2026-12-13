from importlib import import_module

import pytest


@pytest.mark.parametrize(
    "module",
    [
        "pairs_trading",
        "pairs_trading.data",
        "pairs_trading.environment",
        "pairs_trading.agents",
        "pairs_trading.evaluation",
        "pairs_trading.pipeline",
        "pairs_trading.utils",
    ],
)
def test_import_package(module):
    assert import_module(module).__name__ == module
