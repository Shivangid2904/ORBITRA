"""Smoke test verifying the development environment is functional."""


def test_environment_imports():
    import sys

    assert sys.version_info >= (3, 10)
