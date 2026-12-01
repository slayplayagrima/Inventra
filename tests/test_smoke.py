"""Smoke tests confirming the package is installed and importable."""

from importlib.metadata import version

import inventra


def test_version_matches_installed_metadata() -> None:
    """The exposed version must match the installed distribution metadata and not be empty."""
    expected = version("inventra")
    assert inventra.__version__ == expected
    assert inventra.__version__ != ""
