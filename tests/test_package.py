"""Check the installed package independently of data and external services."""

import subprocess
import sys
import tomllib
from importlib import metadata
from pathlib import Path


def test_package_imports_outside_checkout(tmp_path: Path) -> None:
    """Installation must support imports without the repository on sys.path."""
    subprocess.run(
        [sys.executable, "-I", "-c", "import credit_card_fraud"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )


def test_installed_metadata_matches_project() -> None:
    """The build backend must preserve the declared package configuration."""
    project_file = Path(__file__).resolve().parents[1] / "pyproject.toml"
    project = tomllib.loads(project_file.read_text(encoding="utf-8"))["project"]
    installed = metadata.metadata(project["name"])

    assert installed["Name"] == project["name"]
    assert installed["Version"] == project["version"]
    assert installed["Requires-Python"] == project["requires-python"]
    assert set(installed.get_all("Provides-Extra", [])) == set(
        project["optional-dependencies"]
    )
