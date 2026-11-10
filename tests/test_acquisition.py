"""Exercise acquisition using synthetic bytes and an entirely local API stub."""

import json
import subprocess
import sys
import types
import zipfile
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

import download_data as acquisition


class FakeAPI:
    def __init__(self):
        self.contents = {name: b"id,value\n1,2\n" for name in acquisition.FILES}
        self.calls = []
        self.creation_date = datetime(2026, 1, 1)
        self.archive = False
        self.bad_archive = False
        self.bad_size = False
        self.fail = False
        self.missing = False

    def competition_list_files(self, competition, page_token=None, page_size=200):
        assert competition == acquisition.COMPETITION
        names = acquisition.FILES[:-1] if self.missing else acquisition.FILES
        return SimpleNamespace(
            files=[
                SimpleNamespace(
                    name=name,
                    total_bytes=len(self.contents[name]),
                    creation_date=self.creation_date,
                )
                for name in names
            ],
            next_page_token=None,
        )

    def competition_download_file(self, competition, name, path, quiet=True):
        self.calls.append(name)
        if self.fail:
            raise ConnectionError("synthetic-sensitive-value")
        contents = b"truncated" if self.bad_size else self.contents[name]
        if self.archive or self.bad_archive:
            with zipfile.ZipFile(Path(path) / f"{name}.zip", "w") as archive:
                archive.writestr(
                    "../outside.csv" if self.bad_archive else name, contents
                )
        else:
            (Path(path) / name).write_bytes(contents)


@pytest.fixture
def api(monkeypatch):
    fake = FakeAPI()
    monkeypatch.setattr(acquisition, "authenticate", lambda: fake)
    return fake


@pytest.mark.parametrize("archive", [False, True])
def test_acquisition_and_verified_repeat(tmp_path, api, archive):
    api.archive = archive
    manifest = acquisition.acquire_data(tmp_path)
    assert api.calls == list(acquisition.FILES)
    original_manifest = (tmp_path / "manifest.json").read_bytes()
    for name in acquisition.FILES:
        assert (tmp_path / name).read_bytes() == api.contents[name]
        assert manifest["files"][name]["sha256"] == acquisition.sha256(tmp_path / name)
    assert acquisition.acquire_data(tmp_path) == manifest
    assert len(api.calls) == 3
    assert (tmp_path / "manifest.json").read_bytes() == original_manifest


def test_corrupt_file_is_preserved_and_not_redownloaded(tmp_path, api):
    acquisition.acquire_data(tmp_path)
    (tmp_path / "train.csv").write_bytes(b"corrupt")
    with pytest.raises(acquisition.AcquisitionError, match="unverified or changed"):
        acquisition.acquire_data(tmp_path)
    assert (tmp_path / "train.csv").read_bytes() == b"corrupt"
    assert len(api.calls) == 3


def test_existing_unverified_file_is_not_overwritten(tmp_path, api):
    (tmp_path / "train.csv").write_bytes(b"keep this original")
    with pytest.raises(acquisition.AcquisitionError, match="unverified or changed"):
        acquisition.acquire_data(tmp_path)
    assert (tmp_path / "train.csv").read_bytes() == b"keep this original"
    assert not api.calls


def test_changed_remote_version_is_not_silently_reused(tmp_path, api):
    acquisition.acquire_data(tmp_path)
    api.creation_date = datetime(2026, 1, 2)
    with pytest.raises(acquisition.AcquisitionError, match="unverified or changed"):
        acquisition.acquire_data(tmp_path)
    assert len(api.calls) == 3


@pytest.mark.parametrize("failure", ["bad_size", "bad_archive", "fail"])
def test_failed_download_does_not_publish_partial_files(tmp_path, api, failure):
    setattr(api, failure, True)
    with pytest.raises(acquisition.AcquisitionError) as error:
        acquisition.acquire_data(tmp_path)
    assert "synthetic-sensitive-value" not in str(error.value)
    assert not (tmp_path / "train.csv").exists()
    assert not list(tmp_path.glob(".download-*"))
    assert not (tmp_path.parent / "outside.csv").exists()


def test_approval_budget_checked_before_download(tmp_path, api):
    with pytest.raises(acquisition.AcquisitionError, match="approved size"):
        acquisition.acquire_data(tmp_path, max_total_bytes=1)
    assert not api.calls


def test_missing_remote_file_rejected(tmp_path, api):
    api.missing = True
    with pytest.raises(acquisition.AcquisitionError, match="missing a required file"):
        acquisition.acquire_data(tmp_path)
    assert not api.calls


@pytest.mark.parametrize(
    "manifest",
    [
        {"competition": "wrong", "files": {}},
        {"competition": acquisition.COMPETITION, "files": {"train.csv": None}},
    ],
)
def test_invalid_manifest_preserved(tmp_path, api, manifest):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(acquisition.AcquisitionError, match="manifest is invalid"):
        acquisition.acquire_data(tmp_path)
    assert json.loads(path.read_text()) == manifest
    assert not api.calls


def test_pagination_is_exhausted(api, monkeypatch):
    original = api.competition_list_files
    complete = original(acquisition.COMPETITION).files
    calls = []

    def page(competition, page_token=None, page_size=200):
        calls.append(page_token)
        return SimpleNamespace(
            files=complete[:1] if page_token is None else complete[1:],
            next_page_token="next" if page_token is None else None,
        )

    monkeypatch.setattr(api, "competition_list_files", page)
    assert set(acquisition.file_metadata(api)) == set(acquisition.FILES)
    assert calls == [None, "next"]


def test_authentication_error_output_is_sanitized(monkeypatch, capsys):
    class BrokenAPI:
        def authenticate(self):
            print("synthetic-sensitive-value")
            raise ValueError("synthetic-sensitive-value")

    for name in ["kaggle", "kaggle.api", "kaggle.api.kaggle_api_extended"]:
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules["kaggle.api.kaggle_api_extended"].KaggleApi = BrokenAPI
    with pytest.raises(acquisition.AcquisitionError) as error:
        acquisition.authenticate()
    assert "synthetic-sensitive-value" not in str(error.value)
    assert "synthetic-sensitive-value" not in capsys.readouterr().out


def test_command_rejects_directory_outside_ignored_data(tmp_path):
    with pytest.raises(
        acquisition.AcquisitionError, match="inside this project's data"
    ):
        acquisition.require_ignored_directory(tmp_path)


def test_competition_data_is_ignored_and_untracked():
    root = Path(__file__).resolve().parents[1]
    for name in [*acquisition.FILES, "manifest.json", "new-format.bin"]:
        result = subprocess.run(
            ["git", "check-ignore", "-v", "--", f"data/raw/{name}"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        )
        assert result.stdout.split("\t")[0].endswith(":data/")
    tracked = subprocess.check_output(
        ["git", "ls-files", "--", "data"], cwd=root, text=True
    )
    assert not tracked.strip()
