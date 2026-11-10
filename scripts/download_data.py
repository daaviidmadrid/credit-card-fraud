"""Acquire original competition files and verify a local checksum manifest."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kaggle.api.kaggle_api_extended import KaggleApi

COMPETITION = "playground-series-s6e11"
FILES = ("train.csv", "test.csv", "sample_submission.csv")
APPROVED_BYTES = 148_000_809


class AcquisitionError(RuntimeError):
    """An acquisition prerequisite or integrity check failed."""


def sha256(path: Path) -> str:
    """Hash file contents without loading the entire file into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextlib.contextmanager
def quiet_kaggle() -> Iterator[None]:
    """Keep third-party diagnostics out of credential-safe command output."""
    with open(os.devnull, "w") as sink:
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            yield


def authenticate() -> KaggleApi:
    """Use existing Kaggle authentication; never log credential values."""
    try:
        with quiet_kaggle():
            from kaggle.api.kaggle_api_extended import KaggleApi

            api = KaggleApi()
            api.args = []
            api.authenticate()
        return api
    except (Exception, SystemExit):
        raise AcquisitionError(
            "Kaggle authentication failed. Configure credentials securely and retry."
        ) from None


def file_metadata(api: KaggleApi) -> dict[str, dict]:
    """Retrieve metadata for the three approved files, including all pages."""
    files = {}
    token = None
    seen_tokens = set()
    try:
        while True:
            with quiet_kaggle():
                page = api.competition_list_files(
                    COMPETITION, page_token=token, page_size=200
                )
            for file in page.files:
                if file.name in FILES:
                    files[file.name] = {
                        "bytes": file.total_bytes,
                        "source_created_at": (
                            file.creation_date.isoformat()
                            if file.creation_date
                            else None
                        ),
                    }
            token = page.next_page_token
            if not token:
                break
            if token in seen_tokens:
                raise AcquisitionError("Kaggle returned repeated pagination tokens.")
            seen_tokens.add(token)
    except AcquisitionError:
        raise
    except (Exception, SystemExit):
        raise AcquisitionError(
            "Cannot list competition files. Check network access and competition entry."
        ) from None
    if set(files) != set(FILES) or any(f["bytes"] <= 0 for f in files.values()):
        raise AcquisitionError("Kaggle metadata is missing a required file or size.")
    return files


def require_ignored_directory(directory: Path) -> None:
    """Restrict command-line downloads to ignored data paths in this checkout."""
    root = Path(__file__).resolve().parents[1]
    destination = directory.resolve()
    if not destination.is_relative_to(root / "data"):
        raise AcquisitionError(
            "The download directory must be inside this project's data/."
        )
    tracked = subprocess.check_output(
        ["git", "ls-files", "--", "data"], cwd=root, text=True
    )
    if tracked.strip():
        raise AcquisitionError(
            "Remove competition data from Git tracking before downloading."
        )
    for name in (*FILES, "manifest.json"):
        result = subprocess.run(
            ["git", "check-ignore", "-q", "--", str(destination / name)],
            cwd=root,
            check=False,
        )
        if result.returncode != 0:
            raise AcquisitionError(
                "The entire download directory must be ignored by Git."
            )


def acquire_data(directory: Path, max_total_bytes: int = APPROVED_BYTES) -> dict:
    """Download missing files; preserve existing files unless fully verified."""
    api = authenticate()
    remote = file_metadata(api)
    if sum(f["bytes"] for f in remote.values()) > max_total_bytes:
        raise AcquisitionError(
            "Listed data exceeds the approved size; obtain new approval."
        )
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    manifest = {"competition": COMPETITION, "files": {}}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest["competition"] != COMPETITION or not isinstance(
                manifest["files"], dict
            ):
                raise ValueError
            if any(
                name not in FILES or not isinstance(record, dict)
                for name, record in manifest["files"].items()
            ):
                raise ValueError
        except (ValueError, KeyError, TypeError):
            raise AcquisitionError(
                "The local acquisition manifest is invalid."
            ) from None

    for name in FILES:
        target = directory / name
        previous = manifest["files"].get(name, {})
        if target.exists():
            if (
                previous.get("bytes") != remote[name]["bytes"]
                or previous.get("source_created_at")
                != remote[name]["source_created_at"]
                or target.stat().st_size != previous.get("bytes")
                or sha256(target) != previous.get("sha256")
            ):
                raise AcquisitionError(
                    f"Existing {name} is unverified or changed; preserve it before retrying."
                )
            print(f"Verified existing {name}; download skipped.")
            continue

        with tempfile.TemporaryDirectory(
            prefix=".download-", dir=directory
        ) as temporary:
            staging = Path(temporary)
            try:
                with quiet_kaggle():
                    api.competition_download_file(
                        COMPETITION, name, path=str(staging), quiet=True
                    )
                source = staging / name
                archive = staging / f"{name}.zip"
                if not source.exists() and archive.exists():
                    with zipfile.ZipFile(archive) as zipped:
                        if zipped.namelist() != [name]:
                            raise AcquisitionError(
                                "Unexpected contents in download archive."
                            )
                        if zipped.getinfo(name).file_size != remote[name]["bytes"]:
                            raise AcquisitionError(
                                "Archive member does not match its listed size."
                            )
                        with zipped.open(name) as src, source.open("xb") as dst:
                            shutil.copyfileobj(src, dst)
                if (
                    not source.is_file()
                    or source.stat().st_size != remote[name]["bytes"]
                ):
                    raise AcquisitionError(
                        f"Downloaded {name} does not match its listed size."
                    )
                record = {**remote[name], "sha256": sha256(source)}
                # Both paths are on the same filesystem; link refuses to overwrite.
                os.link(source, target)
            except AcquisitionError:
                raise
            except (Exception, SystemExit):
                raise AcquisitionError(
                    f"Download failed for {name}; check connectivity and competition access."
                ) from None
        manifest["files"][name] = record
        temporary_manifest = directory / "manifest.json.part"
        temporary_manifest.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        temporary_manifest.replace(manifest_path)
        print(f"Downloaded and verified {name} ({record['bytes']} bytes).")
    return manifest


def main() -> None:
    """Run the approved acquisition procedure without displaying API errors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--max-total-bytes", type=int, default=APPROVED_BYTES)
    args = parser.parse_args()
    try:
        require_ignored_directory(args.data_dir)
        acquire_data(args.data_dir, args.max_total_bytes)
    except (AcquisitionError, OSError) as exc:
        parser.exit(1, f"Data acquisition failed: {exc}\n")


if __name__ == "__main__":
    main()
