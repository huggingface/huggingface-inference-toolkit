from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

from huggingface_inference_toolkit.vertex_ai_utils import _load_repository_from_gcs


@pytest.fixture
def storage():
    from google.cloud import storage

    return storage


def test__load_repository_from_gcs(tmp_path, monkeypatch, storage):
    """Download a public artifact without credentials.

    References:
        - https://cloud.google.com/storage/docs/public-datasets/era5
        - https://console.cloud.google.com/storage/browser/gcp-public-data-arco-era5/raw/date-variable-static/2021/12/31/soil_type?pageState=(%22StorageObjectListTable%22:(%22f%22:%22%255B%255D%22))
    """

    public_artifact_uri = "gs://gcp-public-data-arco-era5/raw/date-variable-static/2021/12/31/soil_type"

    client = storage.Client.create_anonymous_client()
    monkeypatch.setattr(storage, "Client", lambda: client)

    target_dir = _load_repository_from_gcs(public_artifact_uri, tmp_path)

    assert Path(target_dir) == tmp_path
    assert (tmp_path / "static.nc").is_file()


@pytest.mark.parametrize("artifact_path", ["models/v1", "models/v1/", ""])
def test_gcs_downloads_only_the_artifact_directory(artifact_path, tmp_path, monkeypatch, storage):
    objects = {
        "models/v1/config.json": b"config",
        "models/v1/shards/weights.bin": b"weights",
        "models/v10/other.bin": b"different version",
        "models/v1-copy/other.bin": b"copy",
    }

    def list_blobs(bucket_name, prefix):
        assert bucket_name == "models"
        for name, contents in objects.items():
            if name.startswith(prefix):
                yield SimpleNamespace(
                    name=name,
                    download_to_filename=partial(Path.write_bytes, data=contents),
                )

    monkeypatch.setattr(storage, "Client", lambda: SimpleNamespace(list_blobs=list_blobs))

    _load_repository_from_gcs(f"gs://models/{artifact_path}", tmp_path)

    downloaded = {p.relative_to(tmp_path).as_posix(): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert downloaded == ({"config.json": b"config", "shards/weights.bin": b"weights"} if artifact_path else objects)
