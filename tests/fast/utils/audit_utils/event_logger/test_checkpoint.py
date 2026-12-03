import errno
import shutil
from argparse import Namespace

import pytest

from miles.utils.audit_utils.event_logger import checkpoint


def _refuse_metadata(*args, **kwargs):
    raise OSError(errno.ENOTSUP if hasattr(errno, "ENOTSUP") else 95, "metadata writes refused")


@pytest.fixture
def metadata_refusing_fs(monkeypatch):
    """A destination that takes file bytes but refuses stat and xattr copies, as an S3-backed mount does."""
    monkeypatch.setattr(shutil, "copystat", _refuse_metadata)
    monkeypatch.setattr(shutil, "copy2", _refuse_metadata)


def _events(tmp_path):
    src = tmp_path / "events"
    (src / "nested").mkdir(parents=True)
    (src / "actor_cell00000_rank00000.jsonl").write_text('{"a": 1}\n')
    (src / "nested" / "env_report.json").write_text("{}")
    return src


def test_snapshot_copies_event_bytes_without_file_metadata(tmp_path, metadata_refusing_fs):
    src = _events(tmp_path)
    dst = tmp_path / "rollout" / ".tmp-9" / checkpoint.SNAPSHOT_DIRNAME

    checkpoint.snapshot(Namespace(save_debug_event_data=str(src)), directory=dst)

    assert (dst / "actor_cell00000_rank00000.jsonl").read_text() == '{"a": 1}\n'
    assert (dst / "nested" / "env_report.json").read_text() == "{}"


def test_snapshot_refuses_an_existing_destination(tmp_path):
    src = _events(tmp_path)
    dst = tmp_path / "snap"
    dst.mkdir()
    with pytest.raises(FileExistsError):
        checkpoint.snapshot(Namespace(save_debug_event_data=str(src)), directory=dst)
