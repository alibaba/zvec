# Copyright 2025-present the zvec project
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from __future__ import annotations

import os
import threading
import time
from contextlib import suppress
from pathlib import Path

import pytest
import zvec
from zvec import (
    CollectionOption,
    CollectionSchema,
    DataType,
    Doc,
    FieldSchema,
    VectorSchema,
)


def _make_schema(name: str = "wal_sync_test") -> CollectionSchema:
    return CollectionSchema(
        name=name,
        fields=[FieldSchema("val", DataType.INT32, nullable=False)],
        vectors=[VectorSchema("vec", DataType.VECTOR_FP32, dimension=4)],
    )


def _make_doc(doc_id: str, val: int) -> Doc:
    return Doc(
        id=doc_id,
        fields={"val": val},
        vectors={"vec": [float(val), 0.1, 0.2, 0.3]},
    )


class TestWalSync:
    @pytest.mark.parametrize("retry_with_write", [False, True])
    @pytest.mark.parametrize("delete_only", [False, True])
    def test_retry_wal_removal_after_checkpoint(
        self, tmp_path, retry_with_write, delete_only
    ):
        path = tmp_path / "checkpoint"
        coll = zvec.create_and_open(str(path), _make_schema(), CollectionOption())
        assert coll.insert(_make_doc("first", 1)).ok()
        if delete_only:
            coll.flush()
            assert coll.delete("first").ok()
        (wal,) = path.rglob("*.wal")
        backup = wal.with_suffix(".backup")
        wal.rename(backup)
        wal.mkdir()  # The open WAL can be synced, but its name cannot be unlinked.
        with pytest.raises(RuntimeError, match="Failed to remove WAL"):
            coll.flush()
        assert list(path.glob("manifest.*"))
        with pytest.raises(RuntimeError, match="Failed to remove WAL"):
            coll.flush()
        assert "Failed to remove WAL" in coll.insert(_make_doc("next", 2)).message()
        coll.sync_wal()

        wal.rmdir()
        backup.rename(wal)
        if not retry_with_write:
            coll.flush()
            assert not wal.exists()
        assert coll.insert(_make_doc("next", 2)).ok()
        (active_wal,) = path.rglob("*.wal")
        # A delete-only checkpoint reuses the same block and WAL name.
        assert (active_wal == wal) == delete_only
        manifests = sorted(
            path.glob("manifest.*"), key=lambda p: int(p.name.rsplit(".", 1)[1])
        )
        assert manifests
        assert len(manifests) <= 3
        coll.close()
        reopened = zvec.open(str(path))
        expected = {"next"} if delete_only else {"first", "next"}
        assert set(reopened.fetch(["first", "next"])) == expected
        reopened.destroy()

    @pytest.mark.skipif(os.name != "posix", reason="uses POSIX file descriptors")
    def test_destroy_after_background_sync_failure(self, tmp_path):
        path = tmp_path / "failed_sync"
        coll = zvec.create_and_open(
            str(path), _make_schema(), CollectionOption(wal_sync_interval_ms=10)
        )
        assert coll.insert(_make_doc("first", 1)).ok()
        coll.sync_wal()
        (wal,) = path.rglob("*.wal")
        wal_stat = wal.stat()
        fd_dir = Path("/proc/self/fd")
        if not fd_dir.is_dir():
            fd_dir = Path("/dev/fd")
        matches = []
        for name in os.listdir(fd_dir):
            fd = int(name)
            with suppress(OSError):  # The directory listing itself opened an fd.
                if os.path.samestat(os.fstat(fd), wal_stat):
                    matches.append(fd)
        (wal_fd,) = matches

        # A pipe accepts WAL writes, but fsync on it fails. Only the worker
        # issues a sync while the descriptor is redirected.
        reader, writer = os.pipe()
        with (
            os.fdopen(reader, "rb", buffering=0) as drain,
            os.fdopen(writer, "wb") as pipe,
            os.fdopen(os.dup(wal_fd), "wb") as original,
        ):
            os.set_blocking(reader, False)
            os.dup2(pipe.fileno(), wal_fd, inheritable=False)
            try:
                doc = _make_doc("probe", 2)
                status = coll.upsert(doc)
                assert status.ok()
                deadline = time.monotonic() + 5
                while status.ok():
                    drain.read(65536)
                    assert time.monotonic() < deadline, "worker did not report failure"
                    time.sleep(0.01)
                    status = coll.upsert(doc)
                assert "Failed to append WAL" in status.message()
            finally:
                os.dup2(original.fileno(), wal_fd, inheritable=False)

        with pytest.raises(RuntimeError, match="Failed to flush WAL"):
            coll.destroy()
        with pytest.raises(ValueError, match="closed"):
            coll.sync_wal()
        with pytest.raises(ValueError, match="closed"):
            _ = coll.stats
        assert wal.is_file()

    def test_option_propagation_and_manual_sync_wal(self, tmp_path):
        path = str(tmp_path / "manual_sync")
        opt = CollectionOption(wal_sync_interval_ms=0)
        assert opt.wal_sync_interval_ms == 0

        coll = zvec.create_and_open(path, _make_schema(), opt)
        assert coll.option.wal_sync_interval_ms == 0

        # No-op before any writes.
        coll.sync_wal()

        # Writes followed by manual sync_wal().
        assert coll.insert(_make_doc("d1", 1)).ok()
        coll.sync_wal()
        assert coll.update(_make_doc("d1", 2)).ok()
        coll.sync_wal()
        assert coll.upsert(_make_doc("d2", 3)).ok()
        coll.sync_wal()
        assert coll.delete("d2").ok()
        coll.sync_wal()
        coll.delete_by_filter("val = 2")
        coll.sync_wal()

        # After flush(), WAL is cleared and sync_wal() remains a clean no-op.
        coll.flush()
        coll.sync_wal()
        coll.close()

        # Closed collection rejects sync_wal().
        with pytest.raises(ValueError, match="closed"):
            coll.sync_wal()

        # Reopen with custom interval and check propagation.
        reopened = zvec.open(path, CollectionOption(wal_sync_interval_ms=250))
        assert reopened.option.wal_sync_interval_ms == 250
        reopened.sync_wal()
        reopened.destroy()

        # Destroyed collection rejects sync_wal().
        with pytest.raises(ValueError, match="destroyed"):
            reopened.sync_wal()

    def test_sync_wal_rejected_on_read_only(self, tmp_path):
        path = str(tmp_path / "ro_sync")
        coll = zvec.create_and_open(path, _make_schema(), CollectionOption())
        assert coll.option.wal_sync_interval_ms == 1000
        assert coll.insert(_make_doc("d1", 1)).ok()
        coll.close()

        ro = zvec.open(path, CollectionOption(read_only=True, wal_sync_interval_ms=50))
        with pytest.raises(ValueError, match="read-only"):
            ro.sync_wal()
        ro.close()

    def test_periodic_wal_sync_and_concurrency(self, tmp_path):
        path = str(tmp_path / "periodic_sync")
        coll = zvec.create_and_open(
            path, _make_schema(), CollectionOption(wal_sync_interval_ms=30)
        )
        assert coll.option.wal_sync_interval_ms == 30

        done = threading.Event()
        errors: list[BaseException] = []

        def sync_worker():
            try:
                while not done.is_set():
                    coll.sync_wal()
                    time.sleep(0.005)
            except BaseException as exc:
                errors.append(exc)

        thread = threading.Thread(target=sync_worker)
        thread.start()
        try:
            for i in range(40):
                assert coll.insert(_make_doc(f"id_{i}", i)).ok()
            # Allow at least one periodic interval to elapse.
            time.sleep(0.1)
        finally:
            done.set()
            thread.join()

        assert not errors
        coll.sync_wal()
        coll.close()

        reopened = zvec.open(path, CollectionOption(wal_sync_interval_ms=0))
        assert reopened.stats.doc_count == 40
        reopened.destroy()
