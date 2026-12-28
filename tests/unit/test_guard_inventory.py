# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Guard inventory delivery over real Unix datagrams and a persistent outbox."""

import mmap
import socket
import sqlite3
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import msgspec
import pytest
from _kvcr_test_utils import _wait_until
from test_recovery_journal import _attachment

from kvcr.service import inventory
from kvcr.service.recovery_journal import RecoveryJournal
from kvcr.service.server import _inventory_publisher, _parse_args
from kvcr.types import BlockKey, CacheTier, InventoryEvent

_EVENT = InventoryEvent((BlockKey(b"expired"),), CacheTier.G3, True)
_NEXT = InventoryEvent((BlockKey(b"next"),), CacheTier.LOCAL_G2, True)


@pytest.fixture
def endpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(inventory, "_RETRY_SECONDS", 0.025)
    return str(tmp_path / "events"), tmp_path / "pending.db"


@contextmanager
def _listen(path):
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as receiver:
        receiver.bind(path)
        receiver.settimeout(3)
        yield receiver


def _read(receiver):
    data, source = receiver.recvfrom(128 * 1024)
    return msgspec.msgpack.decode(data), source


def _ack(receiver, source, message, **changes):
    reply = {k: message[k] for k in ("generation", "guard_index")}
    reply["ack"] = message["delivery_id"]
    reply.update(changes)
    receiver.sendto(msgspec.msgpack.encode(reply), source)


def _empty(publish):
    with publish._condition:
        return not publish._streams


def test_retry_reuses_identity_and_never_overtakes(endpoint):
    path, db = endpoint
    with _inventory_publisher(path, db) as publish:
        publish(0, "old", _EVENT)
        publish(0, "old", _NEXT)
        with _listen(path) as receiver:
            first, _ = _read(receiver)  # lost ACK
            assert first["event"] == {
                "keys": [b"expired"],
                "tier": "G3",
                "removed": True,
            }
            assert first["clock"] and first["observed_ns"] > 0
            for bad in (
                {"ack": "wrong"},
                {"generation": "new"},
                {"guard_index": 1},
                {"guard_index": False},
            ):
                retry, source = _read(receiver)
                assert retry == first
                _ack(receiver, source, retry, **bad)
            retry, source = _read(receiver)
            assert retry == first
            receiver.sendto(b"bad", source)
            retry, source = _read(receiver)
            assert retry == first
            # Bad UTF-8 in a typed MessagePack string raises UnicodeDecodeError.
            receiver.sendto(b"\x81\xa3ack\xa1\xff", source)
            retry, source = _read(receiver)
            assert retry == first
            _ack(receiver, source, retry)
            second, source = _read(receiver)
            assert second["event"]["tier"] == "DRAM"
            assert second["delivery_id"] != first["delivery_id"]
            _ack(receiver, source, second)
            _wait_until(lambda: _empty(publish))


def test_delayed_install_removals_precede_the_replacement_snapshot(endpoint):
    path, db = endpoint
    with (
        mmap.mmap(-1, 3 * mmap.PAGESIZE) as region,
        _listen(path) as receiver,
        _inventory_publisher(path, db) as publish,
    ):
        journal = RecoveryJournal(_attachment(region, 2 * mmap.PAGESIZE))
        journal.reset()
        journal.on_install = lambda cutoff: publish(0, "pool", _EVENT)
        assert journal.publish_install(1.25)
        # A replacement may already have re-added this key before standby replay.
        boundary = time.monotonic_ns()
        assert journal.read_next() is None
        publish(0, "pool", _NEXT)
        old, source = _read(receiver)
        _ack(receiver, source, old)
        new, source = _read(receiver)
        _ack(receiver, source, new)
        assert old["observed_ns"] == 1_250_000_000 < boundary <= new["observed_ns"]


def test_offline_restart_and_exclusive_destination(endpoint):
    path, db = endpoint
    with _inventory_publisher(path, db) as publish:
        publish(7, "pool", _EVENT)
        with (
            pytest.raises(sqlite3.OperationalError, match="locked"),
            _inventory_publisher(path, db),
        ):
            pytest.fail("two writers opened one queue")
        # The refused local open must leave the original process lock intact.
        check = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sqlite3, sys; "
                "sqlite3.connect(sys.argv[1], timeout=0).execute('BEGIN EXCLUSIVE')",
                str(db),
            ],
            timeout=10,
            capture_output=True,
            text=True,
        )
        assert check.returncode and "database is locked" in check.stderr
    assert not publish._worker.is_alive()
    with (
        pytest.raises(ValueError, match="different destination"),
        _inventory_publisher(path + "2", db),
    ):
        pytest.fail("redirected a pending event")
    with _listen(path) as receiver:
        with _inventory_publisher(path, db):
            original, _ = _read(receiver)
        with _inventory_publisher(path, db) as restarted:
            retry, source = _read(receiver)
            assert retry == original
            assert retry["guard_index"] == 7
            _ack(receiver, source, retry)
            _wait_until(lambda: _empty(restarted))
    with _inventory_publisher(path, db) as restarted:
        assert _empty(restarted)


def test_old_generation_without_ack_does_not_block_other_pools(endpoint):
    path, db = endpoint
    with _listen(path) as receiver, _inventory_publisher(path, db) as publish:
        publish(0, "old", _EVENT)
        first, address = _read(receiver)
        # These calls return while the receiver is withholding its reply.
        publish(0, "new", _NEXT)
        publish(1, "other", _EVENT)
        _ack(receiver, address, first, generation="wrong")
        for generation in ("new", "other", "old"):
            message, address = _read(receiver)
            assert message["generation"] == generation
            if generation == "old":
                assert message == first
            _ack(receiver, address, message)
        _wait_until(lambda: _empty(publish))


def test_capacity_keeps_admitted_events_and_fences_late_resync_ack(
    endpoint, monkeypatch
):
    path, db = endpoint
    monkeypatch.setattr(inventory, "_MAX_EVENTS", 1)
    with _listen(path) as receiver, _inventory_publisher(path, db) as publish:
        publish(0, "pool", _EVENT)
        admitted, source = _read(receiver)
        for _ in range(4):
            publish(0, "pool", _NEXT)
        _ack(receiver, source, admitted)
        gap, source = _read(receiver)
        assert gap["resync_required"] and "event" not in gap
        assert gap["guard_index"] == -1
        publish(
            0, "pool", InventoryEvent((BlockKey(b"x" * 130000),), CacheTier.G3, True)
        )
        _ack(receiver, source, gap)
        new_gap, source = _read(receiver)
        assert new_gap["resync_required"]
        assert new_gap["delivery_id"] != gap["delivery_id"]
        _ack(receiver, source, new_gap)
        _wait_until(lambda: _empty(publish))
        publish(0, "pool", _NEXT)
        accepted, source = _read(receiver)
        assert accepted["event"]["keys"] == [b"next"]
        _ack(receiver, source, accepted)
        _wait_until(lambda: _empty(publish))


def test_dropped_resync_ack_cannot_hide_a_later_loss(endpoint):
    path, db = endpoint
    with _listen(path) as receiver, _inventory_publisher(path, db, 1) as publish:
        publish(0, "pool", _EVENT)
        first, source = _read(receiver)
        _ack(receiver, source, first, ack="wrong")
        # A receiver could have acted on the first request before losing the ACK.
        # Replaying that ID alone would be deduplicated.
        publish(0, "pool", _NEXT)
        second, source = _read(receiver)
        assert second["resync_required"]
        assert first["delivery_id"] != second["delivery_id"]
        _ack(receiver, source, second)
        _wait_until(lambda: _empty(publish))


def test_byte_limit_survives_restart(endpoint):
    path, db = endpoint
    with _inventory_publisher(path, db, 1) as publish:
        publish(0, "pool", _EVENT)
    with _listen(path) as receiver, _inventory_publisher(path, db) as publish:
        gap, source = _read(receiver)
        assert gap["resync_required"]
        _ack(receiver, source, gap)
        _wait_until(lambda: _empty(publish))


def test_storage_failure_does_not_lose_an_admitted_entry(endpoint):
    path, db = endpoint

    def deny_insert(operation, table, *args):
        if operation == sqlite3.SQLITE_INSERT and table == "kvcr_delivery":
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    with _inventory_publisher(path, db) as publish:
        publish(0, "pool", _EVENT)
        # Fail both the ordinary insert and the emergency row until restart.
        with publish._condition:
            publish._db.set_authorizer(deny_insert)
        publish(0, "pool", _NEXT)
        assert publish._lost
    with _listen(path) as receiver, _inventory_publisher(path, db) as publish:
        first, source = _read(receiver)
        assert first["event"]["keys"] == [b"expired"]
        _ack(receiver, source, first)
        gap, source = _read(receiver)
        assert gap["resync_required"]
        _ack(receiver, source, gap)
        _wait_until(lambda: _empty(publish))


def test_unclean_shutdown_replays_committed_removal_and_signals_gap(endpoint):
    path, db = endpoint
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import os,sys
from pathlib import Path
from kvcr.service.inventory import _InventoryOutbox
from kvcr.types import BlockKey, CacheTier, InventoryEvent
box = _InventoryOutbox(sys.argv[1], Path(sys.argv[2]), 4096)
box(2, 'previous', InventoryEvent((BlockKey(b'key'),), CacheTier.LOCAL_G2, True))
os._exit(0)
""",
            path,
            str(db),
        ],
        timeout=10,
        check=True,
    )
    with _listen(path) as receiver, _inventory_publisher(path, db) as publish:
        messages = []
        for _ in range(2):
            message, source = _read(receiver)
            messages.append(message)
            _ack(receiver, source, message)
        assert {m["guard_index"] for m in messages} == {-1, 2}
        assert messages[0]["generation"] == "previous"
        assert messages[1]["resync_required"]
        _wait_until(lambda: _empty(publish))


def test_cli_outbox_checks_paths_and_capacity(tmp_path):
    base = (
        "--socket-path control --pool-dir d --guard-count 1 "
        "--pool-sizes-gb 1 --compatibility-digest g"
    ).split()
    socket_args = ["--inventory-socket-path", "channel"]
    for opts in (
        ["--inventory-outbox", "state"],
        ["--inventory-outbox-bytes", "1"],
        [*socket_args, "--inventory-outbox", "state", "--inventory-outbox-bytes", "0"],
        [*socket_args, "--inventory-outbox", "control"],
        [*socket_args, "--inventory-outbox", "channel"],
        ["--inventory-socket-path", "state-wal", "--inventory-outbox", "state"],
    ):
        with pytest.raises(SystemExit):
            _parse_args(base + opts)
    outbox = tmp_path / "state.db"
    args = _parse_args(
        base
        + socket_args
        + ["--inventory-outbox", str(outbox), "--inventory-outbox-bytes", "1024"]
    )
    assert args.inventory_outbox == Path(outbox) and args.inventory_outbox_bytes == 1024
