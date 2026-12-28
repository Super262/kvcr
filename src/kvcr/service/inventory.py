# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Acknowledged delivery of Guard inventory over a local Unix datagram socket."""

import logging
import os
import socket
import sqlite3
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path

import msgspec

from ..types import InventoryEvent
from .protocol import _clock_domain
from .recovery_journal import _install_ns

logger = logging.getLogger(__name__)

# The emergency row has its own slot, even when the data budget is exhausted.
_RESYNC = (-1, "")
_MAX_EVENTS = 100_000
_MAX_DATAGRAM = 120 * 1024
_ACK_TIMEOUT = 0.1
_RETRY_SECONDS = 0.25
_Stream = tuple[int, str]


class _Ack(msgspec.Struct, forbid_unknown_fields=True):
    ack: str
    guard_index: int
    generation: str


_ACK = msgspec.msgpack.Decoder(_Ack)


class _InventoryOutbox:
    """Commit on the Guard thread. Only the sender waits for the local indexer.

    The condition serializes a single SQLite connection and its queue counters.
    Keep socket operations outside it, including retries and shutdown.
    """

    def __init__(self, target: str, path: Path, limit: int) -> None:
        self._target = os.path.abspath(target)
        self._limit = limit
        self._clock = _clock_domain()
        self._condition = threading.Condition()
        self._stopping = False
        self._lost = False
        self._unsent_resync = False
        self._next_warning = 0.0
        self._streams: OrderedDict[_Stream, float] = OrderedDict()
        # Create private files, but never open and close an existing DB outside
        # SQLite. Even closing an unrelated fd drops this process's POSIX locks.
        path = path.absolute()
        try:
            os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
        except FileExistsError:
            if path.is_symlink():
                raise ValueError("inventory outbox must not be a symlink") from None
        self._db = sqlite3.connect(
            path, timeout=0, check_same_thread=False, isolation_level=None
        )
        try:
            with self._condition:
                self._open()
            self._worker = threading.Thread(target=self._deliver, name="kvcr-inventory")
            self._worker.start()
        except BaseException:
            self._db.close()
            raise

    def _open(self) -> None:
        execute = self._db.execute
        # A second sender must not race the first on a shared outbox.
        execute("PRAGMA locking_mode=EXCLUSIVE")
        tables = {
            r[0] for r in execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        if tables - {"kvcr_destination", "kvcr_delivery"}:
            raise ValueError("expected a dedicated KVCR inventory outbox")
        execute("PRAGMA journal_mode=WAL")
        execute("PRAGMA synchronous=NORMAL")
        execute(
            "CREATE TABLE IF NOT EXISTS kvcr_destination (path TEXT "
            "PRIMARY KEY, dirty INTEGER)"
        )
        execute(
            "CREATE TABLE IF NOT EXISTS kvcr_delivery (seq INTEGER "
            "PRIMARY KEY, guard INTEGER, generation TEXT, token TEXT, body BLOB)"
        )
        execute(
            "CREATE INDEX IF NOT EXISTS kvcr_stream ON kvcr_delivery "
            "(guard, generation, seq)"
        )
        previous = execute("SELECT path, dirty FROM kvcr_destination").fetchone()
        if previous is not None and previous[0] != self._target:
            raise ValueError("inventory outbox belongs to a different destination")
        execute(
            "INSERT OR REPLACE INTO kvcr_destination VALUES (?, 1)", (self._target,)
        )
        self._count, self._bytes = execute(
            "SELECT count(*), coalesce(sum(length(body)), 0) FROM "
            "kvcr_delivery WHERE seq > 0"
        ).fetchone()
        for stream in execute(
            "SELECT guard, generation FROM kvcr_delivery GROUP BY "
            "guard, generation ORDER BY min(seq)"
        ):
            self._streams[stream] = 0.0
        # A crash can fall between a residency change and its inventory callback.
        if previous is not None and previous[1]:
            self._resync()

    def __call__(self, guard: int, generation: str, event: InventoryEvent) -> None:
        with self._condition:
            if self._stopping:
                raise RuntimeError("inventory outbox is closed")
            try:
                if self._count >= _MAX_EVENTS:
                    self._resync()
                    return
                token, body = self._encode(guard, generation, event)
                if len(body) > min(_MAX_DATAGRAM, self._limit - self._bytes):
                    self._resync()
                    return
                self._db.execute(
                    "INSERT INTO kvcr_delivery(guard, generation, "
                    "token, body) VALUES (?, ?, ?, ?)",
                    (guard, generation, token, body),
                )
                self._count += 1
                self._bytes += len(body)
                self._activate((guard, generation))
            except sqlite3.Error:
                # Leave the dirty flag set across shutdown if storage stays full.
                self._lost = True
                self._condition.notify()
                self._warn("Guard inventory write failed, resync required")

    def _encode(
        self, guard: int, generation: str, event: InventoryEvent | None
    ) -> tuple[str, bytes]:
        token = uuid.uuid4().hex
        installed = _install_ns.get() if event is not None else None
        data = dict(
            guard_index=guard,
            generation=generation,
            delivery_id=token,
            clock=self._clock,
            observed_ns=time.monotonic_ns() if installed is None else installed,
        )
        if event is None:
            data["resync_required"] = True
        else:
            data["event"] = event
        return token, msgspec.msgpack.encode(data)

    def _activate(self, stream: _Stream) -> None:
        if stream not in self._streams:
            self._streams[stream] = 0.0
            self._condition.notify()

    def _resync(self) -> None:
        # Coalesce only until the next send. On restart a persisted marker
        # might already be in flight, so a new loss always gets a fresh token.
        if not self._unsent_resync:
            token, body = self._encode(*_RESYNC, None)
            self._db.execute(
                "INSERT OR REPLACE INTO kvcr_delivery VALUES (0, ?, ?, ?, ?)",
                (*_RESYNC, token, body),
            )
            self._unsent_resync = True
            self._activate(_RESYNC)
            self._warn("Guard inventory requires resynchronization")
        self._lost = False

    def _next(self) -> tuple[_Stream, tuple[int, str, bytes]] | None:
        # Only the head of each generation may be sent. A missing ACK from an
        # old pool must not prevent progress for a newly allocated pool.
        now = time.monotonic()
        for _ in range(len(self._streams)):
            stream = next(iter(self._streams))
            self._streams.move_to_end(stream)
            if self._streams[stream] > now:
                continue
            row = self._db.execute(
                "SELECT seq, token, body FROM kvcr_delivery WHERE "
                "guard=? AND generation=? ORDER BY seq LIMIT 1",
                stream,
            ).fetchone()
            if row is not None:
                if stream == _RESYNC:
                    self._unsent_resync = False
                return stream, row
            del self._streams[stream]
        timeout = max(0.0, min(self._streams.values()) - now) if self._streams else None
        if self._lost:
            timeout = _RETRY_SECONDS
        self._condition.wait(timeout)
        return None

    def _send(self, stream: _Stream, token: str, body: bytes) -> bool:
        try:
            # Linux autobinds a private return address. A connected datagram
            # socket accepts replies only from this destination. Reconnect on
            # every attempt so a restarted receiver can rebind its path.
            with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sender:
                sender.settimeout(_ACK_TIMEOUT)
                if len(body) > 64 * 1024:
                    sender.setsockopt(
                        socket.SOL_SOCKET, socket.SO_SNDBUF, len(body) + 1024
                    )
                sender.bind("")
                sender.connect(self._target)
                sender.send(body)
                data = sender.recv(1025)
                return len(data) <= 1024 and _ACK.decode(data) == _Ack(token, *stream)
        except (OSError, msgspec.DecodeError, UnicodeDecodeError, RecursionError):
            return False

    def _deliver(self) -> None:
        while True:
            try:
                with self._condition:
                    if self._stopping:
                        return
                    if self._lost:
                        try:
                            self._resync()
                        except sqlite3.Error:
                            # Try draining existing rows even if we cannot grow the DB.
                            self._warn("Cannot persist inventory resync request")
                    item = self._next()
                    if item is None:
                        continue
                stream, (seq, token, body) = item
                ok = self._send(stream, token, body)
                with self._condition:
                    if ok:
                        self._db.execute(
                            "DELETE FROM kvcr_delivery WHERE seq=? AND token=?",
                            (seq, token),
                        )
                        if seq:
                            self._bytes -= len(body)
                            self._count -= 1
                        self._streams[stream] = 0.0
                    else:
                        self._warn("Guard inventory not acknowledged, retrying")
                        self._streams[stream] = time.monotonic() + _RETRY_SECONDS
            except sqlite3.Error:
                self._warn("Guard inventory outbox unavailable, retrying")
                with self._condition:
                    if not self._stopping:
                        self._condition.wait(_RETRY_SECONDS)

    def _warn(self, message: str) -> None:
        now = time.monotonic()
        if now >= self._next_warning:
            self._next_warning = now + 30
            logger.warning("%s: %s", message, self._target)

    def close(self) -> None:
        with self._condition:
            self._stopping = True
            self._condition.notify()
        self._worker.join()
        try:
            if not self._lost:
                self._db.execute("UPDATE kvcr_destination SET dirty=0")
        finally:
            self._db.close()
