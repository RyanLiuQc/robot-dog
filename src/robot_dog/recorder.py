"""Passive async ZeroMQ Flight Recorder ('.jsonl.gz' bag logger).

IMPORTANT: This module MUST NOT import ``mujoco`` or ``jax``. All disk I/O and
gzip compression run on a dedicated background writer thread so recording adds
zero blocking latency to the 500 Hz SITL runtime.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import math
import queue
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

import zmq

from robot_dog.config import ZmqEndpoints

BAG_VERSION: int = 1

TOPIC_TO_ATTR: dict[str, str] = {
    "sensor": "sensor_addr",
    "motor": "motor_addr",
    "operator": "operator_addr",
    "telemetry": "telemetry_addr",
    "disturbance": "disturbance_addr",
    "perception": "perception_addr",
    "nav_cmd": "nav_cmd_addr",
}
DEFAULT_TOPICS: tuple[str, ...] = tuple(TOPIC_TO_ATTR.keys())


@dataclass(frozen=True)
class BagRecord:
    """Single decoded record from a recorded ZeroMQ flight bag."""

    topic: str
    recv_mono: float
    recv_wall: float
    raw_bytes: bytes


@dataclass(frozen=True)
class RecorderConfig:
    """Configuration for ``ZmqFlightRecorder``."""

    output_path: Path
    endpoints: ZmqEndpoints = field(default_factory=ZmqEndpoints)
    topics: tuple[str, ...] = DEFAULT_TOPICS
    queue_maxsize: int = 50_000
    compresslevel: int = 3
    metadata: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "output_path", Path(self.output_path))
        if not self.topics:
            raise ValueError("topics must be non-empty")
        unknown = [t for t in self.topics if t not in TOPIC_TO_ATTR]
        if unknown:
            raise ValueError(f"Unknown topic(s): {unknown} (valid: {sorted(TOPIC_TO_ATTR)})")
        if len(set(self.topics)) != len(self.topics):
            raise ValueError(f"Duplicate topics are not allowed: {self.topics!r}")
        if (
            isinstance(self.queue_maxsize, bool)
            or not isinstance(self.queue_maxsize, int)
            or self.queue_maxsize < 1
        ):
            raise ValueError(f"queue_maxsize must be an int >= 1, got {self.queue_maxsize!r}")
        if (
            isinstance(self.compresslevel, bool)
            or not isinstance(self.compresslevel, int)
            or not (0 <= self.compresslevel <= 9)
        ):
            raise ValueError(f"compresslevel must be an int in [0, 9], got {self.compresslevel!r}")


@dataclass(frozen=True)
class RecorderMetrics:
    """Capture summary returned by ``ZmqFlightRecorder``."""

    output_path: str
    total_records: int
    per_topic_counts: dict[str, int]
    dropped_records: int
    malformed_utf8_records: int
    bytes_written: int
    duration_s: float


def _open_bag_text(path: Path, mode: str, *, compresslevel: int = 3) -> IO[str]:
    if path.suffix == ".gz":
        return gzip.open(path, mode, encoding="utf-8", compresslevel=compresslevel)
    return path.open(mode, encoding="utf-8")


class ZmqFlightRecorder:
    """Zero-blocking passive ZMQ bag recorder writing JSONL (optionally gzipped)."""

    def __init__(self, config: RecorderConfig) -> None:
        self.config = config
        self._start_mono = time.monotonic()
        self._closed = False
        self._total_records = 0
        self._per_topic: dict[str, int] = {t: 0 for t in config.topics}
        self._dropped_records = 0
        self._malformed_utf8 = 0
        self._metrics_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._writer_error: BaseException | None = None

        self._queue: queue.Queue[BagRecord | None] = queue.Queue(maxsize=config.queue_maxsize)
        self.config.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._writer_thread = threading.Thread(
            target=self._writer_loop,
            name="robot-dog-bag-writer",
            daemon=True,
        )
        self._writer_thread.start()

        self._ctx: zmq.Context | None = zmq.Context()
        self._poller = zmq.Poller()
        self._sockets: dict[zmq.Socket, str] = {}
        try:
            for topic in config.topics:
                addr = getattr(config.endpoints, TOPIC_TO_ATTR[topic])
                sock = self._ctx.socket(zmq.SUB)
                sock.setsockopt(zmq.LINGER, 0)
                sock.setsockopt(zmq.RCVHWM, 100_000)
                sock.setsockopt(zmq.SUBSCRIBE, b"")
                sock.connect(addr)
                self._sockets[sock] = topic
                self._poller.register(sock, zmq.POLLIN)
        except Exception:
            self.close()
            raise

    def _serialize_record(self, rec: BagRecord) -> str:
        try:
            envelope = rec.raw_bytes.decode("utf-8")
            payload: dict[str, Any] = {
                "record_type": "msg",
                "topic": rec.topic,
                "recv_mono": rec.recv_mono,
                "recv_wall": rec.recv_wall,
                "envelope": envelope,
            }
        except UnicodeDecodeError:
            with self._metrics_lock:
                self._malformed_utf8 += 1
            payload = {
                "record_type": "msg",
                "topic": rec.topic,
                "recv_mono": rec.recv_mono,
                "recv_wall": rec.recv_wall,
                "raw_b64": base64.b64encode(rec.raw_bytes).decode("ascii"),
            }
        return json.dumps(payload, separators=(",", ":")) + "\n"

    def _writer_loop(self) -> None:
        header = {
            "record_type": "header",
            "bag_version": BAG_VERSION,
            "created_wall_time": time.time(),
            "topics": list(self.config.topics),
            "metadata": dict(self.config.metadata),
        }
        try:
            with _open_bag_text(
                self.config.output_path, "wt", compresslevel=self.config.compresslevel
            ) as fh:
                fh.write(json.dumps(header, separators=(",", ":")) + "\n")
                while True:
                    if self._stop_event.is_set() and self._queue.empty():
                        break
                    try:
                        item = self._queue.get(timeout=0.05)
                    except queue.Empty:
                        continue
                    if item is None:
                        # Drain any remaining records pushed prior to stop.
                        while True:
                            try:
                                rem = self._queue.get_nowait()
                            except queue.Empty:
                                break
                            if rem is not None:
                                fh.write(self._serialize_record(rem))
                        break
                    batch = [self._serialize_record(item)]
                    for _ in range(255):
                        try:
                            nxt = self._queue.get_nowait()
                        except queue.Empty:
                            break
                        if nxt is None:
                            continue
                        batch.append(self._serialize_record(nxt))
                    fh.writelines(batch)
        except BaseException as exc:
            self._writer_error = exc

    def _enqueue(self, topic: str, raw: bytes) -> None:
        rec = BagRecord(
            topic=topic,
            recv_mono=time.monotonic(),
            recv_wall=time.time(),
            raw_bytes=raw,
        )
        try:
            self._queue.put_nowait(rec)
            self._total_records += 1
            self._per_topic[topic] += 1
        except queue.Full:
            self._dropped_records += 1

    def poll_once(
        self,
        timeout_ms: int = 10,
        *,
        max_per_socket: int = 512,
        max_total: int | None = None,
    ) -> int:
        """Drain ready messages from all subscribed ZMQ sockets without blocking on disk."""
        if self._closed:
            raise RuntimeError("ZmqFlightRecorder is closed")
        if self._writer_error is not None:
            raise RuntimeError(f"Bag writer thread failed: {self._writer_error}") from (
                self._writer_error
            )
        events = dict(self._poller.poll(timeout_ms))
        captured = 0
        for sock, flag in events.items():
            if max_total is not None and captured >= max_total:
                break
            if not (flag & zmq.POLLIN):
                continue
            topic = self._sockets[sock]
            for _ in range(max_per_socket):
                if max_total is not None and captured >= max_total:
                    break
                try:
                    raw = sock.recv(flags=zmq.NOBLOCK)
                except zmq.Again:
                    break
                self._enqueue(topic, raw)
                captured += 1
        return captured

    def build_metrics(self) -> RecorderMetrics:
        size = (
            int(self.config.output_path.stat().st_size)
            if self.config.output_path.is_file()
            else 0
        )
        with self._metrics_lock:
            malformed = self._malformed_utf8
        return RecorderMetrics(
            output_path=str(self.config.output_path),
            total_records=self._total_records,
            per_topic_counts=dict(self._per_topic),
            dropped_records=self._dropped_records,
            malformed_utf8_records=malformed,
            bytes_written=size,
            duration_s=max(0.0, time.monotonic() - self._start_mono),
        )

    def run(
        self,
        *,
        duration_s: float | None = None,
        max_records: int | None = None,
        stop_event: Any | None = None,
    ) -> RecorderMetrics:
        if duration_s is not None and (not math.isfinite(duration_s) or duration_s < 0.0):
            raise ValueError(f"duration_s must be finite and >= 0, got {duration_s!r}")
        if max_records is not None and (
            isinstance(max_records, bool) or not isinstance(max_records, int) or max_records < 0
        ):
            raise ValueError(f"max_records must be an int >= 0, got {max_records!r}")
        deadline = None if duration_s is None else time.monotonic() + duration_s
        try:
            while True:
                if stop_event is not None and stop_event.is_set():
                    break
                if deadline is not None and time.monotonic() >= deadline:
                    break
                if max_records is not None and self._total_records >= max_records:
                    break
                remaining = None if max_records is None else max_records - self._total_records
                self.poll_once(timeout_ms=10, max_total=remaining)
        except KeyboardInterrupt:
            pass
        # Final non-blocking drain before returning (respecting max_records if set).
        remaining = None if max_records is None else max(0, max_records - self._total_records)
        if remaining is None or remaining > 0:
            self.poll_once(timeout_ms=0, max_total=remaining)
        return self.build_metrics()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            for sock in list(self._sockets.keys()):
                try:
                    self._poller.unregister(sock)
                except Exception:
                    pass
                try:
                    sock.close(linger=0)
                except Exception:
                    pass
            self._sockets.clear()
            if self._ctx is not None:
                self._ctx.term()
                self._ctx = None
        finally:
            self._stop_event.set()
            if self._writer_thread.is_alive():
                self._writer_thread.join(timeout=15.0)
            if self._writer_thread.is_alive():
                raise RuntimeError("Bag writer thread did not finish flushing within timeout")
            if self._writer_error is not None:
                raise RuntimeError(f"Bag writer thread failed: {self._writer_error}") from (
                    self._writer_error
                )

    def __enter__(self) -> ZmqFlightRecorder:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def read_bag_header(bag_path: Path | str) -> dict[str, Any]:
    """Read and validate the header JSON line of a ``.jsonl`` / ``.jsonl.gz`` bag."""
    path = Path(bag_path)
    with _open_bag_text(path, "rt") as fh:
        line = fh.readline()
    if not line:
        raise ValueError(f"Bag file is empty: {path}")
    obj = json.loads(line)
    if not isinstance(obj, dict) or obj.get("record_type") != "header":
        raise ValueError(f"Invalid bag header in {path}")
    if obj.get("bag_version") != BAG_VERSION:
        raise ValueError(
            f"Unsupported bag_version={obj.get('bag_version')!r} (expected {BAG_VERSION})"
        )
    return obj


def iter_bag_records(bag_path: Path | str) -> Iterator[BagRecord]:
    """Yield every recorded ``BagRecord`` from a ``.jsonl`` / ``.jsonl.gz`` bag in order."""
    path = Path(bag_path)
    with _open_bag_text(path, "rt") as fh:
        header_line = fh.readline()
        if not header_line:
            raise ValueError(f"Bag file is empty: {path}")
        header = json.loads(header_line)
        if (
            not isinstance(header, dict)
            or header.get("record_type") != "header"
            or header.get("bag_version") != BAG_VERSION
        ):
            raise ValueError(f"Invalid or unsupported bag header in {path}")
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict) or obj.get("record_type") != "msg":
                continue
            if "envelope" in obj:
                raw_bytes = str(obj["envelope"]).encode("utf-8")
            elif "raw_b64" in obj:
                raw_bytes = base64.b64decode(str(obj["raw_b64"]).encode("ascii"))
            else:
                raise ValueError("Bag message record missing 'envelope' and 'raw_b64'")
            yield BagRecord(
                topic=str(obj["topic"]),
                recv_mono=float(obj["recv_mono"]),
                recv_wall=float(obj["recv_wall"]),
                raw_bytes=raw_bytes,
            )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unitree Go2 passive ZeroMQ Flight Recorder")
    parser.add_argument("--out", type=Path, required=True, help="Output .jsonl.gz bag path")
    parser.add_argument("--duration-s", type=float, default=None)
    parser.add_argument("--sensor-port", type=int, default=5555)
    parser.add_argument("--motor-port", type=int, default=5556)
    parser.add_argument("--operator-port", type=int, default=5557)
    parser.add_argument("--telemetry-port", type=int, default=5558)
    parser.add_argument("--disturbance-port", type=int, default=5559)
    parser.add_argument("--perception-port", type=int, default=5560)
    parser.add_argument("--nav-cmd-port", type=int, default=5561)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    endpoints = ZmqEndpoints.from_ports(
        args.sensor_port,
        args.motor_port,
        args.operator_port,
        args.telemetry_port,
        args.disturbance_port,
        perception_port=args.perception_port,
        nav_cmd_port=args.nav_cmd_port,
    )
    cfg = RecorderConfig(output_path=args.out, endpoints=endpoints)
    rec = ZmqFlightRecorder(cfg)
    try:
        rec.run(duration_s=args.duration_s)
    finally:
        rec.close()
    m = rec.build_metrics()
    print(
        f"Recorder wrote {m.total_records} records ({m.bytes_written:,} bytes) "
        f"to {m.output_path} | dropped={m.dropped_records} | topics={m.per_topic_counts}"
    )


if __name__ == "__main__":
    main()
