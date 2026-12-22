"""Single-owner, host-memory Mooncake L2 plugin for LMCache Layerwise MP."""

import ctypes
import logging
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import count
from threading import RLock
from types import MappingProxyType
from uuid import uuid4

from lmcache.lmcache_native import Bitmap
from lmcache.v1.distributed.api import MemoryResidency, MemorySegment, MemoryTags
from lmcache.v1.distributed.internal_api import L2StoreResult
from lmcache.v1.distributed.l2_adapters.base import AdapterUsage, L2AdapterInterface
from lmcache.v1.distributed.pending_fill import FillTracker
from lmcache.v1.platform import create_event_notifier

from ._layerwise_qat_fill import fill_qat_groups

logger = logging.getLogger(__name__)


@dataclass
class _Record:
    raw: str
    ends: tuple
    size: int
    groups: tuple = ()
    attempted: bool = False


class MooncakeLayerwiseQatAdapter(L2AdapterInterface):
    def __init__(self, config, l1_memory_desc=None):
        capacity = int(config["capacity_bytes"])
        self._ends = {
            int(group): tuple(ends) for group, ends in config["group_ends"].items()
        }
        if (
            capacity <= 0
            or not self._ends
            or any(
                not ends
                or any(
                    type(end) is not int or end <= start
                    for start, end in zip((0,) + ends, ends)
                )
                for ends in self._ends.values()
            )
        ):
            raise ValueError(
                "capacity_bytes and increasing group-relative byte ends required"
            )
        super().__init__(max_capacity_bytes=capacity)
        self._store = self._open_store(config["setup"])
        self._lock = RLock()
        self._entries = OrderedDict()
        self._pins = Counter()
        self._used = 0
        self._migrated = self._group_reads = 0
        self._raw_reads = 0
        self._stored_objects = 0
        self._migration_enabled = config.get("migration_enabled", True)
        self._ids = count()
        self._results = [{}, {}, {}]
        self._events = [create_event_notifier() for _ in self._results]
        self._fills = {}
        self._load = ThreadPoolExecutor(1, "mc-layerwise-read")
        self._migration = ThreadPoolExecutor(1, "mc-layerwise-migrate")
        self._moving = None
        self._garbage = set()
        self._closed = False

    @staticmethod
    def _open_store(setup):
        from mooncake.store import MooncakeDistributedStore

        store = MooncakeDistributedStore()
        if not all(
            hasattr(store, method)
            for method in (
                "get_compressed_into",
                "batch_get_compressed_into",
                "put_compressed",
                "compressed_storage_key",
            )
        ):
            raise RuntimeError(
                "QAT-enabled Mooncake Store with direct reads (#6777) required"
            )
        if store.setup(**setup) != 0:
            raise RuntimeError("Mooncake Store setup failed")
        return store

    def get_store_event_fd(self):
        return self._events[0].fileno()

    def get_lookup_and_lock_event_fd(self):
        return self._events[1].fileno()

    def get_load_event_fd(self):
        return self._events[2].fileno()

    def _publish(self, channel, task, value):
        self._results[channel][task] = value
        self._events[channel].notify()

    def pop_completed_store_tasks(self):
        with self._lock:
            done, self._results[0] = self._results[0], {}
            return done

    def query_lookup_and_lock_result(self, task_id):
        with self._lock:
            return self._results[1].pop(task_id, None)

    def query_load_result(self, task_id):
        with self._lock:
            return self._results[2].pop(task_id, None)

    def take_load_fill(self, task_id):
        with self._lock:
            return self._fills.pop(task_id, None)

    def _remove(self, names):
        for name in names:
            self._garbage.add(name)
            if self._store.remove(name, True) == 0:
                self._garbage.discard(name)

    def _names(self, record):
        return (
            [self._store.compressed_storage_key(name) for name in record.groups]
            if record.groups
            else [record.raw]
        )

    def _drop(self, key):
        record = self._entries.pop(key)
        self._remove(self._names(record))
        self._used -= record.size
        self._notify_keys_deleted([key], [record.ends[-1]])

    def submit_store_task(self, keys, objects):
        with self._lock:
            task = next(self._ids)
            written = 0
            success = True
            try:
                for key, obj in zip(keys, objects, strict=True):
                    if key in self._entries:
                        self._entries.move_to_end(key)
                        continue
                    ends = self._ends[key.object_group_id]
                    size = obj.get_size()
                    if size != ends[-1] or size > self._max_capacity_bytes:
                        raise ValueError(
                            "object size incompatible with configured layout or capacity"
                        )
                    while self._used + size > self._max_capacity_bytes:
                        victim = next(
                            (
                                old
                                for old in self._entries
                                if not self._pins[old] and old != self._moving
                            ),
                            None,
                        )
                        if victim is None:
                            raise BufferError("all eviction candidates in use")
                        self._drop(victim)
                    raw = "lmcache-mp-qat/" + uuid4().hex
                    payload = bytes(obj.byte_array.cast("B")[:size])
                    if len(payload) != size or self._store.put(raw, payload) != 0:
                        raise OSError("Mooncake raw store failed")
                    self._entries[key] = _Record(raw, ends, size)
                    self._stored_objects += 1
                    self._used += size
                    written += size
                    self._notify_keys_stored([key], [size])
                self._schedule()
            except Exception:
                logger.exception("Mooncake L2 store task failed")
                success = False
            self._publish(0, task, L2StoreResult(success, written))
            return task

    def _schedule(self):
        if not self._migration_enabled:
            return
        if (
            self._closed
            or self._moving is not None
            or self._used * 10 < self._max_capacity_bytes * 7
        ):
            return
        for key, record in self._entries.items():
            if not self._pins[key] and not record.attempted:
                self._moving = key
                record.attempted = True
                self._migration.submit(self._migrate, key, record)
                break

    def _migrate(self, key, record):
        names = []
        try:
            data = self._store.get(record.raw)
            if data is None or len(data) != record.ends[-1]:
                raise OSError("incomplete raw source")
            start = total = 0
            for index, end in enumerate(record.ends):
                name = f"{record.raw}/{index}"
                if self._store.put_compressed(name, data[start:end], "qat") != 0:
                    raise OSError("Mooncake QAT store failed")
                names.append(name)
                physical = self._store.compressed_storage_key(name)
                replicas = self._store.batch_get_replica_desc([physical]).get(
                    physical, []
                )
                if len(replicas) != 1:
                    raise ValueError("expected one memory replica")
                size = replicas[0].get_memory_descriptor().buffer_descriptor.size
                if size <= 0:
                    raise ValueError("empty compressed replica")
                total += size
                start = end
            with self._lock:
                if total < record.size and not self._pins[key] and not self._closed:
                    self._remove([record.raw])
                    self._used += total - record.size
                    record.groups, record.size = tuple(names), total
                    self._migrated += 1
                    names.clear()
        except Exception:
            logger.exception("Mooncake migration failed; retaining raw object")
        finally:
            with self._lock:
                self._remove(
                    [self._store.compressed_storage_key(name) for name in names]
                )
                self._moving = None
                self._schedule()

    def submit_lookup_and_lock_task(self, keys, group_layout_descs):
        with self._lock:
            task = next(self._ids)
            bitmap = Bitmap(len(keys))
            for index, key in enumerate(keys):
                if key in self._entries:
                    self._entries.move_to_end(key)
                    self._pins[key] += 1
                    bitmap.set(index)
            self._publish(1, task, bitmap)
            return task

    def submit_unlock(self, keys):
        with self._lock:
            for key in keys:
                if self._pins[key] <= 0:
                    raise ValueError("unbalanced Mooncake unlock")
                self._pins[key] -= 1
                if not self._pins[key]:
                    del self._pins[key]

    def submit_load_task(self, keys, objects):
        with self._lock:
            task = next(self._ids)
            selected = [
                (index, key, obj, self._entries[key])
                for index, (key, obj) in enumerate(zip(keys, objects, strict=True))
                if key in self._entries
                and obj.get_size() == self._entries[key].ends[-1]
            ]
            bitmap = Bitmap(len(keys))
            early = bool(selected) and all(
                rec.groups and rec.ends == selected[0][3].ends
                for _, _, _, rec in selected
            )
            tracker = FillTracker([obj for _, _, obj, _ in selected]) if early else None
            self._pins.update(key for _, key, _, _ in selected)
            self._load.submit(self._read, task, selected, bitmap, tracker)
            if early:
                self._fills[task] = tracker
                for index, _, _, _ in selected:
                    bitmap.set(index)
                self._publish(2, task, bitmap)
            return task

    def _read(self, task, selected, bitmap, tracker):
        group_reads = 0
        raw_reads = 0
        try:
            if tracker is not None:
                ends = selected[0][3].ends
                groups = list(zip(*(record.groups for _, _, _, record in selected)))
                buffers = [
                    obj.byte_array.cast("B")[: ends[-1]] for _, _, obj, _ in selected
                ]
                fill_qat_groups(self._store, groups, ends, buffers, tracker)
                group_reads = len(selected)
            else:
                for index, _, obj, record in selected:
                    dest = obj.byte_array.cast("B")[: record.ends[-1]]
                    if record.groups:
                        if len(dest) != record.ends[-1]:
                            raise ValueError("insufficient Mooncake destination")
                        base = ctypes.addressof(ctypes.c_ubyte.from_buffer(dest))
                        start = 0
                        for name, end in zip(record.groups, record.ends):
                            written = self._store.get_compressed_into(
                                name, base + start, end - start, "qat"
                            )
                            if written != end - start:
                                logger.error("Incomplete Mooncake read: %s", written)
                                break
                            start = end
                        if start != record.ends[-1]:
                            continue
                        group_reads += 1
                    else:
                        dest[:] = self._store.get(record.raw)
                        raw_reads += 1
                    bitmap.set(index)
        except Exception:
            if tracker is not None and not tracker.failed:
                tracker.settle(False)
            logger.exception("Mooncake L2 read failed")
        finally:
            with self._lock:
                self._group_reads += group_reads
                self._raw_reads += raw_reads
                self.submit_unlock([key for _, key, _, _ in selected])
                if tracker is None:
                    self._publish(2, task, bitmap)

    def get_memory_tags(self):
        return MemoryTags(MemorySegment.STORAGE, MemoryResidency.REMOTE)

    def get_usage(self):
        with self._lock:
            by_salt = Counter()
            for key, record in self._entries.items():
                by_salt[key.cache_salt] += record.size
            return AdapterUsage(
                total_bytes_used=self._used,
                total_capacity_bytes=self._max_capacity_bytes,
                bytes_by_cache_salt=MappingProxyType(dict(by_salt)),
            )

    def report_status(self):
        with self._lock:
            return dict(
                is_healthy=not self._closed,
                migrated_objects=self._migrated,
                grouped_reads=self._group_reads,
                raw_reads=self._raw_reads,
                total_stored_objects=self._stored_objects,
                current_size_bytes=self._used,
                stored_object_count=len(self._entries),
                max_capacity_bytes=self._max_capacity_bytes,
            )

    def close(self):
        with self._lock:
            self._closed = True
        self._migration.shutdown(wait=True)
        self._load.shutdown(wait=True)
        with self._lock:
            for key in list(self._entries):
                self._drop(key)
            self._remove(tuple(self._garbage))
            if self._garbage:
                logger.error(
                    "Failed to remove %d Mooncake records on close", len(self._garbage)
                )
            for tracker in self._fills.values():
                tracker.release()
            self._fills.clear()
            for event in self._events:
                event.close()
            self._store.close()
