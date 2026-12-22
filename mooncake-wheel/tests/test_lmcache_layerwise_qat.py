import ctypes
from threading import Event
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch
from importlib.util import find_spec


class _Object:
    def __init__(self, value):
        self.byte_array = memoryview(bytearray(value))
        self.data_ptr = ctypes.addressof(ctypes.c_ubyte.from_buffer(self.byte_array))

    def get_size(self):
        return len(self.byte_array)


class _Store(dict):
    def __init__(self):
        super().__init__()
        self.second = Event()
        self.resume = Event()
        self.fail = False

    def put(self, key, value):
        self[key] = value
        return 0

    def compressed_storage_key(self, name):
        return "encoded/" + name

    def put_compressed(self, name, value, backend):
        return self.put(self.compressed_storage_key(name), value)

    def batch_get_replica_desc(self, names):
        replica = SimpleNamespace(
            get_memory_descriptor=lambda: SimpleNamespace(
                buffer_descriptor=SimpleNamespace(size=2)
            )
        )
        return {name: [replica] for name in names if name in self}

    def get_compressed_into(self, name, address, capacity, backend):
        value = self[self.compressed_storage_key(name)]
        assert len(value) == capacity and backend == "qat"
        ctypes.memmove(address, value, capacity)
        return capacity - 1 if self.fail and name.endswith("/1") else capacity

    def batch_get_compressed_into(self, names, addresses, capacities, backend):
        if names[0].endswith("/1"):
            self.second.set()
            assert self.resume.wait(10)
            if self.fail:
                return [-1] * len(names)

        return [
            self.get_compressed_into(name, address, capacity, backend)
            for name, address, capacity in zip(names, addresses, capacities)
        ]

    def remove(self, name, force):
        del self[name]
        return 0

    def close(self):
        pass


@skipUnless(find_spec("lmcache"), "requires the Layerwise MP build of LMCache")
class TestAdapter(TestCase):
    def test_mixed_batch_direct_read(self):
        from lmcache.v1.distributed.api import ObjectKey
        from mooncake.lmcache_layerwise_qat import MooncakeLayerwiseQatAdapter

        store = _Store()
        config = dict(capacity_bytes=20, group_ends={"0": [4, 8]}, setup={})
        with patch.object(
            MooncakeLayerwiseQatAdapter, "_open_store", return_value=store
        ):
            adapter = MooncakeLayerwiseQatAdapter(config)
        try:
            keys = [ObjectKey(name, "model", 0) for name in (b"first", b"second")]
            adapter.submit_store_task(
                keys, [_Object(b"abcdefgh"), _Object(b"raw-data")]
            )
            adapter._migration.submit(lambda: None).result(10)
            self.assertEqual(adapter.report_status()["migrated_objects"], 1)
            for fail in (False, True):
                store.fail = fail
                targets = [_Object(bytes(8)), _Object(bytes(8))]
                task = adapter.submit_load_task(keys, targets)
                adapter._load.submit(lambda: None).result(10)
                self.assertIsNone(adapter.take_load_fill(task))
                result = adapter.query_load_result(task)
                self.assertEqual(result.test(0), not fail)
                self.assertTrue(result.test(1))
                if not fail:
                    self.assertEqual(bytes(targets[0].byte_array), b"abcdefgh")
                self.assertEqual(bytes(targets[1].byte_array), b"raw-data")
        finally:
            adapter.close()

    def test_controller_handoff(self):
        from lmcache.v1.distributed.api import ObjectKey
        from lmcache.v1.distributed.l2_adapters.plugin_l2_adapter import (
            PluginL2AdapterConfig,
            _create_plugin_adapter,
        )
        from lmcache.v1.distributed.pending_fill import FillFailedError
        from mooncake.lmcache_layerwise_qat import (
            MooncakeLayerwiseQatAdapter as Adapter,
        )

        for fail in (False, True):
            with self.subTest(fail=fail):
                store = _Store()
                store.fail = fail
                config = PluginL2AdapterConfig(
                    Adapter.__module__,
                    Adapter.__name__,
                    dict(capacity_bytes=10, group_ends={"0": [4, 8]}, setup={}),
                )
                with patch.object(Adapter, "_open_store", return_value=store):
                    adapter = _create_plugin_adapter(config)
                try:
                    key = ObjectKey(b"first", "model", 0)
                    adapter.submit_store_task([key], [_Object(b"abcdefgh")])
                    adapter._migration.submit(lambda: None).result(10)
                    self.assertEqual(adapter.report_status()["current_size_bytes"], 4)
                    self.assertEqual(adapter.get_usage().total_bytes_used, 4)
                    self.assertEqual(adapter.get_usage().bytes_by_cache_salt, {"": 4})
                    lookup = adapter.submit_lookup_and_lock_task([key], {})
                    self.assertTrue(
                        adapter.query_lookup_and_lock_result(lookup).test(0)
                    )
                    target = _Object(bytes(8))
                    task = adapter.submit_load_task([key], [target])
                    self.assertTrue(adapter.query_load_result(task).test(0))
                    fill = adapter.take_load_fill(task)
                    self.assertIsNone(adapter.take_load_fill(task))
                    adapter.submit_unlock([key])
                    self.assertTrue(store.second.wait(10))
                    fill.wait(4)
                    self.assertEqual(bytes(target.byte_array), b"abcd" + bytes(4))
                    adapter.submit_store_task(
                        [ObjectKey(b"other", "model", 0)], [_Object(b"XXXXXXXX")]
                    )
                    self.assertEqual(len(store), 2)
                    store.resume.set()
                    if fail:
                        with self.assertRaises(FillFailedError):
                            fill.wait(8)
                        fill.release()
                    else:
                        fill.wait(8)
                        self.assertEqual(bytes(target.byte_array), b"abcdefgh")
                finally:
                    store.resume.set()
                    adapter.close()
                self.assertFalse(store)
