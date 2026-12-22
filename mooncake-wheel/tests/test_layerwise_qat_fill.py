import ctypes
import unittest
from unittest.mock import Mock

from mooncake._layerwise_qat_fill import fill_qat_groups


class TestLayerwiseFill(unittest.TestCase):
    def reader(self, values):
        def read(keys, addresses, capacities, backend):
            self.assertEqual(backend, "qat")
            results = []
            for key, address, capacity in zip(keys, addresses, capacities):
                value = values.get(key)
                if value is None:
                    results.append(-1)
                else:
                    self.assertLessEqual(len(value), capacity)
                    ctypes.memmove(address, value, len(value))
                    results.append(len(value))
            return results

        return read

    def test_partial_tail_and_watermarks(self):
        buffers = [bytearray(3), bytearray(3)]
        store, tracker = Mock(), Mock()
        store.batch_get_compressed_into.side_effect = self.reader(
            {"a0": b"ab", "b0": b"cd", "a1": b"e", "b1": b"f"}
        )
        snapshots = []
        tracker.advance.side_effect = lambda end: snapshots.append(
            (end, [bytes(view) for view in buffers])
        )
        keys = [["a0", "b0"], ["a1", "b1"]]
        fill_qat_groups(store, keys, [2, 3], buffers, tracker)
        self.assertEqual(snapshots, [(2, [b"ab\0", b"cd\0"]), (3, [b"abe", b"cdf"])])
        self.assertEqual(store.batch_get_compressed_into.call_count, 2)
        tracker.settle.assert_called_once_with(True)

    def test_missing_group_not_published(self):
        store, tracker = Mock(), Mock()
        store.batch_get_compressed_into.side_effect = self.reader(
            {"a": b"a", "b": b"b", "c": b"x"}
        )
        buffers = [bytearray(2), bytearray(2)]
        with self.assertRaises(ValueError):
            fill_qat_groups(store, [["a", "b"], ["c", "d"]], [1, 2], buffers, tracker)
        tracker.advance.assert_called_once_with(1)
        tracker.settle.assert_called_once_with(False)
        self.assertEqual(buffers, [b"ax", b"b\0"])

    def test_short_read_not_published(self):
        store, tracker = Mock(), Mock()
        store.batch_get_compressed_into.side_effect = self.reader({"a": b"x"})
        with self.assertRaises(ValueError):
            fill_qat_groups(store, [["a"]], [2], [bytearray(2)], tracker)
        tracker.advance.assert_not_called()
        tracker.settle.assert_called_once_with(False)

    def test_invalid_layout_does_not_read(self):
        store, tracker = Mock(), Mock()
        with self.assertRaises(ValueError):
            fill_qat_groups(store, [["a"], ["b"]], [3, 2], [bytearray(2)], tracker)
        store.batch_get_compressed_into.assert_not_called()
        tracker.advance.assert_not_called()
        tracker.settle.assert_called_once_with(False)
