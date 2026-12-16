import unittest
from unittest.mock import Mock, call

from mooncake._layerwise_qat_fill import fill_qat_groups


class TestLayerwiseFill(unittest.TestCase):
    def test_partial_tail_and_watermarks(self):
        buffers = [bytearray(3), bytearray(3)]
        store, tracker = Mock(), Mock()
        store.get_compressed_batch.side_effect = [[b"ab", b"cd"], [b"e", b"f"]]
        snapshots = []
        tracker.advance.side_effect = lambda end: snapshots.append(
            (end, [bytes(view) for view in buffers])
        )
        keys = [["a0", "b0"], ["a1", "b1"]]
        fill_qat_groups(store, keys, [2, 3], buffers, tracker)
        self.assertEqual(snapshots, [(2, [b"ab\0", b"cd\0"]), (3, [b"abe", b"cdf"])])
        self.assertEqual(
            store.get_compressed_batch.call_args_list,
            [call(keys[0], 2, "qat"), call(keys[1], 1, "qat")],
        )
        tracker.settle.assert_called_once_with(True)

    def test_missing_group_not_published(self):
        store, tracker = Mock(), Mock()
        store.get_compressed_batch.side_effect = [[b"a", b"b"], [b"x", None]]
        buffers = [bytearray(2), bytearray(2)]
        with self.assertRaises(ValueError):
            fill_qat_groups(store, [["a", "b"], ["c", "d"]], [1, 2], buffers, tracker)
        tracker.advance.assert_called_once_with(1)
        tracker.settle.assert_called_once_with(False)
        self.assertEqual(buffers, [b"a\0", b"b\0"])

    def test_invalid_layout_does_not_read(self):
        store, tracker = Mock(), Mock()
        with self.assertRaises(ValueError):
            fill_qat_groups(store, [["a"], ["b"]], [3, 2], [bytearray(2)], tracker)
        store.get_compressed_batch.assert_not_called()
        tracker.advance.assert_not_called()
        tracker.settle.assert_called_once_with(False)
