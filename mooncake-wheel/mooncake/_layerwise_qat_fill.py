"""Mooncake Store operations for LMCache MP layer groups."""

import ctypes


def compressed_group_size(store, names):
    keys = [store.compressed_storage_key(name) for name in names]
    descriptors = store.batch_get_replica_desc(keys)
    total = 0
    for key in keys:
        replicas = descriptors.get(key, [])
        if len(replicas) != 1:
            raise ValueError("expected one memory replica")
        size = replicas[0].get_memory_descriptor().buffer_descriptor.size
        if size <= 0:
            raise ValueError("empty compressed replica")
        total += size
    return total


def fill_qat_groups(store, group_keys, ends, destinations, tracker):
    """Fill contiguous ranges; the MP caller owns the buffers until settlement.

    group_keys is group-major: one immutable Store key per destination per
    range. ends contains object-relative exclusive offsets from the layout.
    The caller must register the tracker before making the objects readable.
    """
    try:
        buffers = [memoryview(destination).cast("B") for destination in destinations]
        if not buffers or not ends or len(group_keys) != len(ends):
            raise ValueError("empty or inconsistent layer-group plan")
        if any(view.readonly or len(view) != ends[-1] for view in buffers):
            raise ValueError("destination does not match the layer-group plan")
        start = 0
        for keys, end in zip(group_keys, ends):
            if not start < end <= ends[-1] or len(keys) != len(buffers):
                raise ValueError("invalid layer-group range or key count")
            start = end

        bases = [ctypes.addressof(ctypes.c_ubyte.from_buffer(view)) for view in buffers]
        start = 0
        for keys, end in zip(group_keys, ends):
            capacities = [end - start] * len(bases)
            results = store.batch_get_compressed_into(
                keys, [base + start for base in bases], capacities, "qat"
            )
            if results != capacities:
                raise ValueError(
                    f"incomplete Mooncake layer group at {start}: {results}"
                )
            tracker.advance(end)
            start = end
    except BaseException:
        tracker.settle(False)
        raise
    tracker.settle(True)
