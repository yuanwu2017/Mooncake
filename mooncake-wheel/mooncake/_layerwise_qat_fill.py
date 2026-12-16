"""Mooncake Store reader for an LMCache MP batch of same-layout L1 objects."""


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

        start = 0
        for keys, end in zip(group_keys, ends):
            size = end - start
            blocks = store.get_compressed_batch(keys, size, "qat")
            if len(blocks) != len(buffers) or any(
                block is None or len(block) != size for block in blocks
            ):
                raise ValueError("missing or incomplete Mooncake layer group")
            for view, block in zip(buffers, blocks):
                view[start:end] = block
            tracker.advance(end)
            start = end
    except BaseException:
        tracker.settle(False)
        raise
    tracker.settle(True)
