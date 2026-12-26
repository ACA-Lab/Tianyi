"""Read MIRNet topology and weights from the Keras SavedModel."""


def varint(b, i):
    n = 0
    s = 0
    while True:
        v = b[i]
        i += 1
        n |= (v & 127) << s
        if v < 128:
            return n, i
        s += 7


def fields(b):
    i = 0
    while i < len(b):
        key, i = varint(b, i)
        t = key & 7
        if t == 0:
            v, i = varint(b, i)
        elif t == 2:
            n, i = varint(b, i)
            v = b[i : i + n]
            i += n
        elif t == 5:
            v = b[i : i + 4]
            i += 4
        elif t == 1:
            v = b[i : i + 8]
            i += 8
        else:
            raise ValueError(t)
        yield key >> 3, v


def graph(path):
    import json

    _, node = next(fields(path.read_bytes()))
    return next(
        json.loads(x)["config"]
        for _, x in fields(node)
        if isinstance(x, bytes) and x.startswith(b"{")
    )


def entries(index):
    # This SavedModel checkpoint has one uncompressed TensorBundle data block.
    data = index.read_bytes()
    meta, _ = varint(data, len(data) - 48)
    end = meta - 5
    assert data[end] == 0
    restarts = int.from_bytes(data[end - 4 : end], "little")
    end -= 4 * (1 + restarts)
    key = b""
    i = 0
    while i < end:
        common, i = varint(data, i)
        new, i = varint(data, i)
        length, i = varint(data, i)
        key = key[:common] + data[i : i + new]
        i += new
        yield key.decode(), dict(fields(data[i : i + length]))
        i += length
    assert i == end


def tensors(root):
    """Read the original uncompressed TF bundle without optimizer slots."""
    import numpy as np

    entries_by_name = dict(entries(root / "variables.index"))
    objects = entries_by_name["_CHECKPOINTABLE_OBJECT_GRAPH"]
    data = (root / "variables.data-00000-of-00001").read_bytes()
    length, start = varint(data, objects[4])
    graph_bytes = data[start + 4 : start + 4 + length]
    arrays = {}
    for _, node in fields(graph_bytes):
        for k, v in fields(node):
            if k != 2:
                continue
            attr = dict(fields(v))
            path = attr[3].decode()
            if not path.startswith("layer_with_weights-") or "OPTIMIZER_SLOT" in path:
                continue
            name = attr[2].decode()
            entry = entries_by_name[path]
            shape = tuple(dict(fields(b))[1] for n, b in fields(entry[2]) if n == 2)
            assert (
                entry[1] == 1 and np.prod(shape) * 4 == entry[5] and name not in arrays
            )
            arrays[name] = (
                np.frombuffer(data, "<f4", count=entry[5] // 4, offset=entry.get(4, 0))
                .reshape(shape)
                .copy()
            )
    assert len(arrays) == 1012
    return arrays
